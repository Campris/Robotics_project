"""
Confronto finale: ammettenza sola (B nominale e B x0.8) e gli actor allenati, su episodi DIVERSI da quelli di confronto_sac.py,
anche fuori dai range del training.
    python confronto_attori.py                              # tutte le politiche che mancano in --out
    python confronto_attori.py --politiche t3               # solo una (le altre restano quelle gia' salvate)
    python confronto_attori.py --rifai                      # rigioca tutto

Griglia: 6 pazienti x 4 ritardi x 4 casi di sussulti = 96 episodi per politica.
    pazienti   riposo min / medio / max (dentro il training: K_ANT_RANGE, K_LAT_RANGE di tissue.py)
               contratto 1600 / 1900 / 2200 N/m (K_CONTRACTED_RANGE di tissue.py: FUORI dal training di t1 e t2, dentro t3 e t4)
    ritardi    2, 4, 6 ms (dentro il training di tutti) e 10 ms (fuori da t3 e t4, 1.3-7 ms)
    sussulti   0: nessuno nella scansione; 6, 8, 10: semi mai usati in confronto_sac.py
               (6: tre sussulti medi; 8: uno solo da ~15 mm; 10: raffica di sussulti piccoli)
Stesso seme e stesse options per tutte le politiche: cambia solo chi sceglie l'azione (deterministic=True).
Metriche sulla forza VERA; "_scan" = solo fino a 25.5 s, prima della frenata in fondo alla riga.
Scrive in --out un CSV per politica (metriche) e un .npz (forza vera ogni 10 ms, per i grafici).
"""
import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from prova_sac import gioca
from sac import SAC
from sac_env import AdmittanceEnv

B08 = "B x0.8"      # azione costante (-1, 0): B_d = 0.8 B_nom, F_add = 0. La baseline del livello 7: il miglior B costante
POLITICHE = {
    "ammettenza": None,                                          # azione (0, 0): B_d = B_nom, l'ammettenza nominale
    "amm08": B08,
    "t1": "out_sac/v4_700k_rit11_wda01/sac_ammettenza_v4.pt",   # ritardo 1.3-11 ms, W_DA 0.1
    "t2": "out_sac/v4_700k_rit15_wda1/sac_ammettenza_v4.pt",    # ritardo 1.3-15 ms, W_DA 1
    "t3": "out_sac/v4_700k_rit7_contr25/sac_ammettenza_v4.pt",  # ritardo 1.3-7 ms, W_DA 1, 25 % pazienti contratti
    "t4": "out_sac/v4_1M_rit7_profili_s0/sac_ammettenza_v4.pt",  # come t3, ma 4 profili misurati 240-2200 N/m, 1M passi
    "t5": "out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt",     # come t4, ma eventi d'esame addominale e rigidezza che cambia; costo compresso, Huber, entropia -3
}
PAZIENTI = {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0),
            "contratto 1600": (1600.0, 1600.0), "contratto 1900": (1900.0, 1900.0), "contratto 2200": (2200.0, 2200.0)}
RITARDI = (2, 4, 6, 10)
SUSSULTI = (0, 6, 8, 10)
CUT = 25.5          # [s] fine della parte "scansione" (la riga dura 25.9 s)
F_LOSS = 1.0        # [N] sotto questa forza vera il contatto e' perso (come in sac_env.py)


class AzioneCostante:
    """Fa le veci dell'actor per la baseline B x0.8: sempre la stessa azione (-1, 0)."""
    def act(self, o, deterministic=True):
        return np.array([-1.0, 0.0], dtype=np.float32)


def agente(pol, env):
    """Chi sceglie l'azione: None = ammettenza nominale (azione 0, 0), AzioneCostante = B x0.8, altrimenti l'actor."""
    if POLITICHE[pol] == B08:
        return AzioneCostante()
    if POLITICHE[pol] is None:
        return None
    agent = SAC(env.observation_space.shape[0], env.action_space.shape[0], env.action_space.low, env.action_space.high)
    agent.load(POLITICHE[pol])
    return agent


def episodio(args):
    """args = (politica, nome del paziente, k_ant, k_lat, ritardo [ms], seme dei sussulti): una riga di metriche e la forza vera."""
    pol, paz, k_ant, k_lat, d, ev = args
    torch.set_num_threads(1)
    env = AdmittanceEnv()
    r = gioca(env, dict(k_ant=k_ant, k_lat=k_lat, delay_steps=d, events_seed=ev), agente(pol, env))
    return metriche(r, dict(politica=pol, paziente=paz, ritardo=d, sussulti=ev))


def metriche(r, chiavi):
    """Da un episodio di gioca(): la riga di metriche (chiavi + numeri) e la forza vera ogni 10 ms."""
    e = r["F_DES"] - r["fn"]
    m = r["t"] < CUT
    lp = np.convolve(e, np.ones(100) / 100, mode="same")           # media mobile su 0.1 s
    hp = (e - lp)[100:-100]                                          # quello che resta: sopra ~10 Hz
    da = np.sqrt(np.diff(r["aB"]) ** 2 + np.diff(r["aF"]) ** 2)
    riga = dict(**chiavi,
                e_rms=float(np.sqrt(np.mean(e ** 2))), e_rms_scan=float(np.sqrt(np.mean(e[m] ** 2))),
                sopra=float(-e.min()), sotto=float(e.max()), sopra_scan=float(-e[m].min()), sotto_scan=float(e[m].max()),
                vibrazione=float(hp.std()), entro_01=r["entro_01"], perdita=float(100 * np.mean(r["fn"] < F_LOSS)),
                Bd_medio=float(r["Bd"].mean()), Fadd_std=float(r["F_add"].std()), scatti=float(da.mean()))
    fn10 = r["fn"][: len(r["fn"]) // 10 * 10].reshape(-1, 10).mean(axis=1)   # forza vera ogni 10 ms
    return riga, fn10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--politiche", nargs="+", default=list(POLITICHE), choices=list(POLITICHE))
    ap.add_argument("--processi", type=int, default=10)
    ap.add_argument("--out", default="out_sac/confronto_attori")
    ap.add_argument("--rifai", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    for pol in a.politiche:
        if (out / f"{pol}.csv").exists() and not a.rifai:
            print(f"{pol}: gia' fatto ({out / f'{pol}.csv'})")
            continue
        if POLITICHE[pol] not in (None, B08) and not Path(POLITICHE[pol]).exists():
            print(f"{pol}: mancano i pesi {POLITICHE[pol]}, salto")
            continue
        lavori = [(pol, p, *PAZIENTI[p], d, ev) for p, d, ev in itertools.product(PAZIENTI, RITARDI, SUSSULTI)]
        print(f"{pol}: {len(lavori)} episodi su {a.processi} processi ...", flush=True)
        with Pool(a.processi) as pool:
            res = pool.map(episodio, lavori)
        righe = [r for r, _ in res]
        with open(out / f"{pol}.csv", "w") as f:
            f.write(",".join(righe[0]) + "\n")
            for r in righe:
                f.write(",".join(str(v) for v in r.values()) + "\n")
        np.savez_compressed(out / f"{pol}.npz", **{f"{p}|{d}|{ev}": fn for (_, p, _, _, d, ev), (_, fn) in zip(lavori, res)})
        e = np.array([r["e_rms"] for r in righe])
        print(f"{pol}: e_rms medio {e.mean():.4f} N, sopra max {max(r['sopra'] for r in righe):.3f} N, "
              f"sotto max {max(r['sotto'] for r in righe):.3f} N, perdita di contatto max {max(r['perdita'] for r in righe):.1f} %", flush=True)


if __name__ == "__main__":
    main()
