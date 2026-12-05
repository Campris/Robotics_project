"""
Confronto su tanti episodi: ammettenza sola contro ammettenza + actor allenato, a PARITA' di disturbi.
    python confronto_sac.py
    python confronto_sac.py --pesi out_sac/sac_ammettenza_v4.pt --processi 8

Griglia: 3 pazienti x 3 ritardi x 4 casi di sussulti = 36 episodi, ognuno giocato due volte:
    ammettenza   azione (0, 0): B_d = B_nom, F_add = 0 (il controllore senza SAC)
    SAC          l'actor allenato, azione al centro della nuvola (deterministic=True)
Stesso seme e stesse options -> stesso paziente, ritardo, sussulti e rumore del sensore: cambia solo chi sceglie l'azione.
Gli episodi girano in parallelo (uno per processo). Il gioco di un episodio e' gioca() di prova_sac.py.
Metriche sulla forza VERA durante la scansione. Scrive la tabella, i riassunti, un CSV e un grafico in --out.
"""
import argparse
import csv
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from prova_sac import gioca
from sac import SAC
from sac_env import AdmittanceEnv

PAZIENTI = {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0)}  # (k_ant, k_lat) [N/m]
RITARDI = (2, 6, 10)            # passi da 1 ms: 10 e' fuori dal range del tentativo 3 (1-7): vedi confronto_attori.py
SUSSULTI = (0, 1, 7, 9)         # 0: nessun sussulto nella finestra; 1, 7, 9: sussulti durante la scansione
POLITICHE = ("ammettenza", "SAC")


def episodio(args):
    """args = (pesi, politica, paziente, ritardo, seme dei sussulti) -> dict di metriche."""
    pesi, politica, paz, delay, ev = args
    torch.set_num_threads(1)
    env = AdmittanceEnv()
    agent = None
    if politica == "SAC":
        agent = SAC(env.observation_space.shape[0], env.action_space.shape[0], env.action_space.low, env.action_space.high)
        agent.load(pesi)
    k_ant, k_lat = PAZIENTI[paz]
    r = gioca(env, dict(k_ant=k_ant, k_lat=k_lat, delay_steps=delay, events_seed=ev), agent)
    return dict(politica=politica, paziente=paz, ritardo=delay, sussulti=ev, ritorno=r["ret"], e_rms=r["e_rms"],
                sopra=r["over"], sotto=r["under"], entro_01=r["entro_01"])


def riassunto(res, chiave, valori):
    """Media di e_rms per ogni valore di chiave (paziente, ritardo, sussulti), ammettenza contro SAC."""
    print(f"\n{chiave:>14s}{'ammettenza':>12s}{'SAC':>10s}{'diff':>9s}")
    for v in valori:
        e = {p: np.mean([r["e_rms"] for r in res if r["politica"] == p and r[chiave] == v]) for p in POLITICHE}
        print(f"{str(v):>14s}{e['ammettenza']:12.4f}{e['SAC']:10.4f}{100 * (1 - e['SAC'] / e['ammettenza']):+8.1f}%")


def grafico(coppie, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    colori = {d: c for d, c in zip(RITARDI, ("tab:green", "tab:orange", "tab:red"))}
    for (paz, d, ev), (a, s) in coppie.items():
        ax[0].scatter(a["e_rms"], s["e_rms"], color=colori[d], s=30)
    lim = max(max(a["e_rms"], s["e_rms"]) for a, s in coppie.values()) * 1.05
    ax[0].plot([0, lim], [0, lim], "k--", lw=0.8)
    for d, c in colori.items():
        ax[0].scatter([], [], color=c, label=f"ritardo {d} ms")
    ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim); ax[0].set_aspect("equal")
    ax[0].set_xlabel("e_rms ammettenza [N]"); ax[0].set_ylabel("e_rms SAC [N]")
    ax[0].set_title("un punto per episodio: sotto la diagonale vince il SAC"); ax[0].legend(); ax[0].grid(alpha=0.3)
    nomi = [f"{p.split()[1]}\nev {ev}" for p in PAZIENTI for ev in SUSSULTI]
    x = np.arange(len(nomi))
    for i, d in enumerate(RITARDI):
        mig = [100 * (1 - coppie[(p, d, ev)][1]["e_rms"] / coppie[(p, d, ev)][0]["e_rms"]) for p in PAZIENTI for ev in SUSSULTI]
        ax[1].bar(x + (i - 1) * 0.27, mig, 0.27, color=colori[d], label=f"ritardo {d} ms")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels(nomi, fontsize=8)
    ax[1].set_ylabel("e_rms ridotto dal SAC [%]"); ax[1].set_title("miglioramento per episodio (positivo = SAC meglio)")
    ax[1].legend(); ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesi", default="out_sac/sac_ammettenza_v4.pt")
    ap.add_argument("--processi", type=int, default=8)
    ap.add_argument("--out", default="out_sac")
    a = ap.parse_args()

    lavori = [(a.pesi, pol, paz, d, ev) for paz, d, ev in itertools.product(PAZIENTI, RITARDI, SUSSULTI) for pol in POLITICHE]
    print(f"{len(lavori)} episodi ({len(lavori) // 2} casi x 2 politiche) su {a.processi} processi, pesi {a.pesi} ...", flush=True)
    with Pool(a.processi) as pool:
        res = pool.map(episodio, lavori)

    coppie = {}
    for r in res:
        coppie.setdefault((r["paziente"], r["ritardo"], r["sussulti"]), [None, None])[POLITICHE.index(r["politica"])] = r

    print(f"\n{'paziente':14s}{'rit':>4s}{'ev':>4s}{'e_rms amm':>11s}{'e_rms SAC':>11s}{'diff':>8s}"
          f"{'sopra amm':>11s}{'sopra SAC':>11s}{'sotto amm':>11s}{'sotto SAC':>11s}")
    for (paz, d, ev), (am, sa) in coppie.items():
        print(f"{paz:14s}{d:4d}{ev:4d}{am['e_rms']:11.4f}{sa['e_rms']:11.4f}{100 * (1 - sa['e_rms'] / am['e_rms']):+7.1f}%"
              f"{am['sopra']:11.3f}{sa['sopra']:11.3f}{am['sotto']:11.3f}{sa['sotto']:11.3f}")

    riassunto(res, "paziente", PAZIENTI)
    riassunto(res, "ritardo", RITARDI)
    riassunto(res, "sussulti", SUSSULTI)

    e_am = np.array([c[0]["e_rms"] for c in coppie.values()])
    e_sa = np.array([c[1]["e_rms"] for c in coppie.values()])
    vinte = int(np.sum(e_sa < e_am))
    print(f"\nTOTALE su {len(coppie)} episodi")
    print(f"  e_rms medio     ammettenza {e_am.mean():.4f} N   SAC {e_sa.mean():.4f} N   ({100 * (1 - e_sa.mean() / e_am.mean()):+.1f} %)")
    print(f"  SAC meglio in   {vinte}/{len(coppie)} episodi")
    for chiave in ("sopra", "sotto"):
        m = {p: max(r[chiave] for r in res if r["politica"] == p) for p in POLITICHE}
        print(f"  {chiave} massimo  ammettenza {m['ammettenza']:.3f} N   SAC {m['SAC']:.3f} N")

    out = Path(a.out); out.mkdir(exist_ok=True)
    with open(out / "confronto_sac.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader(); w.writerows(res)
    grafico(coppie, out / "confronto_sac.png")
    print(f"\nsalvati {out / 'confronto_sac.csv'} e {out / 'confronto_sac.png'}")


if __name__ == "__main__":
    main()
