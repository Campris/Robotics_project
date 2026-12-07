"""
Confronto definitivo per l'ecografia ADDOMINALE: ammettenza nominale, B x0.8, t4 e t5 sugli stessi pazienti e sugli
stessi eventi (azione deterministica).
    python confronto_finale.py                  # gioca quello che manca (~45 min su 11 processi; riparte da parziali/)
    python confronto_finale.py --rifai
    python confronto_finale.py --solo-grafici

Pazienti: le 4 rigidezze dell'addome misurate in vivo (k anteriore / laterale, N/m), come confronto_scansione.py
    rilassato 290 / 255 (Remus 2024), riposo 485 / 810 (Tran 2016), attivato 1410 / 1220 (Remus 2024),
    contratto 1900 / 1900 (Tran 2016, Valsalva).
Ritardi 2, 4, 6 ms.

A) Un evento alla volta, sulla diagonale di 27 s (eventi.csv): 12 casi x 4 pazienti x 3 ritardi x 3 realizzazioni.
   Gli intervalli degli eventi sono quelli di tissue.randomize_esame (fonti in REGISTRO_TRAINING.md):
     respiro tranquillo   solo respiro, parete 3-6 mm, un respiro ogni 4-6 s
     respiro affannato    solo respiro, parete 9-12 mm, un respiro ogni 2.5-3.5 s (profondo e veloce)
     sussulti, tosse, singhiozzo, battito, si sposta, si ritrae, trasalimento, apnea, irrigidimento
     esame misto          piu' famiglie insieme, estratte come nel training (almeno due)
   La stessa realizzazione (esame_seed) vale per tutti i pazienti, i ritardi e i controllori.
B) La serpentina intera (scansione.csv): i 6 scenari di confronto_scansione.py, 4 pazienti x 3 ritardi.
"""
import argparse
import csv
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import confronto_scansione as cs
from confronto_attori import agente, metriche
from prova_sac import gioca
from sac_env import AdmittanceEnv
from tissue import FAMIGLIE, Breathing

POL = ("ammettenza", "amm08", "t4", "t5")
PAZIENTI = cs.PAZIENTI
RITARDI = (2, 4, 6)
SEMI = (0, 1, 2)
EVENTI = ["respiro tranquillo", "respiro affannato", "sussulti", "tosse", "singhiozzo", "battito", "si sposta",
          "si ritrae", "trasalimento", "apnea", "irrigidimento", "esame misto"]
RESPIRO = {"respiro tranquillo": (4.0, 6.0, 0.003, 0.006), "respiro affannato": (2.5, 3.5, 0.009, 0.012)}
D_TRACCE, SEME_TRACCE = 4, 0      # le serie temporali si salvano solo per questo ritardo e questa realizzazione


def seme_esame(ev, seme):
    return 9000 + 100 * EVENTI.index(ev) + seme        # mai usati prima (validazione: 5000-5029)


def famiglie(ev, seme):
    if ev in RESPIRO:
        return []
    if ev != "esame misto":
        return [ev]
    rng = np.random.default_rng(seme_esame(ev, seme) + 50)
    while True:                                         # come nel training, ma almeno due famiglie
        f = [x for x, p in FAMIGLIE.items() if rng.uniform() < p]
        if len(f) >= 2:
            return f


class Respiro:
    """scenario: cambia solo il respiro (respiro tranquillo / affannato)."""
    def __init__(self, ev, seme):
        rng = np.random.default_rng(seme_esame(ev, seme) + 77)
        t0, t1, a0, a1 = RESPIRO[ev]
        self.T, self.a = rng.uniform(t0, t1), rng.uniform(a0, a1)

    def __call__(self, sim):
        sim.tissue.breathing = Breathing(period=self.T, amp_abdomen=self.a, amp_chest=self.a * 0.0015 / 0.0055)


def episodio_evento(args):
    pol, ev, paz, d, seme = args
    torch.set_num_threads(1)
    env = AdmittanceEnv()
    k_ant, k_lat = PAZIENTI[paz]
    opz = dict(delay_steps=d, k_ant=k_ant, k_lat=k_lat, esame_seed=seme_esame(ev, seme), esame_famiglie=famiglie(ev, seme))
    if ev in RESPIRO:
        opz["scenario"] = Respiro(ev, seme)
    r = gioca(env, opz, agente(pol, env))
    riga, fn10 = metriche(r, dict(politica=pol, evento=ev, paziente=paz, ritardo=d, seme=seme))
    riga = {k: v for k, v in riga.items() if not k.endswith("_scan")}
    tracce = None
    if d == D_TRACCE and seme == SEME_TRACCE:          # pelle e rigidezza sotto la sonda, ogni 10 ms
        sim, i0 = env.sim, int(np.searchsorted(env.sim.log["t"], env.t_start))
        t, x, y, zs = (np.asarray(sim.log[k][i0:]) for k in ("t", "x", "y", "zs"))
        n = len(fn10) * 10
        idx = np.arange(0, min(n, len(t)), 10)
        pelle = np.array([zs[i] - sim.tissue.geom.z0(x[i], y[i]) for i in idx])
        k = np.array([sim.tissue.stiff(x[i], y[i], t[i]) for i in idx])
        tracce = dict(fn=fn10, pelle=pelle, k=k)
    return riga, tracce


def scansione(args):
    riga, fn10, k10 = cs.episodio(args)
    return riga, dict(fn=fn10, k=k10)


def nome_file(tipo, args):
    return "_".join(str(x) for x in (tipo, *args)).replace(" ", "-").replace(".", "") + ".npz"


def lavoro(job):
    """Un episodio; il risultato va subito su disco (parziali/), cosi' un'interruzione non perde nulla."""
    tipo, args, cartella = job
    riga, tr = scansione(args) if tipo == "B" else episodio_evento(args)
    if tipo == "B" and args[3] != D_TRACCE:          # serpentine: serie temporali solo a 4 ms
        tr = None
    np.savez_compressed(Path(cartella) / nome_file(tipo, args), riga=json.dumps(riga), **(tr or {}))
    return tipo


def gioca_tutto(out, processi, rifai):
    parz = out / "parziali"; parz.mkdir(exist_ok=True)
    jobs = [("B", (p, paz, sc, d)) for p, paz, sc, d in itertools.product(POL, PAZIENTI, cs.SCENARI, RITARDI)]
    jobs += [("A", (p, ev, paz, d, s)) for p, ev, paz, d, s in itertools.product(POL, EVENTI, PAZIENTI, RITARDI, SEMI)]
    da_fare = [(t, a, str(parz)) for t, a in jobs if rifai or not (parz / nome_file(t, a)).exists()]
    print(f"{len(jobs)} episodi, {len(jobs) - len(da_fare)} gia' fatti, {len(da_fare)} da fare su {processi} processi ...", flush=True)
    if da_fare:
        with Pool(processi) as pool:
            for i, _ in enumerate(pool.imap_unordered(lavoro, da_fare, chunksize=1)):
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(da_fare)}", flush=True)
    for tipo, nome in (("A", "eventi"), ("B", "scansione")):     # rimette insieme csv e serie temporali
        righe, dati = [], {}
        for t, args in jobs:
            if t != tipo:
                continue
            z = np.load(parz / nome_file(t, args))
            righe.append(json.loads(str(z["riga"])))
            chiave = "|".join(str(a) for a in (args[:4] if tipo == "A" else args))
            dati.update({f"{c}|{chiave}": z[c] for c in z.files if c != "riga"})
        with open(out / f"{nome}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(righe[0])); w.writeheader(); w.writerows(righe)
        np.savez_compressed(out / f"tracce_{nome}.npz", **dati)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processi", type=int, default=11)
    ap.add_argument("--out", default="out_sac/confronto_finale")
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--solo-grafici", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.solo_grafici:
        gioca_tutto(out, a.processi, a.rifai)
    import grafici_finale
    grafici_finale.tutti(out)


if __name__ == "__main__":
    main()
