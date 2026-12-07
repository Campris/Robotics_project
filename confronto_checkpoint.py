"""
I pesi intermedi di un training (sac_ammettenza_v4_<k>k.pt, salvati con train_sac.py --keep-every) sulla griglia di
confronto_attori.py, ritardi 2-6 ms (dentro il training): dove smette di migliorare l'actor?
    python confronto_checkpoint.py                    # t4: out_sac/v4_1M_rit7_profili_s0
    python confronto_checkpoint.py --solo-grafici
Con azione deterministica e gli stessi 72 episodi per ogni peso: 6 pazienti x 2, 4, 6 ms x sussulti 0, 6, 8, 10.
Il grafico mette accanto il registro del training (azioni pescate a caso, un episodio a riga) e la prova deterministica.
"""
import argparse
import csv
import itertools
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import confronto_attori as ca

PROFILI = ["riposo", "rilassato", "attivato", "contratto"]       # colonna profilo del registro (tissue.PROFILI)
COL = {"riposo": "#257de0", "rilassato": "#8ecbff", "attivato": "#f47230", "contratto": "#c0392b"}


def pesi(cartella):
    return sorted(Path(cartella).glob("sac_ammettenza_v4_*k.pt"), key=lambda p: int(p.stem.split("_")[-1][:-1]))


def gioca(cartella, out, processi):
    for p in pesi(cartella):
        ca.POLITICHE[p.stem.split("_")[-1]] = str(p)                 # "100k" -> file dei pesi
    lavori = [(k, paz, *ca.PAZIENTI[paz], d, ev) for k in ca.POLITICHE if k.endswith("k")
              for paz, d, ev in itertools.product(ca.PAZIENTI, (2, 4, 6), ca.SUSSULTI)]
    print(f"{len(lavori)} episodi su {processi} processi ...", flush=True)
    with Pool(processi, initializer=_registra, initargs=(cartella,)) as pool:
        res = pool.map(ca.episodio, lavori, chunksize=2)
    righe = [r for r, _ in res]
    with open(out / "checkpoint.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0])); w.writeheader(); w.writerows(righe)


def _registra(cartella):
    """Nei processi figli (forkserver) POLITICHE va riempito di nuovo."""
    for p in pesi(cartella):
        ca.POLITICHE[p.stem.split("_")[-1]] = str(p)


def grafico(cartella, out, path, riferimento="out_sac/confronto_attori/t3.csv"):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    # registro del training: mediana mobile su 15 episodi, per profilo
    log = list(csv.DictReader(open(Path(cartella) / "log_ammettenza_v4.csv")))
    a = ax[0]
    for i, nome in enumerate(PROFILI):
        r = [x for x in log if int(x["profilo"]) == i]
        passi = np.array([int(x["passo"]) for x in r]) / 1000
        e = np.array([float(x["e_rms"]) for x in r]) * 1000
        med = np.array([np.median(e[max(0, j - 7): j + 8]) for j in range(len(e))])
        a.scatter(passi, e, s=6, color=COL[nome], alpha=0.25, lw=0)
        a.plot(passi, med, color=COL[nome], lw=2, label=nome)
    a.set_yscale("log"); a.set_ylim(10, 200)
    a.set_title("registro del training (azioni pescate): errore RMS per episodio, mediana mobile", fontsize=10)
    a.set_xlabel("passi [migliaia]"); a.set_ylabel("errore RMS [mN]")
    a.legend(frameon=False, ncol=4, fontsize=9, loc="upper right")
    # prova deterministica dei pesi intermedi
    a = ax[1]
    R = list(csv.DictReader(open(out / "checkpoint.csv")))
    ks = sorted({int(r["politica"][:-1]) for r in R})
    t3 = [r for r in csv.DictReader(open(riferimento)) if int(r["ritardo"]) <= 6]
    for gruppo, col, filtro in (("riposo 410-1000 N/m", "#257de0", lambda p: p.startswith("riposo")),
                                ("contratto 1600-2200 N/m", "#c0392b", lambda p: p.startswith("contratto"))):
        y = [1000 * np.mean([float(r["e_rms"]) for r in R if int(r["politica"][:-1]) == k and filtro(r["paziente"])]) for k in ks]
        a.plot(ks, y, color=col, lw=2, marker="o", ms=5, label=f"t4, {gruppo}")
        ref = 1000 * np.mean([float(r["e_rms"]) for r in t3 if filtro(r["paziente"])])
        a.axhline(ref, color=col, lw=1.2, ls="--", label=f"t3 finale, {gruppo.split()[0]}: {ref:.1f} mN")
    a.set_title("pesi intermedi, azione deterministica: 72 episodi di confronto_attori a 2-6 ms", fontsize=10)
    a.set_xlabel("passi [migliaia]"); a.set_ylabel("errore RMS medio [mN]"); a.set_xticks(ks)
    a.set_ylim(0, None)
    a.legend(frameon=False, fontsize=9, loc="lower left", ncol=2)
    for a in ax:
        a.grid(True, color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartella", default="out_sac/v4_1M_rit7_profili_s0")
    ap.add_argument("--processi", type=int, default=11)
    ap.add_argument("--out", default="out_sac/confronto_checkpoint_t4")
    ap.add_argument("--solo-grafici", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.solo_grafici:
        gioca(a.cartella, out, a.processi)
    grafico(a.cartella, out, out / "checkpoint.png")
    print(f"grafico in {out}/")


if __name__ == "__main__":
    main()
