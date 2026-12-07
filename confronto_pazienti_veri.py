"""
Ammettenza sola e gli actor (t1-t4) su pazienti con rigidezze MISURATE in vivo, FUORI dai range del training di t1-t3,
ritardo basso (1-9 ms: il prof si aspetta pochi millisecondi), sussulti mai usati.
    python confronto_pazienti_veri.py                 # gioca quello che manca e rifa' i grafici
    python confronto_pazienti_veri.py --rifai         # rigioca tutto
    python confronto_pazienti_veri.py --solo-grafici  # solo i grafici, dai CSV gia' salvati

Rigidezze: Remus et al. 2024, "Soft tissue material properties based on human abdominal in vivo macro-indenter
measurements", Front. Bioeng. Biotechnol. 12:1384062 (10 volontari sani, indentatore emisferico r = 10 mm).
    rilassato, tratto iniziale (0-~12 mm): 0.24-0.34 N/mm sull'addome anteriore, 0.25-0.26 laterale  -> sotto K_ANT_RANGE
    muscoli attivati, tratto lineare:      1.39-1.43 N/mm anteriore, 1.08-1.36 laterale              -> fra K_LAT_RANGE (max
                                                                                                        1000) e K_CONTRACTED_RANGE (min 1600)
t1-t3 non hanno visto queste rigidezze: training 410-560 / 620-1000 N/m a riposo, 1600-2200 contratti (solo t3).
t4 invece si', tranne "attivato laterale" (1080 N/m anche davanti): per t4 e' prestazione, non generalizzazione.
Sussulti (tempi dall'inizio dell'episodio, che parte a 5.66 s di simulazione, dopo la discesa):
    0 nessuno; 15 uno grande (12 mm a 7.6 s) e due in fondo alla riga; 17 tre piccoli ravvicinati (3-5 mm a 15.0-16.1 s)
    e uno a 23.9 s; 30 quattro medi (5-7 mm a 7.1, 13.2, 22.4, 25.4 s).
    Mai usati in confronto_sac.py (1, 7, 9) ne' in confronto_attori.py (6, 8, 10).
Griglia: 5 pazienti x 9 ritardi x 4 sussulti = 180 episodi per politica, azione deterministica.
Due ammettenze di riferimento: B nominale (azione 0, 0) e B x0.8 (azione costante -1, 0: il miglior B costante del livello 7).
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

from confronto_attori import POLITICHE, episodio

PAZIENTI = {                                   # (k_ant, k_lat) [N/m], regioni di Remus 2024
    "rilassato morbido": (240.0, 250.0),       # R3 (retto, sotto) / R5 (laterale), tratto iniziale
    "rilassato": (340.0, 260.0),               # R1 (linea alba) / R4 (laterale), tratto iniziale
    "attivato laterale": (1080.0, 1080.0),     # A4 (laterale) su tutto l'addome
    "attivato": (1390.0, 1080.0),              # A2 (retto, ombelico) / A4 (laterale)
    "attivato rigido": (1430.0, 1360.0),       # A3 (retto, sotto) / A5 (laterale)
}
RITARDI = tuple(range(1, 10))                  # [ms]
SUSSULTI = (0, 15, 17, 30)
COLORI = {"ammettenza": "#8a8a8a", "amm08": "#4d4d4d", "t1": "#257de0", "t2": "#f47230", "t3": "#00b894", "t4": "#8e44ad"}
NOMI = {"ammettenza": "ammettenza (B nominale)", "amm08": "ammettenza B x0.8", "t1": "t1 (ritardo 1.3-11 ms)", "t2": "t2 (1.3-15 ms)", "t3": "t3 (1.3-7 ms, + contratti)", "t4": "t4 (1.3-7 ms, 4 profili, 1M)"}
T3_RITARDO = (1.3, 7.0)                        # [ms] range di ritardo del training di t3 (e t4)
CASO_TRACCIA = ("attivato", 5, 15)             # paziente, ritardo, sussulti per il grafico della forza


def gioca_tutto(out, processi, rifai):
    for pol in POLITICHE:
        if (out / f"{pol}.csv").exists() and not rifai:
            print(f"{pol}: gia' fatto"); continue
        lavori = [(pol, p, *PAZIENTI[p], d, ev) for p, d, ev in itertools.product(PAZIENTI, RITARDI, SUSSULTI)]
        print(f"{pol}: {len(lavori)} episodi su {processi} processi ...", flush=True)
        with Pool(processi) as pool:
            res = pool.map(episodio, lavori)
        righe = [r for r, _ in res]
        with open(out / f"{pol}.csv", "w") as f:
            f.write(",".join(righe[0]) + "\n")
            for r in righe:
                f.write(",".join(str(v) for v in r.values()) + "\n")
        np.savez_compressed(out / f"{pol}.npz", **{f"{p}|{d}|{ev}": fn for (_, p, _, _, d, ev), (_, fn) in zip(lavori, res)})


def leggi(out):
    """dati[pol][(paziente, ritardo, sussulti)] = riga del CSV (numeri come float)."""
    dati = {}
    for pol in POLITICHE:
        with open(out / f"{pol}.csv") as f:
            dati[pol] = {(r["paziente"], int(r["ritardo"]), int(r["sussulti"])):
                         {k: float(v) for k, v in r.items() if k not in ("politica", "paziente")} for r in csv.DictReader(f)}
    return dati


def media(dati, pol, paz, d, chiave):
    return float(np.mean([dati[pol][(paz, d, ev)][chiave] for ev in SUSSULTI]))


def grafico_ritardo(dati, path):
    """Righe: errore RMS e picco sopra (forza in eccesso); colonne: pazienti. Asse x: ritardo."""
    metriche = [("e_rms_scan", "errore RMS [N]"), ("sopra_scan", "picco sopra 5 N [N]")]
    fig, ax = plt.subplots(len(metriche), len(PAZIENTI), figsize=(17, 7.2), sharex=True, sharey="row")
    for j, paz in enumerate(PAZIENTI):
        for i, (chiave, etichetta) in enumerate(metriche):
            a = ax[i, j]
            a.axvspan(*T3_RITARDO, color="#00b894", alpha=0.07, lw=0)
            for pol in POLITICHE:
                y = [media(dati, pol, paz, d, chiave) for d in RITARDI]
                a.plot(RITARDI, y, color=COLORI[pol], lw=2, marker="o", ms=4, ls="--" if pol == "amm08" else "-",
                       label=NOMI[pol], zorder=3 if pol in ("t3", "t4") else 2)
            a.set_yscale("log")
            a.grid(True, which="major", color="#e6e6e6", lw=0.8); a.set_axisbelow(True)
            for s in ("top", "right"): a.spines[s].set_visible(False)
            if i == 0:
                k_ant, k_lat = PAZIENTI[paz]
                a.set_title(f"{paz}\nK {k_ant:.0f} / {k_lat:.0f} N/m", fontsize=10.5)
            if j == 0: a.set_ylabel(etichetta)
            if i == len(metriche) - 1: a.set_xlabel("ritardo [ms]")
            a.set_xticks(RITARDI)
    ax[0, 0].text(1.4, ax[0, 0].get_ylim()[1], "training t3, t4", color="#00806a", fontsize=8.5, va="top")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(POLITICHE), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Pazienti con rigidezze misurate in vivo (Remus et al. 2024), fuori dal training di t1-t3 (dentro t4). "
                 "Media su 4 casi di sussulti mai visti; solo scansione (< 25.5 s)", y=0.935, fontsize=10, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150); plt.close(fig)


def grafico_riepilogo(dati, path):
    """Barre: errore RMS medio sui 5 pazienti, per ritardo 1-3, 4-6, 7-9 ms."""
    gruppi = [("1-3 ms", (1, 2, 3)), ("4-6 ms", (4, 5, 6)), ("7-9 ms", (7, 8, 9))]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, (titolo, paz) in zip(ax, [("muscoli rilassati (240-340 N/m)", [p for p in PAZIENTI if p.startswith("rilassato")]),
                                     ("muscoli attivati (1080-1430 N/m)", [p for p in PAZIENTI if p.startswith("attivato")])]):
        w = 0.84 / len(POLITICHE)
        for k, pol in enumerate(POLITICHE):
            v = [np.mean([media(dati, pol, p, d, "e_rms_scan") for p in paz for d in ds]) for _, ds in gruppi]
            x = np.arange(len(gruppi)) + (k - (len(POLITICHE) - 1) / 2) * w
            a.bar(x, [vi * 1000 for vi in v], w * 0.9, color=COLORI[pol], label=NOMI[pol])
            for xi, vi in zip(x, v):
                a.text(xi, vi * 1000 + 0.6, f"{vi*1000:.0f}", ha="center", fontsize=8.5, color="#333")
        a.set_xticks(range(len(gruppi)), [f"ritardo {g}" for g, _ in gruppi]); a.set_ylim(0, 56)
        a.set_title(titolo, fontsize=11); a.set_ylabel("errore RMS medio [mN]")
        a.grid(True, axis="y", color="#e6e6e6"); a.set_axisbelow(True)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(POLITICHE), frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(path, dpi=150); plt.close(fig)


def grafico_forza(out, path):
    paz, d, ev = CASO_TRACCIA
    fig, ax = plt.subplots(len(POLITICHE), 1, figsize=(12, 1.9 * len(POLITICHE)), sharex=True, sharey=True)
    for a, pol in zip(ax, POLITICHE):
        fn = np.load(out / f"{pol}.npz")[f"{paz}|{d}|{ev}"]
        t = np.arange(len(fn)) * 0.01
        a.axvspan(25.5, t[-1], color="#efefef", lw=0)
        a.axhline(5.0, color="#191919", lw=0.8, ls="--")
        a.plot(t, fn, color=COLORI[pol], lw=1.2)
        e = 5.0 - fn[t < 25.5]
        a.text(0.005, 0.95, f"{NOMI[pol]}:  errore RMS {np.sqrt(np.mean(e ** 2)) * 1000:.0f} mN, picco sopra "
               f"{-e.min() * 1000:.0f} mN", transform=a.transAxes, fontsize=10, va="top")
        a.set_ylabel("forza [N]"); a.set_ylim(4.6, 5.4)
        for s in ("top", "right"): a.spines[s].set_visible(False)
    ax[-1].set_xlabel("tempo [s]")
    k_ant, k_lat = PAZIENTI[paz]
    ax[-1].text(25.6, 4.65, "fine riga", fontsize=8.5, color="#666")
    fig.suptitle(f"Forza vera, paziente {paz} (K {k_ant:.0f} / {k_lat:.0f} N/m), ritardo {d} ms, sussulti seme {ev} "
                 f"(sussulto da 12 mm a 7.6 s); tratteggio: 5 N", fontsize=10.5)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def tabella(dati, path):
    righe = []
    for paz in PAZIENTI:
        for d in RITARDI:
            ref = media(dati, "ammettenza", paz, d, "e_rms_scan")
            righe.append(f"{paz:18s} {d} ms  amm {ref:.4f}  " + "  ".join(
                f"{pol} {media(dati, pol, paz, d, 'e_rms_scan'):.4f} ({100 * (media(dati, pol, paz, d, 'e_rms_scan') / ref - 1):+4.0f} %)"
                for pol in POLITICHE if pol != "ammettenza"))
    Path(path).write_text("errore RMS medio (scansione) su 4 sussulti, e differenza rispetto all'ammettenza\n" + "\n".join(righe) + "\n")
    print("\n".join(righe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processi", type=int, default=10)
    ap.add_argument("--out", default="out_sac/confronto_pazienti_veri")
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--solo-grafici", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.solo_grafici:
        gioca_tutto(out, a.processi, a.rifai)
    dati = leggi(out)
    grafico_ritardo(dati, out / "errore_e_picco_per_ritardo.png")
    grafico_riepilogo(dati, out / "riepilogo.png")
    grafico_forza(out, out / "forza_esempio.png")
    tabella(dati, out / "tabella.txt")
    print(f"grafici in {out}/")


if __name__ == "__main__":
    main()
