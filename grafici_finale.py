"""
Grafici e file per la presentazione del confronto definitivo (confronto_finale.py).
    python grafici_finale.py                    # legge out_sac/confronto_finale, scrive i PNG e la cartella dash/
Colori fissi per controllore (palette categoriale in ordine): ammettenza, B x0.8, t4, t5.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POL = ("ammettenza", "amm08", "t4", "t5")
NOMI = {"ammettenza": "ammettenza", "amm08": "B x0.8", "t4": "t4", "t5": "t5"}
COL = {"ammettenza": "#257de0", "amm08": "#f47230", "t4": "#00b894", "t5": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
PAZIENTI = ("rilassato", "riposo", "attivato", "contratto")
K_PAZ = {"rilassato": "290 / 255", "riposo": "485 / 810", "attivato": "1410 / 1220", "contratto": "1900 / 1900"}
SCENARI = ("respiro tranquillo", "sussulti come in training", "inspiri e trattenga", "si irrigidisce", "imprevisti", "esame realistico")
LANCI = [("t4 (senza eventi d'esame)", "out_sac/v4_1M_rit7_profili_s0", "#8a8a8a"),
         ("t5 a: costo quadratico", "out_sac/v5_divergente_costo_quadratico", "#ec4647"),
         ("t5 b: costo compresso", "out_sac/v5_alpha_senza_equilibrio", "#ee7fac"),
         ("t5 c: + entropia -3", "out_sac/v5_entropia3_alpha_sale", "#6a4ce2"),
         ("t5 d: + Huber (finale)", "out_sac/v5_1M_esame_s0", "#f2a600")]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False})


def pulisci(a, griglia="y"):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    if griglia:
        a.grid(True, axis=griglia, color=GRID, lw=0.8)
    a.set_axisbelow(True)


def leggi(path):
    with open(path) as f:
        R = list(csv.DictReader(f))
    for r in R:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return R


def media(R, chiave="e_rms", **filtro):
    v = [r[chiave] for r in R if all(r[k] == x for k, x in filtro.items())]
    return float(np.mean(v)) if v else float("nan")


def eventi_ordinati(E):
    ev = list(dict.fromkeys(r["evento"] for r in E))
    return sorted(ev, key=lambda e: media(E, politica="ammettenza", evento=e))


# ----------------------------------------------------------------------------------------------- prova A: eventi
def per_evento(E, path):
    ev = eventi_ordinati(E)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    y = np.arange(len(ev))
    for i, p in enumerate(POL):
        x = [1000 * media(E, politica=p, evento=e) for e in ev]
        ax.scatter(x, y, s=70 if p == "t5" else 46, color=COL[p], zorder=3 + i, label=NOMI[p], edgecolor="white", lw=1.2)
    for j, e in enumerate(ev):
        xs = [1000 * media(E, politica=p, evento=e) for p in POL]
        ax.plot([min(xs), max(xs)], [j, j], color="#d0d0d0", lw=1.5, zorder=1)
        d = 100 * (xs[3] / xs[0] - 1)
        ax.text(1.01, j, f"{d:+.0f} %", transform=ax.get_yaxis_transform(), va="center", fontsize=9.5,
                color="#006c10" if d < 0 else "#dc3c3d", fontweight="bold")
    ax.text(1.01, len(ev) - 0.3, "t5 contro\nammettenza", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(y, ev); ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(9, 300)
    ax.set_xlabel("errore RMS di forza [mN], media su 4 pazienti x 3 ritardi x 3 realizzazioni (scala log)")
    ax.set_title("Un evento alla volta: errore di forza per controllore")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5, handletextpad=0.3, columnspacing=1.2)
    ax.set_title("Un evento alla volta: errore di forza per controllore", pad=38)
    pulisci(ax, "x")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def miglioramento(E, path):
    ev = eventi_ordinati(E)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.2))
    for a, (rif, tit) in zip(ax, (("ammettenza", "t5 contro ammettenza"), ("t4", "t5 contro t4"))):
        M = np.array([[100 * (media(E, politica="t5", evento=e, paziente=p) / media(E, politica=rif, evento=e, paziente=p) - 1)
                       for p in PAZIENTI] for e in ev])
        lim = 60 if rif == "ammettenza" else 30
        a.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(ev)):
            for j in range(len(PAZIENTI)):
                a.text(j, i, f"{M[i, j]:+.0f}%", ha="center", va="center", fontsize=9,
                       color="white" if abs(M[i, j]) > 0.6 * lim else INK)
        a.set_xticks(range(len(PAZIENTI)), [f"{p}\n{K_PAZ[p]} N/m" for p in PAZIENTI], fontsize=8.5)
        a.set_yticks(range(len(ev)), ev if a is ax[0] else [""] * len(ev))
        a.set_title(f"{tit}: variazione dell'errore RMS (blu = t5 meglio)")
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def ritardo_pazienti(E, S, path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    a = ax[0]
    for p in POL:
        y = [1000 * media(E, politica=p, ritardo=float(d)) for d in (2, 4, 6)]
        a.plot((2, 4, 6), y, color=COL[p], lw=2.2, marker="o", ms=6, label=NOMI[p])
        a.text(6.12, y[-1], NOMI[p], va="center", fontsize=9, color=INK)
    a.set_xticks((2, 4, 6), ["2 ms", "4 ms", "6 ms"]); a.set_xlim(1.7, 6.9); a.set_ylim(0, None)
    a.set_ylabel("errore RMS medio [mN]"); a.set_title("Al crescere del ritardo (tutti gli eventi)")
    pulisci(a)
    a = ax[1]
    w = 0.2
    for i, p in enumerate(POL):
        y = [1000 * media(E, politica=p, paziente=q) for q in PAZIENTI]
        a.bar(np.arange(4) + (i - 1.5) * w, y, w * 0.9, color=COL[p], label=NOMI[p])
    a.set_xticks(range(4), [f"{q}\n{K_PAZ[q]} N/m" for q in PAZIENTI], fontsize=9)
    a.set_ylabel("errore RMS medio [mN]"); a.set_title("Per paziente (tutti gli eventi, 2-6 ms)")
    a.legend(ncol=4, fontsize=9, loc="upper left")
    pulisci(a)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


CASI_TRACCIA = ("tosse", "singhiozzo", "apnea", "irrigidimento", "si sposta", "respiro affannato")


def finestra(tr, ev, paz):
    """Dove guardare: attorno al punto peggiore dell'ammettenza (larghezza secondo l'evento)."""
    fn = tr[f"fn|ammettenza|{ev}|{paz}|4"]
    t = np.arange(len(fn)) * 0.01
    larg = {"apnea": 16.0, "irrigidimento": 9.0, "respiro affannato": 10.0, "singhiozzo": 10.0}.get(ev, 5.0)
    i = int(np.argmax(np.abs(fn - 5.0)[50:-50])) + 50
    t0 = float(np.clip(t[i] - 0.45 * larg, 0, t[-1] - larg))
    return t0, t0 + larg


def tracce_eventi(tr, path, paz="riposo"):
    fig, ax = plt.subplots(4, 3, figsize=(15, 9.5), gridspec_kw=dict(height_ratios=(0.55, 1, 0.55, 1)), sharex=False)
    for n, ev in enumerate(CASI_TRACCIA):
        r, c = 2 * (n // 3), n % 3
        a1, a2 = ax[r, c], ax[r + 1, c]
        t0, t1 = finestra(tr, ev, paz)
        fn0 = tr[f"fn|ammettenza|{ev}|{paz}|4"]
        t = np.arange(len(fn0)) * 0.01
        m = (t >= t0) & (t <= t1)
        if ev == "irrigidimento":
            a1.plot(t[m], tr[f"k|t5|{ev}|{paz}|4"][m], color=INK2, lw=1.6); a1.set_ylabel("K [N/m]", fontsize=8.5)
        else:
            a1.plot(t[m], 1000 * tr[f"pelle|t5|{ev}|{paz}|4"][m], color=INK2, lw=1.6); a1.set_ylabel("pelle [mm]", fontsize=8.5)
        a1.set_xticks([])
        err = []
        for p in POL:
            fn = tr[f"fn|{p}|{ev}|{paz}|4"]
            err.append(f"{ {'ammettenza': 'amm'}.get(p, NOMI[p])} {1000 * np.sqrt(np.mean((5 - fn[m]) ** 2)):.0f}")
            a2.plot(t[m], fn[m], color=COL[p], lw=2.0 if p == "t5" else 1.3, label=NOMI[p], zorder=5 if p == "t5" else 3)
        a1.set_title(ev, loc="left")
        a2.axhline(5.0, color=INK, lw=0.8, ls="--")
        a2.set_ylabel("forza [N]", fontsize=8.5)
        a2.set_xlabel("tempo [s]   ·   errore nella finestra [mN]: " + " · ".join(err), fontsize=8.5)
        for a in (a1, a2):
            pulisci(a)
    fig.suptitle(f"Che cosa succede durante l'evento (paziente {paz} {K_PAZ[paz]} N/m, ritardo 4 ms): "
                 "sopra la pelle (o la rigidezza), sotto la forza vera", fontsize=11, x=0.01, ha="left")
    h = [plt.Line2D([], [], color=COL[p], lw=2.4) for p in POL] + [plt.Line2D([], [], color=INK, lw=0.8, ls="--")]
    fig.legend(h, [NOMI[p] for p in POL] + ["5 N desiderati"], ncol=5, loc="upper left", bbox_to_anchor=(0.005, 0.965), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=160); plt.close(fig)


# ------------------------------------------------------------------------------------------- prova B: serpentina
def scansione_scenari(S, path):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=(2.2, 1)))
    a = ax[0]
    w = 0.2
    for i, p in enumerate(POL):
        y = [1000 * media(S, politica=p, scenario=s) for s in SCENARI]
        a.bar(np.arange(len(SCENARI)) + (i - 1.5) * w, y, w * 0.9, color=COL[p], label=NOMI[p])
    a.set_xticks(range(len(SCENARI)), [s.replace(" come ", "\ncome ").replace(" e ", "\ne ") for s in SCENARI], fontsize=9)
    a.set_ylabel("errore RMS [mN]"); a.set_title("Serpentina intera (164 s): errore per scenario, 4 pazienti x 2-6 ms")
    a.legend(ncol=4, fontsize=9, loc="upper left")
    pulisci(a)
    a = ax[1]
    metr = [("e_rms", "errore RMS", 1000, np.mean), ("sopra", "picco sopra (max)", 1000, np.max),
            ("vibrazione", "vibrazione", 1000, np.mean)]
    w = 0.2
    for i, p in enumerate(POL):
        y = [sc * f([r[k] for r in S if r["politica"] == p]) for k, _, sc, f in metr]
        a.bar(np.arange(3) + (i - 1.5) * w, y, w * 0.9, color=COL[p])
    a.set_yscale("log"); a.set_xticks(range(3), [m[1] for m in metr], fontsize=9)
    a.set_ylabel("[mN], scala log"); a.set_title("Le altre metriche, tutte le 72 scansioni")
    pulisci(a)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def scansione_traccia(trs, path, paz="riposo", sc="esame realistico", d=4):
    k = trs[f"k|t5|{paz}|{sc}|{d}"]
    t = np.arange(len(k)) * 0.01
    fig, ax = plt.subplots(3, 1, figsize=(15, 7.5), sharex=True, gridspec_kw=dict(height_ratios=(0.6, 1, 1)))
    ax[0].plot(t, k, color=INK2, lw=1.2); ax[0].set_ylabel("K sotto\nla sonda [N/m]")
    ax[0].set_title(f"Un esame realistico intero: paziente {paz} ({K_PAZ[paz]} N/m), ritardo {d} ms")
    for a, p in zip(ax[1:], ("ammettenza", "t5")):
        fn = trs[f"fn|{p}|{paz}|{sc}|{d}"]
        a.plot(np.arange(len(fn)) * 0.01, fn, color=COL[p], lw=0.9)
        a.axhline(5.0, color=INK, lw=0.8, ls="--"); a.set_ylim(3.0, 7.0); a.set_ylabel("forza [N]")
        a.text(0.005, 0.95, f"{NOMI[p]}: errore RMS {1000 * np.sqrt(np.mean((5 - fn) ** 2)):.0f} mN, "
                            f"picco sopra {1000 * (fn.max() - 5):.0f} mN", transform=a.transAxes, va="top", fontsize=10)
    ax[-1].set_xlabel("tempo dall'inizio della scansione [s]")
    for a in ax:
        pulisci(a)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


# ------------------------------------------------------------------------------------------------ i training
def storia(path_png, passo=50000):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    righe = []
    for nome, cart, col in LANCI:
        R = leggi(Path(cart) / "log_ammettenza_v4.csv")
        ha_eventi = "eventi" in R[0]
        xs, al, ca = [], [], []
        for lo in range(10000, int(R[-1]["passo"]) + 1, passo):
            a = [r for r in R if lo < r["passo"] <= lo + passo]
            c = [r["e_rms"] for r in a if (r["eventi"] == "calmo" if ha_eventi else True)]
            if not a:
                continue
            xs.append((lo + passo / 2) / 1000); al.append(float(np.median([r["alpha"] for r in a])))
            ca.append(1000 * float(np.median(c)) if c else float("nan"))
            righe.append(dict(lancio=nome, passo_k=xs[-1], alpha=round(al[-1], 4), calmo_mN=round(ca[-1], 1)))
        ax[0].plot(xs, al, color=col, lw=2.2 if "finale" in nome else 1.6, label=nome)
        m = np.isfinite(ca)
        ax[1].plot(np.array(xs)[m], np.array(ca)[m], color=col, lw=2.2 if "finale" in nome else 1.6, marker="o", ms=3)
    ax[0].set_yscale("log"); ax[0].set_ylabel("alpha (mediana ogni 50k passi)"); ax[0].set_xlabel("passi [migliaia]")
    ax[0].set_title("alpha: senza Huber sale sempre, con Huber resta fermo")
    ax[0].legend(fontsize=8.5)
    ax[1].set_ylabel("errore negli episodi calmi [mN]"); ax[1].set_xlabel("passi [migliaia]"); ax[1].set_ylim(0, 80)
    ax[1].set_title("errore sul calmo (registro del training, azioni pescate)")
    for a in ax:
        pulisci(a)
    fig.tight_layout(); fig.savefig(path_png, dpi=160); plt.close(fig)
    return righe


# --------------------------------------------------------------------------------------- file per l'artefatto
def esporta(out, E, S, tr, trs, storia_righe):
    d = out / "dash"; d.mkdir(exist_ok=True)
    campi = ["politica", "evento", "paziente", "ritardo", "seme", "e_rms_mN", "sopra_mN", "vibrazione_mN", "entro_01", "perdita"]
    with open(d / "eventi.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(campi)
        for r in E:
            w.writerow([NOMI[r["politica"]], r["evento"], r["paziente"], int(r["ritardo"]), int(r["seme"]),
                        round(1000 * r["e_rms"], 2), round(1000 * r["sopra"], 1), round(1000 * r["vibrazione"], 2),
                        round(r["entro_01"], 2), round(r["perdita"], 3)])
    with open(d / "scansione.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["politica", "scenario", "paziente", "ritardo", "e_rms_mN", "sopra_mN", "vibrazione_mN", "entro_01", "perdita"])
        for r in S:
            w.writerow([NOMI[r["politica"]], r["scenario"], r["paziente"], int(r["ritardo"]), round(1000 * r["e_rms"], 2),
                        round(1000 * r["sopra"], 1), round(1000 * r["vibrazione"], 2), round(r["entro_01"], 2), round(r["perdita"], 3)])
    with open(d / "tracce_eventi.csv", "w", newline="") as f:     # paziente riposo, 4 ms, ogni 50 ms
        w = csv.writer(f); w.writerow(["evento", "t", "pelle_mm", "k", *[NOMI[p] for p in POL]])
        for ev in dict.fromkeys(r["evento"] for r in E):
            fn = {p: tr[f"fn|{p}|{ev}|riposo|4"] for p in POL}
            pel, k = tr[f"pelle|t5|{ev}|riposo|4"], tr[f"k|t5|{ev}|riposo|4"]
            for i in range(0, len(pel), 5):
                w.writerow([ev, round(i * 0.01, 2), round(1000 * pel[i], 2), round(float(k[i]), 0), *[round(float(fn[p][i]), 4) for p in POL]])
    with open(d / "tracce_scansione.csv", "w", newline="") as f:  # esame realistico, riposo, 4 ms, ogni 50 ms
        w = csv.writer(f); w.writerow(["t", "k", *[NOMI[p] for p in POL]])
        k = trs["k|t5|riposo|esame realistico|4"]
        fn = {p: trs[f"fn|{p}|riposo|esame realistico|4"] for p in POL}
        for i in range(0, len(k), 5):
            w.writerow([round(i * 0.01, 2), round(float(k[i]), 0), *[round(float(fn[p][i]), 4) for p in POL]])
    with open(d / "storia_training.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(storia_righe[0])); w.writeheader(); w.writerows(storia_righe)


def tutti(out):
    out = Path(out)
    E, S = leggi(out / "eventi.csv"), leggi(out / "scansione.csv")
    tr, trs = np.load(out / "tracce_eventi.npz"), np.load(out / "tracce_scansione.npz")
    per_evento(E, out / "1_per_evento.png")
    miglioramento(E, out / "2_miglioramento_per_paziente.png")
    ritardo_pazienti(E, S, out / "3_ritardo_e_pazienti.png")
    tracce_eventi(tr, out / "4_tracce_eventi.png")
    scansione_scenari(S, out / "5_serpentina_scenari.png")
    scansione_traccia(trs, out / "6_serpentina_esame_realistico.png")
    righe = storia(out / "0_storia_training_t5.png")
    esporta(out, E, S, tr, trs, righe)
    print(f"grafici e file in {out}/")


if __name__ == "__main__":
    tutti(sys.argv[1] if len(sys.argv) > 1 else "out_sac/confronto_finale")
