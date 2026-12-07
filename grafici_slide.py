"""
Grafici per la presentazione a slide del confronto definitivo: uno per slide, un messaggio per grafico.
    python grafici_slide.py          # legge out_sac/confronto_finale, scrive out_sac/confronto_finale/slide/*.png
Dimensioni pensate per una slide 1920x1080 (area utile circa 1660 px di larghezza), testo grande.
Colori: ammettenza e B x0.8 in grigio-ardesia (i riferimenti), t4 blu, t5 arancione (il protagonista).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from grafici_finale import LANCI, PAZIENTI, SCENARI, leggi, media

OUT = Path("out_sac/confronto_finale")
POL = ("ammettenza", "amm08", "t4", "t5")
NOMI = {"ammettenza": "ammettenza", "amm08": "B ×0.8", "t4": "t4", "t5": "t5"}
COL = {"ammettenza": "#6B7785", "amm08": "#B4BCC6", "t4": "#3D7FC1", "t5": "#E8762B"}
BG, INK, MUTED, GRID = "#F7F6F2", "#1B2430", "#5A6472", "#E3E1DA"

plt.rcParams.update({"font.size": 17, "font.family": "DejaVu Sans", "axes.edgecolor": "#B9B6AD",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelsize": 17,
                     "legend.frameon": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})


def pulisci(a, griglia="y"):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    if griglia:
        a.grid(True, axis=griglia, color=GRID, lw=1)
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=8)


def salva(fig, nome):
    (OUT / "slide").mkdir(exist_ok=True)
    fig.savefig(OUT / "slide" / nome, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ training di t5
def training():
    """Errore negli episodi calmi del training: solo con Huber t5 scende al livello di t4."""
    fig, ax = plt.subplots(1, 2, figsize=(16.6, 6.4), gridspec_kw=dict(wspace=0.28))
    stile = {"t4 (senza eventi d'esame)": (COL["t4"], 2.6, "--", "t4 (senza eventi)"),
             "t5 a: costo quadratico": ("#C9C5BB", 2.2, "-", "a: costo quadratico"),
             "t5 b: costo compresso": ("#A7A296", 2.2, "-", "b: costo compresso"),
             "t5 c: + entropia -3": ("#7F7A6E", 2.2, "-", "c: + entropia −3"),
             "t5 d: + Huber (finale)": (COL["t5"], 4.0, "-", "d: + Huber = t5")}
    for nome, cart, _ in LANCI:
        R = leggi(Path(cart) / "log_ammettenza_v4.csv")
        ev = "eventi" in R[0]
        xs, al, ca = [], [], []
        for lo in range(10000, int(R[-1]["passo"]) + 1, 50000):
            a = [r for r in R if lo < r["passo"] <= lo + 50000]
            if not a:
                continue
            c = [r["e_rms"] for r in a if (r["eventi"] == "calmo" if ev else True)]
            xs.append((lo + 25000) / 1000)
            al.append(float(np.median([r["alpha"] for r in a])))
            ca.append(1000 * float(np.median(c)) if c else np.nan)
        col, lw, ls, et = stile[nome]
        ax[0].plot(xs, al, color=col, lw=lw, ls=ls, zorder=5 if "Huber" in nome else 3)
        m = np.isfinite(ca)
        x, y = np.array(xs)[m], np.array(ca)[m]
        ax[1].plot(x, y, color=col, lw=lw, ls=ls, zorder=5 if "Huber" in nome else 3)
        ax[0].text(xs[-1] + 15, al[-1], et, color=INK if "Huber" in nome else MUTED, fontsize=15, va="center",
                   fontweight="bold" if "Huber" in nome else None)
    ax[0].set_yscale("log")
    ax[0].set_yticks([0.05, 0.1, 0.2, 0.5, 1], ["0.05", "0.1", "0.2", "0.5", "1"])
    ax[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_ylabel("alpha (peso dell'esplorazione)")
    ax[1].set_ylabel("errore negli episodi calmi [mN]")
    ax[1].set_ylim(0, 80)
    for a in ax:
        a.set_xlabel("passi di training [migliaia]")
        a.set_xlim(0, 1000)
        pulisci(a)
    ax[0].set_xlim(0, 1330)
    ax[0].set_xticks([0, 250, 500, 750, 1000])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.14)
    salva(fig, "training.png")


# --------------------------------------------------------------------------------------- risultato in breve
def riassunto(E, S):
    fig, ax = plt.subplots(1, 2, figsize=(16.6, 5.2), gridspec_kw=dict(wspace=0.35))
    for a, R, tit in ((ax[0], E, "un evento alla volta (432 episodi ciascuno)"),
                      (ax[1], S, "serpentina intera, 164 s (72 scansioni ciascuno)")):
        v = [1000 * media(R, politica=p) for p in POL]
        y = np.arange(4)[::-1]
        a.barh(y, v, 0.62, color=[COL[p] for p in POL])
        for yi, vi, p in zip(y, v, POL):
            a.text(vi + 2, yi, f"{vi:.0f} mN", va="center", fontsize=18, color=INK,
                   fontweight="bold" if p == "t5" else None)
        a.set_yticks(y, [NOMI[p] for p in POL], fontsize=18, color=INK)
        a.set_xlim(0, max(v) * 1.22)
        a.set_xlabel("errore RMS medio della forza [mN]")
        a.set_title(tit, loc="left", fontsize=17, color=MUTED, pad=14)
        pulisci(a, "x")
        a.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.17)
    salva(fig, "riassunto.png")


# ------------------------------------------------------------------------------------------------ per evento
def per_evento(E):
    """Quanto t4 e t5 riducono l'errore dell'ammettenza, evento per evento."""
    ev = list(dict.fromkeys(r["evento"] for r in E))
    rid = {p: {e: 100 * (1 - media(E, politica=p, evento=e) / media(E, politica="ammettenza", evento=e)) for e in ev}
           for p in ("t4", "t5")}
    ev.sort(key=lambda e: rid["t5"][e])
    y = np.arange(len(ev))
    fig, a = plt.subplots(figsize=(16.6, 7.6))
    h = 0.38
    a.barh(y + h / 2, [rid["t5"][e] for e in ev], h, color=COL["t5"], label="t5")
    a.barh(y - h / 2, [rid["t4"][e] for e in ev], h, color=COL["t4"], label="t4")
    for yi, e in zip(y, ev):
        a.text(rid["t5"][e] + 1, yi + h / 2, f"−{rid['t5'][e]:.0f} %", va="center", fontsize=15, color=INK, fontweight="bold")
    a.set_yticks(y, ev, fontsize=17, color=INK)
    a.set_xlim(-4, 80)
    a.set_xticks([0, 20, 40, 60], ["0", "−20 %", "−40 %", "−60 %"])
    a.axvline(0, color="#B9B6AD", lw=1)
    a.set_xlabel("riduzione dell'errore RMS rispetto all'ammettenza (più lunga = meglio)")
    a.legend(loc="lower right", fontsize=17, handlelength=1.2)
    pulisci(a, "x")
    a.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.98, bottom=0.11)
    salva(fig, "per_evento.png")


# -------------------------------------------------------------------------------------------- dentro l'evento
def traccia(tr, ev, nome, larg, usa_k=False, paz="riposo", pol=("ammettenza", "t4", "t5")):
    fn = {p: tr[f"fn|{p}|{ev}|{paz}|4"] for p in POL}
    t = np.arange(len(fn["ammettenza"])) * 0.01
    i = int(np.argmax(np.abs(fn["ammettenza"] - 5.0)[50:-50])) + 50
    t0 = float(np.clip(t[i] - 0.4 * larg, 0, t[-1] - larg))
    m = (t >= t0) & (t <= t0 + larg)
    sopra = tr[f"k|ammettenza|{ev}|{paz}|4"] if usa_k else 1000 * tr[f"pelle|ammettenza|{ev}|{paz}|4"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16.6, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.6], hspace=0.12))
    a1.plot(t[m], sopra[m], color=INK, lw=2.2)
    a1.set_ylabel("rigidezza\n[N/m]" if usa_k else "pelle\n[mm]", fontsize=15)
    a2.axhline(5, color=INK, lw=1.2, ls=(0, (5, 4)))
    for p in pol:
        a2.plot(t[m], fn[p][m], color=COL[p], lw=3.4 if p == "t5" else 2.0, zorder=5 if p == "t5" else 3)
    lo, hi = min(fn[p][m].min() for p in pol), max(fn[p][m].max() for p in pol)
    pad = 0.12 * (hi - lo)
    a2.set_ylim(min(lo - pad, 4.85), max(hi + pad, 5.15))
    a2.set_ylabel("forza vera [N]")
    a2.set_xlabel("tempo [s]")
    a2.set_xlim(t0, t0 + larg * 1.13)
    # etichette dirette a destra, con l'errore RMS nella finestra
    etich = sorted(((fn[p][m][-1], p) for p in pol))
    ys = np.linspace(*a2.get_ylim(), len(pol) + 2)[1:-1]
    for (_, p), yy in zip(etich, ys):
        e = 1000 * np.sqrt(np.mean((5 - fn[p][m]) ** 2))
        a2.text(t0 + larg * 1.015, yy, f"{NOMI[p]}\n{e:.0f} mN", color=COL[p] if p != "amm08" else MUTED, fontsize=16,
                va="center", fontweight="bold")
    for a in (a1, a2):
        pulisci(a)
    a1.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.11)
    salva(fig, nome)


# --------------------------------------------------------------------------------------- pazienti e ritardi
def pazienti_ritardi(E):
    fig, ax = plt.subplots(1, 2, figsize=(16.6, 6.2), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.22))
    a = ax[0]
    w = 0.2
    for i, p in enumerate(POL):
        y = [1000 * media(E, politica=p, paziente=q) for q in PAZIENTI]
        a.bar(np.arange(4) + (i - 1.5) * w, y, w * 0.92, color=COL[p], label=NOMI[p])
        if p == "t5":
            for x, v in zip(np.arange(4) + (i - 1.5) * w, y):
                a.text(x, v + 2, f"{v:.0f}", ha="center", fontsize=14, color=INK, fontweight="bold")
    a.set_xticks(range(4), [f"{q}\n{k}" for q, k in zip(PAZIENTI, ("290 N/m", "485 N/m", "1410 N/m", "1900 N/m"))],
                 fontsize=15, color=INK)
    a.set_ylabel("errore RMS medio [mN]")
    a.legend(ncol=4, loc="upper left", fontsize=15, handlelength=1, bbox_to_anchor=(0, 1.12))
    a = ax[1]
    fine = {}
    for p in POL:
        y = [1000 * media(E, politica=p, ritardo=d) for d in (2, 4, 6)]
        a.plot((2, 4, 6), y, color=COL[p], lw=3.4 if p == "t5" else 2.2, marker="o", ms=8)
        fine[p] = y[-1]
    ys = sorted(fine.items(), key=lambda kv: kv[1])          # etichette distanziate di almeno 7 mN
    for i in range(1, len(ys)):
        if ys[i][1] - ys[i - 1][1] < 7:
            ys[i] = (ys[i][0], ys[i - 1][1] + 7)
    for p, yy in ys:
        a.text(6.2, yy, f"{NOMI[p]} {fine[p]:.0f}", va="center", fontsize=15, color=INK, fontweight="bold" if p == "t5" else None)
    a.set_xticks((2, 4, 6), ["2 ms", "4 ms", "6 ms"])
    a.set_xlim(1.6, 8.4)
    a.set_ylim(0, 110)
    a.set_xlabel("ritardo di sensore e attuazione")
    for a in ax:
        pulisci(a)
    ax[0].set_ylim(0, 125)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.17)
    salva(fig, "pazienti_ritardi.png")


# ---------------------------------------------------------------------------------------------- serpentina
def serpentina(S):
    fig, a = plt.subplots(figsize=(16.6, 6.6))
    w = 0.2
    nomi = {"sussulti come in training": "sussulti", "inspiri e trattenga": "inspiri e\ntrattenga",
            "respiro tranquillo": "respiro\ntranquillo", "si irrigidisce": "si irrigidisce",
            "imprevisti": "imprevisti\n(tosse, trasalimento)", "esame realistico": "esame realistico\n(tutto insieme)"}
    for i, p in enumerate(POL):
        y = [1000 * media(S, politica=p, scenario=s) for s in SCENARI]
        a.bar(np.arange(6) + (i - 1.5) * w, y, w * 0.92, color=COL[p], label=NOMI[p])
        if p == "t5":
            for x, v in zip(np.arange(6) + (i - 1.5) * w, y):
                a.text(x, v + 3, f"{v:.0f}", ha="center", fontsize=14, color=INK, fontweight="bold")
    a.set_xticks(range(6), [nomi[s] for s in SCENARI], fontsize=15, color=INK)
    a.set_ylabel("errore RMS medio [mN]")
    a.legend(ncol=4, loc="upper left", fontsize=16, handlelength=1)
    pulisci(a)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.17)
    salva(fig, "serpentina.png")


def esame(trs, paz="riposo", sc="esame realistico"):
    k = trs[f"k|ammettenza|{paz}|{sc}|4"]
    t = np.arange(len(k)) * 0.01
    fig, ax = plt.subplots(3, 1, figsize=(16.6, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.5, 1.5], hspace=0.32))
    ax[0].plot(t, k, color=INK, lw=1.4)
    ax[0].set_ylabel("rigidezza\n[N/m]", fontsize=15)
    for a, p in ((ax[1], "ammettenza"), (ax[2], "t5")):
        fn = trs[f"fn|{p}|{paz}|{sc}|4"]
        a.axhline(5, color=INK, lw=1, ls=(0, (5, 4)))
        a.plot(np.arange(len(fn)) * 0.01, fn, color=COL[p], lw=1.3)
        a.set_ylim(3.5, 6.5)
        a.set_yticks([4, 5, 6])
        a.set_ylabel("forza [N]", fontsize=15)
        e = 1000 * np.sqrt(np.mean((5 - fn) ** 2))
        dentro = 100 * np.mean(np.abs(fn - 5) < 0.1)
        a.set_title(f"{NOMI[p]}: errore {e:.0f} mN, entro ±0.1 N il {dentro:.0f} % del tempo", loc="left",
                    fontsize=16, color=COL[p] if p == "t5" else INK, fontweight="bold", pad=6)
    ax[2].set_xlabel("tempo [s]")
    ax[2].set_xlim(0, t[-1])
    for a in ax:
        pulisci(a)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.98, bottom=0.11)
    salva(fig, "esame.png")


def tutti():
    E, S = leggi(OUT / "eventi.csv"), leggi(OUT / "scansione.csv")
    tr, trs = np.load(OUT / "tracce_eventi.npz"), np.load(OUT / "tracce_scansione.npz")
    training()
    riassunto(E, S)
    per_evento(E)
    traccia(tr, "tosse", "tosse.png", 4.0)
    traccia(tr, "irrigidimento", "irrigidimento.png", 9.0, usa_k=True)
    traccia(tr, "singhiozzo", "singhiozzo.png", 3.0)
    traccia(tr, "trasalimento", "trasalimento.png", 3.0)
    pazienti_ritardi(E)
    serpentina(S)
    esame(trs)
    print(f"grafici in {OUT / 'slide'}/")


if __name__ == "__main__":
    tutti()
