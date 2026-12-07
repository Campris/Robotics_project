"""
Prova da sforzo: ammettenze e actor su eventi e pazienti che NESSUN training ha visto, per vedere chi generalizza
e chi ha imparato a memoria il training.
    python confronto_eventi.py                 # gioca quello che manca e rifa' grafici e tabella
    python confronto_eventi.py --rifai         # rigioca tutto
    python confronto_eventi.py --solo-grafici

Cosa ha visto il training (tutti gli actor): respiro fisso (4 s, addome 5.5 mm, torace 1.5 mm), sussulti solo
VERSO la sonda (gaussiane, A 1.5-15 mm, sigma 0.15-0.35 s, uno ogni 8-40 s), rigidezza COSTANTE per episodio e
uniforme lungo x. Qui si cambia tutto questo, uno alla volta (scenari) e su pazienti diversi.

Fonti dei numeri (fra parentesi quando il valore e' una STIMA nostra, non una misura):
    respiro       4-12 mm a 0.2-0.34 Hz sul torace (Shafiq e Veluvolu 2014, Sci Rep 4:5093, marker VICON, 9 soggetti);
                  respiro forzato: parete anteriore dell'addome > 26 mm a fine inspirazione (Jourdan et al., ISMRM 2021)
    battito       0.2-0.5 mm a 1-1.34 Hz sul torace (Shafiq e Veluvolu 2014)
    tosse         parete laterale verso l'interno fino a 9.9 +- 4.1 mm, retto dell'addome variabile nei due versi
                  (Jourdan et al. 2022, Comput Methods Programs Biomed 217:106667, MRI dinamica, 20 volontari);
                  (durata del colpo: sigma 0.08 s, piu' veloce del minimo del training)
    Valsalva      rigidezza da riposo a contratto 1600-2200 N/m (Tran 2016) DURANTE la scansione; parete verso l'interno
                  (Joppin et al. 2025, arXiv 2508.12827: muscoli laterali -6.5 % del raggio; qui 6 mm)
    singhiozzo    da 4 a 60 al minuto (StatPearls, Singultus); (ampiezza 4 mm, colpo da sigma 0.04 s)
    sussulto      (trasalimento: 20 mm, sigma 0.08 s, oltre i 15 mm e sotto i 0.15 s del training)
    rigidezze del torace: NESSUNA misura in vivo con indentazioni di pochi mm. Riferimenti indiretti: torace intero
                  4.5 N/mm a 15 mm di compressione (Neurauter et al. 2009, Resuscitation, RCP su 90 pazienti);
                  ISO/TS 15066: torace 25 N/mm, addome 10 N/mm (collisioni, valori mai verificati sperimentalmente)
                  -> torace circa 2.5 volte l'addome. (Costole 3000 N/m, intercostale 800 N/m, passo 25 mm.)
    molto morbido (150 N/m: seno/adipe, E circa 3.3 kPa ex vivo, Samani et al. 2007, con la sonda come punzone)

Griglia: 6 pazienti x 12 scenari x ritardi 2 e 5 ms = 144 episodi per politica (ritardi dentro il training di t3, t4).
I tempi degli eventi sono in tempo di simulazione: la scansione parte a ~5.7 s e finisce a ~31.5 s.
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
import torch

from confronto_attori import POLITICHE, agente, metriche
from prova_sac import gioca
from sac_env import AdmittanceEnv
from tissue import Breathing, Event, StiffnessMap, min_jerk

RITARDI = (2, 5)                     # [ms]
X_TR = 0.02                          # [m] passaggio torace (x < X_TR) / addome, come Breathing.x_tr


class Costole:
    """Torace con le costole lungo x (asse cranio-caudale), addome normale dopo X_TR.
    Lungo la diagonale la sonda passa su una costola ogni ~2 s: la rigidezza cambia DURANTE la scansione."""
    def __init__(self, k_ic=800.0, k_cost=3000.0, passo=0.025, larg=0.012, rampa=0.003, addome=StiffnessMap(485.0, 810.0)):
        self.k_ic, self.k_cost, self.passo, self.larg, self.rampa, self.addome = k_ic, k_cost, passo, larg, rampa, addome

    def __call__(self, x, y, t=None):     # t lo passa Tissue; le costole non cambiano nel tempo
        u = (x + 1.0) % self.passo                                        # posizione dentro il passo
        c = min(min_jerk(u / self.rampa), min_jerk((self.larg - u) / self.rampa))   # 1 sulla costola, 0 fra due
        k_torace = self.k_ic + (self.k_cost - self.k_ic) * c
        s = min_jerk((x - X_TR + 0.01) / 0.02)                            # raccordo torace -> addome su 2 cm
        return float(k_torace + (self.addome(x, y) - k_torace) * s)


class Valsalva:
    """Il paziente spinge fra t1 e t2: la rigidezza va da quella a riposo a k_contr (rampe di 0.5 s) e torna."""
    def __init__(self, base, sim, k_contr=1900.0, t1=14.0, t2=22.0, rampa=0.5):
        self.base, self.sim, self.k_contr, self.t1, self.t2, self.rampa = base, sim, k_contr, t1, t2, rampa

    def __call__(self, x, y, t=None):     # t lo passa Tissue (qui si usa sim.data.time)
        t = self.sim.data.time
        s = min(min_jerk((t - self.t1) / self.rampa), min_jerk((self.t2 - t) / self.rampa))
        k0 = self.base(x, y)
        return float(k0 + (self.k_contr - k0) * s)


PAZIENTI = {   # nome: funzione sim -> rigidezza k(x, y)
    "addome riposo": lambda sim: StiffnessMap(485.0, 810.0),        # dentro il training di tutti
    "addome rilassato": lambda sim: StiffnessMap(290.0, 255.0),     # Remus 2024, dentro t4
    "molto morbido": lambda sim: StiffnessMap(150.0, 150.0),        # sotto tutti i training
    "torace e costole": lambda sim: Costole(),                       # rigidezza che cambia ogni ~2 s
    "torace rigido": lambda sim: StiffnessMap(3000.0, 3000.0),      # sopra tutti i training
    "sterno 4500": lambda sim: StiffnessMap(4500.0, 4500.0),        # Neurauter 2009, torace intero
}


def g(t0, A, s, kind="gauss"):
    return Event(t0, s, A, kind)


def raffica(seme=3, t0=8.0, t1=30.0):
    """Eventi ogni ~2 s, dei due segni, ampiezze 3-10 mm, sigma 0.05-0.35 s."""
    rng = np.random.default_rng(seme)
    ev, t = [], t0 + rng.exponential(2.0)
    while t < t1:
        ev.append(g(t, rng.choice((-1, 1)) * rng.uniform(0.003, 0.010), rng.uniform(0.05, 0.35)))
        t += rng.exponential(2.0)
    return ev


TOSSE = [g(t, -0.008, 0.08) for t in (9.0, 9.6, 10.2, 19.0, 19.5)]
SCENARI = {   # nome: (eventi, respiro o None = quello del training, Valsalva?)
    "calmo": ([], None, False),
    "tosse, parete via": (TOSSE, None, False),
    "tosse, parete contro": ([g(e.t0, -e.amplitude, e.duration) for e in TOSSE], None, False),
    "singhiozzo": ([g(t, 0.004, 0.04) for t in np.arange(8.0, 30.0, 2.5)], None, False),
    "battito": ([g(t, 0.0005, 0.06) for t in np.arange(6.0, 31.0, 0.8)], None, False),
    "respiro affannato": ([], Breathing(period=2.0, amp_chest=0.004, amp_abdomen=0.012), False),
    "respiro profondo": ([], Breathing(period=6.0, amp_chest=0.008, amp_abdomen=0.026), False),
    "trasalimento": ([g(12.0, 0.020, 0.08), g(24.0, 0.020, 0.08)], None, False),
    "si ritrae": ([g(12.0, -0.015, 0.15), g(24.0, -0.015, 0.15)], None, False),
    "si sposta": ([g(10.0, 0.006, 0.4, "step"), g(17.0, -0.010, 0.4, "step"), g(24.0, 0.004, 0.4, "step")], None, False),
    "raffica dei due segni": (raffica(), None, False),
    "Valsalva": ([g(14.0, -0.006, 8.0, "bump")], None, True),
}


def episodio(args):
    pol, paz, sc, d = args
    torch.set_num_threads(1)
    eventi, respiro, valsalva = SCENARI[sc]

    def scenario(sim):
        k = PAZIENTI[paz](sim)
        sim.tissue.stiff = Valsalva(k, sim) if valsalva else k
        sim.tissue.events = list(eventi)
        if respiro is not None:
            sim.tissue.breathing = respiro

    env = AdmittanceEnv()
    r = gioca(env, dict(delay_steps=d, events_seed=0, scenario=scenario), agente(pol, env))
    return metriche(r, dict(politica=pol, paziente=paz, scenario=sc, ritardo=d))


def gioca_tutto(out, processi, rifai):
    pol_da_fare = [p for p in POLITICHE if rifai or not (out / f"{p}.csv").exists()]
    if not pol_da_fare:
        return
    lavori = [(p, paz, sc, d) for p in pol_da_fare for paz, sc, d in itertools.product(PAZIENTI, SCENARI, RITARDI)]
    print(f"{', '.join(pol_da_fare)}: {len(lavori)} episodi su {processi} processi ...", flush=True)
    with Pool(processi) as pool:
        res = pool.map(episodio, lavori, chunksize=2)
    for p in pol_da_fare:
        sel = [(l, r) for l, r in zip(lavori, res) if l[0] == p]
        righe = [r for _, (r, _) in sel]
        with open(out / f"{p}.csv", "w", newline="") as f:      # csv: alcuni scenari hanno una virgola nel nome
            w = csv.DictWriter(f, fieldnames=list(righe[0]))
            w.writeheader()
            w.writerows(righe)
        np.savez_compressed(out / f"{p}.npz", **{f"{paz}|{sc}|{d}": fn for (_, paz, sc, d), (_, fn) in sel})


def leggi(out):
    dati = {}
    for pol in POLITICHE:
        with open(out / f"{pol}.csv") as f:
            dati[pol] = {(r["paziente"], r["scenario"], int(r["ritardo"])):
                         {k: float(v) for k, v in r.items() if k not in ("politica", "paziente", "scenario")} for r in csv.DictReader(f)}
    return dati


ADDOME = ("addome riposo", "addome rilassato", "molto morbido")            # rigidezze dentro o sotto i training
TORACE = ("torace e costole", "torace rigido", "sterno 4500")               # sopra i training, o variabile


def media(dati, pol, chiave, filtro):
    return float(np.mean([v[chiave] for (paz, sc, d), v in dati[pol].items() if filtro(paz, sc)]))


def mappa(dati, path):
    """Tre mappe di errore RMS: scenari sull'addome, scenari sul torace, pazienti. Numero = errore [mN];
    colore = rapporto con B x0.8 nelle stesse condizioni (blu meglio, rosso peggio, scala log2)."""
    pol = list(POLITICHE)
    pannelli = [(list(SCENARI), lambda r: (lambda paz, sc: sc == r and paz in ADDOME), "addome: riposo, rilassato, molto morbido"),
                (list(SCENARI), lambda r: (lambda paz, sc: sc == r and paz in TORACE), "torace: costole, 3000 e 4500 N/m"),
                (list(PAZIENTI), lambda r: (lambda paz, sc: paz == r), "per paziente, media sui 12 scenari")]
    fig, ax = plt.subplots(1, 3, figsize=(20, 7.6), gridspec_kw=dict(width_ratios=(1, 1, 1), height_ratios=(1,)))
    for k, (a, (nomi, filtro, titolo)) in enumerate(zip(ax, pannelli)):
        M = np.array([[media(dati, p, "e_rms_scan", filtro(r)) for p in pol] for r in nomi]) * 1000
        R = np.log2(M / M[:, [pol.index("amm08")]])
        a.imshow(R, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
        for i, j in itertools.product(range(len(nomi)), range(len(pol))):
            a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9.5,
                   fontweight="bold" if M[i, j] == M[i].min() else "normal", color="white" if abs(R[i, j]) > 1.0 else "#222")
        a.set_xticks(range(len(pol)), [p.replace("amm08", "B x0.8").replace("ammettenza", "B nom.") for p in pol])
        a.set_yticks(range(len(nomi)), nomi if k != 1 else [""] * len(nomi))
        a.set_title(titolo, fontsize=10.5)
        a.tick_params(length=0)
        for s_ in a.spines.values(): s_.set_visible(False)
    fig.suptitle("Errore RMS [mN] su eventi e pazienti mai visti in training, ritardi 2 e 5 ms. Grassetto: il migliore della riga.\n"
                 "Colore: rapporto con B x0.8 nelle stesse condizioni (blu = meglio, rosso = peggio; pieno = 3 volte)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path, dpi=150); plt.close(fig)


CASI_FORZA = (("addome riposo", "tosse, parete via", 5, (2.5, 9.5)), ("addome riposo", "singhiozzo", 5, (8.0, 14.0)),
              ("addome riposo", "Valsalva", 5, (6.0, 19.0)), ("addome riposo", "trasalimento", 5, (5.0, 9.0)),
              ("torace e costole", "calmo", 5, (3.5, 15.0)))


def grafico_forza(out, path, casi=CASI_FORZA):
    pol = [p for p in ("amm08", "t3", "t4") if p in POLITICHE]
    col = {"amm08": "#4d4d4d", "t3": "#00b894", "t4": "#8e44ad"}
    fig, ax = plt.subplots(len(casi), 1, figsize=(12, 2.5 * len(casi)))
    for a, (paz, sc, d, (t0, t1)) in zip(ax, casi):
        a.axhline(5.0, color="#191919", lw=0.8, ls="--")
        for p in pol:
            fn = np.load(out / f"{p}.npz")[f"{paz}|{sc}|{d}"]
            t = np.arange(len(fn)) * 0.01
            k = (t >= t0) & (t <= t1)
            a.plot(t[k], fn[k], color=col[p], lw=1.2, label=p.replace("amm08", "B x0.8"))
        a.set_title(f"{paz}, {sc}, ritardo {d} ms", fontsize=10, loc="left")
        a.set_ylabel("forza vera [N]"); a.set_xlim(t0, t1)
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    ax[0].legend(ncol=len(pol), frameon=False, loc="upper right")
    ax[-1].set_xlabel("tempo dall'inizio della scansione [s]")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def tabella(dati, path):
    pol = list(POLITICHE)
    righe = ["errore RMS medio [mN] (scansione) | picco sopra max [mN] | perdita di contatto max [%]",
             f"{'scenario':24s}" + "".join(f"{p:>12s}" for p in pol)]
    for sc in SCENARI:
        for chiave, nome, f in (("e_rms_scan", "", np.mean), ("sopra_scan", "  picco", np.max), ("perdita", "  perdita %", np.max)):
            v = [f([x[chiave] for (paz, s, d), x in dati[p].items() if s == sc]) for p in pol]
            k = 1 if chiave == "perdita" else 1000
            righe.append(f"{(sc if not nome else nome):24s}" + "".join(f"{k * x:12.1f}" for x in v))
    righe.append("")
    righe.append(f"{'paziente (media)':24s}" + "".join(f"{p:>12s}" for p in pol))
    for paz in PAZIENTI:
        v = [np.mean([x["e_rms_scan"] for (pz, s, d), x in dati[p].items() if pz == paz]) for p in pol]
        righe.append(f"{paz:24s}" + "".join(f"{1000 * x:12.1f}" for x in v))
    Path(path).write_text("\n".join(righe) + "\n")
    print("\n".join(righe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processi", type=int, default=11)
    ap.add_argument("--out", default="out_sac/confronto_eventi")
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--solo-grafici", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.solo_grafici:
        gioca_tutto(out, a.processi, a.rifai)
    dati = leggi(out)
    mappa(dati, out / "mappa_errore.png")
    grafico_forza(out, out / "forza_esempi.png")
    tabella(dati, out / "tabella.txt")
    print(f"grafici in {out}/")


if __name__ == "__main__":
    main()
