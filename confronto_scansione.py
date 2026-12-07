"""
La prova che conta per il progetto: una scansione ecografica ADDOMINALE standard, dall'inizio alla fine.
    python confronto_scansione.py                 # gioca quello che manca e rifa' grafici e tabella
    python confronto_scansione.py --rifai
    python confronto_scansione.py --solo-grafici

Percorso: la serpentina intera di run_admittance.py (7 righe cranio-caudali da 32 cm, dalla linea mediana ai fianchi,
164 s), non la diagonale del training. Le righe a |y| <= 8 cm stanno sul retto (k_ant), quelle a 11 cm quasi sugli
obliqui (k_lat): la rigidezza sotto la sonda cambia riga per riga, e a fine riga c'e' la frenata.

Pazienti: solo rigidezze dell'addome MISURATE in vivo (k anteriore / laterale, N/m)
    rilassato   290 / 255     Remus et al. 2024, muscoli rilassati, tratto iniziale
    riposo      485 / 810     Tran et al. 2016 (sonda ecografica come indentatore), centro del range
    attivato   1410 / 1220    Remus et al. 2024, muscoli attivati
    contratto  1900 / 1900    Tran et al. 2016, Valsalva

Scenari: quello che succede durante un esame vero (tempi in tempo di simulazione; la scansione va da ~6 a ~170 s)
    respiro tranquillo        solo il respiro del training (4 s, 5.5 mm), nessun sussulto
    sussulti come in training sussulti casuali con la stessa distribuzione del training (seme mai usato)
    inspiri e trattenga       4 apnee comandate (fegato, reni): inspirazione profonda in 2 s fino a 20 mm sulla parete
                              (stima fra i 4-12 mm del respiro normale e gli oltre 26 mm del respiro forzato,
                              Shafiq e Veluvolu 2014, Jourdan et al. 2021), 8 s fermi, espirazione in 2 s
    si irrigidisce            3 volte il paziente contrae l'addome (sonda che preme, solletico, dolore): rigidezza x3
                              (al massimo 2200 N/m, il massimo misurato) per 3-5 s, salita in 0.3 s, parete -3 mm
    imprevisti                tosse (+-8 mm, Jourdan et al. 2022), singhiozzo (4 mm ogni 2.5 s per 12 s),
                              un trasalimento da 10 mm, il paziente che si sposta di +-5 mm
    esame realistico          tutto insieme: apnee, sussulti, imprevisti, irrigidimenti
Ritardi 2, 4, 6 ms (dentro il training di t3 e t4). 4 pazienti x 6 scenari x 3 ritardi = 72 scansioni per controllore.
Metriche su tutta la scansione (frenate di fine riga comprese: in un esame vero ci sono).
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

from admittance_control import AdmittanceParams, LineTrajectory
from confronto_attori import POLITICHE, agente, metriche
from prova_sac import gioca
from sac_env import AdmittanceEnv
from tissue import Breathing, Event, StiffnessMap, min_jerk, randomize_gaussian_events

RITARDI = (2, 4, 6)                  # [ms]
K_MAX = 2200.0                       # [N/m] rigidezza massima misurata (Tran 2016, Valsalva)
PAZIENTI = {"rilassato": (290.0, 255.0), "riposo": (485.0, 810.0), "attivato": (1410.0, 1220.0), "contratto": (1900.0, 1900.0)}
NOMI_POL = {"ammettenza": "B nominale", "amm08": "B x0.8", "t1": "t1", "t2": "t2", "t3": "t3", "t4": "t4", "t5": "t5"}
COLORI = {"ammettenza": "#8a8a8a", "amm08": "#4d4d4d", "t1": "#257de0", "t2": "#f47230", "t3": "#00b894", "t4": "#8e44ad", "t5": "#f2a600"}


class Apnee:
    """s(t) del respiro: quello normale del training, tranne alle richieste "inspiri e trattenga"."""
    def __init__(self, inizi=(20.0, 60.0, 100.0, 140.0), parete=0.020, t_su=2.0, t_fermo=8.0, t_giu=2.0):
        self.norm, self.inizi = Breathing(), inizi
        self.s_max = parete / self.norm.amp_abdomen          # s che porta la parete dell'addome a `parete`
        self.t_su, self.t_fermo, self.t_giu = t_su, t_fermo, t_giu

    def __call__(self, t):
        s = self.norm.s(t)
        for t0 in self.inizi:
            u = t - t0
            if 0.0 <= u < self.t_su:
                return s + (self.s_max - s) * min_jerk(u / self.t_su)
            if self.t_su <= u < self.t_su + self.t_fermo:
                return self.s_max
            if self.t_su + self.t_fermo <= u < self.t_su + self.t_fermo + self.t_giu:
                return self.s_max + (s - self.s_max) * min_jerk((u - self.t_su - self.t_fermo) / self.t_giu)
        return s


class Irrigidisce:
    """Rigidezza del paziente x `fattore` (al massimo K_MAX) nelle finestre (t0, durata), rampe di `rampa` s."""
    FINESTRE = ((35.0, 3.0), (80.0, 5.0), (125.0, 3.0))

    def __init__(self, base, sim, fattore=3.0, rampa=0.3, finestre=FINESTRE):
        self.base, self.sim, self.fattore, self.rampa, self.finestre = base, sim, fattore, rampa, finestre

    def __call__(self, x, y, t=None):     # t lo passa Tissue (qui si usa sim.data.time)
        k0 = self.base(x, y)
        t = self.sim.data.time
        s = max(min(min_jerk((t - t0) / self.rampa), min_jerk((t0 + d - t) / self.rampa)) for t0, d in self.finestre)
        return float(k0 + (min(self.fattore * k0, max(k0, K_MAX)) - k0) * s)


class Registra:
    """Passa la rigidezza a Tissue e se ne segna una ogni 10 ms: la rigidezza che la sonda ha sentito davvero."""
    def __init__(self, k, sim):
        self.k, self.sim, self.t_ult, self.serie = k, sim, -1.0, []

    def __call__(self, x, y, t=None):     # t lo passa Tissue; qui basta sim.data.time
        k = self.k(x, y)
        t = self.sim.data.time
        if t - self.t_ult >= 0.01 - 1e-9:
            self.serie.append((t, k)); self.t_ult = t
        return k


def g(t0, A, s, kind="gauss"):
    return Event(t0, s, A, kind)


IMPREVISTI = ([g(t, -0.008, 0.08) for t in (45.0, 45.6, 46.2)] + [g(t, 0.008, 0.08) for t in (110.0, 110.5)]
              + [g(t, 0.004, 0.04) for t in np.arange(70.0, 82.0, 2.5)]
              + [g(150.0, 0.010, 0.10), g(95.0, 0.005, 0.4, "step"), g(130.0, -0.005, 0.4, "step")])
PARETE_IRRIGIDITA = [g(t0 - 0.3, -0.003, d + 0.6, "bump") for t0, d in Irrigidisce.FINESTRE]
SCENARI = {   # nome: (eventi in piu', tieni i sussulti casuali del training?, apnee?, irrigidimenti?)
    "respiro tranquillo": ([], False, False, False),
    "sussulti come in training": ([], True, False, False),
    "inspiri e trattenga": ([], False, True, False),
    "si irrigidisce": (PARETE_IRRIGIDITA, False, False, True),
    "imprevisti": (IMPREVISTI, False, False, False),
    "esame realistico": (IMPREVISTI + PARETE_IRRIGIDITA, True, True, True),
}
SEME_SUSSULTI = 41                   # mai usato nei confronti (0-10, 15, 17, 30)


def durata():
    """Durata della serpentina + 3 s di margine, come prova_sac.py --serpentina."""
    return LineTrajectory(AdmittanceParams()).T + 3.0


def scenario_di(paz, sc):
    """La funzione sim -> None che prepara paziente e scenario (options["scenario"] di sac_env), e il registro della rigidezza."""
    eventi, sussulti, apnee, irrigidisce = SCENARI[sc]
    reg = {}

    def scenario(sim):
        k = StiffnessMap(*PAZIENTI[paz])
        if irrigidisce:
            k = Irrigidisce(k, sim)
        reg["k"] = sim.tissue.stiff = Registra(k, sim)
        if sussulti:
            sim.tissue.events, _ = randomize_gaussian_events(np.random.default_rng(SEME_SUSSULTI), t_end=250.0)
        else:
            sim.tissue.events = []
        sim.tissue.events = sim.tissue.events + list(eventi)
        if apnee:
            sim.tissue.breathing = Breathing(fn=Apnee())

    return scenario, reg


def episodio(args):
    pol, paz, sc, d = args
    torch.set_num_threads(1)
    scenario, reg = scenario_di(paz, sc)
    env = AdmittanceEnv(episode_s=durata())
    r = gioca(env, dict(delay_steps=d, serpentina=True, scenario=scenario), agente(pol, env))
    riga, fn10 = metriche(r, dict(politica=pol, paziente=paz, scenario=sc, ritardo=d))
    for k in [k for k in riga if k.endswith("_scan")]:          # il taglio a 25.5 s vale solo per la diagonale
        del riga[k]
    tk = np.array(reg["k"].serie)
    tk = tk[tk[:, 0] >= env.t_start]
    k10 = np.interp(np.arange(len(fn10)) * 0.01 + env.t_start, tk[:, 0], tk[:, 1])   # rigidezza sotto la sonda, ogni 10 ms
    return riga, fn10, k10


def gioca_tutto(out, processi, rifai):
    da_fare = [p for p in POLITICHE if rifai or not (out / f"{p}.csv").exists()]
    if not da_fare:
        return
    lavori = [(p, paz, sc, d) for p in da_fare for paz, sc, d in itertools.product(PAZIENTI, SCENARI, RITARDI)]
    print(f"{', '.join(da_fare)}: {len(lavori)} scansioni da {durata():.0f} s su {processi} processi ...", flush=True)
    with Pool(processi) as pool:
        res = pool.map(episodio, lavori, chunksize=1)
    for p in da_fare:
        sel = [(l, r) for l, r in zip(lavori, res) if l[0] == p]
        righe = [r for _, (r, _, _) in sel]
        with open(out / f"{p}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(righe[0])); w.writeheader(); w.writerows(righe)
        dati = {f"{paz}|{sc}|{d}": fn for (_, paz, sc, d), (_, fn, _) in sel}
        dati.update({f"k|{paz}|{sc}|{d}": k for (_, paz, sc, d), (_, _, k) in sel})
        np.savez_compressed(out / f"{p}.npz", **dati)


def leggi(out):
    dati = {}
    for pol in POLITICHE:
        with open(out / f"{pol}.csv") as f:
            dati[pol] = {(r["paziente"], r["scenario"], int(r["ritardo"])):
                         {k: float(v) for k, v in r.items() if k not in ("politica", "paziente", "scenario")} for r in csv.DictReader(f)}
    return dati


def media(dati, pol, chiave, filtro=lambda paz, sc, d: True):
    return float(np.mean([v[chiave] for (paz, sc, d), v in dati[pol].items() if filtro(paz, sc, d)]))


def mappa(dati, path):
    """Errore RMS [mN] per scenario e per paziente; colore = rapporto con B x0.8 (blu meglio, rosso peggio)."""
    pol = list(POLITICHE)
    pannelli = [(list(SCENARI), lambda r: (lambda paz, sc, d: sc == r), "per scenario (media su 4 pazienti e 3 ritardi)"),
                (list(PAZIENTI), lambda r: (lambda paz, sc, d: paz == r), "per paziente (media su 6 scenari e 3 ritardi)"),
                ([f"{d} ms" for d in RITARDI], lambda r: (lambda paz, sc, d: f"{d} ms" == r), "per ritardo (media su tutto il resto)")]
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw=dict(width_ratios=(1, 1, 1)))
    for a, (nomi, filtro, titolo) in zip(ax, pannelli):
        M = np.array([[media(dati, p, "e_rms", filtro(r)) for p in pol] for r in nomi]) * 1000
        R = np.log2(M / M[:, [pol.index("amm08")]])
        a.imshow(R, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
        for i, j in itertools.product(range(len(nomi)), range(len(pol))):
            a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10,
                   fontweight="bold" if M[i, j] == M[i].min() else "normal", color="white" if abs(R[i, j]) > 1.0 else "#222")
        a.set_xticks(range(len(pol)), [NOMI_POL[p] for p in pol]); a.set_yticks(range(len(nomi)), nomi)
        a.set_title(titolo, fontsize=10.5); a.tick_params(length=0)
        for s_ in a.spines.values(): s_.set_visible(False)
    fig.suptitle("Scansione addominale standard (serpentina intera, 164 s): errore RMS [mN]. Grassetto: il migliore della riga. "
                 "Colore: rapporto con B x0.8 (blu meglio, rosso peggio)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(path, dpi=150); plt.close(fig)


def barre(dati, path):
    """Per controllore: errore RMS, picco sopra, vibrazione, tempo entro 0.1 N; media sulle 72 scansioni."""
    pol = list(POLITICHE)
    metr = [("e_rms", "errore RMS [mN]", 1000, np.mean), ("sopra", "picco sopra 5 N, il peggiore [mN]", 1000, np.max),
            ("vibrazione", "vibrazione (sopra ~10 Hz) [mN]", 1000, np.mean), ("entro_01", "tempo entro +-0.1 N [%]", 1, np.mean)]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    for a, (k, tit, sc, f) in zip(ax, metr):
        v = [sc * f([x[k] for x in dati[p].values()]) for p in pol]
        a.bar(range(len(pol)), v, color=[COLORI[p] for p in pol], width=0.7)
        for i, vi in enumerate(v):
            a.text(i, vi, f"{vi:.0f}" if vi >= 10 else f"{vi:.1f}", ha="center", va="bottom", fontsize=9)
        a.set_xticks(range(len(pol)), [NOMI_POL[p] for p in pol]); a.set_title(tit, fontsize=10.5)
        a.grid(True, axis="y", color="#e6e6e6"); a.set_axisbelow(True)
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    fig.suptitle("Scansione addominale standard: 72 scansioni per controllore (4 pazienti x 6 scenari x 2, 4, 6 ms)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(path, dpi=150); plt.close(fig)


def traccia(out, path, paz="riposo", sc="esame realistico", d=4, pol=("amm08", "t3", "t4")):
    """Una scansione intera: rigidezza sotto la sonda e forza vera dei controllori."""
    f = {p: np.load(out / f"{p}.npz") for p in pol}
    k = f[pol[0]][f"k|{paz}|{sc}|{d}"]
    t = np.arange(len(k)) * 0.01
    fig, ax = plt.subplots(len(pol) + 1, 1, figsize=(15, 2.0 * (len(pol) + 1)), sharex=True,
                           gridspec_kw=dict(height_ratios=[0.8] + [1] * len(pol)))
    ax[0].plot(t, k, color="#444", lw=1.2)
    ax[0].set_ylabel("K sotto\nla sonda [N/m]"); ax[0].set_ylim(0, None)
    ax[0].set_title(f"paziente {paz} ({PAZIENTI[paz][0]:.0f} / {PAZIENTI[paz][1]:.0f} N/m), {sc}, ritardo {d} ms", fontsize=10.5, loc="left")
    for a, p in zip(ax[1:], pol):
        fn = f[p][f"{paz}|{sc}|{d}"]
        a.axhline(5.0, color="#191919", lw=0.8, ls="--")
        a.plot(np.arange(len(fn)) * 0.01, fn, color=COLORI[p], lw=0.9)
        e = 5.0 - fn
        a.text(0.005, 0.92, f"{NOMI_POL[p]}: errore RMS {1000 * np.sqrt(np.mean(e ** 2)):.0f} mN, picco sopra {-1000 * e.min():.0f} mN",
               transform=a.transAxes, fontsize=9.5, va="top")
        a.set_ylabel("forza [N]"); a.set_ylim(3.0, 7.0)
    for a in ax:
        for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    ax[-1].set_xlabel("tempo dall'inizio della scansione [s]")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def tabella(dati, path):
    pol = list(POLITICHE)
    righe = ["errore RMS medio [mN] su tutta la scansione; tra parentesi le scansioni vinte contro B x0.8",
             f"{'':26s}" + "".join(f"{NOMI_POL[p]:>14s}" for p in pol)]
    for gruppo, nomi, chiave in (("scenario", SCENARI, 1), ("paziente", PAZIENTI, 0), ("ritardo", RITARDI, 2)):
        for n in nomi:
            sel = lambda q: [v for kk, v in dati[q].items() if kk[chiave] == n]
            ref = [v["e_rms"] for v in sel("amm08")]
            celle = []
            for p in pol:
                e = [v["e_rms"] for v in sel(p)]
                celle.append(f"{1000 * np.mean(e):7.1f} ({sum(a < b for a, b in zip(e, ref)):2d}/{len(e)})")
            righe.append(f"{str(n):26s}" + "".join(f"{c:>14s}" for c in celle))
        righe.append("")
    righe.append(f"{'picco sopra max [mN]':26s}" + "".join(f"{1000 * max(v['sopra'] for v in dati[p].values()):14.0f}" for p in pol))
    righe.append(f"{'perdita contatto max [%]':26s}" + "".join(f"{max(v['perdita'] for v in dati[p].values()):14.2f}" for p in pol))
    Path(path).write_text("\n".join(righe) + "\n")
    print("\n".join(righe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processi", type=int, default=11)
    ap.add_argument("--out", default="out_sac/confronto_scansione")
    ap.add_argument("--rifai", action="store_true")
    ap.add_argument("--solo-grafici", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.solo_grafici:
        gioca_tutto(out, a.processi, a.rifai)
    dati = leggi(out)
    mappa(dati, out / "mappa_errore.png")
    barre(dati, out / "riepilogo.png")
    traccia(out, out / "scansione_esame_realistico.png")
    traccia(out, out / "scansione_irrigidisce.png", paz="riposo", sc="si irrigidisce")
    tabella(dati, out / "tabella.txt")
    print(f"grafici in {out}/")


if __name__ == "__main__":
    main()
