"""
Prova dell'actor allenato: lo STESSO episodio giocato due volte, senza SAC e con SAC, e il confronto.
Di default l'actor e' t5, il definitivo (out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt).
    python prova_sac.py                                  # solo grafico e numeri (veloce, senza finestra)
    python prova_sac.py --viewer                         # in piu' la finestra MuJoCo: prima senza SAC, poi con SAC
    python prova_sac.py --viewer --evento tosse          # un evento d'esame sulla diagonale (come confronto_finale.py)
    python prova_sac.py --viewer --evento irrigidimento --paziente contratto --delay 6
    python prova_sac.py --viewer --serpentina --scenario "esame realistico" --durata 40   # serpentina, primi 40 s
    python prova_sac.py --viewer --attore t4 --evento tosse                               # un altro actor
    python prova_sac.py --delay 6 --events-seed 1 --k-ant 410 --k-lat 620                # i sussulti di t1-t4

senza SAC  azione (0, 0) a ogni passo: B_d = B_nom, F_add = 0 -> e' l'ammettenza di prima, invariata
con SAC    l'actor allenato, azione al centro della nuvola (deterministic=True): B_d e F_add cambiano ogni 10 ms
Stesso seme e stesse options -> stesso paziente, stesso ritardo, stessi eventi, stesso rumore del sensore:
l'unica differenza fra le due corse e' chi sceglie l'azione.
Nella finestra la punta della sonda e' verde se la forza vera e' entro 1 N da 5 N, gialla altrimenti.
Metriche sulla forza VERA del tessuto durante la scansione.
Grafico (out_sac/prova_*.png): pelle e rigidezza sotto la sonda, forza vera delle due corse, errore RMS su 1 s
(dove e quando vince chi), i quattro numeri a barre, zoom sul momento peggiore dell'ammettenza.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

import panda_scene as ps
from sac import SAC
from admittance_control import AdmittanceParams, LineTrajectory
from sac_env import AdmittanceEnv


def gioca(env, opzioni, agent=None, viewer=False):
    """Un episodio. agent=None -> senza SAC (azione 0, 0). Restituisce un dict con le serie e le metriche."""
    o, info = env.reset(seed=0, options=opzioni)        # discesa e attesa sono gia' fatte qui dentro
    sim = env.sim
    v = None
    if viewer:
        import mujoco.viewer
        v = mujoco.viewer.launch_passive(sim.model, sim.data)
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 140, -25, 1.3
        v.cam.lookat[:] = [0.0, 0.0, 0.15]
    ret, done, passi = 0.0, False, []
    while not done:
        t_wall = time.time()
        a = np.zeros(2, dtype=np.float32) if agent is None else agent.act(o, deterministic=True)
        o, r, term, trunc, inf = env.step(a)
        ret += r
        done = term or trunc
        passi.append((sim.data.time, inf["B_d"], inf["F_add"], a[0], a[1]))
        if v is not None:                               # grafica come run_viewer di run_admittance.py
            if not v.is_running():
                v = None
                continue
            m, d, ids = sim.model, sim.data, sim.ids
            comp = ps.measure_tissue_compression(m, d, ids, sim.tissue, d.time)
            c = d.geom_xpos[ids["tip_geom"]]
            ps.update_tissue_mesh(m, sim.tissue, d.time, 1.0, (c[0], c[1], comp) if comp > 0 else None)
            fn = sim.log["fn"][-1]
            m.geom_rgba[ids["tip_geom"]] = (0.2, 0.8, 0.3, 1) if abs(fn - env.F_DES) <= 1.0 else (0.95, 0.8, 0.2, 1)
            v.update_hfield(ids["hfield"])
            v.sync()
            time.sleep(max(0.0, 0.010 - (time.time() - t_wall)))   # un passo di policy = 10 ms: tempo reale
    if v is not None:
        v.close()

    t = np.asarray(sim.log["t"])
    k = t >= env.t_start                                # solo la scansione, come nella reward
    fn = np.asarray(sim.log["fn"])[k]
    e = env.F_DES - fn
    p = np.asarray(passi)
    return dict(t=t[k] - env.t_start, fn=fn, fmeas=np.asarray(sim.log["fmeas"])[k], Bd=np.asarray(sim.log["Bd"])[k],
                tp=p[:, 0] - env.t_start, F_add=p[:, 2], aB=p[:, 3], aF=p[:, 4], F_DES=env.F_DES, info=info,
                ret=ret, e_rms=float(np.sqrt(np.mean(e ** 2))), over=float(fn.max() - env.F_DES),
                under=float(env.F_DES - fn.min()), entro_01=float(100 * np.mean(np.abs(e) < 0.1)))


def disturbo(env):
    """Cosa fa il paziente sotto la sonda, ogni 10 ms dall'inizio della scansione: pelle [mm] e rigidezza [N/m].
    Va chiamata subito dopo gioca(), prima del prossimo reset."""
    sim = env.sim
    t = np.asarray(sim.log["t"])
    idx = np.arange(int(np.searchsorted(t, env.t_start)), len(t), 10)
    x, y, zs = (np.asarray(sim.log[k]) for k in ("x", "y", "zs"))
    pelle = 1000 * np.array([zs[i] - sim.tissue.geom.z0(x[i], y[i]) for i in idx])
    st = sim.tissue.stiff
    if getattr(st, "serie", None):            # scenari della serpentina: la rigidezza registrata durante la corsa
        s = np.array(st.serie)
        k = np.interp(t[idx], s[:, 0], s[:, 1])
    else:
        k = np.array([st(x[i], y[i], t[i]) for i in idx])
    return dict(td=t[idx] - env.t_start, pelle=pelle, k=k)


def rms_mobile(r, finestra=1.0):
    """Errore RMS della forza vera su una finestra mobile di `finestra` secondi [mN] (forza a 1 kHz)."""
    n = max(1, int(round(finestra / np.median(np.diff(r["t"])))))
    e2 = (r["F_DES"] - r["fn"]) ** 2
    return 1000 * np.sqrt(np.convolve(e2, np.ones(n) / n, mode="same"))


def grafico(senza, con, nome, titolo, sottotitolo, path):
    """Una figura: cosa fa il paziente, la forza vera, dove e quando vince chi, i numeri, lo zoom sul momento peggiore."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, INK, MUTED, GRID = "#F7F6F2", "#1B2430", "#5A6472", "#E3E1DA"
    CA, CS = "#6B7785", "#E8762B"                  # ammettenza grigio-ardesia, SAC arancione
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#B9B6AD", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                         "legend.frameon": False})
    corse = [(r, n, c) for r, n, c in ((senza, "ammettenza", CA), (con, nome, CS)) if r is not None]
    t, F = con["t"], con["F_DES"]
    d = con["dist"]
    varia_k = np.ptp(d["k"]) > 0.05 * np.mean(d["k"])

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(4 if varia_k else 3, 3, width_ratios=[1, 1, 0.82], hspace=0.42, wspace=0.28,
                          height_ratios=([0.55, 0.55] if varia_k else [0.7]) + [1.5, 1.0],
                          left=0.06, right=0.985, top=0.86, bottom=0.07)
    righe = list(range(4 if varia_k else 3))
    def pulisci(a, griglia="y"):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.grid(True, axis=griglia, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)

    # ---- cosa fa il paziente
    ap = fig.add_subplot(gs[righe[0], :2])
    ap.plot(d["td"], d["pelle"], color=INK, lw=1.2)
    ap.set_ylabel("pelle [mm]")
    ap.set_title("cosa fa il paziente sotto la sonda", loc="left", fontsize=11.5, color=MUTED)
    pulisci(ap)
    assi_t = [ap]
    if varia_k:
        ak = fig.add_subplot(gs[righe[1], :2], sharex=ap)
        ak.plot(d["td"], d["k"], color=INK, lw=1.2)
        ak.set_ylabel("rigidezza\n[N/m]")
        pulisci(ak)
        assi_t.append(ak)

    # ---- la forza vera
    af = fig.add_subplot(gs[righe[-2], :2], sharex=ap)
    af.axhspan(F - 0.1, F + 0.1, color="#D9EBD9", lw=0, zorder=0, label="±0.1 N")
    af.axhline(F, color=INK, lw=1, ls=(0, (5, 4)))
    for r, n, c in corse:
        af.plot(r["t"], r["fn"], color=c, lw=1.6 if c == CS else 1.0, zorder=3 if c == CS else 2,
                label=f"{n}: errore RMS {1000 * r['e_rms']:.0f} mN")
    lo = min(r["fn"].min() for r, _, _ in corse); hi = max(r["fn"].max() for r, _, _ in corse)
    af.set_ylim(min(lo, F - 0.3) - 0.05, max(hi, F + 0.3) + 0.05)
    af.set_ylabel("forza vera [N]")
    af.set_title("forza della sonda sulla pelle (obiettivo 5 N)", loc="left", fontsize=11.5, color=MUTED)
    af.legend(loc="upper left", ncol=3, fontsize=10.5, bbox_to_anchor=(0, 1.0))
    pulisci(af)
    assi_t.append(af)

    # ---- dove e quando vince chi: errore RMS su 1 s
    ae = fig.add_subplot(gs[righe[-1], :2], sharex=ap)
    mob = {n: rms_mobile(r) for r, n, _ in corse}
    if senza is not None:
        ma, ms = mob["ammettenza"], mob[nome]
        ae.fill_between(t, ms, ma, where=ms <= ma, color=CS, alpha=0.25, lw=0, label=f"{nome} meglio")
        ae.fill_between(t, ms, ma, where=ms > ma, color=CA, alpha=0.35, lw=0, label="ammettenza meglio")
        quota = 100 * np.mean(ms <= ma)
    for r, n, c in corse:
        ae.plot(t, mob[n], color=c, lw=1.6 if c == CS else 1.1)
    ae.set_ylim(0, None)
    ae.set_ylabel("errore RMS su 1 s\n[mN]")
    ae.set_xlabel("tempo dall'inizio della scansione [s]")
    tit = "dove e quando sbaglia di più chi" if senza is not None else "errore nel tempo"
    if senza is not None:
        tit += f": {nome} sbaglia meno per il {quota:.0f} % del tempo"
        ae.legend(loc="upper left", ncol=2, fontsize=10.5)
    ae.set_title(tit, loc="left", fontsize=11.5, color=MUTED)
    ae.set_xlim(t[0], t[-1])
    pulisci(ae)
    assi_t.append(ae)
    for a in assi_t[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)

    # ---- i numeri: quattro misure, ammettenza contro SAC
    gnum = gs[: len(righe) - 2, 2].subgridspec(2, 2, hspace=0.9 if varia_k else 1.1, wspace=0.18)
    misure = [("errore RMS", lambda r: 1000 * r["e_rms"], " mN", True),
              ("tempo entro ±0.1 N", lambda r: r["entro_01"], " %", False),
              ("picco sopra 5 N", lambda r: 1000 * r["over"], " mN", True),
              ("picco sotto 5 N", lambda r: 1000 * r["under"], " mN", True)]
    for i, (tit_m, f, u, basso) in enumerate(misure):
        am = fig.add_subplot(gnum[i // 2, i % 2])
        v = [f(r) for r, _, _ in corse]
        y = np.arange(len(corse))[::-1]
        am.barh(y, v, 0.7, color=[c for _, _, c in corse])
        for yi, vi in zip(y, v):
            am.text(vi, yi, f" {vi:.0f}{u}", va="center", fontsize=10.5, color=INK)
        am.set_yticks([]); am.set_xticks([])
        am.set_xlim(0, max(v) * 1.6 if max(v) > 0 else 1)
        am.set_ylim(-0.6, len(corse) - 0.4)
        sotto_t = ""
        if senza is not None and abs(v[1] - v[0]) > 1e-9:
            vin = (v[1] < v[0]) if basso else (v[1] > v[0])
            sotto_t = f"\n{nome} {'meglio' if vin else 'peggio'}"
        am.set_title(tit_m + sotto_t, loc="left", fontsize=10.5, color=INK if i == 0 else MUTED)
        for s_ in ("top", "right", "bottom"):
            am.spines[s_].set_visible(False)
        am.tick_params(length=0)

    # ---- zoom sul momento peggiore dell'ammettenza (o del SAC se corre da solo)
    rif = senza if senza is not None else con
    e = np.abs(rif["F_DES"] - rif["fn"])
    bordo = min(len(e) // 10, 500)
    i = int(np.argmax(e[bordo:len(e) - bordo])) + bordo
    larg = min(4.0, t[-1] - t[0])
    t0 = float(np.clip(t[i] - 0.4 * larg, t[0], t[-1] - larg))
    m = (t >= t0) & (t <= t0 + larg)
    az = fig.add_subplot(gs[len(righe) - 2:, 2])
    az.axhspan(F - 0.1, F + 0.1, color="#D9EBD9", lw=0, zorder=0)
    az.axhline(F, color=INK, lw=1, ls=(0, (5, 4)))
    for r, n, c in corse:
        az.plot(r["t"][m], r["fn"][m], color=c, lw=2.2 if c == CS else 1.4, zorder=3 if c == CS else 2)
    az.set_title(f"zoom sul momento peggiore ({t0:.1f}–{t0 + larg:.1f} s)", loc="left", fontsize=11.5, color=MUTED)
    az.set_xlabel("tempo [s]")
    az.set_ylabel("forza vera [N]")
    pulisci(az)
    af.axvspan(t0, t0 + larg, color="#C9C5BB", alpha=0.25, lw=0, zorder=0)

    fig.suptitle(titolo, x=0.06, ha="left", y=0.975, fontsize=17, fontweight="bold", color=INK)
    fig.text(0.06, 0.915, sottotitolo, ha="left", fontsize=12, color=MUTED)
    fig.savefig(path, dpi=130)
    plt.close(fig)


T5 = "out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt"


def main():
    import confronto_finale as cf          # import qui dentro: quei moduli importano a loro volta prova_sac
    import confronto_scansione as cs
    from confronto_attori import POLITICHE
    ap = argparse.ArgumentParser(description="lo stesso episodio senza SAC e con SAC (actor di default: t5)")
    ap.add_argument("--attore", choices=[p for p in POLITICHE if p.startswith("t")], default=None,
                    help="quale actor (al posto di --pesi): t1-t4 i training precedenti, t5 il definitivo")
    ap.add_argument("--pesi", default=T5, help="file dei pesi dell'actor")
    ap.add_argument("--paziente", choices=list(cs.PAZIENTI), default=None,
                    help="una delle 4 rigidezze dell'addome misurate (al posto di --k-ant/--k-lat)")
    ap.add_argument("--k-ant", type=float, default=485.0, help="rigidezza anteriore [N/m] (paziente medio a riposo)")
    ap.add_argument("--k-lat", type=float, default=810.0, help="rigidezza laterale [N/m]")
    ap.add_argument("--delay", type=int, default=4, help="ritardo totale in passi da 1 ms (training: 1.3-7)")
    ap.add_argument("--evento", choices=cf.EVENTI, default=None, help="un evento d'esame sulla diagonale")
    ap.add_argument("--realizzazione", type=int, default=0, help="quale realizzazione dell'evento (0, 1, 2 come nel confronto)")
    ap.add_argument("--scenario", choices=list(cs.SCENARI), default=None, help="scenario della serpentina (con --serpentina)")
    ap.add_argument("--events-seed", type=int, default=7, help="senza --evento/--scenario: seme dei sussulti di t1-t4")
    ap.add_argument("--viewer", action="store_true", help="finestra MuJoCo in tempo reale")
    ap.add_argument("--solo-sac", action="store_true", help="salta la corsa senza SAC")
    ap.add_argument("--serpentina", action="store_true", help="tutta la serpentina (7 righe) al posto della diagonale")
    ap.add_argument("--durata", type=float, default=None, help="secondi di scansione per corsa (default: tutto il percorso)")
    ap.add_argument("--out", default="out_sac")
    a = ap.parse_args()
    if a.evento and a.serpentina:
        ap.error("--evento vale sulla diagonale; sulla serpentina usa --scenario")
    if a.scenario and not a.serpentina:
        ap.error("--scenario richiede --serpentina")
    torch.set_num_threads(1)
    pesi = POLITICHE[a.attore] if a.attore else a.pesi
    nome_att = a.attore or ("t5" if a.pesi == T5 else Path(a.pesi).parent.name)
    if a.paziente:
        a.k_ant, a.k_lat = cs.PAZIENTI[a.paziente]

    if a.durata is not None:   # prova ridotta: l'episodio finisce dopo --durata secondi di scansione
        env = AdmittanceEnv(episode_s=a.durata)
    elif a.serpentina:         # durata del percorso a serpentina + 3 s di margine (il clock si ferma se cala la forza)
        env = AdmittanceEnv(episode_s=LineTrajectory(AdmittanceParams()).T + 3.0)
    else:
        env = AdmittanceEnv()
    agent = SAC(env.observation_space.shape[0], env.action_space.shape[0], env.action_space.low, env.action_space.high)
    agent.load(pesi)

    if a.scenario:             # serpentina con uno scenario d'esame: il paziente lo fissa lo scenario
        paz = a.paziente or "riposo"
        a.k_ant, a.k_lat = cs.PAZIENTI[paz]
        opzioni = dict(delay_steps=a.delay, serpentina=True, scenario=cs.scenario_di(paz, a.scenario)[0])
        cosa = f"scenario {a.scenario}"
    elif a.evento:             # un evento d'esame alla volta, come in confronto_finale.py
        opzioni = dict(k_ant=a.k_ant, k_lat=a.k_lat, delay_steps=a.delay,
                       esame_seed=cf.seme_esame(a.evento, a.realizzazione), esame_famiglie=cf.famiglie(a.evento, a.realizzazione))
        if a.evento in cf.RESPIRO:
            opzioni["scenario"] = cf.Respiro(a.evento, a.realizzazione)
        cosa = f"evento {a.evento} ({a.realizzazione})"
    else:                      # i sussulti casuali dei training t1-t4
        opzioni = dict(k_ant=a.k_ant, k_lat=a.k_lat, delay_steps=a.delay, events_seed=a.events_seed, serpentina=a.serpentina)
        cosa = f"sussulti seme {a.events_seed}"

    senza = None
    if not a.solo_sac:
        print("senza SAC (ammettenza) ...", flush=True)
        senza = gioca(env, opzioni, None, a.viewer)
        senza["dist"] = disturbo(env)
    print(f"con SAC ({nome_att}) ...", flush=True)
    con = gioca(env, opzioni, agent, a.viewer)
    con["dist"] = disturbo(env)

    print(f"\npaziente K {a.k_ant:.0f}/{a.k_lat:.0f} N/m, ritardo {a.delay} ms, {cosa}, "
          f"V_CONTACT {env.v_contact * 100:.0f} cm/s, pesi {pesi}")
    print(f"{'':12s}{'ritorno':>10s}{'e_rms [N]':>11s}{'sopra [N]':>11s}{'sotto [N]':>11s}{'|e|<0.1 N':>11s}")
    for nome, r in (("senza SAC", senza), ("con SAC", con)):
        if r is not None:
            print(f"{nome:12s}{r['ret']:10.1f}{r['e_rms']:11.4f}{r['over']:11.3f}{r['under']:11.3f}{r['entro_01']:10.1f}%")
    if senza is not None:
        print(f"e_rms: {100 * (1 - con['e_rms'] / senza['e_rms']):+.1f} % con il SAC (positivo = errore ridotto)")
        quota = 100 * np.mean(rms_mobile(con) <= rms_mobile(senza))
        print(f"{nome_att} sbaglia meno dell'ammettenza per il {quota:.0f} % del tempo (errore RMS su finestre di 1 s)")
    out = Path(a.out); out.mkdir(exist_ok=True)
    serp = ("_serpentina" if a.serpentina else "") + (f"_{a.durata:.0f}s" if a.durata is not None else "")
    quale = (a.scenario or a.evento or f"ev{a.events_seed}").replace(" ", "-")
    path = out / f"prova_{nome_att}_k{a.k_ant:.0f}-{a.k_lat:.0f}_d{a.delay}_{quale}{serp}{'_solo' if senza is None else ''}.png"
    paz = a.paziente or next((n for n, kk in cs.PAZIENTI.items() if tuple(kk) == (a.k_ant, a.k_lat)), None)
    chi = f"paziente {paz}" if paz else "paziente"
    sotto = f"{chi} (K {a.k_ant:.0f}/{a.k_lat:.0f} N/m) · ritardo {a.delay} ms · " + ("serpentina" if a.serpentina else "diagonale")
    if senza is not None:
        d = 100 * (1 - con["e_rms"] / senza["e_rms"])
        titolo = (f"{cosa[0].upper() + cosa[1:]}: errore RMS {1000 * senza['e_rms']:.0f} mN con l'ammettenza, "
                  f"{1000 * con['e_rms']:.0f} mN con {nome_att} ({-d:+.0f} %)")
    else:
        titolo = f"{cosa[0].upper() + cosa[1:]}: errore RMS {1000 * con['e_rms']:.0f} mN con {nome_att}"
    grafico(senza, con, nome_att, titolo, sotto, path)
    print(f"grafico: {path}")

if __name__ == "__main__":
    main()
