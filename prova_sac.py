"""
Prova dell'actor allenato: lo STESSO episodio giocato due volte, senza SAC e con SAC, e il confronto.
    python prova_sac.py                      # solo grafico e numeri (veloce)
    python prova_sac.py --viewer             # in piu' la finestra MuJoCo: prima senza SAC, poi con SAC (27 s l'una)
    python prova_sac.py --delay 10 --events-seed 1 --k-ant 410 --k-lat 620     # un altro episodio
    python prova_sac.py --serpentina --viewer --delay 4    # la serpentina intera di run_admittance.py (~170 s l'una)
    python prova_sac.py --serpentina --viewer --durata 40  # solo i primi 40 s di scansione (prova veloce)

senza SAC  azione (0, 0) a ogni passo: B_d = B_nom, F_add = 0 -> e' l'ammettenza di prima, invariata
con SAC    l'actor allenato, azione al centro della nuvola (deterministic=True): B_d e F_add cambiano ogni 10 ms
Stesso seme e stesse options -> stesso paziente, stesso ritardo, stessi sussulti, stesso rumore del sensore:
l'unica differenza fra le due corse e' chi sceglie l'azione.
Metriche sulla forza VERA del tessuto durante la scansione (i 27 s dell'episodio).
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


def grafico(senza, con, titolo, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    ax[0].plot(senza["t"], senza["fn"], color="tab:gray", lw=0.8, label=f"senza SAC  (e_rms {senza['e_rms']:.4f} N)")
    ax[0].plot(con["t"], con["fn"], color="tab:blue", lw=0.8, label=f"con SAC  (e_rms {con['e_rms']:.4f} N)")
    ax[0].axhline(con["F_DES"], color="k", ls="--", lw=0.8, label="F_DES")
    ax[0].set_ylabel("forza vera [N]"); ax[0].legend(loc="upper right"); ax[0].set_title(titolo)
    ax[1].plot(senza["t"], senza["F_DES"] - senza["fn"], color="tab:gray", lw=0.8, label="senza SAC")
    ax[1].plot(con["t"], con["F_DES"] - con["fn"], color="tab:blue", lw=0.8, label="con SAC")
    ax[1].axhline(0.0, color="k", lw=0.6); ax[1].set_ylabel("errore F_DES - F [N]"); ax[1].legend(loc="upper right")
    ax[2].plot(senza["t"], senza["Bd"], color="tab:gray", lw=1.0, label="senza SAC (B_nom)")
    ax[2].plot(con["t"], con["Bd"], color="tab:blue", lw=0.8, label="con SAC")
    ax[2].set_ylabel("B_d [Ns/m]"); ax[2].legend(loc="upper right")
    ax[3].plot(con["tp"], con["F_add"], color="tab:blue", lw=0.8, label="con SAC")
    ax[3].axhline(0.0, color="tab:gray", lw=1.0, label="senza SAC")
    ax[3].set_ylabel("F_add [N]"); ax[3].set_xlabel("tempo dall'inizio della scansione [s]"); ax[3].legend(loc="upper right")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesi", default="out_sac/sac_ammettenza_v4.pt")
    ap.add_argument("--k-ant", type=float, default=485.0, help="rigidezza anteriore [N/m] (paziente medio a riposo)")
    ap.add_argument("--k-lat", type=float, default=810.0, help="rigidezza laterale [N/m]")
    ap.add_argument("--delay", type=int, default=8, help="ritardo totale in passi da 1 ms (training: 1-7)")
    ap.add_argument("--events-seed", type=int, default=7, help="seme dei sussulti (0: nessuno nella finestra; 1, 7, 9: si')")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--serpentina", action="store_true", help="tutta la serpentina (7 righe) al posto della diagonale")
    ap.add_argument("--durata", type=float, default=None, help="secondi di scansione per corsa (default: tutto il percorso)")
    ap.add_argument("--out", default="out_sac")
    a = ap.parse_args()
    torch.set_num_threads(1)

    if a.durata is not None:   # prova ridotta: l'episodio finisce dopo --durata secondi di scansione
        env = AdmittanceEnv(episode_s=a.durata)
    elif a.serpentina:         # durata del percorso a serpentina + 3 s di margine (il clock si ferma se cala la forza)
        env = AdmittanceEnv(episode_s=LineTrajectory(AdmittanceParams()).T + 3.0)
    else:
        env = AdmittanceEnv()
    agent = SAC(env.observation_space.shape[0], env.action_space.shape[0], env.action_space.low, env.action_space.high)
    agent.load(a.pesi)
    opzioni = dict(k_ant=a.k_ant, k_lat=a.k_lat, delay_steps=a.delay, events_seed=a.events_seed, serpentina=a.serpentina)

    print("senza SAC ...", flush=True)
    senza = gioca(env, opzioni, None, a.viewer)
    print("con SAC ...", flush=True)
    con = gioca(env, opzioni, agent, a.viewer)

    print(f"\npaziente K {a.k_ant:.0f}/{a.k_lat:.0f} N/m, ritardo {a.delay} ms, sussulti seme {a.events_seed}, "
          f"V_CONTACT {env.v_contact * 100:.0f} cm/s, pesi {a.pesi}")
    print(f"{'':12s}{'ritorno':>10s}{'e_rms [N]':>11s}{'sopra [N]':>11s}{'sotto [N]':>11s}{'|e|<0.1 N':>11s}")
    for nome, r in (("senza SAC", senza), ("con SAC", con)):
        print(f"{nome:12s}{r['ret']:10.1f}{r['e_rms']:11.4f}{r['over']:11.3f}{r['under']:11.3f}{r['entro_01']:10.1f}%")
    print(f"e_rms: {100 * (1 - con['e_rms'] / senza['e_rms']):+.1f} % con il SAC (positivo = errore ridotto)")
    print(f"azioni del SAC: a_B media {con['aB'].mean():+.2f} (B_d medio {con['Bd'].mean():.2f} contro {senza['Bd'].mean():.2f} Ns/m), "
          f"F_add fra {con['F_add'].min():+.2f} e {con['F_add'].max():+.2f} N")

    out = Path(a.out); out.mkdir(exist_ok=True)
    serp = ("_serpentina" if a.serpentina else "") + (f"_{a.durata:.0f}s" if a.durata is not None else "")
    path = out / f"prova_sac_k{a.k_ant:.0f}-{a.k_lat:.0f}_d{a.delay}_ev{a.events_seed}{serp}.png"
    grafico(senza, con, f"K {a.k_ant:.0f}/{a.k_lat:.0f} N/m, ritardo {a.delay} ms, sussulti seme {a.events_seed}"
            + (", serpentina" if a.serpentina else ""), path)
    print(f"grafico: {path}")


if __name__ == "__main__":
    main()
