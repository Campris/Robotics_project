"""
Valutazione dei due training (V_CONTACT 2 e 5 cm/s) contro le baseline, sugli stessi episodi.
    python eval_sac.py
Per ogni V_CONTACT di MODELLI di cui esistono i pesi, le quattro politiche giocano gli stessi 36 episodi
(stesso paziente, stesso ritardo, stessi sussulti) con quella V_CONTACT:
    nominale   azione (0, 0): B_d = B_nom, F_add = 0   (il controllore senza SAC)
    B x0.8     azione (-1, 0): il miglior B costante della griglia del livello 7
    oracolo    B x0.8 piu' la F_add che segue esattamente la pelle: la conosce solo la simulazione (riferimento ideale)
    SAC        l'actor allenato con quella V_CONTACT, con l'azione al centro della nuvola (deterministica)
Metriche sulla forza VERA durante i 27 s dell'episodio. Alla fine il confronto fra i due training.
Lo scrivi tu al livello 17, seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 17.
"""
import itertools
import os
from multiprocessing import Pool

import numpy as np
import torch

from sac import SAC
from sac_env import F_ADD_MAX, AdmittanceEnv

MODELLI = {0.02: "out_sac/sac_ammettenza_v2.pt", 0.05: "out_sac/sac_ammettenza_v5.pt"}   # V_CONTACT -> pesi
PAZIENTI_TEST = {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0)}  # (k_ant, k_lat)
DELAY_TEST = (1, 11, 21)
EVENTS_TEST = (0, 1, 7, 9)          # 0: nessun sussulto nella finestra; 1, 7, 9: sussulti fra 12 e 25 s
POLITICHE = ("nominale", "B x0.8", "oracolo", "SAC")


def f_add_oracolo(sim, b_factor):
    """F_add che fa seguire alla sonda la pelle sotto la punta, senza ritardo: -B_d * velocita' della pelle lungo n."""
    zs = sim.log["zs"]
    zdot = (zs[-1] - zs[-2]) / sim.dt                  # quota della pelle sotto la punta: respiro, sussulti e scansione
    nz = sim.tissue.normal(sim.log["x"][-1], sim.log["y"][-1], sim.data.time)[2]
    return -sim.B_nom * b_factor * zdot * nz


def episodio(args):
    """args = (path dei pesi, politica, nome del paziente, ritardo, seme dei sussulti, V_CONTACT). Gioca un episodio e restituisce un dict di metriche."""
    path, policy, paz, delay, ev, vc = args
    torch.set_num_threads(1)
    env = AdmittanceEnv(v_contact=vc)
    k_ant, k_lat = PAZIENTI_TEST[paz]
    o, _ = env.reset(seed=0, options=dict(k_ant=k_ant, k_lat=k_lat, delay_steps=delay, events_seed=ev))
    agent = None
    if policy == "SAC":
        agent = SAC(env.observation_space.shape[0], 2, env.action_space.low, env.action_space.high)
        agent.load(path)
    ret, done, a_hist = 0.0, False, []
    while not done:
        if policy == "nominale":
            a = np.zeros(2)
        elif policy == "B x0.8":
            a = np.array([-1.0, 0.0])
        elif policy == "oracolo":
            a = np.array([-1.0, np.clip(f_add_oracolo(env.sim, 0.8) / F_ADD_MAX, -1.0, 1.0)])
        else:
            a = agent.act(o, deterministic=True)
        a_hist.append(a)
        o, r, term, trunc, info = env.step(a)
        ret += r
        done = term or trunc
    t = np.asarray(env.sim.log["t"])
    fn = np.asarray(env.sim.log["fn"])[t >= env.t_start]
    e = env.F_DES - fn
    a_hist = np.asarray(a_hist)
    return dict(policy=policy, paz=paz, delay=delay, ev=ev, vc=vc, ret=ret, e_rms=float(np.sqrt(np.mean(e ** 2))),
                over=float(fn.max() - env.F_DES), under=float(env.F_DES - fn.min()),
                aB=float(a_hist[:, 0].mean()), aF_std=float(a_hist[:, 1].std()))


def medie(res, policy, vc):
    """Medie di ritorno ed errore RMS, e massimi di sopra e sotto, sugli episodi di una politica con una V_CONTACT."""
    rr = [r for r in res if r["policy"] == policy and r["vc"] == vc]
    return (np.mean([r["ret"] for r in rr]), np.mean([r["e_rms"] for r in rr]),
            max(r["over"] for r in rr), max(r["under"] for r in rr))


def main():
    modelli = {vc: p for vc, p in MODELLI.items() if os.path.exists(p)}
    if not modelli:
        raise SystemExit("nessun modello: allena prima con train_sac.py (i pesi vanno in " + ", ".join(MODELLI.values()) + ")")
    casi = list(itertools.product(modelli, PAZIENTI_TEST, DELAY_TEST, EVENTS_TEST))
    jobs = [(modelli[vc], pol, paz, d, ev, vc) for pol in POLITICHE for vc, paz, d, ev in casi]
    with Pool(min(11, len(jobs))) as pool:
        res = pool.map(episodio, jobs)
    print(f"{'v':>4} {'paziente':>12} {'ms':>3} {'ev':>3} | " + " | ".join(f"{p:^22}" for p in POLITICHE))
    print(f"{'':25}| " + " | ".join(f"{'ritorno':>8} {'eRMS':>6} {'sopra':>5}" for _ in POLITICHE))
    for vc, paz, d, ev in casi:
        row = [next(r for r in res if (r["policy"], r["paz"], r["delay"], r["ev"], r["vc"]) == (p, paz, d, ev, vc))
               for p in POLITICHE]
        print(f"{vc:4.2f} {paz:>12} {d:3d} {ev:3d} | " + " | ".join(f"{r['ret']:8.1f} {r['e_rms']:6.3f} {r['over']:5.2f}" for r in row)
              + f"   (SAC: a_B medio {row[3]['aB']:+.2f})")
    for vc in modelli:
        print(f"\nmedie sui 36 episodi con V_CONTACT = {vc} m/s  (SAC: {modelli[vc]})")
        for p in POLITICHE:
            ret, erms, sopra, sotto = medie(res, p, vc)
            print(f"  {p:9s} ritorno {ret:8.1f}   eRMS {erms:.4f} N   sopra max {sopra:.2f} N   sotto max {sotto:.2f} N")
    if len(modelli) == 2:
        print("\nil confronto fra i due training: errore del SAC e quanto migliora rispetto a B x0.8 con la stessa V_CONTACT")
        for vc in modelli:
            sac, b08 = medie(res, "SAC", vc)[1], medie(res, "B x0.8", vc)[1]
            print(f"  V_CONTACT {vc * 100:.0f} cm/s:  eRMS SAC {sac:.4f} N   B x0.8 {b08:.4f} N   miglioramento {100 * (1 - sac / b08):+.1f} %")


if __name__ == "__main__":
    main()
