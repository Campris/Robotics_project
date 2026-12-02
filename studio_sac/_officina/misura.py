# Misure per le tabelle della guida (livelli 0, 6, 7, 17). Uso: cd _cantiere && $PY ../misura.py ../misure.json
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "_cantiere"))
from sac_env import AdmittanceEnv
import eval_sac

def ep(args):
    nome, k, d, aB, vc, ev, rand = args
    env = AdmittanceEnv(v_contact=vc)
    env.reset(seed=0, options=dict(k_ant=k[0], k_lat=k[1], delay_steps=d, events_seed=ev))
    rng = np.random.default_rng(1)
    R, T, e2, tr, fmin = 0.0, [], [], False, 1e9
    while not tr:
        a = rng.uniform(-1, 1, 2) if rand else np.array([aB, 0.0])
        _, r, _, tr, info = env.step(a)
        R += r; T.append([info[c] for c in ("c_err", "c_over", "c_osc", "c_da", "c_loss")]); e2.append(info["e_rms"] ** 2)
    fn = np.asarray(env.sim.log["fn"])[np.asarray(env.sim.log["t"]) >= env.t_start]
    return dict(nome=nome, k=k, d=d, aB=aB, vc=vc, ev=ev, rand=rand, R=R, terms=np.mean(T, 0).tolist(),
                erms=float(np.sqrt(np.mean(e2))), osc=float(np.sum(np.array(T)[:, 2])), fmin=float(fn.min()))

if __name__ == "__main__":
    jobs = []
    # tabella dei costi (livello 6)
    for nome, k, d, aB, rand in (("B x0.8 riposo medio 1 ms", (485., 810.), 1, -1., 0), ("B x1 riposo medio 1 ms", (485., 810.), 1, 0., 0),
                                 ("B x0.8 contratto 1900 11 ms", (1900., 1900.), 11, -1., 0), ("casuali riposo medio 11 ms", (485., 810.), 11, 0., 1)):
        jobs.append(("costi:" + nome, k, d, aB, 0.02, 0, rand))
    # griglia del muro (livello 7), rigidezza uniforme
    for k, ds in ((485., (11, 21)), (1600., (11, 16, 21)), (1900., (11, 21)), (2200., (11, 21))):
        for d in ds:
            for aB in (-1., 0., 1.):
                jobs.append((f"muro:{k:.0f}:{d}", (k, k), d, aB, 0.02, 0, 0))
    # collo di bottiglia V_CONTACT (livello 0/3): sussulti 1, 7, 9, paziente medio, 11 ms, B x0.8
    for ev in (1, 7, 9):
        for vc in (0.02, 0.05):
            jobs.append((f"vc:{ev}", (485., 810.), 11, -1., vc, ev, 0))
    with Pool(8) as p:
        res = p.map(ep, jobs)
    # oracolo vs B x0.8 (livello 0/17)
    orc = [eval_sac.episodio((None, pol, "riposo medio", 11, 0, 0.02)) for pol in ("nominale", "B x0.8", "oracolo")]
    json.dump(dict(res=res, orc=orc), open(sys.argv[1], "w"), indent=0)
    for r in res:
        print(r["nome"], r["aB"], r["vc"], "R %.1f erms %.4f osc %.1f fmin %.2f" % (r["R"], r["erms"], r["osc"], r["fmin"]), np.round(r["terms"], 3))
    for o in orc:
        print("orc", o["policy"], round(o["ret"], 1), round(o["e_rms"], 4))
