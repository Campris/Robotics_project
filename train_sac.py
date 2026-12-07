"""
Training del SAC.
    python train_sac.py --env pendulum --steps 15000          # collaudo dell'algoritmo su Pendulum-v1
    python train_sac.py --env ammettenza --steps 300000       # il nostro problema, con la V_CONTACT di sac_env.py
Salva in out_sac/ i pesi (sac_<nome>.pt) e il registro degli episodi (log_<nome>.csv). Il nome contiene V_CONTACT:
ammettenza_v2 = 2 cm/s, ammettenza_v5 = 5 cm/s, cosi' il secondo training non sovrascrive il primo.
Lo scrivi tu al livello 15, seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 15 e 16.
"""
import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from sac import SAC, ReplayBuffer


def make_env(name):
    """(ambiente, nome dei file): Pendulum-v1 e "pendulum", oppure AdmittanceEnv e "ammettenza_v2" (o _v5)."""
    if name == "pendulum":
        return gym.make("Pendulum-v1"), "pendulum"
    from sac_env import AdmittanceEnv
    env = AdmittanceEnv()
    return env, f"ammettenza_v{env.v_contact * 100:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=("pendulum", "ammettenza"), default="ammettenza")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--learning-starts", type=int, default=None, help="default: 5000 pendulum, 10000 ammettenza")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--target-entropy", type=float, default=None, help="entropia target di alpha; default -act_dim (-2). t5: -3")
    ap.add_argument("--critic-loss", choices=("mse", "huber"), default="mse", help="loss della critica; t5: huber")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=20_000)
    ap.add_argument("--keep-every", type=int, default=100_000, help="copia dei pesi che resta (sac_<nome>_<k>k.pt), 0: nessuna")
    ap.add_argument("--out", default="out_sac")
    a = ap.parse_args()
    starts = a.learning_starts or (5_000 if a.env == "pendulum" else 10_000)
    
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(exist_ok=True)
    
    env, nome = make_env(a.env)
    print(f"training {nome}: pesi in {out / f'sac_{nome}.pt'}, registro in {out / f'log_{nome}.csv'}", flush=True)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    agent = SAC(obs_dim, act_dim, env.action_space.low, env.action_space.high, gamma=a.gamma, target_entropy=a.target_entropy, critic_loss=a.critic_loss)
    buf = ReplayBuffer(obs_dim, act_dim, size=min(1_000_000, a.steps))
    env.action_space.seed(a.seed)
    
    log = open(out / f"log_{nome}.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["passo", "episodio", "ritorno", "e_rms", "alpha", "loss_q", "loss_pi", "k_ant", "k_lat", "contratto", "profilo", "delay_steps", "v_contact", "eventi", "secondi"])

    o, info = env.reset(seed=a.seed)
    ep, ret, e2, t0 = 0, 0.0, [], time.time()
    loss_q = loss_pi = float("nan")
    for t in range(a.steps):
        if t < starts:
            act = env.action_space.sample()
        else:
            act = agent.act(o)
    
        o2, r, term, trunc, info2 = env.step(act)
        buf.add(o, act, r, o2, float(term))
        o = o2
        ret += r
        if "e_rms" in info2:
            e2.append(info2["e_rms"] ** 2)
        if t >= starts:
            loss_q, loss_pi, _ = agent.update(buf, a.batch)
        if term or trunc:
            e_rms = float(np.sqrt(np.mean(e2))) if e2 else float("nan")
            w.writerow([t + 1, ep, f"{ret:.2f}", f"{e_rms:.4f}", f"{agent.alpha:.4f}", f"{loss_q:.4f}",
                        f"{loss_pi:.4f}", info.get("k_ant", ""), info.get("k_lat", ""), info.get("contratto", ""), info.get("profilo", ""),
                        info.get("delay_steps", ""), info.get("v_contact", ""), info.get("eventi", ""),
                        f"{time.time() - t0:.0f}"])
            log.flush()
            print(f"passo {t + 1:7d}  ep {ep:4d}  ritorno {ret:10.1f}  e_rms {e_rms:.3f}  alpha {agent.alpha:.3f}  "
                  f"K {info.get('k_ant', 0):.0f}/{info.get('k_lat', 0):.0f}  ritardo {info.get('delay_steps', '-')}  "
                  f"{time.time() - t0:.0f} s", flush=True)
            o, info = env.reset()
            ep, ret, e2 = ep + 1, 0.0, []
        if (t + 1) % a.save_every == 0:
            agent.save(out / f"sac_{nome}.pt")
        if a.keep_every and (t + 1) % a.keep_every == 0:     # i pesi intermedi restano: si vede dove smette di migliorare
            agent.save(out / f"sac_{nome}_{(t + 1) // 1000}k.pt")
    agent.save(out / f"sac_{nome}.pt")
    log.close()


if __name__ == "__main__":
    main()
