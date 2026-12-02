"""
Ambiente Gymnasium attorno ad AdmittanceSim: il SAC modula lo smorzamento (+-20 %) e aggiunge una forza
all'ingresso dell'ammettenza. Un passo di policy = N_SIM passi di simulazione da 1 ms (100 Hz).

Osservazione (cosa vede l'actor, e anche i critic): la forza e' quella MISURATA, cioe' ritardata e rumorosa
    [ finestra di e_F (N_WIN medie da 10 ms) / E_SCALE,  dF/dt / DFDT_SCALE,  v_in / V_SCALE,  a_B prec.,  a_F prec. ]
Azione a in [-1, 1]^2:   B_d = B_nom * (1 + B_RANGE * a_B)      F_add = F_ADD_MAX * a_F
Reward (sulla forza VERA): meno la somma pesata di errore, sovrappressione, oscillazione, scatti delle azioni,
perdita di contatto.
V_CONTACT e' la stessa per tutto un training: 0.02 m/s nel primo, 0.05 m/s nel secondo (si cambia qui sotto).
Lo scrivi tu, un livello alla volta (dal 3 al 6), seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 3 ... 6.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from admittance_control import AdmittanceParams, AdmittanceSim
from ft_sensor import randomize_delay
from tissue import P_CONTRACTED, StiffnessMap, randomize_gaussian_events, randomize_patient

# ===================================================================== LIVELLO 3: le costanti
# ---- il problema (paziente, ritardo e sussulti si estraggono a ogni episodio con le funzioni randomize_*)
V_CONTACT = 0.02                      # [m/s] velocita' max verso la pelle, fissa per tutto il training: 0.02 poi 0.05
SCAN_LINE = ((-0.16, -0.11), (0.16, 0.11))    # [m] diagonale: fianco -> linea mediana -> fianco, torace -> addome
EPISODE_S = 27.0                      # [s] durata della parte con il SAC: la diagonale (39 cm) dura 25.9 s
N_SIM = 10                            # passi da 1 ms per passo di policy -> 100 Hz
N_WIN = 50                            # finestra di e_F: 50 medie da 10 ms = 0.5 s

# ---- l'azione
B_RANGE = 0.2                         # B_d = B_nom * (1 + 0.2 a_B): da x0.8 a x1.2
F_ADD_MAX = 1.0                       # [N] F_add = 1 N * a_F, raccordata linearmente dentro i 10 ms

# ---- scale dell'osservazione (portano i numeri intorno a +-1)
E_SCALE = 0.2                         # [N]
DFDT_SCALE = 5.0                      # [N/s]
V_SCALE = 0.02                        # [m/s]

# ---- reward: scale e pesi
R_E_SCALE = 0.1                       # [N]
R_DFDT_SCALE = 5.0                    # [N/s]
W_ERR, W_OVER, W_OSC, W_DA, W_LOSS = 1.0, 1.0, 0.1, 0.1, 10.0
F_LOSS = 1.0                          # [N] sotto questa forza vera il contatto e' perso


class AdmittanceEnv(gym.Env):
    metadata = {"render_modes": []}

    # ================================================================= LIVELLO 3: i due spazi
    def __init__(self, v_contact=V_CONTACT, episode_s=EPISODE_S):
        super().__init__()
        self.v_contact = float(v_contact)
        self.episode_s = float(episode_s)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(N_WIN + 4,), dtype=np.float32)
        self.sim = None

    # ================================================================= LIVELLO 4: l'inizio di un episodio
    def reset(self, seed=None, options=None):
        """Nuovo paziente (rigidezza, ritardo, sussulti), discesa e attesa finche' parte la scansione.
        Restituisce (osservazione, info). options puo' fissare a mano k_ant e k_lat, delay_steps, events_seed."""
        super().reset(seed=seed)
        opt = options or {}
        rng = self.np_random
        p = AdmittanceParams()
        p.SCAN_PATTERN = "line"
        p.SCAN_START, p.SCAN_END = SCAN_LINE
        p.V_CONTACT = self.v_contact
        info = dict(v_contact=p.V_CONTACT)

        sim = AdmittanceSim(p, seed=int(rng.integers(2**31)))
        info.update(randomize_patient(sim.tissue, rng, P_CONTRACTED))
        info.update(randomize_delay(sim.ft, rng))
        ev_rng = np.random.default_rng(opt["events_seed"]) if "events_seed" in opt else rng
        sim.tissue.events, ev = randomize_gaussian_events(ev_rng, t_end=60.0)
        info.update(ev)
        if "k_ant" in opt:                          # paziente fissato a mano (valutazione e verifiche)
            sim.tissue.stiff = StiffnessMap(float(opt["k_ant"]), float(opt["k_lat"]))
            info.update(contratto=int(opt["k_ant"] == opt["k_lat"]), k_ant=float(opt["k_ant"]), k_lat=float(opt["k_lat"]))
        if "delay_steps" in opt:
            sim.ft.set_delay(opt["delay_steps"])
            info["delay_steps"] = int(opt["delay_steps"])
        while sim.traj.clock == 0.0 and sim.data.time < 15.0:
            sim.step()
        if sim.traj.clock == 0.0:
            raise RuntimeError("la scansione non e' partita entro 15 s: contatto mai stabilito")
        self.sim = sim
        self.t_start = sim.data.time
        self.F_DES = p.F_DES

        fm = float(np.mean(sim.log["fmeas"][-N_SIM:]))
        self.fm_prev = fm
        self.win = deque([self.F_DES - fm] * N_WIN, maxlen=N_WIN)
        self.a_prev = np.zeros(2, dtype=np.float32)
        self.fn_last = sim.log["fn"][-1]
        self.info0 = info
        return self._obs(0.0), dict(self.info0)

    # ================================================================= LIVELLO 4: cosa vede l'actor
    def _obs(self, dfdt):
        """Vettore di N_WIN + 4 = 54 numeri float32: finestra di e_F, dF/dt, v_in, azione precedente (tutti scalati)."""
        e = np.asarray(self.win, dtype=np.float32) / E_SCALE
        extra = np.array([dfdt / DFDT_SCALE, self.sim.adm.v / V_SCALE, self.a_prev[0], self.a_prev[1]], dtype=np.float32)
        return np.concatenate([e, extra]).astype(np.float32)

    # ================================================================= LIVELLO 5: un passo di policy
    def step(self, action):
        """Applica l'azione per N_SIM ms. Restituisce (obs, reward, terminated, truncated, info)."""
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        sim = self.sim
        sim.b_factor = 1.0 + B_RANGE * float(a[0])
        F_prev, F_new = sim.F_add, F_ADD_MAX * float(a[1])
        for k in range(N_SIM):
            sim.F_add = F_prev + (F_new - F_prev) * (k + 1) / N_SIM   # rampa: niente gradini ogni 10 ms
            sim.step()

        fn = np.asarray(sim.log["fn"][-N_SIM:])            # forza VERA, un valore per ms
        fm = float(np.mean(sim.log["fmeas"][-N_SIM:]))     # forza MISURATA, media sui 10 ms
        dfdt_obs = (fm - self.fm_prev) / (N_SIM * sim.dt)
        self.fm_prev = fm
        self.win.append(self.F_DES - fm)

        reward, terms = self._reward(fn, a)

        self.a_prev = a
        obs = self._obs(dfdt_obs)
        terminated = False
        truncated = sim.data.time - self.t_start >= self.episode_s - 1e-9
        info = dict(self.info0, **terms, B_d=sim.log["Bd"][-1], F_add=sim.F_add)
        return obs, reward, terminated, truncated, info

    # ================================================================= LIVELLO 6: il voto del passo
    def _reward(self, fn, a):
        """fn: forza VERA dei 10 ms appena simulati; a: azione appena usata. Restituisce (reward, termini)."""
        e = self.F_DES - fn
        over = np.maximum(0.0, fn - self.F_DES)
        dfdt = np.diff(np.concatenate([[self.fn_last], fn])) / self.sim.dt
        self.fn_last = fn[-1]
        c_err = float(np.mean((e / R_E_SCALE) ** 2))
        c_over = float(np.mean((over / R_E_SCALE) ** 2))
        c_osc = float(np.mean((dfdt / R_DFDT_SCALE) ** 2))
        c_da = float(np.sum((a - self.a_prev) ** 2))
        c_loss = float(np.mean(fn < F_LOSS))
        cost = W_ERR * c_err + W_OVER * c_over + W_OSC * c_osc + W_DA * c_da + W_LOSS * c_loss
        terms = dict(c_err=c_err, c_over=c_over, c_osc=c_osc, c_da=c_da, c_loss=c_loss,
                     e_rms=float(np.sqrt(np.mean(e ** 2))))
        return -cost, terms
