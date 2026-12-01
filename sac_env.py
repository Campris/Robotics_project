"""
Ambiente Gymnasium attorno ad AdmittanceSim: il SAC modula lo smorzamento (+-20 %) e aggiunge una forza
all'ingresso dell'ammettenza. Un passo di policy = N_SIM passi di simulazione da 1 ms (100 Hz).
Lo scrivi tu, un livello alla volta (dal 3 al 6). Verifica: ./verifica_progetto 3, 4, 5, 6.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from admittance_control import AdmittanceParams, AdmittanceSim
from ft_sensor import randomize_delay
from tissue import P_CONTRACTED, StiffnessMap, randomize_gaussian_events, randomize_patient

# ===================================================================== LIVELLO 3: le costanti
# TODO: RAND_V_CONTACT, V_CONTACT_RANGE, SCAN_LINE, EPISODE_S, N_SIM, N_WIN   (il problema)
# TODO: B_RANGE, F_ADD_MAX                                                 (l'azione)
# TODO: E_SCALE, DFDT_SCALE, V_SCALE                                       (scale dell'osservazione)
# TODO: R_E_SCALE, R_DFDT_SCALE, W_ERR, W_OVER, W_OSC, W_DA, W_LOSS, F_LOSS (reward)


class AdmittanceEnv(gym.Env):
    metadata = {"render_modes": []}

    # ================================================================= LIVELLO 3: i due spazi
    def __init__(self, rand_v_contact=RAND_V_CONTACT, episode_s=EPISODE_S):
        super().__init__()
        # TODO: self.rand_v_contact, self.episode_s, self.action_space, self.observation_space, self.sim = None
        raise NotImplementedError("LIVELLO 3: AdmittanceEnv.__init__")

    # ================================================================= LIVELLO 4: l'inizio di un episodio
    def reset(self, seed=None, options=None):
        """Nuovo paziente (rigidezza, ritardo, sussulti), discesa e attesa finche' parte la scansione.
        Restituisce (osservazione, info). options puo' fissare a mano k_tissue, delay_steps, events_seed, v_contact."""
        super().reset(seed=seed)
        # TODO
        raise NotImplementedError("LIVELLO 4: AdmittanceEnv.reset")

    # ================================================================= LIVELLO 4: cosa vede l'actor
    def _obs(self, dfdt):
        """Vettore di N_WIN + 5 numeri float32: finestra di e_F, dF/dt, v_in, V_CONTACT, azione precedente (tutti scalati)."""
        # TODO
        raise NotImplementedError("LIVELLO 4: AdmittanceEnv._obs")

    # ================================================================= LIVELLO 5: un passo di policy
    def step(self, action):
        """Applica l'azione per N_SIM ms. Restituisce (obs, reward, terminated, truncated, info)."""
        # TODO
        raise NotImplementedError("LIVELLO 5: AdmittanceEnv.step")

    # ================================================================= LIVELLO 6: il voto del passo
    def _reward(self, fn, a):
        """fn: forza VERA dei 10 ms appena simulati; a: azione appena usata. Restituisce (reward, termini)."""
        # TODO
        raise NotImplementedError("LIVELLO 6: AdmittanceEnv._reward")
