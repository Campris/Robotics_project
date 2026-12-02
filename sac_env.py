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
V_CONTACT = 0.02  # m/s, velocita' di contatto proviamo con 4 cm/s
EPISODE_S = 27.0  # s, durata di un episodio tempo calcolato per diagonale del paziente da (-0.16,-0.11) a (0.16,0.11) m con V_CONTACT  
N_SIM = 10  # quanti millisecondi di simulazioine per ogni decisione dell'actor -> 100Hz
N_WIN = 50  # quanti errori di forza passati nella finestra di osservazione (10 ms ciascuno) -> 0.5 s

# TODO: B_RANGE, F_ADD_MAX                                                   (l'azione)
# TODO: E_SCALE, DFDT_SCALE, V_SCALE                                         (scale dell'osservazione)
# TODO: R_E_SCALE, R_DFDT_SCALE, W_ERR, W_OVER, W_OSC, W_DA, W_LOSS, F_LOSS   (reward)


class AdmittanceEnv(gym.Env):
    metadata = {"render_modes": []}

    # ================================================================= LIVELLO 3: i due spazi
    def __init__(self, v_contact=V_CONTACT, episode_s=EPISODE_S):
        super().__init__() #chiamo il costruttore della superclasse gym.Env
        self.v_contact = v_contact #salvo su l'oggetto l'attributo v_contact
        self.episode_s = episode_s #salvo su l'oggetto l'attributo episode_s
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32) #spazio azione due numeri tra -1 e 1
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(N_WIN + 4,), dtype=np.float32) #spazio osservazione 54 numeri 50 errori di forza + 4 numeri aggiuntivi dF/dt, v_in, azione precedente
        self.sim = None #simulatore AdmittanceSim, inizializzato a None perche nasce in reset, qui si dichiara solo che esiste 
    # ================================================================= LIVELLO 4: l'inizio di un episodio
    def reset(self, seed=None, options=None):
        """Nuovo paziente (rigidezza, ritardo, sussulti), discesa e attesa finche' parte la scansione.
        Restituisce (osservazione, info). options puo' fissare a mano k_ant e k_lat, delay_steps, events_seed."""
        # TODO: generatore, parametri, simulazione, estrazioni, opzioni, discesa, memoria fra i passi
        raise NotImplementedError("LIVELLO 4: AdmittanceEnv.reset")

    # ================================================================= LIVELLO 4: cosa vede l'actor
    def _obs(self, dfdt):
        """Vettore di N_WIN + 4 = 54 numeri float32: finestra di e_F, dF/dt, v_in, azione precedente (tutti scalati)."""
        # TODO: finestra / E_SCALE, poi dF/dt, v_in, azione precedente (scalati)
        raise NotImplementedError("LIVELLO 4: AdmittanceEnv._obs")

    # ================================================================= LIVELLO 5: un passo di policy
    def step(self, action):
        """Applica l'azione per N_SIM ms. Restituisce (obs, reward, terminated, truncated, info)."""
        # TODO: azione -> manopole, 10 ms con la rampa, forze, finestra, reward, osservazione, fine
        raise NotImplementedError("LIVELLO 5: AdmittanceEnv.step")

    # ================================================================= LIVELLO 6: il voto del passo
    def _reward(self, fn, a):
        """fn: forza VERA dei 10 ms appena simulati; a: azione appena usata. Restituisce (reward, termini)."""
        # TODO: errore, sovrappressione, derivata; cinque costi; meno la somma pesata
        raise NotImplementedError("LIVELLO 6: AdmittanceEnv._reward")
