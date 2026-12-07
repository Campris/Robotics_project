"""
Ambiente Gymnasium attorno ad AdmittanceSim: il SAC modula lo smorzamento (+-20 %) e aggiunge una forza
all'ingresso dell'ammettenza. Un passo di policy = N_SIM passi di simulazione da 1 ms (100 Hz).

Osservazione (cosa vede l'actor, e anche i critic): la forza e' quella MISURATA, cioe' ritardata e rumorosa
    [ finestra di e_F (N_WIN medie da 10 ms) / E_SCALE,  dF/dt / DFDT_SCALE,  v_in / V_SCALE,  a_B prec.,  a_F prec. ]
Azione a in [-1, 1]^2:   B_d = B_nom * (1 + B_RANGE * a_B)      F_add = F_ADD_MAX * a_F
Reward (sulla forza VERA): meno la somma pesata di errore, sovrappressione, oscillazione, scatti delle azioni,
perdita di contatto.
V_CONTACT e' la stessa per tutto un training: 0.04 m/s (si cambia qui sotto; a 0.02 m/s il clamp fa da collo di bottiglia).
Non e' la velocita' lungo la diagonale: e' il limite della velocita' lungo la normale (verso la pelle) quando c'e' contatto.
Lo scrivi tu, un livello alla volta (dal 3 al 6), seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 3 ... 6.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from admittance_control import AdmittanceParams, AdmittanceSim
from ft_sensor import randomize_delay
from tissue import StiffnessMap, randomize_esame, randomize_gaussian_events, randomize_profile

# ===================================================================== LIVELLO 3: le costanti
V_CONTACT = 0.04  # m/s, velocita' di contatto proviamo con 4 cm/s
SCAN_LINE = ((-0.16, -0.11), (0.16, 0.11))  # m, diagonale del paziente
EPISODE_S = 27.0  # s, durata di un episodio: diagonale di 0.388 m a SCAN_SPEED = 0.015 m/s = 25.9 s, piu' margine (non dipende da V_CONTACT)
N_SIM = 10  # quanti millisecondi di simulazioine per ogni decisione dell'actor -> 100Hz
N_WIN = 50  # quanti errori di forza passati nella finestra di osservazione (10 ms ciascuno) -> 0.5 s
# ---- scale dell'osservazione (portano i numeri intorno a +-1) cerco di portare tutti i numeri intorno a +-1, perche' il SAC funziona meglio cosi
E_SCALE = 0.2                         # [N]
DFDT_SCALE = 5.0                      # [N/s]
V_SCALE = 0.02                        # [m/s]
# ---- l'azione
B_RANGE = 0.2                         # B_d = B_nom * (1 + 0.2 a_B): da x0.8 a x1.2
F_ADD_MAX = 1.0                       # [N] F_add = 1 N * a_F, raccordata linearmente dentro i 10 ms                                                   (l'azione)
                                  
# ---- reward: scale e pesi
R_E_SCALE = 0.1                       # [N]
R_DFDT_SCALE = 5.0                    # [N/s]
W_ERR, W_OVER, W_OSC, W_DA, W_LOSS = 1.0, 1.0, 0.1, 1.0, 10.0   # W_DA da 0.1 a 1 (4/12/2026): a 0.1 gli scatti costavano ~1 % e a 10 ms l'actor vibrava a 7-13 Hz
F_LOSS = 1.0                          # [N] sotto questa forza vera il contatto e' perso
C_COST = 20.0                         # t5 (6/12/2026): costo del passo compresso, C*log(1+costo/C). Sotto ~5 quasi uguale,
                                      # un picco da 33000 (tosse+singhiozzo+irrigidimento) vale ~150: la critica non diverge piu'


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
        Restituisce (osservazione, info). options puo' fissare a mano k_ant e k_lat, delay_steps, events_seed (sussulti di t1-t4), esame_seed (eventi di t5), scenario;
        serpentina=True gioca la serpentina intera di AdmittanceParams al posto della diagonale (solo prova_sac.py)."""
        super().reset(seed=seed) #prendo il reset da la superclasse gym.Env, che gestisce il seed
        opt = options or {} #se options e' None, opt e' un dizionario vuoto
        rng = self.np_random #rng e' il generatore di numeri casuali dell'ambiente gym
        p = AdmittanceParams() #creo un oggetto AdmittanceParams
        serp = bool(opt.get("serpentina", False)) #True: serpentina intera (prova del robot), False: diagonale (training)
        if not serp:
            p.SCAN_PATTERN = "line" #pattern di scansione e' lineare
            p.SCAN_START, p.SCAN_END = SCAN_LINE #inizio e fine della scansione sono definiti da SCAN_LINE
        p.V_CONTACT = self.v_contact #velocita' di contatto e' quella
        info = dict(v_contact=p.V_CONTACT) #info e' un dizionario con la velocita di contatto
        
        sim = AdmittanceSim(p, seed=int(rng.integers(2**31)))
        info.update(randomize_profile(sim.tissue, rng))   # t4: uno dei 4 profili misurati (fino a t3: randomize_patient)
        info.update(randomize_delay(sim.ft, rng))
        if "k_ant" in opt:                          # paziente fissato a mano (valutazione e verifiche)
            sim.tissue.stiff = StiffnessMap(float(opt["k_ant"]), float(opt["k_lat"]))
            info.update(contratto=int(opt["k_ant"] == opt["k_lat"]), profilo=-1, k_ant=float(opt["k_ant"]), k_lat=float(opt["k_lat"]))
        if "delay_steps" in opt:     #delay fissato a mano (valutazione e verifiche)
            sim.ft.set_delay(opt["delay_steps"])
            info["delay_steps"] = int(opt["delay_steps"])
        if "events_seed" in opt or serp:   # confronti di t1-t4 e serpentina: i sussulti del training di t1-t4, riproducibili
            ev_rng = np.random.default_rng(opt["events_seed"]) if "events_seed" in opt else rng
            sim.tissue.events, ev = randomize_gaussian_events(ev_rng, t_end=250.0 if serp else 60.0) #la serpentina dura ~170 s
        else:                              # training (t5) o esame_seed: eventi di un'ecografia addominale, rigidezza che cambia
            ev = randomize_esame(sim.tissue, np.random.default_rng(opt["esame_seed"]) if "esame_seed" in opt else rng,
                                 famiglie=opt.get("esame_famiglie"))   # esame_famiglie: un evento alla volta (confronto_finale.py)
        info.update(ev)
        if "scenario" in opt:        # prove fuori dal training (confronto_scansione.py, confronto_finale.py): una funzione sim -> None che cambia
            opt["scenario"](sim)     # rigidezza, respiro ed eventi; il training non la passa mai

        while sim.traj.clock == 0.0 and sim.data.time < 15.0:   #controllo che la scansione parta entro 15 secondi, altrimenti errore
            sim.step()
        if sim.traj.clock == 0.0:
            raise RuntimeError("la scansione non e' partita entro 15 s: contatto mai stabilito")
        self.sim = sim  #salvo il simulatore nell'oggetto AdmittanceEnv
        self.t_start = sim.data.time #salvo il tempo di inizio della simulazione nell'oggetto AdmittanceEnv
        self.F_DES = p.F_DES #le cose con self. le salvo nell'oggetto AdmittanceEnv, le cose senza self. le uso solo in reset
        
        fm = float(np.mean(sim.log["fmeas"][-N_SIM:]))   #calcolo la media della forza misurata negli ultimi N_SIM passi di simulazione
        self.fm_prev = fm
        self.win = deque([self.F_DES - fm] * N_WIN, maxlen=N_WIN)   #faccio una finestra di N_WIN errori di forza, inizializzata con l'errore iniziale
        self.a_prev = np.zeros(2, dtype=np.float32)  #salvo l'azione precedente, inizializzata a zero
        self.fn_last = sim.log["fn"][-1]  #salvo l'ultima forza vera, inizializzata con l'ultima forza vera della simulazione
        self.info0 = info #salvo le informazioni iniziali dell'ambiente nell'oggetto AdmittanceEnv
        return self._obs(0.0), dict(self.info0)  #ristituisco l'osservazione iniziale e le informazioni iniziali dell'ambiente
        

    # ================================================================= LIVELLO 4: cosa vede l'actor
    def _obs(self, dfdt):
        """Vettore di N_WIN + 4 = 54 numeri float32: finestra di e_F, dF/dt, v_in, azione precedente (tutti scalati)."""
        e = np.asarray(self.win, dtype=np.float32) / E_SCALE #finestra di errori di forza scalata
        extra = np.array([dfdt / DFDT_SCALE, self.sim.adm.v / V_SCALE, self.a_prev[0], self.a_prev[1]], dtype=np.float32) #derivata scalata, velocita' di ingresso scalata, azione precedente
        return np.concatenate([e,extra]).astype(np.float32)  #ritorno l'osservazione come un array di float32

    # ================================================================= LIVELLO 5: un passo di policy
    def step(self, action):
        """Applica l'azione per N_SIM ms. Restituisce (obs, reward, terminated, truncated, info)."""
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) #clippo l'azione tra -1 e 1
        sim = self.sim #prendo il simulatore dall'oggetto AdmittanceEnv
        sim.b_factor = 1.0 + B_RANGE * float(a[0]) #modifico il fattore di smorzamento del simulatore
        F_prev, F_new = sim.F_add, F_ADD_MAX * float(a[1]) #modifico la forza aggiuntiva del simulatore
        for k in range(N_SIM): #faccio N_SIM passi di simulazione
            sim.F_add = F_prev + (F_new - F_prev) * (k + 1) / N_SIM #raccordo linearmente la forza aggiuntiva
            sim.step() #faccio un passo di simulazione
        fn = np.asarray(sim.log["fn"][-N_SIM:]) #prendo le ultime N_SIM forze vere (float64: e' fisica, non va alla rete)
        fm = float(np.mean(sim.log["fmeas"][-N_SIM:])) #prendo la media delle ultime N_SIM forze misurate
        dfdt_obs = (fm - self.fm_prev) / (N_SIM * 0.001) #calcolo la derivata della forza misurata
        self.fm_prev = fm #aggiorno la forza misurata precedente
        self.win.append(self.F_DES - fm) #aggiorno la finestra di error

        reward, terms = self._reward(fn, a) #voto del passo, restituisce reward e termini per info
 
        self.a_prev = a  #salvo l'azione precedente
        obs = self._obs(dfdt_obs) #calcolo l'osservazione corrente
        terminated = False #l'episodio non termina mai per il SAC, ma solo per timeout
        truncated = sim.data.time - self.t_start >= self.episode_s - 1e-9 #l'episodio termina se il tempo di simulazione supera la durata dell'episodio
        info = dict(self.info0, **terms, B_d=sim.log["Bd"][-1], F_add=sim.F_add) #info contiene le informazioni iniziali dell'ambiente, i termini del voto, il fattore di smorzamento e la forza aggiuntiva
        return obs, reward, terminated, truncated, info #ritorn l'osservazione, il reward, se l'episodio e' terminato, se e' stato troncato e le informazioni

    # ================================================================= LIVELLO 6: il voto del passo
    def _reward(self, fn, a):
        """fn: forza VERA dei 10 ms appena simulati; a: azione appena usata. Restituisce (reward, termini)."""
        e = self.F_DES - fn  #errore di forza vera
        over = np.maximum(0.0, fn - self.F_DES) #sovrappressione di forza vera
        dfdt = np.diff(np.concatenate([[self.fn_last], fn])) / self.sim.dt #derivata della forza vera
        self.fn_last = fn[-1] 
        
        c_err = float(np.mean((e / R_E_SCALE) ** 2))  #costo per errore di forza
        c_over = float(np.mean((over / R_E_SCALE) ** 2))  #costo per sovrappressione di forza
        c_osc = float(np.mean((dfdt / R_DFDT_SCALE) ** 2)) #costo per oscillazione della forza
        c_da = float(np.sum((a - self.a_prev) ** 2)) #costo per scatti delle azioni
        c_loss = float(np.mean(fn < F_LOSS)) #costo per perdita di contatto (forza vera sotto F_LOSS)
        
        cost = W_ERR * c_err + W_OVER * c_over + W_OSC * c_osc + W_DA * c_da + W_LOSS * c_loss #costo totale pesato
        terms = dict(c_err=c_err, c_over=c_over, c_osc=c_osc, c_da=c_da, c_loss=c_loss, cost=cost,
                     e_rms=float(np.sqrt(np.mean(e ** 2))))
        return -C_COST * np.log1p(cost / C_COST), terms   #compresso: i picchi degli eventi non schiacciano il resto
