"""
Geometria, respiro, eventi e modello di contatto Hunt-Crossley del torso.

La superficie e' analitica z = zs(x, y, t) (geometria + respiro + eventi).
Tissue.contact() calcola la forza del tessuto sulla sonda (Hunt-Crossley): e' QUESTA la forza
che il controllore di ammettenza applica al robot (panda_scene.apply_tip_force).

Convenzioni: unita' SI. z verso l'alto, la normale n punta fuori dal corpo.
delta > 0 = penetrazione della punta nel tessuto.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


def sigmoid(x):                                              #sigmoid((u-c/w)) dove c è il centro della transizione e w la larghezza della transizione
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def min_jerk(s):
    """0 -> 1 con derivata prima e seconda nulle agli estremi (C2)."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def min_jerk_dot(s):
    """Derivata di min_jerk rispetto a s."""
    s = np.clip(s, 0.0, 1.0)
    return 30 * s**2 - 60 * s**3 + 30 * s**4

#---------------------------------------------------------------------------
# Geometria
# --------------------------------------------------------------------------
@dataclass
class TorsoGeometry:
    """Sezione ellittica (curvatura trasversale) con asse x cranio-caudale."""
    H: float = 0.10        # altezza dell'apice [m]
    B: float = 0.20        # semiasse trasversale [m]
    taper: float = 0.0     # variazione di altezza lungo x
    z_base: float = 0.0

    def z0(self, x, y):
        r = np.clip(y / self.B, -0.9, 0.9)
        return self.z_base + self.H * np.sqrt(1.0 - r**2) * (1.0 + self.taper * x)


# --------------------------------------------------------------------------
# Rigidita' del tessuto (uniforme, dalla letteratura)
# --------------------------------------------------------------------------
# Rigidezza equivalente del tessuto sotto la sonda [N/m] (pendenza dF/d(delta)), in vivo a riposo, misurata con
# una sonda ecografica usata come indentatore (Tran et al. 2016, J Mech Behav Biomed Mater 60):
# ~0.5 N/mm sull'addome anteriore, ~1 N/mm sull'addome laterale. Coerente con Frontiers Bioeng 2024 (macro-indentatore):
# 0.41-0.56 N/mm anteriore, 0.62 N/mm laterale. K_TISSUE_MEAN = centro dell'intervallo, usato anche come stima K_hat
# del controllore; K_TISSUE_RANGE = intervallo da cui randomize_stiffness estrae la rigidezza VERA a ogni episodio.
# PERCHE' niente mappa: costole/sterno a 900-2200 N/m non avevano basi sperimentali per indentazioni di pochi mm.
K_TISSUE_MEAN = 750.0               # [N/m]
K_TISSUE_RANGE = (500.0, 1000.0)    # [N/m]


# --------------------------------------------------------------------------
# Respiro ed eventi
# --------------------------------------------------------------------------
@dataclass
class Breathing:
    """
    u(x, t) = gain(x) * s(t) [m]: gain = QUANTO sale quel punto, s = QUANDO (0 espirato, 1 inspirato, max 1.15).
    Con fn = la TUA funzione t -> s si sostituisce il modello di s() (period viene ignorato).
    """
    period: float = 4.0                            # [s] durata di un respiro (QUANDO)
    amp_chest: float = 0.0015                      # [m] salita del torace a s = 1 (QUANTO)
    amp_abdomen: float = 0.0055                    # [m] salita dell'addome a s = 1 (QUANTO)
    x_tr: float = 0.02                             # [m] centro transizione torace-addome 
    fn: Optional[Callable[[float], float]] = None  # funzione t -> s; None = modello qui sotto

    def s(self, t):
        if self.fn is not None:
            return self.fn(t)                               # usa la funzione passata ed esce
        phi = 2 * np.pi * t / self.period                   # tempo -> angolo: un respiro = un giro
        phi_w = phi + 0.35 * np.sin(phi)                    # QUANDO: forma del ciclo (resta simmetrica, cima a T/2)
        mod = 1.0 + 0.15 * np.sin(2 * np.pi * t / 17.0)     # QUANTO: profondita' 0.85..1.15, periodo 17 s
        return mod * 0.5 * (1.0 - np.cos(phi_w))            # gobba 0 -> 1 -> 0 (parte espirato), scalata da mod

    def gain(self, x):
        return self.amp_chest + (self.amp_abdomen - self.amp_chest) * sigmoid((x - self.x_tr) / 0.03)  # media in x_tr

    def u(self, x, t):
        return self.gain(x) * self.s(t)


@dataclass
class Event:
    """Evento liscio. 'gauss' = impulso gaussiano (t0 = picco, duration = sigma); 'bump' sale e scende (C2); 'step' resta."""
    t0: float               #siccome non c'è l' = non sono di default, ma vanno settati ogni volta che si crea un oggetto Event
    duration: float
    amplitude: float       # [m], positivo = la pelle sale verso la sonda
    kind: str = "bump"

    def value(self, t):
        if self.kind == "gauss":            # impulso gaussiano: A * exp(-(t - t0)^2 / (2 sigma^2)), liscio ovunque
            return self.amplitude * np.exp(-0.5 * ((t - self.t0) / self.duration) ** 2)
        s = (t - self.t0) / self.duration   #tempo locale dell'evento, normalizzato alla durata
        if self.kind == "step":             #evento del tipo: pelle sale e resta alta
            return self.amplitude * min_jerk(s)   
        if s <= 0.0 or s >= 1.0:            #qui sono fuori dall'evento, quindi non c'è spostamento della pelle
            return 0.0
        return self.amplitude * min_jerk(1.0 - abs(2.0 * s - 1.0))  #sto facendo smussamento di segnale triangolare 1-abs(2t-1)
                                                                    #che va da 0 a 1 a 0, e lo smusso con min_jerk per avere continuita' C2


def gaussian_events(seed=0, t_end=200.0, t_first=10.0, rate=1 / 20, A=(0.005, 0.010), sigma=(0.15, 0.35)):
    """Sussulti casuali (appunti T2): impulsi gaussiani con picco t0, ampiezza A [m] e sigma [s] estratti a caso."""
    rng = np.random.default_rng(seed)                       # generatore con seme: stesso seed, stessi eventi
    events = []
    t0 = t_first + rng.exponential(1 / rate)                # primo picco: dopo t_first, attesa media 1/rate = 20 s
    while t0 < t_end:
        events.append(Event(t0, rng.uniform(*sigma), rng.uniform(*A), "gauss"))  # Event(t0, duration=sigma, amplitude)
        t0 += rng.exponential(1 / rate)                     # attesa casuale fino al picco successivo
    return events


def randomize_gaussian_events(rng, t_end=200.0, t_first=10.0, rate=(1 / 40, 1 / 8), A_max=(0.003, 0.015),
                              A_min_ratio=0.5, sigma=(0.15, 0.35)):
    """
    Domain randomization dei sussulti, da chiamare a ogni reset di episodio del SAC.

    Per episodio si estraggono:
      rate_ep  [1/s]  frequenza media del processo di Poisson, uniforme in `rate`
      A_ep     [m]    ampiezza massima, uniforme in `A_max`; ogni evento ha A in [A_min_ratio * A_ep, A_ep]
    Poi gli eventi sono generati da gaussian_events con un seme preso da rng (riproducibile).

    Restituisce (eventi, dict dei parametri estratti).
    """
    rate_ep = rng.uniform(*rate)
    A_ep = rng.uniform(*A_max)
    events = gaussian_events(seed=int(rng.integers(2**31)), t_end=t_end, t_first=t_first, rate=rate_ep,
                             A=(A_min_ratio * A_ep, A_ep), sigma=sigma)
    return events, dict(event_rate=rate_ep, event_A_max=A_ep, n_events=len(events))


def randomize_stiffness(tissue, rng, k_range=K_TISSUE_RANGE):
    """
    Domain randomization della rigidezza VERA del tessuto, da chiamare a ogni reset di episodio del SAC.
    Il controllore continua a usare la stima fissa K_HAT: la differenza e' l'errore di stima che il SAC deve compensare.
    Restituisce un dict con il valore estratto.
    """
    tissue.k_eq = float(rng.uniform(*k_range))
    return dict(k_tissue=tissue.k_eq)

# --------------------------------------------------------------------------
# Pazienti: mappe di rigidezza fatte SOLO di valori misurati in vivo sull'addome
# --------------------------------------------------------------------------
K_ANT_RANGE = (410.0 , 560.0)    # [N/m] addome anteriore (linea alba e retto), a riposo
K_LAT_RANGE = (620.0 , 1000.0)   # [N/m] addome laterale (obliqui), a riposo
K_CONTRACTED_RANGE = (1600.0, 2200.0)    # [N/m] addome laterale (obliqui), contratti (usato con probabilita' P_CONTRACTED)
Y_ANT, Y_LAT = 0.08, 0.12             # [m] |y| fino a Y_ANT anteriore, da Y_LAT laterale: IPOTESI anatomica (bordo
                                      #     del retto dell'addome), non una misura di rigidezza
P_CONTRACTED = 0.25                   # probabilita' di un paziente con l'addome contratto (tentativo 3, 4/12/2026: con 0 l'actor oscillava sui contratti)


@dataclass
class StiffnessMap:
    """Rigidezza k(x, y) [N/m] di un paziente: k_ant vicino alla linea mediana (|y| <= y_ant), k_lat verso i fianchi
    (|y| >= y_lat), raccordo min-jerk in mezzo. Non dipende da x: le misure sono solo dell'addome."""
    k_ant: float
    k_lat : float
    y_ant: float = Y_ANT
    y_lat: float = Y_LAT
   
    def __call__(self, x, y, t=None):    # t: Tissue lo passa sempre; qui non serve (rigidezza costante nel tempo)
        s = min_jerk((abs(y) - self.y_ant) / (self.y_lat - self.y_ant))  # s = 0 -> y = y_ant, s = 1 -> y = y_lat
        return float(self.k_ant + (self.k_lat - self.k_ant) * s)  # k(y) = k_ant + (k_lat - k_ant) * s, raccordo min-jerk
    
def randomize_patient(tissue, rng, p_contracted=P_CONTRACTED):
    

        if rng.uniform() < p_contracted:

          k = float(rng.uniform(*K_CONTRACTED_RANGE))

          tissue.stiff = StiffnessMap(k, k)

          return dict(contratto=1, k_ant=k, k_lat=k)

        tissue.stiff = StiffnessMap(float(rng.uniform(*K_ANT_RANGE)), float(rng.uniform(*K_LAT_RANGE)))

        return dict(contratto=0, k_ant=tissue.stiff.k_ant, k_lat=tissue.stiff.k_lat)


# Tentativo 4 (5/12/2026): tutti i pazienti misurati in vivo, 240-2200 N/m. Solo coppie anteriore/laterale misurate
# sullo stesso addome; i buchi rimasti (1000-1080, 1430-1600 N/m) stanno fra due profili, e t3 ha mostrato che li copre.
PROFILI = (  # (nome, K anteriore [N/m], K laterale [N/m] o None = uguale all'anteriore, fonte)
    ("riposo", K_ANT_RANGE, K_LAT_RANGE, "Tran 2016, Frontiers 2024"),
    ("rilassato", (240.0, 340.0), (250.0, 260.0), "Remus 2024, rilassato, tratto iniziale: R1-R3 / R4-R5"),
    ("attivato", (1390.0, 1430.0), (1080.0, 1360.0), "Remus 2024, muscoli attivati: A1-A3 / A4-A5"),
    ("contratto", K_CONTRACTED_RANGE, None, "Tran 2016, Valsalva: rigidezza uniforme"),
)


def randomize_profile(tissue, rng, profili=PROFILI):
    """Un profilo misurato a caso (stessa probabilita'), poi k_ant e k_lat dentro i suoi intervalli.
    Consuma sempre tre numeri (profilo, k_ant, k_lat), anche quando k_lat non serve: gli episodi restano confrontabili."""
    i = int(rng.integers(len(profili)))
    _, ka_r, kl_r, _ = profili[i]
    u_ant, u_lat = rng.uniform(size=2)
    k_ant = float(ka_r[0] + (ka_r[1] - ka_r[0]) * u_ant)
    k_lat = k_ant if kl_r is None else float(kl_r[0] + (kl_r[1] - kl_r[0]) * u_lat)
    tissue.stiff = StiffnessMap(k_ant, k_lat)
    return dict(contratto=int(kl_r is None), profilo=i, k_ant=k_ant, k_lat=k_lat)

# --------------------------------------------------------------------------
# Tentativo 5 (6/12/2026): l'esame addominale. Eventi che capitano durante un'ecografia, tutti randomizzati
# (quali, quando, quanto), e rigidezza che cambia DURANTE l'episodio. Fonti in REGISTRO_TRAINING.md; dove non c'e'
# una misura gli intervalli sono larghi attorno alla stima.
# --------------------------------------------------------------------------
K_MAX = 2200.0          # [N/m] rigidezza massima misurata sull'addome (Tran 2016, Valsalva): l'irrigidimento non la supera


@dataclass
class Periodico:
    """Impulsi gaussiani uguali ogni `periodo` s fra t0 e t1 (battito, singhiozzo): un solo oggetto al posto di decine."""
    t0: float
    t1: float
    periodo: float
    sigma: float
    amplitude: float

    def value(self, t):
        if t < self.t0 - 4 * self.sigma or t > self.t1 + 4 * self.sigma:
            return 0.0
        n = np.clip(np.round((t - self.t0) / self.periodo), 0, np.floor((self.t1 - self.t0) / self.periodo))
        return self.amplitude * np.exp(-0.5 * ((t - self.t0 - n * self.periodo) / self.sigma) ** 2)   # impulso piu' vicino


class Apnee:
    """s(t) del respiro: quello di `base` (un Breathing), tranne nelle apnee comandate ("inspiri e trattenga"):
    ogni apnea (t0, s_max, t_su, t_fermo, t_giu) sale min-jerk fino a s_max, resta ferma, poi torna al respiro."""
    def __init__(self, base, apnee):
        self.base, self.apnee = base, apnee

    def __call__(self, t):
        s = self.base.s(t)
        for t0, s_max, su, fermo, giu in self.apnee:
            u = t - t0
            if 0.0 <= u < su:
                return s + (s_max - s) * min_jerk(u / su)
            if su <= u < su + fermo:
                return s_max
            if su + fermo <= u < su + fermo + giu:
                return s_max + (s - s_max) * min_jerk((u - su - fermo) / giu)
        return s


class Irrigidimento:
    """Il paziente contrae l'addome: nelle finestre (t0, durata, fattore, rampa) la rigidezza di `base` va a
    fattore x base (al massimo K_MAX) con rampe min-jerk, poi torna."""
    def __init__(self, base, finestre):
        self.base, self.finestre = base, finestre

    def __call__(self, x, y, t=None):
        k0 = self.base(x, y, t)
        for t0, d, f, r in self.finestre:
            s = min(min_jerk((t - t0) / r), min_jerk((t0 + d - t) / r))
            if s > 0.0:
                return float(k0 + (min(f * k0, max(k0, K_MAX)) - k0) * s)
        return k0


P_CALMO = 0.3           # episodi "tranquilli": respiro e sussulti come t1-t4 (perche' l'actor non peggiori sul calmo, come t4)
FAMIGLIE = {            # probabilita' che una famiglia compaia in un episodio non tranquillo (almeno una compare sempre)
    "sussulti": 0.5, "tosse": 0.4, "singhiozzo": 0.2, "battito": 0.4, "si sposta": 0.3,
    "si ritrae": 0.3, "trasalimento": 0.15, "apnea": 0.35, "irrigidimento": 0.35,
}


def randomize_esame(tissue, rng, t_inizio=7.0, t_fine=32.0, t_end=60.0, famiglie=None):
    """
    Eventi di un'ecografia addominale, da chiamare a ogni reset DOPO aver scelto il paziente (avvolge tissue.stiff).
    Gli eventi cadono fra t_inizio e t_fine [s di simulazione]: la scansione della diagonale va da ~5.7 a ~32.7 s.
    Intervalli (misura -> scelta):
      respiro       4-12 mm a 12-20 al minuto (Shafiq 2014)          -> parete 3-12 mm, periodo 2.5-6 s
      apnea         oltre 26 mm in respiro forzato (Jourdan 2021)    -> 10-26 mm, su 1-3 s, ferma 3-10 s, giu' 1-3 s
      battito       0.2-0.5 mm a 1-1.34 Hz (Shafiq 2014)             -> 0.2-0.8 mm a 0.8-1.7 Hz
      tosse         parete fino a ~10 mm nei due versi (Jourdan 2022) -> 1-2 raffiche di 1-4 colpi, +-3-10 mm, sigma 0.04-0.15 s
      singhiozzo    4-60 al minuto (StatPearls)                       -> 2-6 mm, sigma 0.03-0.08 s, ogni 1-15 s per 5-20 s
      sussulti      come t1-t4 ma dei due segni
      si sposta     (stima) 1-2 gradini di +-2-10 mm in 0.2-0.8 s
      si ritrae     (stima) -5..-15 mm, sigma 0.1-0.35 s
      trasalimento  (stima) +8..+20 mm, sigma 0.06-0.15 s
      irrigidimento contratto 1600-2200 N/m (Tran 2016)               -> 1-2 volte rigidezza x2-4 (max 2200) per 2-8 s,
                    rampe 0.2-0.6 s, parete verso l'interno 0-4 mm
    Restituisce un dict per il registro: eventi = famiglie presenti separate da "+", "calmo" se tranquillo.
    famiglie (solo prove, il training non la passa): lista delle famiglie da mettere per forza, [] = solo respiro.
    """
    u = lambda a, b: float(rng.uniform(a, b))
    if famiglie is not None:                 # prova di un evento alla volta (confronto_finale.py)
        scelte = list(famiglie)
    else:
        if rng.uniform() < P_CALMO:
            tissue.events, ev = randomize_gaussian_events(rng, t_end=t_end)
            return dict(eventi="calmo", **ev)
        scelte = [f for f, p in FAMIGLIE.items() if rng.uniform() < p]
        if not scelte:
            scelte = [list(FAMIGLIE)[int(rng.integers(len(FAMIGLIE)))]]
    t = lambda: u(t_inizio, t_fine)
    ev = []
    amp = u(0.003, 0.012)
    respiro = Breathing(period=u(2.5, 6.0), amp_abdomen=amp, amp_chest=amp * 0.0015 / 0.0055)
    if "sussulti" in scelte:
        for e in randomize_gaussian_events(rng, t_end=t_end)[0]:
            ev.append(Event(e.t0, e.duration, e.amplitude * (1 if rng.uniform() < 0.5 else -1), "gauss"))
    if "tosse" in scelte:
        for _ in range(int(rng.integers(1, 3))):
            t0, segno, A, sg = t(), (1 if rng.uniform() < 0.5 else -1), u(0.003, 0.010), u(0.04, 0.15)
            for i in range(int(rng.integers(1, 5))):
                ev.append(Event(t0, sg, segno * A * u(0.7, 1.0), "gauss"))
                t0 += u(0.35, 0.8)
    if "singhiozzo" in scelte:
        t0 = t()
        ev.append(Periodico(t0, t0 + u(5.0, 20.0), u(1.0, 15.0), u(0.03, 0.08), u(0.002, 0.006)))
    if "battito" in scelte:
        ev.append(Periodico(0.0, t_end, 1.0 / u(0.8, 1.7), 0.06, u(0.0002, 0.0008)))
    if "si sposta" in scelte:
        for _ in range(int(rng.integers(1, 3))):
            ev.append(Event(t(), u(0.2, 0.8), (1 if rng.uniform() < 0.5 else -1) * u(0.002, 0.010), "step"))
    if "si ritrae" in scelte:
        ev.append(Event(t(), u(0.10, 0.35), -u(0.005, 0.015), "gauss"))
    if "trasalimento" in scelte:
        ev.append(Event(t(), u(0.06, 0.15), u(0.008, 0.020), "gauss"))
    if "apnea" in scelte:
        respiro.fn = Apnee(Breathing(period=respiro.period, amp_abdomen=amp, amp_chest=respiro.amp_chest),
                           [(u(t_inizio, t_fine - 8.0), u(0.010, 0.026) / amp, u(1.0, 3.0), u(3.0, 10.0), u(1.0, 3.0))])
    if "irrigidimento" in scelte:
        finestre = []
        for _ in range(int(rng.integers(1, 3))):
            t0, d = t(), u(2.0, 8.0)
            finestre.append((t0, d, u(2.0, 4.0), u(0.2, 0.6)))
            ev.append(Event(t0 - 0.3, d + 0.6, -u(0.0, 0.004), "bump"))
        tissue.stiff = Irrigidimento(tissue.stiff, finestre)
    tissue.events, tissue.breathing = ev, respiro
    return dict(eventi="+".join(scelte), n_events=len(ev))

# --------------------------------------------------------------------------
# Tessuto + contatto Hunt-Crossley
# --------------------------------------------------------------------------
@dataclass
class ContactResult:
    force: np.ndarray      # forza del tessuto sulla sonda [N], mondo
    fn: float              # modulo della forza normale [N]
    delta: float           # penetrazione [m]
    ddelta: float          # velocita' di penetrazione [m/s]
    k_eq: float            # rigidita' equivalente del tessuto [N/m]
    normal: np.ndarray     # normale uscente della pelle sotto la punta
    zs: float              # quota della superficie sotto la punta [m]


class Tissue:
    """
    Contatto Hunt-Crossley: F = k * d^n * (1 + 1.5 * alpha * d_dot)
      k      [N/m^n]  derivato da k_eq [N/m], uniforme sul busto: k = k_eq / (n * delta_ref^(n-1))  (dF/d(delta) = k_eq a delta_ref)
      n      1.5 = Hertz (rigidita' che cresce con la penetrazione)
      alpha  [s/m]  dissipazione
    Anti-spike:
      * penetrazione liscia (softplus, scala eps) -> nessun gradino all'inizio del contatto
      * il fattore di smorzamento e' saturato a >= 0 -> la forza non diventa mai negativa
      * il termine viscoso e' proporzionale a d^n -> va a zero con continuita' al distacco
      * respiro/eventi C2 -> accelerazione limitata della superficie
      * nel calcolo di d_dot entra anche lo scorrimento lungo la superficie curva
    """

    def __init__(self, geom=None, k_eq=K_TISSUE_MEAN, breathing=None, events=None,
                 n=1.5, alpha=1.5, delta_ref=0.008, eps=1e-4, stiff= None):
        self.geom = geom or TorsoGeometry()                      #questo or è per dire se nessuno me l'ha dato uso il default
        self.k_eq = float(k_eq)                                                    #rigidezza VERA del tessuto [N/m], uniforme (randomize_stiffness la cambia per episodio)
        self.breathing = breathing or Breathing()                                  #mod ello di respiro, default = Breathing() con parametri di default
        self.events = list(events or [])                                           # lista di eventi (vuota di default)
        self.n, self.alpha, self.delta_ref, self.eps = n, alpha, delta_ref, eps    # parametri del contatto (A6)
        self.stiff = stiff

    # -- superficie --------------------------------------------------------
    def surface_height(self, x, y, t):
        z = self.geom.z0(x, y) + self.breathing.u(x, t)       #forma a riposo + respiro
        for e in self.events:                                 #per ogni evento, se attivo, sommo lo spostamento della pelle dovuto all'evento
            z += e.value(t)
        return z

    def _grad(self, x, y, t, h=1e-4):
        gx = (self.surface_height(x + h, y, t) - self.surface_height(x - h, y, t)) / (2 * h)  #derivata parziale della superficie rispetto a x
        gy = (self.surface_height(x, y + h, t) - self.surface_height(x, y - h, t)) / (2 * h)   #derivata parziale della superficie rispetto a y
        return gx, gy

    def normal(self, x, y, t):
        gx, gy = self._grad(x, y, t)
        n = np.array([-gx, -gy, 1.0])
        return n / np.linalg.norm(n)

    # -- contatto ----------------------------------------------------------
    def contact(self, p, v, t, h=5e-4) -> ContactResult:
        x, y, zp = p                                # punta VERA (da MuJoCo): x, y e quota zp
        zs = self.surface_height(x, y, t)           # quota della pelle sotto la punta, adesso
        gx, gy = self._grad(x, y, t)                # pendenze della pelle in x e y
        nvec = np.array([-gx, -gy, 1.0])            # normale uscente (non ancora di modulo 1), meno davanti i gradienti perche' la normale punta fuori dal corpo
        inv_norm = 1.0 / np.linalg.norm(nvec)       # 1/lunghezzadella normale
        n_hat = nvec * inv_norm                     # se faccio normale per 1/lunghezza della normale ottengo 1
        nz = n_hat[2]                               # = cos(inclinazione della pelle)

        delta_raw = (zs - zp) * nz                  # proietto il segmento su asse z del world sulla normale della pelle. Se delta_raw > 0 = punta dentro la pelle, delta_raw < 0 = punta fuori dalla pelle
        zs_dot = (self.surface_height(x, y, t + h) - self.surface_height(x, y, t - h)) / (2 * h)  # pelle sale/scende (respiro, tosse)
        v_pelle = np.array([0.0, 0.0, zs_dot])      # la pelle si muove solo in verticale
        ddelta_raw = np.dot(v_pelle - v, n_hat)     # vel. relativa pelle-punta lungo la normale: >0 la punta entra, <0 esce

        # penetrazione liscia (softplus) e sua derivata
        d = self.eps * np.logaddexp(0.0, delta_raw / self.eps)    # come max(0, delta_raw) ma senza spigolo (eps = 0.1 mm) ossia ln(1 + exp(delta_raw / eps)) * eps
        dd = sigmoid(delta_raw / self.eps) * ddelta_raw          # velocita' che conta solo a contatto (fuori = 0) nb: derivata di softplus = sigmoid(delta_raw / eps)

        k_eq = self.stiff(x, y, t) if self.stiff is not None else self.k_eq  # rigidezza vera sotto la punta, adesso
        k = k_eq / (self.n * self.delta_ref ** (self.n - 1.0))  # k di Hunt-Crossley: a delta_ref la pendenza dF/d(delta) vale k_eq
        damping_factor = max(0.0, 1.0 + 1.5 * self.alpha * dd)   # >1 entra, <1 esce; mai <0 (niente forza che tira)
        fn = k * d**self.n * damping_factor                      # Hunt-Crossley: modulo della forza [N]
        return ContactResult(fn * n_hat, fn, delta_raw, ddelta_raw, k_eq, n_hat, zs)  # force = fn lungo la normale
