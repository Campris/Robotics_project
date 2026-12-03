"""
Verifica del percorso «Il tuo SAC»:   ./studio_sac/verifica N        (N da 1 a 17, dalla cartella del progetto)
Controlli a meta' livello (senza parola d'ordine): 2a, 2b, 10a, 10b, 11a, 11b.

Controlla il livello N sui file del TUO progetto, cioe' la cartella che contiene studio_sac/ (branch sac).
Se e' tutto giusto stampa la parola d'ordine da scrivere nella guida.
I numeri attesi (riferimenti.npz) vengono da studio_sac/soluzione/, girata il 2026-12-01 sui file di main (1fe2ced):
F_add massima 1 N raccordata, V_CONTACT fissa per training (qui 0.02), pazienti con mappa di rigidezza.
"""
import copy
import csv
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import time
import traceback
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.environ.get("SAC_PROGETTO", os.path.dirname(HERE))
sys.path.insert(0, PROG)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RIF = np.load(os.path.join(HERE, "riferimenti.npz"))
BASI = {"1d33254": "prof", "1fe2ced": "main"}     # gli stessi tre commit di prof, su prof e su main


def parola(n):
    return hashlib.sha256(f"sac-progetto-{n}".encode()).hexdigest()[:5].upper()


class Boccia(Exception):
    pass


def ok(cond, msg):
    if not cond:
        raise Boccia(msg)


def vicino(a, b, msg, rtol=1e-6, atol=1e-8):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok(a.shape == b.shape, f"{msg}: forma {a.shape}, attesa {b.shape}")
    if not np.allclose(a, b, rtol=rtol, atol=atol):
        i = np.unravel_index(np.argmax(np.abs(a - b)), a.shape)
        raise Boccia(f"{msg}: diverso. Primo scarto grande all'indice {tuple(int(x) for x in i)}: "
                     f"hai {a[i]!r}, atteso {b[i]!r}")


def git(*args):
    r = subprocess.run(["git", "-C", PROG, *args], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def env_mod():
    for m in ("sac_env", "admittance_control"):
        sys.modules.pop(m, None)
    return importlib.import_module("sac_env")


def sac_mod():
    sys.modules.pop("sac", None)
    return importlib.import_module("sac")


# ============================================================================================ livelli
def livello_1():
    code, branch = git("rev-parse", "--abbrev-ref", "HEAD")
    ok(code == 0, f"{PROG} non e' un repository git")
    ok(branch == "sac", f"sei sul branch '{branch}': torna sul branch del SAC con  git switch sac")
    basi = [b for b in BASI if git("merge-base", "--is-ancestor", b, "HEAD")[0] == 0]
    ok(basi, "il branch sac non contiene le funzioni di prof: deve partire da main (1fe2ced) o da prof (1d33254)")
    for f in ("sac_env.py", "sac.py", "train_sac.py"):
        ok(os.path.exists(os.path.join(PROG, f)), f"manca {f} nella cartella del progetto: copia lo scheletro da studio_sac/scheletri/")
    ft = open(os.path.join(PROG, "ft_sensor.py")).read()
    ok("def randomize_delay" in ft and "def set_delay" in ft, "ft_sensor.py non ha randomize_delay/set_delay: sei davvero su prof?")


def livello_2a():
    """Le manopole (passi 2.1-2.4)."""
    sys.modules.pop("admittance_control", None)
    ac = importlib.import_module("admittance_control")
    ok(ac.AdmittanceParams().V_CONTACT == 0.02, "AdmittanceParams().V_CONTACT deve restare 0.02 (il default di prof): "
       "la V_CONTACT del training si sceglie in sac_env.py, non qui")
    sim = ac.AdmittanceSim()
    ok(getattr(sim, "b_factor", None) == 1.0, "AdmittanceSim deve avere self.b_factor = 1.0 dopo il costruttore (passo 2.1: subito sotto self.B_nom)")
    ok(getattr(sim, "F_add", None) == 0.0, "AdmittanceSim deve avere self.F_add = 0.0 dopo il costruttore (passo 2.1: subito sotto self.b_factor)")
    while sim.data.time < 6.0:
        sim.step()
    for k in ("fmeas", "v_in", "Bd", "fn"):
        a, b = np.asarray(sim.log[k]), RIF["hook_" + k]
        ok(a.shape == b.shape and np.array_equal(a, b),
           f"con le manopole ai valori di default la simulazione deve restare identica al bit a prof (segnale {k})")
    sim = ac.AdmittanceSim()
    sim.b_factor, sim.F_add = 1.2, 0.3
    while sim.data.time < 4.0:
        sim.step()
    vicino(sim.log["Bd"], RIF["manopole_Bd"], "B_d con b_factor = 1.2 (deve essere B_nom * b_factor)", rtol=1e-12)
    vicino(sim.log["v_in"], RIF["manopole_vin"], "v_in con F_add = 0.3 N (F_add va sommata all'ingresso di adm.step)",
           rtol=1e-9, atol=1e-12)


def livello_2b():
    """I pazienti (passi 2.5-2.9)."""
    for m in ("tissue",):
        sys.modules.pop(m, None)
    ti = importlib.import_module("tissue")
    for nome in ("StiffnessMap", "randomize_patient", "K_ANT_RANGE", "K_LAT_RANGE", "K_CONTRACTED_RANGE", "P_CONTRACTED"):
        ok(hasattr(ti, nome), f"manca {nome} in tissue.py")
    ok(ti.K_ANT_RANGE == (410.0, 560.0) and ti.K_LAT_RANGE == (620.0, 1000.0) and ti.K_CONTRACTED_RANGE == (1600.0, 2200.0),
       "intervalli di rigidezza: anteriore (410, 560), laterale (620, 1000), contratto (1600, 2200) N/m")
    mp = ti.StiffnessMap(485.0, 810.0)
    vicino([mp(0.0, 0.0), mp(0.1, -0.05), mp(0.0, 0.10), mp(-0.1, 0.12), mp(0.0, -0.2)], [485.0, 485.0, 647.5, 810.0, 810.0],
           "StiffnessMap(485, 810) a |y| = 0, 0.05, 0.10, 0.12, 0.2 (raccordo min-jerk fra 0.08 e 0.12, niente dipendenza da x)", rtol=1e-9)
    ok(ti.Tissue().stiff is None, "Tissue() senza argomenti: stiff = None (rigidezza uniforme come in prof)")
    tt = ti.Tissue()
    info = ti.randomize_patient(tt, np.random.default_rng(4))
    g = np.random.default_rng(4); g.uniform(); ka, kl = g.uniform(410.0, 560.0), g.uniform(620.0, 1000.0)
    ok(info == dict(contratto=0, k_ant=ka, k_lat=kl) and tt.stiff.k_ant == ka and tt.stiff.k_lat == kl,
       "randomize_patient: prima rng.uniform() per decidere se contratto, poi k_ant e k_lat; restituisce dict(contratto, k_ant, k_lat)")
    info = ti.randomize_patient(tt, np.random.default_rng(4), p_contracted=1.0)
    ok(info["contratto"] == 1 and info["k_ant"] == info["k_lat"] and 1600 <= info["k_ant"] <= 2200 and tt.stiff.k_ant == info["k_ant"],
       "randomize_patient con p_contracted = 1: addome contratto, k uguale ovunque fra 1600 e 2200")
    tt = ti.Tissue(stiff=ti.StiffnessMap(485.0, 810.0))
    z = tt.surface_height(0.0, 0.11, 0.0)
    r = tt.contact(np.array([0.0, 0.11, z - 0.008]), np.zeros(3), 0.0)
    ok(abs(r.k_eq - tt.stiff(0.0, 0.11)) < 1e-9, "Tissue.contact deve usare la mappa: k_eq = self.stiff(x, y) quando stiff non e' None")


def livello_2():
    livello_2a()
    livello_2b()


def costanti(m, attese):
    """Ogni costante arriva nel livello in cui serve (guida «Costruiamo il SAC»): qui si controllano quelle del livello."""
    for k, v in attese.items():
        ok(hasattr(m, k), f"manca la costante {k}")
        ok(getattr(m, k) == v, f"{k} vale {getattr(m, k)!r}, atteso {v!r}")


def livello_3():
    m = env_mod()
    costanti(m, dict(EPISODE_S=27.0, N_SIM=10, N_WIN=50))
    ok(hasattr(m, "V_CONTACT"), "manca la costante V_CONTACT")
    ok(m.V_CONTACT in (0.02, 0.04, 0.05), f"V_CONTACT vale {m.V_CONTACT!r}: 0.04 (scelta del 2 dicembre), oppure 0.02 o 0.05")
    for k in ("RAND_V_CONTACT", "V_CONTACT_RANGE"):
        ok(not hasattr(m, k), f"{k} non serve piu': V_CONTACT non si estrae, e' fissa per tutto il training")
    env = m.AdmittanceEnv()
    ok(getattr(env, "v_contact", None) == m.V_CONTACT, "AdmittanceEnv() salva self.v_contact = V_CONTACT (il default del costruttore)")
    ok(m.AdmittanceEnv(v_contact=0.05).v_contact == 0.05, "AdmittanceEnv(v_contact=0.05) deve salvare 0.05")
    A, O = env.action_space, env.observation_space
    ok(A.shape == (2,) and A.dtype == np.float32, "action_space: Box di forma (2,) e dtype float32")
    ok(np.all(A.low == -1) and np.all(A.high == 1), "action_space: limiti -1 e 1")
    ok(O.shape == (m.N_WIN + 4,) and O.dtype == np.float32, "observation_space: forma (N_WIN + 4,) = 54 e dtype float32")
    ok(env.sim is None, "nel costruttore self.sim = None: la simulazione nasce in reset")
    ok(env.episode_s == 27.0, "salva episode_s")


def livello_4():
    m = env_mod()
    costanti(m, dict(SCAN_LINE=((-0.16, -0.11), (0.16, 0.11)), E_SCALE=0.2, DFDT_SCALE=5.0, V_SCALE=0.02))
    env = m.AdmittanceEnv(v_contact=0.02)
    o, info = env.reset(seed=5)
    chiavi = ("v_contact", "contratto", "k_ant", "k_lat", "delay_steps", "event_rate", "event_A_max", "n_events")
    vals = [info.get(k) for k in chiavi]
    ok(None not in vals, "info deve contenere " + ", ".join(chiavi))
    vicino(vals, RIF["reset_libero_info"], "valori estratti con seed=5 (controlla l'ORDINE delle estrazioni dal rng)",
           rtol=1e-12)
    ok(isinstance(o, np.ndarray) and o.dtype == np.float32 and o.shape == (54,), "l'osservazione e' un array float32 di 54 numeri")
    ok(env.sim.p.V_CONTACT == 0.02 and info["v_contact"] == 0.02, "reset scrive self.v_contact in p.V_CONTACT e in info")
    vicino(env.t_start, RIF["reset_libero_tstart"], "t_start (istante in cui parte la scansione)", rtol=1e-12)
    vicino(o, RIF["reset_libero_obs"], "osservazione iniziale con seed=5", rtol=1e-5, atol=1e-6)
    ok(env.sim.p.SCAN_PATTERN == "line" and tuple(env.sim.p.SCAN_START) == (-0.16, -0.11) and tuple(env.sim.p.SCAN_END) == (0.16, 0.11),
       "il SAC lavora sulla diagonale: SCAN_PATTERN line da SCAN_LINE[0] a SCAN_LINE[1]")
    o, info = env.reset(seed=5, options=dict(k_ant=480.0, k_lat=800.0, delay_steps=8, events_seed=7))
    ok(info["k_ant"] == 480.0 and info["k_lat"] == 800.0 and info["delay_steps"] == 8, "con options, k_ant, k_lat e delay_steps fissati a mano finiscono in info")
    ok(env.sim.tissue.stiff.k_ant == 480.0 and env.sim.tissue.stiff.k_lat == 800.0 and env.sim.ft.buf.maxlen == 9,
       "con options, mappa del paziente e ritardo vanno davvero nel simulatore")
    vicino(o, RIF["reset_obs"], "osservazione iniziale con options", rtol=1e-5, atol=1e-6)
    e5 = m.AdmittanceEnv(v_contact=0.05)
    _, info = e5.reset(seed=5)
    ok(info["v_contact"] == 0.05 and e5.sim.p.V_CONTACT == 0.05, "con AdmittanceEnv(v_contact=0.05) il simulatore usa V_CONTACT = 0.05")
    ok(env.sim.traj.clock > 0.0, "reset deve restituire quando la scansione e' partita (traj.clock > 0)")


def _passi(env, n, stub=False):
    if stub:
        def finto(fn, a):
            env.fn_last = fn[-1]
            return 0.0, {}
        env._reward = finto
    out = []
    for k in range(n):
        act = np.array([np.sin(k / 5) * 0.7, np.cos(k / 7) * 0.4], dtype=np.float32)
        out.append(env.step(act))
    return out


def livello_5():
    m = env_mod()
    costanti(m, dict(B_RANGE=0.2, F_ADD_MAX=1.0))
    env = m.AdmittanceEnv(v_contact=0.02)
    env.reset(seed=5, options=dict(k_ant=480.0, k_lat=800.0, delay_steps=8, events_seed=7))
    t0 = env.sim.data.time
    out = _passi(env, 300, stub=True)
    ok(all(len(x) == 5 for x in out), "step restituisce 5 cose: obs, reward, terminated, truncated, info")
    ok(abs(env.sim.data.time - t0 - 3.0) < 1e-6, "300 passi di policy devono far avanzare la simulazione di 3 s (10 ms l'uno)")
    vicino(np.array([x[0] for x in out]), RIF["step_obs"], "sequenza delle osservazioni con azioni note", rtol=1e-4, atol=1e-5)
    ok(not any(x[2] for x in out) and not any(x[3] for x in out), "in 3 s non c'e' ne' terminated ne' truncated")
    ok(abs(env.sim.b_factor - (1 + 0.2 * float(np.float32(np.sin(299 / 5) * 0.7)))) < 1e-6,
       "sim.b_factor = 1 + B_RANGE * a_B (con l'ultima azione)")
    info = out[-1][4]
    ok("B_d" in info and "F_add" in info and "k_ant" in info, "info del passo: info0 piu' B_d e F_add")
    env.reset(seed=1, options=dict(k_ant=450.0, k_lat=700.0, delay_steps=3, events_seed=0))
    visti, vero_step = [], env.sim.step
    def spia():
        visti.append(env.sim.F_add)
        vero_step()
    env.sim.step = spia
    env.step(np.array([0.0, 1.0]))
    vicino(visti, [0.1 * (k + 1) for k in range(10)], "F_add da 0 a 1 N deve salire a rampa in 10 ms: 0.1, 0.2, ..., 1.0", rtol=1e-9, atol=1e-12)
    env.sim.step = vero_step
    n, tr = 1, False
    while not tr:
        _, _, te, tr, _ = env.step(np.zeros(2))
        n += 1
        ok(n <= 2701, "l'episodio non si chiude: truncated deve diventare vero dopo episode_s")
    ok(n == 2700, f"un episodio da 27 s deve durare 2700 passi di policy, ne ha fatti {n}")


def livello_6():
    m = env_mod()
    costanti(m, dict(R_E_SCALE=0.1, R_DFDT_SCALE=5.0, W_ERR=1.0, W_OVER=1.0, W_OSC=0.1, W_DA=0.1, W_LOSS=10.0, F_LOSS=1.0))
    env = m.AdmittanceEnv(v_contact=0.02)
    env.reset(seed=5, options=dict(k_ant=480.0, k_lat=800.0, delay_steps=8, events_seed=7))
    out = _passi(env, 300)
    vicino(np.array([x[1] for x in out]), RIF["step_rew"], "sequenza delle reward", rtol=1e-6, atol=1e-9)
    nomi = ("c_err", "c_over", "c_osc", "c_da", "c_loss", "e_rms")
    for i, k in enumerate(nomi):
        ok(k in out[0][4], f"info del passo deve contenere il termine {k}")
        vicino(np.array([x[4][k] for x in out]), RIF["step_terms"][:, i], f"termine {k}", rtol=1e-6, atol=1e-9)
    ok(all(x[1] <= 0 for x in out), "la reward e' meno un costo: non puo' essere positiva")


def livello_7():
    from gymnasium.utils.env_checker import check_env
    m = env_mod()
    check_env(m.AdmittanceEnv(v_contact=0.02), skip_render_check=True)

    def episodio(aB, K, d):
        env = m.AdmittanceEnv(v_contact=0.02)
        env.reset(seed=0, options=dict(k_ant=K[0], k_lat=K[1], delay_steps=d, events_seed=0))
        R, osc, tr = 0.0, 0.0, False
        while not tr:
            _, r, _, tr, info = env.step(np.array([aB, 0.0]))
            R += r
            osc += info["c_osc"]
        return R, osc
    r08, _ = episodio(-1.0, (485.0, 810.0), 1)
    r10, _ = episodio(0.0, (485.0, 810.0), 1)
    ok(r08 > r10, "paziente a riposo e ritardo corto: B x0.8 deve fare meglio di B x1 (meno smorzamento, inseguimento migliore)")
    o08, o10 = episodio(-1.0, (1900.0, 1900.0), 11)[1], episodio(0.0, (1900.0, 1900.0), 11)[1]
    ok(o08 > 5 * o10, "addome contratto (1900 N/m) e 11 ms: B x0.8 deve oscillare molto piu' di B x1 (il muro)")
    print(f"  ritorno, paziente medio a riposo e 1 ms:  B x0.8 {r08:.1f}   B x1 {r10:.1f}")
    print(f"  oscillazione, addome contratto e 11 ms (somma di c_osc):  B x0.8 {o08:.1f}   B x1 {o10:.1f}")


def livello_8():
    s = sac_mod()
    b = s.ReplayBuffer(3, 2, size=5)
    for name, shape in (("obs", (5, 3)), ("act", (5, 2)), ("rew", (5, 1)), ("next_obs", (5, 3)), ("done", (5, 1))):
        arr = getattr(b, name, None)
        ok(isinstance(arr, np.ndarray) and arr.shape == shape and arr.dtype == np.float32,
           f"tabella {name}: numpy float32 di forma {shape}")
    ok(len(b) == 0, "memoria appena creata: len = 0")
    for i in range(3):
        b.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 0.5), 0.0)
    ok(len(b) == 3 and b.ptr == 3 and not b.full, "dopo 3 add: len 3, ptr 3, full False")
    o, a, r, o2, d = b.sample(200)
    ok(all(isinstance(x, torch.Tensor) and x.dtype == torch.float32 for x in (o, a, r, o2, d)), "sample restituisce 5 tensori float32")
    ok(o.shape == (200, 3) and a.shape == (200, 2) and r.shape == (200, 1) and o2.shape == (200, 3) and d.shape == (200, 1),
       "forme del campione: (B, obs_dim), (B, act_dim), (B, 1), (B, obs_dim), (B, 1)")
    ok(set(r[:, 0].tolist()) <= {0.0, 1.0, 2.0}, "sample deve pescare solo fra le righe gia' scritte")
    ok(torch.allclose(o2[:, 0], o[:, 0] + 0.5), "le colonne di uno stesso campione devono venire dalla stessa riga")
    for i in range(3, 7):
        b.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 0.5), 1.0)
    ok(b.full and b.ptr == 2 and len(b) == 5, "dopo 7 add in una memoria da 5: full True, ptr 2, len 5")
    ok(b.rew[0, 0] == 5.0 and b.rew[1, 0] == 6.0 and b.rew[2, 0] == 2.0, "il giro: le righe 0 e 1 vanno sovrascritte dal 6° e 7° add")
    big = s.ReplayBuffer(54, 2, size=1_000_000)
    big.ptr, big.full = 0, True
    t = time.time()
    for _ in range(20):
        big.sample(256)
    ms = (time.time() - t) / 20 * 1000
    ok(ms < 5.0, f"sample su una memoria piena da 1e6 righe impiega {ms:.1f} ms: troppo (usa np.random.randint, non choice senza ripetizione)")


def livello_9():
    s = sac_mod()
    q = s.QNet(5, 2)
    lin = [x for x in q.modules() if isinstance(x, nn.Linear)]
    ok([(l.in_features, l.out_features) for l in lin] == [(7, 256), (256, 256), (256, 1)], "strati: 7 -> 256 -> 256 -> 1")
    ok(sum(isinstance(x, nn.ReLU) for x in q.modules()) == 2, "due ReLU, dopo i primi due strati")
    o, a = torch.randn(8, 5), torch.randn(8, 2)
    out = q(o, a)
    ok(out.shape == (8, 1), "forward(o, a) deve dare forma (B, 1)")
    x = torch.cat([o, a], dim=-1)
    x = lin[2](torch.relu(lin[1](torch.relu(lin[0](x)))))
    ok(torch.allclose(out, x, atol=1e-6), "ingresso = torch.cat([o, a], dim=-1): prima o, poi a; ReLU dopo i primi due strati")


def _actor10():
    s = sac_mod()
    torch.manual_seed(0)
    low, high = np.array([0.0, -2.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32)
    return s, low, high, s.Actor(5, 2, low, high)


def livello_10a():
    """Costruttore e forward dell'actor (passi 10.1-10.3)."""
    s, low, high, pi = _actor10()
    ok(torch.allclose(pi.scale, torch.tensor([0.5, 2.0])) and torch.allclose(pi.bias, torch.tensor([0.5, 0.0])),
       "scale = (high - low) / 2 e bias = (high + low) / 2")
    ok("scale" in dict(pi.named_buffers()) and "bias" in dict(pi.named_buffers()), "scale e bias registrati come buffer")
    o = torch.randn(64, 5)
    mu, ls = pi(o)
    ok(mu.shape == (64, 2) and ls.shape == (64, 2), "forward: (mu, log_std), forma (B, act_dim)")
    with torch.no_grad():
        for p in pi.parameters():
            p.mul_(0)
        list(pi.log_std.parameters())[-1].fill_(10.0)
    ok(torch.allclose(pi(o)[1], torch.full((64, 2), s.LOG_STD_MAX)), "log_std va limitato fra LOG_STD_MIN e LOG_STD_MAX")


def livello_10b():
    """sample: la pescata, la tanh, la log-probabilita' (passi 10.4-10.6)."""
    s, low, high, pi = _actor10()
    o = torch.randn(64, 5)
    mu, ls = pi(o)
    a, logp, a_det = pi.sample(o)
    ok(a.shape == (64, 2) and logp.shape == (64, 1) and a_det.shape == (64, 2), "sample: a (B, 2), logp (B, 1), a_det (B, 2)")
    ok(bool(torch.all(a >= torch.tensor(low))) and bool(torch.all(a <= torch.tensor(high))), "a deve stare nel range")
    ok(torch.allclose(a_det, torch.tanh(mu) * pi.scale + pi.bias, atol=1e-6), "a_det = tanh(mu) * scale + bias")
    ok(a.requires_grad, "a deve avere il gradiente: si pesca con rsample, non con sample")
    y = ((a - pi.bias) / pi.scale).clamp(-0.999999, 0.999999)
    u = torch.atanh(y)
    atteso = (torch.distributions.Normal(mu, ls.exp()).log_prob(u) - torch.log(pi.scale * (1 - y ** 2) + 1e-6)).sum(-1, keepdim=True)
    vicino(logp.detach(), atteso.detach(), "logp corretta per la tanh e per scale", rtol=2e-3, atol=2e-3)


def livello_10():
    livello_10a()
    livello_10b()


def nuovo_agente(s, seed=0):
    torch.manual_seed(seed)
    return s.SAC(5, 2, np.array([-1, -1], dtype=np.float32), np.array([1, 1], dtype=np.float32))


def livello_11a():
    """Costruttore dell'agente e alpha (passi 11.1-11.5)."""
    s = sac_mod()
    ag = nuovo_agente(s)
    for net, tgt in ((ag.q1, ag.q1_t), (ag.q2, ag.q2_t)):
        ok(net is not tgt, "le reti target sono copie vere (copy.deepcopy), non la stessa rete")
        ok(all(torch.equal(p, pt) for p, pt in zip(net.parameters(), tgt.parameters())), "all'inizio target = rete")
        ok(all(not pt.requires_grad for pt in tgt.parameters()), "le reti target non hanno gradiente")
    ok(not any(p1 is p2 for p1, p2 in zip(ag.q1.parameters(), ag.q2.parameters())), "q1 e q2 sono due reti diverse")
    nq = sum(1 for _ in ag.q1.parameters()) + sum(1 for _ in ag.q2.parameters())
    ok(len(ag.q_opt.param_groups[0]["params"]) == nq, "q_opt ottimizza i parametri di q1 E q2 insieme")
    ok(len(ag.pi_opt.param_groups[0]["params"]) == sum(1 for _ in ag.actor.parameters()), "pi_opt ottimizza l'actor")
    ok(ag.log_alpha.requires_grad and float(ag.log_alpha) == 0.0 and abs(ag.alpha - 1.0) < 1e-12, "log_alpha parte da 0 (alpha = 1)")
    ok(ag.target_entropy == -2.0 and ag.gamma == 0.99 and ag.rho == 0.005, "target_entropy = -act_dim, gamma 0.99, rho 0.005")


def livello_11b():
    """act: giocare un'azione (passo 11.6)."""
    s = sac_mod()
    ag = nuovo_agente(s)
    o = np.random.randn(5).astype(np.float32)
    a = ag.act(o)
    ok(isinstance(a, np.ndarray) and a.shape == (2,), "act restituisce un array numpy (act_dim,)")
    ok(np.array_equal(ag.act(o, deterministic=True), ag.act(o, deterministic=True)), "act deterministico: sempre la stessa azione")


def livello_11():
    livello_11a()
    livello_11b()


def batch(seed=3, n=64):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 5, generator=g), torch.rand(n, 2, generator=g) * 2 - 1, torch.randn(n, 1, generator=g),
            torch.randn(n, 5, generator=g), (torch.rand(n, 1, generator=g) < 0.2).float())


def livello_12():
    s = sac_mod()
    ag = nuovo_agente(s)
    with torch.no_grad():
        ag.log_alpha.fill_(-1.0)
    cp = copy.deepcopy(ag)
    o, a, r, o2, d = batch()
    torch.manual_seed(7)
    loss = ag.aggiorna_critic(o, a, r, o2, d)
    torch.manual_seed(7)
    with torch.no_grad():
        a2, logp2, _ = cp.actor.sample(o2)
        y = r + cp.gamma * (1 - d) * (torch.min(cp.q1_t(o2, a2), cp.q2_t(o2, a2)) - cp.alpha * logp2)
    atteso = (torch.nn.functional.mse_loss(cp.q1(o, a), y) + torch.nn.functional.mse_loss(cp.q2(o, a), y)).item()
    ok(isinstance(loss, float), "aggiorna_critic restituisce la loss come float (.item())")
    vicino(loss, atteso, "loss dei critic (target: minimo delle due TARGET, meno alpha*logp2, per (1 - d))", rtol=1e-5)
    ok(not all(torch.equal(p, q) for p, q in zip(ag.q1.parameters(), cp.q1.parameters())), "q1 deve cambiare (q_opt.step)")
    ok(not all(torch.equal(p, q) for p, q in zip(ag.q2.parameters(), cp.q2.parameters())), "q2 deve cambiare")
    ok(all(torch.equal(p, q) for p, q in zip(ag.q1_t.parameters(), cp.q1_t.parameters())), "le target NON cambiano qui")
    ok(all(torch.equal(p, q) for p, q in zip(ag.actor.parameters(), cp.actor.parameters())), "l'actor NON cambia qui")


def livello_13():
    s = sac_mod()
    ag = nuovo_agente(s)
    cp = copy.deepcopy(ag)
    o = batch()[0]
    torch.manual_seed(11)
    lp, alpha = ag.aggiorna_actor_e_alpha(o)
    torch.manual_seed(11)
    a, logp, _ = cp.actor.sample(o)
    atteso = (cp.alpha * logp - torch.min(cp.q1(o, a), cp.q2(o, a))).mean().item()
    ok(isinstance(lp, float) and isinstance(alpha, float), "restituisce (loss_pi, alpha) come due float")
    vicino(lp, atteso, "loss dell'actor = media di alpha*logp - min(q1, q2)", rtol=1e-5)
    ok(not all(torch.equal(p, q) for p, q in zip(ag.actor.parameters(), cp.actor.parameters())), "l'actor deve cambiare")
    ok(all(torch.equal(p, q) for p, q in zip(ag.q1.parameters(), cp.q1.parameters())), "i critic NON cambiano qui")
    segno = float(np.sign((logp.detach() + cp.target_entropy).mean().item()))
    passo = float(ag.log_alpha) - float(cp.log_alpha)
    ok(np.sign(passo) == segno, "log_alpha: sale se l'entropia e' sotto il target (logp + target_entropy > 0), scende se e' sopra")
    ok(abs(alpha - float(ag.log_alpha.exp())) < 1e-6, "alpha restituito = exp(log_alpha) DOPO il passo")


def livello_14():
    s = sac_mod()
    ag = nuovo_agente(s)
    with torch.no_grad():
        for p in ag.q1.parameters():
            p.add_(torch.randn_like(p))
    old = [p.clone() for p in ag.q1_t.parameters()]
    ag.aggiorna_target()
    for p, pt, po in zip(ag.q1.parameters(), ag.q1_t.parameters(), old):
        vicino(pt.detach(), (1 - ag.rho) * po + ag.rho * p.detach(), "soft update: target <- (1 - rho) target + rho rete", rtol=1e-5, atol=1e-7)
    buf = s.ReplayBuffer(5, 2, size=1000)
    for _ in range(300):
        buf.add(np.random.randn(5), np.random.uniform(-1, 1, 2), np.random.randn(), np.random.randn(5), 0.0)
    out = ag.update(buf, batch_size=64)
    ok(len(out) == 3 and all(isinstance(x, float) for x in out), "update restituisce (loss_q, loss_pi, alpha)")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "prova.pt")
        ag.save(path)
        ag2 = nuovo_agente(s, seed=99)
        ag2.load(path)
        o = np.random.randn(5).astype(np.float32)
        ok(np.allclose(ag.act(o, True), ag2.act(o, True)), "dopo load, l'actor deve dare le stesse azioni")
        ok(abs(ag.alpha - ag2.alpha) < 1e-9, "load deve ripristinare anche log_alpha")
        ok(all(torch.equal(p, q) for p, q in zip(ag.q1_t.parameters(), ag2.q1_t.parameters())), "load ripristina le target")


def _train(args, minuti, name):
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, "train_sac.py", *args, "--out", tmp]
        print("  " + " ".join(cmd[1:]) + f"   (circa {minuti})")
        r = subprocess.run(cmd, cwd=PROG, capture_output=True, text=True)
        ok(r.returncode == 0, "train_sac.py si e' fermato con un errore:\n" + r.stderr[-2000:])
        log = os.path.join(tmp, f"log_{name}.csv")
        ok(os.path.exists(log), f"manca il registro log_{name}.csv: train_sac.py deve chiamare i file con il nome {name}")
        ok(os.path.exists(os.path.join(tmp, f"sac_{name}.pt")), "mancano i pesi salvati")
        rows = list(csv.DictReader(open(log)))
        return rows


def livello_15():
    rows = _train(["--env", "pendulum", "--steps", "15000"], "1 minuto e mezzo", "pendulum")
    ok(len(rows) == 75, f"15000 passi di Pendulum sono 75 partite da 200: il registro ne ha {len(rows)}")
    ok("ritorno" in rows[0] and "alpha" in rows[0], "colonne del registro: passo, episodio, ritorno, e_rms, alpha, ...")
    finali = [float(r["ritorno"]) for r in rows[-5:]]
    print(f"  ultime 5 partite: {', '.join(f'{x:.0f}' for x in finali)}")
    ok(np.mean(finali) > -500, f"Pendulum non ha imparato: media delle ultime 5 partite {np.mean(finali):.0f} (serve sopra -500)")


def livello_16():
    v = env_mod().V_CONTACT
    name = f"ammettenza_v{v * 100:.0f}"
    rows = _train(["--env", "ammettenza", "--steps", "3000", "--learning-starts", "2500", "--save-every", "1000"], "20 secondi", name)
    ok(len(rows) >= 1, "nessun episodio nel registro")
    ok(all(rows[0].get(k, "") != "" for k in ("k_ant", "k_lat", "contratto", "delay_steps", "v_contact")),
       "il registro deve riportare k_ant, k_lat, contratto, delay_steps e v_contact dell'episodio")
    ok(float(rows[0]["v_contact"]) == v, f"nel registro v_contact deve essere {v}, la V_CONTACT di sac_env.py")


def _e_rms_a_mano(e, opzioni, agent=None):
    """Un episodio scritto qui, indipendente da prova_sac: seme 0, azione (0, 0) oppure l'actor al centro della nuvola."""
    o, _ = e.reset(seed=0, options=opzioni)
    done = False
    while not done:
        a = np.zeros(2, dtype=np.float32) if agent is None else agent.act(o, deterministic=True)
        o, _, term, trunc, _ = e.step(a)
        done = term or trunc
    t = np.asarray(e.sim.log["t"])
    fn = np.asarray(e.sim.log["fn"])[t >= e.t_start]
    return float(np.sqrt(np.mean((e.F_DES - fn) ** 2)))


def livello_17():
    """Il confronto: confronto_sac.py (36 episodi, ammettenza sola contro actor) e prova_sac.py (un episodio, viewer)."""
    for f in ("prova_sac.py", "confronto_sac.py"):
        ok(os.path.exists(os.path.join(PROG, f)), f"manca {f} nella cartella del progetto")
    for k in ("prova_sac", "confronto_sac"):
        sys.modules.pop(k, None)
    m = env_mod()
    p = importlib.import_module("prova_sac")
    c = importlib.import_module("confronto_sac")
    ok(callable(getattr(p, "gioca", None)), "prova_sac.py: manca gioca(env, opzioni, agent=None, viewer=False)")
    ok(getattr(c, "POLITICHE", None) == ("ammettenza", "SAC"), "confronto_sac.py: POLITICHE = ('ammettenza', 'SAC')")
    ok(getattr(c, "PAZIENTI", None) == {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0)},
       "confronto_sac.py: PAZIENTI con i tre pazienti a riposo (k_ant, k_lat)")
    ft = importlib.import_module("ft_sensor")
    import inspect
    par = inspect.signature(ft.randomize_delay).parameters
    rit_max = int(round(par["read_ms"].default[1] + par["act_ms"].default[1]))
    rit = getattr(c, "RITARDI", ())
    ok(len(rit) >= 2 and all(1 <= d <= rit_max for d in rit),
       f"confronto_sac.py: RITARDI {rit} deve stare dentro il range del training, da 1 a {rit_max} passi (randomize_delay)")
    sus = getattr(c, "SUSSULTI", ())
    ok(0 in sus and len(sus) >= 2, "confronto_sac.py: SUSSULTI con il caso senza sussulti (0) e almeno un seme con sussulti")
    nome = f"sac_ammettenza_v{m.V_CONTACT * 100:.0f}.pt"
    ok(nome in open(os.path.join(PROG, "confronto_sac.py")).read(),
       f"confronto_sac.py: i pesi di default devono essere out_sac/{nome}, quelli della V_CONTACT di sac_env.py")

    opz = dict(k_ant=485.0, k_lat=810.0, delay_steps=6, events_seed=1)
    print("  ammettenza sola: confronto_sac.episodio contro un episodio scritto qui (circa 20 s)")
    r = c.episodio((None, "ammettenza", "riposo medio", 6, 1))
    for k in ("politica", "paziente", "ritardo", "sussulti", "e_rms", "sopra", "sotto"):
        ok(k in r, f"confronto_sac.episodio deve restituire la chiave '{k}'")
    vicino(r["e_rms"], _e_rms_a_mano(m.AdmittanceEnv(), opz), "e_rms dell'ammettenza sola (azione 0, 0, seme 0)", rtol=1e-9)

    print("  con l'actor: stessi disturbi, azione deterministica (circa 20 s)")
    s = sac_mod()
    env = m.AdmittanceEnv()
    torch.manual_seed(5)
    ag = s.SAC(env.observation_space.shape[0], 2, env.action_space.low, env.action_space.high)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pesi.pt")
        ag.save(path)
        r2 = c.episodio((path, "SAC", "riposo medio", 6, 1))
    vicino(r2["e_rms"], _e_rms_a_mano(env, opz, ag), "e_rms con l'actor (pesi caricati, deterministic=True, seme 0)", rtol=1e-9)
    ok(r2["e_rms"] != r["e_rms"], "con l'actor l'episodio deve cambiare: l'azione del SAC non arriva all'ambiente?")


LIVELLI = {str(n): globals()[f"livello_{n}"] for n in range(1, 18)}
PARZIALI = {k: globals()[f"livello_{k}"] for k in ("2a", "2b", "10a", "10b", "11a", "11b")}   # controlli a meta' livello


def main():
    if len(sys.argv) != 2 or (sys.argv[1] not in LIVELLI and sys.argv[1] not in PARZIALI):
        print(__doc__)
        sys.exit(1)
    n = sys.argv[1]
    fun = LIVELLI.get(n) or PARZIALI[n]
    print(f"Livello {n} · progetto in {PROG}")
    t = time.time()
    try:
        fun()
    except Boccia as e:
        print(f"\nNON ANCORA: {e}")
        sys.exit(1)
    except NotImplementedError as e:
        print(f"\nNON ANCORA: c'e' ancora un TODO da scrivere ({e})")
        sys.exit(1)
    except (ImportError, NameError) as e:
        print(f"\nNON ANCORA: {e}\nDi solito vuol dire che manca un pezzo di un livello precedente: "
              "passa prima quelli, nell'ordine (la guida dice in che passo si scrive ogni nome).")
        sys.exit(1)
    except Exception:
        print("\nERRORE nel tuo codice:\n")
        traceback.print_exc()
        sys.exit(1)
    if n in PARZIALI:
        print(f"\nCONTROLLO {n} SUPERATO in {time.time() - t:.0f} s: questa meta' del livello e' giusta, vai avanti. "
              f"La parola d'ordine arriva con ./studio_sac/verifica {n[:-1]}")
    else:
        print(f"\nLIVELLO {n} SUPERATO in {time.time() - t:.0f} s.  Parola d'ordine: {parola(int(n))}")


if __name__ == "__main__":
    main()
