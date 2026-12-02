"""
Rigenera ../riferimenti.npz, i numeri attesi da ../verifica.py.
    python3 genera_riferimenti.py
hook_*: 6 s del controllore ORIGINALE di main (git archive main), senza nessuna modifica: la verifica 2 chiede che il
        tuo admittance_control.py con le manopole a 1.0 e 0.0 dia gli stessi numeri al bit.
tutto il resto: la soluzione (../soluzione/), copiata in _cantiere/ sopra i file di main.
"""
import os
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.normpath(os.path.join(HERE, "..", ".."))
SOL = os.path.normpath(os.path.join(HERE, "..", "soluzione"))
PY = os.path.expanduser("~/Scrivania/Robotics/ppo-minecraft/venv/bin/python")

HOOK = r"""
import numpy as np, sys
from admittance_control import AdmittanceSim
sim = AdmittanceSim()
while sim.data.time < 6.0:
    sim.step()
np.savez(sys.argv[1], **{"hook_" + k: np.asarray(sim.log[k]) for k in ("fmeas", "v_in", "Bd", "fn")})
"""

SOL_CODE = r"""
import numpy as np, sys
from admittance_control import AdmittanceSim
from sac_env import AdmittanceEnv
import eval_sac
R = {}
sim = AdmittanceSim()
sim.b_factor, sim.F_add = 1.2, 0.3
while sim.data.time < 4.0:
    sim.step()
R["manopole_Bd"], R["manopole_vin"] = np.asarray(sim.log["Bd"]), np.asarray(sim.log["v_in"])

env = AdmittanceEnv(v_contact=0.02)
o, info = env.reset(seed=5)
chiavi = ("v_contact", "contratto", "k_ant", "k_lat", "delay_steps", "event_rate", "event_A_max", "n_events")
R["reset_libero_info"] = np.array([info[k] for k in chiavi], dtype=float)
R["reset_libero_obs"], R["reset_libero_tstart"] = o, np.array(env.t_start)
o, info = env.reset(seed=5, options=dict(k_ant=480.0, k_lat=800.0, delay_steps=8, events_seed=7))
R["reset_obs"], R["reset_tstart"] = o, np.array(env.t_start)
out = []
for k in range(300):
    act = np.array([np.sin(k / 5) * 0.7, np.cos(k / 7) * 0.4], dtype=np.float32)
    out.append(env.step(act))
R["step_obs"] = np.array([x[0] for x in out])
R["step_rew"] = np.array([x[1] for x in out])
R["step_terms"] = np.array([[x[4][k] for k in ("c_err", "c_over", "c_osc", "c_da", "c_loss", "e_rms")] for x in out])
for nome, args in (("eval_oracolo", (None, "oracolo", "riposo medio", 11, 0, 0.02)),
                   ("eval_nominale", (None, "nominale", "riposo medio", 11, 1, 0.02)),
                   ("eval_b08", (None, "B x0.8", "riposo max", 21, 0, 0.05))):
    r = eval_sac.episodio(args)
    R[nome] = np.array([r["ret"], r["e_rms"], r["over"], r["under"]])
np.savez(sys.argv[1], **R)
"""


def gira(cartella, codice, out):
    p = os.path.join(cartella, "_genera.py")
    open(p, "w").write(codice)
    subprocess.run([PY, "_genera.py", out], cwd=cartella, check=True)
    os.remove(p)
    return dict(np.load(out))


with tempfile.TemporaryDirectory() as tmp:
    main_dir = os.path.join(tmp, "main")
    os.makedirs(main_dir)
    a = subprocess.run(["git", "-C", PROG, "archive", "main"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", main_dir], input=a, check=True)
    R = gira(main_dir, HOOK, os.path.join(tmp, "hook.npz"))
    sol_dir = os.path.join(tmp, "sol")
    shutil.copytree(main_dir, sol_dir)
    for f in os.listdir(SOL):
        if f.endswith(".py"):
            shutil.copy(os.path.join(SOL, f), sol_dir)
    R.update(gira(sol_dir, SOL_CODE, os.path.join(tmp, "sol.npz")))
dest = os.path.join(HERE, "..", "riferimenti.npz")
np.savez(dest, **R)
print("scritto", os.path.normpath(dest), {k: v.shape for k, v in R.items()})
print("reset(seed=5):", dict(zip(("v_contact", "contratto", "k_ant", "k_lat", "delay_steps", "event_rate", "event_A_max", "n_events"),
                                 np.round(R["reset_libero_info"], 5))), "t_start", float(R["reset_libero_tstart"]))
print("eval oracolo / nominale / B x0.8:", R["eval_oracolo"].round(4), R["eval_nominale"].round(4), R["eval_b08"].round(4))
