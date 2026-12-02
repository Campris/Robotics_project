import re
import warnings
from gymnasium.utils.env_checker import check_env
from sac_env import AdmittanceEnv
with warnings.catch_warnings(record=True) as avvisi:
    warnings.simplefilter("always")
    check_env(AdmittanceEnv(), skip_render_check=True)
for a in avvisi:
    print("avviso:", re.sub(r"\x1b\[[0-9;]*m", "", str(a.message))[:110])
print("check_env: nessun errore")