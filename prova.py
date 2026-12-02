from sac_env import AdmittanceEnv
env = AdmittanceEnv()
o, info = env.reset(seed=5)
for k, v in info.items():
    print(f"{k:13s} {v:.4f}")
print("t_start", round(env.t_start, 3), "  forma", o.shape, o.dtype)
print("finestra", o[:3], "...  ultimi 4:", o[50:])