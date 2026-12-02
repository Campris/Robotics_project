from sac_env import AdmittanceEnv
env = AdmittanceEnv()
print(env.action_space)
print(env.observation_space.shape, env.observation_space.dtype)
print(env.v_contact, env.episode_s, env.sim)
print(AdmittanceEnv(v_contact=0.05).v_contact)
env.action_space.seed(0)
print(env.action_space.sample())

