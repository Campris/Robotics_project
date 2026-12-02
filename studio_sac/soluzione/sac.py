"""
SAC (Soft Actor-Critic) con twin critic, reti target con soft update e temperatura alpha automatica.
Sul modello di CleanRL sac_continuous_action.py e di Spinning Up. Nomi come nella Scuola del SAC.
Lo scrivi tu, un livello alla volta (dall'8 al 14), seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 8 ... 14.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


# ===================================================================== LIVELLO 8: la memoria
class ReplayBuffer:
    """Memoria circolare di transizioni (o, a, r, o2, d)."""

    def __init__(self, obs_dim, act_dim, size=1_000_000):
        self.size, self.ptr, self.full = size, 0, False
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros((size, 1), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)

    def add(self, o, a, r, o2, d):
        self.obs[self.ptr], self.act[self.ptr], self.rew[self.ptr] = o, a, r
        self.next_obs[self.ptr], self.done[self.ptr] = o2, d
        self.ptr += 1
        if self.ptr == self.size:
            self.ptr, self.full = 0, True

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, batch_size):
        idx = np.random.randint(0, len(self), size=batch_size)
        return tuple(torch.as_tensor(x[idx]) for x in (self.obs, self.act, self.rew, self.next_obs, self.done))


# ===================================================================== LIVELLO 9: il critic
class QNet(nn.Module):
    """Critic: (o, a) -> Q(o, a), forma (B, 1)."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, o, a):
        return self.net(torch.cat([o, a], dim=-1))


# ===================================================================== LIVELLO 10: l'actor
class Actor(nn.Module):
    """Policy gaussiana schiacciata dalla tanh nel range dell'azione."""

    def __init__(self, obs_dim, act_dim, act_low, act_high, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.register_buffer("scale", torch.as_tensor((act_high - act_low) / 2.0, dtype=torch.float32))
        self.register_buffer("bias", torch.as_tensor((act_high + act_low) / 2.0, dtype=torch.float32))

    def forward(self, o):
        h = self.body(o)
        return self.mu(h), torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, o):
        mu, log_std = self(o)
        normal = torch.distributions.Normal(mu, log_std.exp())
        u = normal.rsample()
        y = torch.tanh(u)
        a = y * self.scale + self.bias
        logp = normal.log_prob(u) - torch.log(self.scale * (1.0 - y.pow(2)) + 1e-6)
        logp = logp.sum(dim=-1, keepdim=True)
        a_det = torch.tanh(mu) * self.scale + self.bias
        return a, logp, a_det


# ===================================================================== LIVELLO 11: l'agente
class SAC:
    def __init__(self, obs_dim, act_dim, act_low, act_high, gamma=0.99, rho=0.005,
                 lr_q=1e-3, lr_pi=3e-4, lr_alpha=1e-3, hidden=256):
        self.actor = Actor(obs_dim, act_dim, act_low, act_high, hidden)
        self.q1 = QNet(obs_dim, act_dim, hidden)
        self.q2 = QNet(obs_dim, act_dim, hidden)
        self.q1_t = copy.deepcopy(self.q1)
        self.q2_t = copy.deepcopy(self.q2)
        for p in list(self.q1_t.parameters()) + list(self.q2_t.parameters()):
            p.requires_grad_(False)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr_q)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_pi)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr_alpha)
        self.target_entropy = -float(act_dim)
        self.gamma, self.rho = gamma, rho

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    @torch.no_grad()
    def act(self, o, deterministic=False):
        o = torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)
        a, _, a_det = self.actor.sample(o)
        return (a_det if deterministic else a)[0].numpy()

    # ================================================================= LIVELLO 12
    def aggiorna_critic(self, o, a, r, o2, d):
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(o2)
            q_next = torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2)) - self.alpha * logp2
            y = r + self.gamma * (1.0 - d) * q_next
        loss = F.mse_loss(self.q1(o, a), y) + F.mse_loss(self.q2(o, a), y)
        self.q_opt.zero_grad()
        loss.backward()
        self.q_opt.step()
        return loss.item()

    # ================================================================= LIVELLO 13
    def aggiorna_actor_e_alpha(self, o):
        a, logp, _ = self.actor.sample(o)
        q = torch.min(self.q1(o, a), self.q2(o, a))
        loss_pi = (self.alpha * logp - q).mean()
        self.pi_opt.zero_grad()
        loss_pi.backward()
        self.pi_opt.step()

        loss_alpha = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.a_opt.zero_grad()
        loss_alpha.backward()
        self.a_opt.step()
        return loss_pi.item(), self.alpha

    # ================================================================= LIVELLO 14
    @torch.no_grad()
    def aggiorna_target(self):
        for net, net_t in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
            for p, p_t in zip(net.parameters(), net_t.parameters()):
                p_t.mul_(1.0 - self.rho).add_(self.rho * p)

    def update(self, buf, batch_size=256):
        o, a, r, o2, d = buf.sample(batch_size)
        loss_q = self.aggiorna_critic(o, a, r, o2, d)
        loss_pi, alpha = self.aggiorna_actor_e_alpha(o)
        self.aggiorna_target()
        return loss_q, loss_pi, alpha

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                        q1_t=self.q1_t.state_dict(), q2_t=self.q2_t.state_dict(), log_alpha=self.log_alpha.detach()),
                   path)

    def load(self, path):
        sd = torch.load(path)
        self.actor.load_state_dict(sd["actor"])
        for k in ("q1", "q2", "q1_t", "q2_t"):
            getattr(self, k).load_state_dict(sd[k])
        with torch.no_grad():
            self.log_alpha.copy_(sd["log_alpha"])
