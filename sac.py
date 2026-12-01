"""
SAC (Soft Actor-Critic) con twin critic, reti target con soft update e temperatura alpha automatica.
Lo scrivi tu, un livello alla volta (dall'8 al 14). Verifica: ./verifica_progetto 8, 9, ...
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
        # TODO: self.size, self.ptr, self.full; cinque tabelle numpy float32
        raise NotImplementedError("LIVELLO 8: ReplayBuffer.__init__")

    def add(self, o, a, r, o2, d):
        # TODO
        raise NotImplementedError("LIVELLO 8: ReplayBuffer.add")

    def __len__(self):
        # TODO: quante righe sono gia' scritte
        raise NotImplementedError("LIVELLO 8: ReplayBuffer.__len__")

    def sample(self, batch_size):
        # TODO: batch_size righe a caso fra quelle scritte, come 5 tensori torch
        raise NotImplementedError("LIVELLO 8: ReplayBuffer.sample")


# ===================================================================== LIVELLO 9: il critic
class QNet(nn.Module):
    """Critic: (o, a) -> Q(o, a), forma (B, 1)."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        # TODO
        raise NotImplementedError("LIVELLO 9: QNet.__init__")

    def forward(self, o, a):
        # TODO
        raise NotImplementedError("LIVELLO 9: QNet.forward")


# ===================================================================== LIVELLO 10: l'actor
class Actor(nn.Module):
    """Policy gaussiana schiacciata dalla tanh nel range dell'azione."""

    def __init__(self, obs_dim, act_dim, act_low, act_high, hidden=256):
        super().__init__()
        # TODO: corpo, due teste (mu, log_std), due buffer (scale, bias)
        raise NotImplementedError("LIVELLO 10: Actor.__init__")

    def forward(self, o):
        # TODO: (mu, log_std) con log_std limitato
        raise NotImplementedError("LIVELLO 10: Actor.forward")

    def sample(self, o):
        # TODO: (a, logp, a_det)
        raise NotImplementedError("LIVELLO 10: Actor.sample")


# ===================================================================== LIVELLO 11: l'agente
class SAC:
    def __init__(self, obs_dim, act_dim, act_low, act_high, gamma=0.99, rho=0.005,
                 lr_q=1e-3, lr_pi=3e-4, lr_alpha=1e-3, hidden=256):
        # TODO: actor, q1, q2, q1_t, q2_t (senza gradiente), tre ottimizzatori, log_alpha, target_entropy, gamma, rho
        raise NotImplementedError("LIVELLO 11: SAC.__init__")

    @property
    def alpha(self):
        # TODO
        raise NotImplementedError("LIVELLO 11: SAC.alpha")

    @torch.no_grad()
    def act(self, o, deterministic=False):
        # TODO
        raise NotImplementedError("LIVELLO 11: SAC.act")

    # ================================================================= LIVELLO 12
    def aggiorna_critic(self, o, a, r, o2, d):
        # TODO
        raise NotImplementedError("LIVELLO 12: SAC.aggiorna_critic")

    # ================================================================= LIVELLO 13
    def aggiorna_actor_e_alpha(self, o):
        # TODO
        raise NotImplementedError("LIVELLO 13: SAC.aggiorna_actor_e_alpha")

    # ================================================================= LIVELLO 14
    @torch.no_grad()
    def aggiorna_target(self):
        # TODO
        raise NotImplementedError("LIVELLO 14: SAC.aggiorna_target")

    def update(self, buf, batch_size=256):
        # TODO
        raise NotImplementedError("LIVELLO 14: SAC.update")

    def save(self, path):
        # TODO
        raise NotImplementedError("LIVELLO 14: SAC.save")

    def load(self, path):
        # TODO
        raise NotImplementedError("LIVELLO 14: SAC.load")
