"""
Training del SAC.
    python train_sac.py --env pendulum --steps 15000          # collaudo dell'algoritmo su Pendulum-v1
    python train_sac.py --env ammettenza --steps 300000       # il nostro problema, con la V_CONTACT di sac_env.py
Salva in out_sac/ i pesi (sac_<nome>.pt) e il registro degli episodi (log_<nome>.csv). Il nome contiene V_CONTACT:
ammettenza_v2 = 2 cm/s, ammettenza_v5 = 5 cm/s, cosi' il secondo training non sovrascrive il primo.
Lo scrivi tu al livello 15, seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 15 e 16.
"""
import argparse
import csv
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from sac import SAC, ReplayBuffer


def make_env(name):
    """(ambiente, nome dei file): Pendulum-v1 e "pendulum", oppure AdmittanceEnv e "ammettenza_v2" (o _v5)."""
    # TODO
    raise NotImplementedError("LIVELLO 15: make_env")


def main():
    # TODO: opzioni, semi, ambiente, agente, memoria, registro, ciclo di gioco, salvataggi
    raise NotImplementedError("LIVELLO 15: main")


if __name__ == "__main__":
    main()
