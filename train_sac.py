"""
Training del SAC.
    python train_sac.py --env pendulum --steps 20000          # collaudo dell'algoritmo su Pendulum-v1
    python train_sac.py --env ammettenza --steps 300000       # il nostro problema
Salva in --out (default out_sac/): i pesi (sac_<env>.pt) e il registro degli episodi (log_<env>.csv).
Lo scrivi tu al LIVELLO 15. Verifica: ./verifica_progetto 15 e 16.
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
    # TODO: Pendulum-v1 oppure AdmittanceEnv
    raise NotImplementedError("LIVELLO 15: make_env")


def main():
    # TODO: opzioni, semi, ambiente, agente, memoria, registro, ciclo di gioco, salvataggi
    raise NotImplementedError("LIVELLO 15: main")


if __name__ == "__main__":
    main()
