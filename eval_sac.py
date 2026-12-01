"""
Valutazione del SAC contro le baseline, sugli stessi episodi (stesso paziente, stesso ritardo, stessi sussulti).
    python eval_sac.py out_sac/sac_ammettenza.pt
Lo scrivi tu al LIVELLO 17. Verifica: ./verifica_progetto 17.
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np
import torch

from sac import SAC
from sac_env import F_ADD_MAX, AdmittanceEnv

PAZIENTI_TEST = {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0)}  # (k_ant, k_lat)
DELAY_TEST = (1, 11, 21)
EVENTS_TEST = (0, 1, 7, 9)          # 0: nessun sussulto nella finestra; 1, 7, 9: sussulti fra 12 e 25 s
V_TEST = (0.02, 0.05)              # V_CONTACT: il valore di prof e il massimo dell'intervallo di training


POLITICHE = ("nominale", "B x0.8", "oracolo", "SAC")


def f_add_oracolo(sim, b_factor):
    """F_add che fa seguire alla sonda la pelle sotto la punta, senza ritardo: -B_d * velocita' della pelle lungo n."""
    # TODO
    raise NotImplementedError("LIVELLO 17: f_add_oracolo")


def episodio(args):
    """args = (path dei pesi, politica, nome del paziente, ritardo, seme dei sussulti, V_CONTACT). Gioca un episodio e restituisce un dict di metriche."""
    # TODO
    raise NotImplementedError("LIVELLO 17: episodio")


def main():
    # TODO: tutti gli episodi in parallelo, poi la tabella e le medie
    raise NotImplementedError("LIVELLO 17: main")


if __name__ == "__main__":
    main()
