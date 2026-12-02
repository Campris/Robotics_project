"""
Valutazione dei due training (V_CONTACT 2 e 5 cm/s) contro le baseline, sugli stessi episodi.
    python eval_sac.py
Per ogni V_CONTACT di MODELLI di cui esistono i pesi, le quattro politiche giocano gli stessi 36 episodi
(stesso paziente, stesso ritardo, stessi sussulti) con quella V_CONTACT:
    nominale   azione (0, 0): B_d = B_nom, F_add = 0   (il controllore senza SAC)
    B x0.8     azione (-1, 0): il miglior B costante della griglia del livello 7
    oracolo    B x0.8 piu' la F_add che segue esattamente la pelle: la conosce solo la simulazione (riferimento ideale)
    SAC        l'actor allenato con quella V_CONTACT, con l'azione al centro della nuvola (deterministica)
Metriche sulla forza VERA durante i 27 s dell'episodio. Alla fine il confronto fra i due training.
Lo scrivi tu al livello 17, seguendo studio_sac/guida.html. Verifica: ./studio_sac/verifica 17.
"""
import itertools
import os
from multiprocessing import Pool

import numpy as np
import torch

from sac import SAC
from sac_env import F_ADD_MAX, AdmittanceEnv

MODELLI = {0.02: "out_sac/sac_ammettenza_v2.pt", 0.05: "out_sac/sac_ammettenza_v5.pt"}   # V_CONTACT -> pesi
PAZIENTI_TEST = {"riposo min": (410.0, 620.0), "riposo medio": (485.0, 810.0), "riposo max": (560.0, 1000.0)}  # (k_ant, k_lat)
DELAY_TEST = (1, 11, 21)
EVENTS_TEST = (0, 1, 7, 9)          # 0: nessun sussulto nella finestra; 1, 7, 9: sussulti fra 12 e 25 s
POLITICHE = ("nominale", "B x0.8", "oracolo", "SAC")


def f_add_oracolo(sim, b_factor):
    """F_add che fa seguire alla sonda la pelle sotto la punta, senza ritardo: -B_d * velocita' della pelle lungo n."""
    # TODO
    raise NotImplementedError("LIVELLO 17: f_add_oracolo")


def episodio(args):
    """args = (path dei pesi, politica, nome del paziente, ritardo, seme dei sussulti, V_CONTACT). Gioca un episodio e restituisce un dict di metriche."""
    # TODO
    raise NotImplementedError("LIVELLO 17: episodio")


def medie(res, policy, vc):
    """Medie di ritorno ed errore RMS, e massimi di sopra e sotto, sugli episodi di una politica con una V_CONTACT."""
    # TODO
    raise NotImplementedError("LIVELLO 17: medie")


def main():
    # TODO: i modelli che esistono, tutti gli episodi in parallelo, la tabella, le medie, il confronto
    raise NotImplementedError("LIVELLO 17: main")


if __name__ == "__main__":
    main()
