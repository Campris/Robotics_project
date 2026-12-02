"""
Genera ../scheletri/ dalla soluzione: stesso file, riga per riga, ma il corpo di ogni funzione da scrivere diventa
    # TODO: <suggerimento>
    raise NotImplementedError("LIVELLO N: nome")
e il blocco delle costanti di sac_env.py diventa una lista di TODO. Tutto il resto (descrizione, import, intestazioni
dei livelli, firme, docstring) resta identico alla soluzione: cosi', quando hai scritto i livelli fino a N, le righe del
tuo file coincidono con i numeri di riga della guida.
    python3 genera_scheletri.py            # scrive ../scheletri/
    python3 genera_scheletri.py --progetto # e li copia anche nella cartella del progetto (SOVRASCRIVE i tuoi file)
"""
import ast
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.normpath(os.path.join(HERE, "..", "soluzione"))
OUT = os.path.normpath(os.path.join(HERE, "..", "scheletri"))
PROG = os.path.normpath(os.path.join(HERE, "..", ".."))

# (file, nome qualificato) -> (livello, suggerimento)
DA_SCRIVERE = {
    ("sac_env.py", "AdmittanceEnv.__init__"): (3, "super().__init__(); self.v_contact, self.episode_s, self.action_space, self.observation_space, self.sim = None"),
    ("sac_env.py", "AdmittanceEnv.reset"): (4, "generatore, parametri, simulazione, estrazioni, opzioni, discesa, memoria fra i passi"),
    ("sac_env.py", "AdmittanceEnv._obs"): (4, "finestra / E_SCALE, poi dF/dt, v_in, azione precedente (scalati)"),
    ("sac_env.py", "AdmittanceEnv.step"): (5, "azione -> manopole, 10 ms con la rampa, forze, finestra, reward, osservazione, fine"),
    ("sac_env.py", "AdmittanceEnv._reward"): (6, "errore, sovrappressione, derivata; cinque costi; meno la somma pesata"),
    ("sac.py", "ReplayBuffer.__init__"): (8, "self.size, self.ptr, self.full; cinque tabelle numpy float32"),
    ("sac.py", "ReplayBuffer.add"): (8, "scrivi la riga ptr, avanza ptr, gira a 0 quando e' piena"),
    ("sac.py", "ReplayBuffer.__len__"): (8, "quante righe sono gia' scritte"),
    ("sac.py", "ReplayBuffer.sample"): (8, "batch_size righe a caso fra quelle scritte, come 5 tensori torch"),
    ("sac.py", "QNet.__init__"): (9, "super().__init__(); self.net: 3 strati lineari, ReLU dopo i primi due"),
    ("sac.py", "QNet.forward"): (9, "o e a attaccati, dentro self.net"),
    ("sac.py", "Actor.__init__"): (10, "super().__init__(); corpo, due teste (mu, log_std), due buffer (scale, bias)"),
    ("sac.py", "Actor.forward"): (10, "(mu, log_std) con log_std limitato"),
    ("sac.py", "Actor.sample"): (10, "(a, logp, a_det)"),
    ("sac.py", "SAC.__init__"): (11, "actor, q1, q2, q1_t, q2_t (senza gradiente), tre ottimizzatori, log_alpha, target_entropy, gamma, rho"),
    ("sac.py", "SAC.alpha"): (11, "exp(log_alpha) come numero"),
    ("sac.py", "SAC.act"): (11, "osservazione -> tensore, azione pescata (o al centro), -> numpy"),
    ("sac.py", "SAC.aggiorna_critic"): (12, "voto giusto senza gradiente, due MSE, un passo di q_opt"),
    ("sac.py", "SAC.aggiorna_actor_e_alpha"): (13, "loss dell'actor, un passo; loss di alpha, un passo"),
    ("sac.py", "SAC.aggiorna_target"): (14, "soft update dei due target"),
    ("sac.py", "SAC.update"): (14, "pesca, critic, actor e alpha, target"),
    ("sac.py", "SAC.save"): (14, "torch.save di un dict con i pesi e log_alpha"),
    ("sac.py", "SAC.load"): (14, "il contrario di save"),
    ("train_sac.py", "make_env"): (15, None),
    ("train_sac.py", "main"): (15, "opzioni, semi, ambiente, agente, memoria, registro, ciclo di gioco, salvataggi"),
    ("eval_sac.py", "f_add_oracolo"): (17, None),
    ("eval_sac.py", "episodio"): (17, None),
    ("eval_sac.py", "medie"): (17, None),
    ("eval_sac.py", "main"): (17, "i modelli che esistono, tutti gli episodi in parallelo, la tabella, le medie, il confronto"),
}
COSTANTI = ("sac_env.py", "# ===================================================================== LIVELLO 3: le costanti",
            ["# TODO: V_CONTACT, SCAN_LINE, EPISODE_S, N_SIM, N_WIN                         (il problema)",
             "# TODO: B_RANGE, F_ADD_MAX                                                   (l'azione)",
             "# TODO: E_SCALE, DFDT_SCALE, V_SCALE                                         (scale dell'osservazione)",
             "# TODO: R_E_SCALE, R_DFDT_SCALE, W_ERR, W_OVER, W_OSC, W_DA, W_LOSS, F_LOSS   (reward)"])


def funzioni(tree):
    """(nome qualificato, nodo) di ogni funzione di primo e secondo livello."""
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            yield n.name, n
        elif isinstance(n, ast.ClassDef):
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    yield f"{n.name}.{m.name}", m


def scheletro(f):
    src = open(os.path.join(SOL, f), encoding="utf-8").read()
    L = src.split("\n")
    tagli = []                                   # (riga iniziale, riga finale, righe nuove), 1-based inclusive
    usati = set()
    for nome, nodo in funzioni(ast.parse(src)):
        if (f, nome) not in DA_SCRIVERE:
            continue
        usati.add(nome)
        livello, hint = DA_SCRIVERE[(f, nome)]
        corpo = nodo.body
        if isinstance(corpo[0], ast.Expr) and isinstance(corpo[0].value, ast.Constant) and isinstance(corpo[0].value.value, str):
            corpo = corpo[1:]                    # la docstring resta
        a, b = corpo[0].lineno, nodo.end_lineno
        ind = " " * corpo[0].col_offset
        nuove = ([ind + "# TODO" + (f": {hint}" if hint else "")] +
                 [ind + f'raise NotImplementedError("LIVELLO {livello}: {nome}")'])
        tagli.append((a, b, nuove))
    mancano = {n for (ff, n) in DA_SCRIVERE if ff == f} - usati
    if mancano:
        sys.exit(f"{f}: non trovo {mancano}")
    if f == COSTANTI[0]:
        i = L.index(COSTANTI[1]) + 1             # 0-based: prima riga dopo l'intestazione
        j = next(k for k in range(i, len(L)) if L[k].startswith("class "))
        while not L[j - 1].strip():
            j -= 1
        tagli.append((i + 1, j, COSTANTI[2]))
    for a, b, nuove in sorted(tagli, reverse=True):
        L[a - 1:b] = nuove
    return "\n".join(L)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in ("sac_env.py", "sac.py", "train_sac.py", "eval_sac.py"):
        s = scheletro(f)
        compile(s, f, "exec")
        open(os.path.join(OUT, f), "w", encoding="utf-8").write(s)
        print(f"scheletri/{f}: {len(s.splitlines())} righe")
        if "--progetto" in sys.argv:
            shutil.copy(os.path.join(OUT, f), os.path.join(PROG, f))
            print(f"  copiato in {PROG}/{f}")
