# Parte 0 (il quadro) e parte A (l'ambiente, sac_env.py) della guida «Costruiamo il SAC».
import json
import os

from dsl import K, S, SR, cap, html, leggi, parte, prova, scrivi, t, verifica

E = "sac_env.py"
_M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "misure.json"), encoding="utf-8"))
_R = {(r["nome"], r["aB"], r["vc"]): r for r in _M["res"]}


def _n(x, d=3):
    return f"{x:.{d}f}".replace("-", "−")


def tabella_costi():
    righe = [("costi:B x0.8 riposo medio 1 ms", -1.0, "B ×0.8, paziente medio a riposo, 1 ms"),
             ("costi:B x1 riposo medio 1 ms", 0.0, "B ×1, paziente medio a riposo, 1 ms"),
             ("costi:B x0.8 contratto 1900 11 ms", -1.0, "B ×0.8, addome contratto 1.9 N/mm, 11 ms"),
             ("costi:casuali riposo medio 11 ms", 0.0, "azioni a caso, paziente medio a riposo, 11 ms")]
    h = ("<div class='tabw'><table class='tab'><tr><th>politica</th><th>c_err</th><th>c_over</th><th>c_osc</th>"
         "<th>c_da</th><th>c_loss</th></tr>")
    for k, aB, nome in righe:
        h += f"<tr><td>{nome}</td>" + "".join(f"<td class='num'>{_n(x)}</td>" for x in _R[(k, aB, 0.02)]["terms"]) + "</tr>"
    return h + "</table></div>"


def tabella_muro():
    h = ("<div class='tabw'><table class='tab'><tr><th>tessuto (uniforme)</th><th>ritardo</th><th>B ×0.8</th><th>B ×1</th>"
         "<th>B ×1.2</th></tr>")
    for k, nome in ((485, "a riposo, 485 N/m"), (1600, "contratto, 1600 N/m"), (1900, "contratto, 1900 N/m"),
                    (2200, "contratto, 2200 N/m")):
        for d in (11, 16, 21):
            if (f"muro:{k}:{d}", -1.0, 0.02) not in _R:
                continue
            cel = []
            for aB in (-1.0, 0.0, 1.0):
                r = _R[(f"muro:{k}:{d}", aB, 0.02)]
                osc = r["osc"] > 100
                cel.append(f"<td class='num'>{'<b>' if osc else ''}{_n(r['erms'])} N{' oscilla</b>' if osc else ''}</td>")
            h += f"<tr><td>{nome}</td><td class='num'>{d} ms</td>" + "".join(cel) + "</tr>"
    return h + "</table></div>"


# =====================================================================================================================
cap("quadro", "", "Il quadro: chi fa cosa, e quando", "la risposta sullo scheletro, i file, il giro del training, "
    "un episodio nel tempo", corto="Il quadro")
t("""
<h3>Lo scheletro: rifarlo da zero o no?</h3>
<p>Riscriverlo a mano partendo da un file vuoto ti insegnerebbe poco: sono una ventina di righe di <code>class</code> e
<code>def</code>, e finiresti per copiarle. Quello che ti manca non è la battitura, è il <b>perché</b>: chi impone ogni riga, chi la
chiama, cosa deve restituire. Se sai rispondere a queste tre domande, lo scheletro è tuo come se l'avessi scritto tu.</p>
<p>Quindi gli scheletri restano, ma prima di riempirli li smontiamo. Il capitolo <a href="#scheletro-env">Lo scheletro di
sac_env.py</a> ricava ogni metodo dalle regole di Gymnasium; il capitolo <a href="#sac-mappa">Il SAC sul tuo codice</a> ricava ogni
pezzo di <code>sac.py</code> dalle equazioni. Da lì in poi scrivi tu, poche righe alla volta, e provi ogni pezzo appena scritto.</p>

<h3>I file, e perché separati</h3>
""")
html("""<div class="tabw"><table class="tab">
<tr><th>file</th><th>cosa contiene</th><th>cosa conosce</th><th>cosa non conosce</th></tr>
<tr><td><code>sac_env.py</code></td><td>l'ambiente <code>AdmittanceEnv</code>: il tuo simulatore visto da un agente</td><td>MuJoCo, l'ammettenza, il paziente, le forze</td><td>le reti neurali</td></tr>
<tr><td><code>sac.py</code></td><td>l'agente: memoria, critic, actor, le tre loss</td><td>PyTorch e la matematica del SAC</td><td>il robot: vede solo vettori di numeri</td></tr>
<tr><td><code>train_sac.py</code></td><td>il ciclo che fa parlare i due</td><td>i nomi dei metodi dei due file sopra</td><td>la fisica e le equazioni</td></tr>
<tr><td><code>prova_sac.py</code>, <code>confronto_sac.py</code></td><td>l'esame, dopo il training: lo stesso episodio con l'ammettenza sola e con l'actor</td><td>l'ambiente e l'actor allenato</td><td>come si allena</td></tr>
</table></div>""")
t("""
<p>La separazione serve a collaudare un pezzo alla volta. L'ambiente lo provi con azioni fisse (livello 7), senza una riga di
PyTorch. L'agente lo provi su Pendulum (livello 15), senza MuJoCo. Quando metti insieme i due, se il training non impara sai già che
ognuno dei pezzi, da solo, funziona.</p>

<h3>Il giro: chi chiama chi</h3>
<p>Questo è <b>tutto</b> il training, letto dall'alto in basso. Il file al centro comanda; gli altri due rispondono.</p>
""")
html("""<div class="sq">
<div class="h">sac_env.py · il mondo</div><div class="h mid">train_sac.py · il ciclo</div><div class="h">sac.py · l'agente</div>
<div class="c">restituisce la prima osservazione <code>o</code> e <code>info</code></div><div class="c mid"><span class="fr">◀ env.reset(seed=0)</span></div><div class="c"></div>
<div class="c"></div><div class="c mid"><span class="fr">agent.act(o) ▶</span></div><div class="c">restituisce l'azione <code>a</code>: 2 numeri</div>
<div class="c">fa 10 ms di simulazione, restituisce <code>o2, r, terminated, truncated, info</code></div><div class="c mid"><span class="fr">◀ env.step(a)</span></div><div class="c"></div>
<div class="c"></div><div class="c mid"><span class="fr">buf.add(o, a, r, o2, d) ▶</span></div><div class="c">la memoria scrive una riga</div>
<div class="c"></div><div class="c mid"><span class="fr">agent.update(buf) ▶</span></div><div class="c">pesca 256 righe, aggiorna critic, actor, α e target</div>
<div class="c last" style="grid-column:1/-1"><span class="ret"><code>o = o2</code>; se l'episodio è finito, <code>o, info = env.reset()</code>. Si ripete 300 000 volte.</span></div>
</div>""")
t("""
<p>Ogni metodo pubblico degli scheletri è una freccia di questa figura: <code>reset</code> e <code>step</code> sono le frecce verso
l'ambiente, <code>act</code> e <code>update</code> quelle verso l'agente, <code>add</code> la memoria. Tutti gli altri metodi
(<code>_obs</code>, <code>_reward</code>, <code>aggiorna_critic</code>, ...) sono pezzi interni di quelle frecce.</p>

<h3>Un episodio nel tempo</h3>
<p>Ci sono tre orologi, ed è bene non confonderli:</p>
<ul>
<li><b>il millisecondo</b>: una chiamata a <code>sim.step()</code>, il controllore di <code>prof</code> a 1 kHz, come prima;</li>
<li><b>il passo di policy</b>, 10 ms: una chiamata a <code>env.step(a)</code>. L'actor decide 100 volte al secondo e, fra una decisione
e l'altra, il controllore gira 10 volte con le stesse manopole;</li>
<li><b>l'episodio</b>: la discesa con il controllore normale, poi 27 s di scansione sulla diagonale, cioè 2700 passi di policy.</li>
</ul>
""")
html("""<figure class="tempo">
<div class="tbar"><div class="tb-d" style="flex:5.7">reset: discesa</div><div class="tb-s" style="flex:27">il SAC agisce: 2700 passi di policy da 10 ms = 27 s</div></div>
<div style="position:relative;height:18px;font:12px 'JetBrains Mono',monospace;color:var(--mut);margin-top:4px">
<span style="position:absolute;left:0">0 s</span><span style="position:absolute;left:17.4%;transform:translateX(-50%)">≈ 5.7 s</span><span style="position:absolute;right:0">≈ 32.7 s</span></div>
<p class="cap-fig">Un episodio in tempo simulato. La discesa è del controllore di <code>prof</code>, con le manopole a riposo; il SAC
comincia quando parte la scansione. In tempo reale: circa 1.4 s per il <code>reset</code> e circa 6 s per i 2700 passi, senza contare
gli aggiornamenti delle reti.</p>
<div class="zoom">
<div style="height:10%"><span>0.1</span></div><div style="height:20%"><span>0.2</span></div><div style="height:30%"><span>0.3</span></div><div style="height:40%"><span>0.4</span></div><div style="height:50%"><span>0.5</span></div><div style="height:60%"><span>0.6</span></div><div style="height:70%"><span>0.7</span></div><div style="height:80%"><span>0.8</span></div><div style="height:90%"><span>0.9</span></div><div style="height:100%"><span>1.0 N</span></div>
</div>
<div class="zl"><span>1 ms</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span><span>8</span><span>9</span><span>10</span></div>
<p class="cap-fig">Dentro un passo di policy: se l'actor porta la forza aggiunta da 0 a 1 N, <code>F_add</code> sale a rampa in 10 ms,
un decimo per millisecondo. Lo smorzamento invece cambia subito e resta fermo per i 10 ms.</p>
</figure>""")
t("""
<h3>Come si legge questa guida</h3>
<ul>
<li>Nei blocchi di codice le righe <b>verdi</b> sono quelle da scrivere, le <b>grigie</b> ci sono già e servono a trovare il punto,
le <b>rosse barrate</b> sono da cancellare. Il numero a sinistra è la riga del <b>tuo</b> file in quel momento: in VS Code ci arrivi
con Ctrl+G.</li>
<li>Sotto ogni blocco c'è la spiegazione di ogni riga nuova: cosa fa, perché, e quando gira.</li>
<li>Le prove si salvano come <code>prova.py</code> nella cartella del progetto e si lanciano con <code>$PY prova.py</code>, dopo aver
scritto una volta nel terminale <code>export PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python</code> (l'unico Python con MuJoCo,
PyTorch e Gymnasium). L'uscita mostrata è quella vera, ottenuta sul codice com'è in quel punto della guida.</li>
<li>Alla fine di ogni capitolo con un numero di livello: la verifica e il commit.</li>
</ul>
""")

# =====================================================================================================================
parte("parte-A", "L'ambiente", "<code>sac_env.py</code>: l'adattatore fra il tuo simulatore e qualunque agente. Prima impari le "
      "regole su un ambiente già fatto, poi leggi lo scheletro, poi lo riempi in quattro capitoli e lo collaudi nel quinto.")

cap("gymnasium", "", "Cos'è un ambiente: Gymnasium dal vivo", "prima di scriverne uno, ne usi uno già fatto: Pendulum",
    corto="Gymnasium")
t("""
<p>Un agente di reinforcement learning non sa niente del mondo. Sa solo tre cose: ricevere un vettore di numeri (l'osservazione),
restituire un vettore di numeri (l'azione), ricevere un voto (la reward). Gymnasium è la libreria che fissa le regole di questo
scambio, uguali per ogni problema. È per questo che lo stesso SAC funziona su un pendolo e sul tuo controllore di ammettenza: cambia
l'ambiente, le regole no.</p>
<p>Il modo più veloce per capire le regole è usare un ambiente che esiste già. <b>Pendulum-v1</b> è un pendolo da portare e tenere in
piedi con una coppia limitata. Quattro prove, una regola per volta.</p>
<h3>1. Gli spazi: che forma hanno i numeri</h3>
""")
prova("""import gymnasium as gym
env = gym.make("Pendulum-v1")
print(env.observation_space)
print(env.action_space)""", nota="""Due <b>spazi</b>. <code>Box(basso, alto, forma, tipo)</code> descrive un vettore di numeri reali.
L'osservazione di Pendulum sono 3 numeri: cos θ, sin θ e la velocità angolare θ̇ (limitata a ±8 rad/s). L'azione è 1 numero: la coppia,
fra −2 e 2 N·m. L'agente non sa altro del pendolo: sa che riceve 3 numeri e ne deve dare 1. Da queste due forme costruirà le sue reti.""")
t("<h3>2. reset: comincia un episodio</h3>")
prova("""import gymnasium as gym
env = gym.make("Pendulum-v1")
o, info = env.reset(seed=0)
print(o, info)
o, info = env.reset(seed=0)
print(o, info)
o, info = env.reset()
print(o)""", nota="""<code>reset</code> rimette il mondo in una condizione iniziale e restituisce <b>due</b> cose: la prima osservazione e un
dizionario <code>info</code> (qui vuoto; il tuo ci metterà il paziente estratto). Con lo stesso <code>seed</code> esce lo stesso
pendolo: l'episodio è riproducibile. Senza seed, la sequenza casuale continua da dove era: un pendolo diverso.""")
t("<h3>3. step: un passo</h3>")
prova("""import gymnasium as gym
import numpy as np
env = gym.make("Pendulum-v1")
o, info = env.reset(seed=0)
o2, r, terminated, truncated, info = env.step(np.array([1.0], dtype=np.float32))
print(o2)
print(r, terminated, truncated, info)""", nota="""<code>step(azione)</code> applica l'azione, fa avanzare il mondo di un passo (per
Pendulum 50 ms) e restituisce <b>cinque</b> cose: la nuova osservazione, la reward, <code>terminated</code>, <code>truncated</code>,
<code>info</code>. La reward di Pendulum è −(θ² + 0.1·θ̇² + 0.001·u²): sempre ≤ 0, vale 0 solo col pendolo dritto e fermo. La tua sarà
fatta allo stesso modo: meno un costo.""")
t("<h3>4. Il giro completo, e quando finisce</h3>")
prova("""import gymnasium as gym
env = gym.make("Pendulum-v1")
print(env)
env.action_space.seed(0)
o, info = env.reset(seed=0)
passi, ritorno = 0, 0.0
while True:
    a = env.action_space.sample()
    o, r, terminated, truncated, info = env.step(a)
    passi += 1
    ritorno += r
    if terminated or truncated:
        break
print(passi, terminated, truncated, round(ritorno, 1))""", nota="""Questo ciclo è già, in piccolo, il giro della figura del
quadro: <code>reset</code>, poi <code>step</code> finché l'episodio non finisce. <code>env.action_space.sample()</code> pesca
un'azione a caso dentro lo spazio: è quello che farà il tuo training nei primi 10 000 passi. Il <b>ritorno</b> è la somma delle reward
di un episodio: il numero che il SAC cerca di rendere grande.""")
t("""
<p>L'episodio è finito dopo 200 passi con <code>truncated = True</code> e <code>terminated = False</code>. La differenza è importante
e la ritroverai nel training:</p>
<ul>
<li><b>terminated</b>: l'episodio è finito per un motivo del problema (il robot è caduto, la partita è persa). Da lì in poi non c'è
futuro, e il critic non deve contare reward dopo quel passo.</li>
<li><b>truncated</b>: è finito il tempo che abbiamo deciso di guardare. Il futuro c'era, abbiamo solo smesso di simularlo. La prima
riga stampata, <code>TimeLimit&lt;...&gt;</code>, è proprio l'involucro che tronca Pendulum a 200 passi.</li>
</ul>
<p>Pendulum non termina mai: tronca. Il tuo ambiente farà lo stesso, dopo 2700 passi.</p>
<h3>Da Pendulum al tuo ambiente</h3>
""")
html("""<div class="tabw"><table class="tab">
<tr><th></th><th>Pendulum-v1</th><th>AdmittanceEnv</th></tr>
<tr><td>osservazione</td><td>3 numeri: cos θ, sin θ, θ̇</td><td>54 numeri: gli ultimi 50 errori di forza misurati (mezzo secondo), dF/dt, v_in, le due azioni del passo prima</td></tr>
<tr><td>azione</td><td>1 numero: la coppia, in [−2, 2] N·m</td><td>2 numeri in [−1, 1]: a_B (smorzamento) e a_F (forza aggiunta)</td></tr>
<tr><td>un passo</td><td>50 ms di pendolo</td><td>10 ms: 10 passi del tuo simulatore</td></tr>
<tr><td>reward</td><td>−(θ² + 0.1·θ̇² + 0.001·u²)</td><td>−(somma pesata di 5 costi, calcolati sulla forza vera)</td></tr>
<tr><td>reset</td><td>il pendolo in una posizione a caso</td><td>paziente, ritardo e sussulti a caso; la sonda scende fino a quando parte la scansione</td></tr>
<tr><td>fine</td><td>truncated dopo 200 passi; terminated mai</td><td>truncated dopo 2700 passi (27 s); terminated mai</td></tr>
</table></div>""")
t("""
<p>Tutto quello che scriverai in <code>sac_env.py</code> serve a riempire la colonna di destra rispettando le regole che hai appena
visto. Eccole, in una riga ciascuna. Torneranno in ogni capitolo della parte A.</p>
<ol>
<li>la classe eredita da <code>gym.Env</code>;</li>
<li>nel costruttore dichiara <code>action_space</code> e <code>observation_space</code>;</li>
<li><code>reset(seed=None, options=None)</code> restituisce <code>(osservazione, info)</code>;</li>
<li><code>step(azione)</code> restituisce <code>(osservazione, reward, terminated, truncated, info)</code>;</li>
<li>ogni osservazione ha la forma e il tipo dichiarati nel suo spazio.</li>
</ol>
""")

# =====================================================================================================================
cap("scheletro-env", "", "Lo scheletro di sac_env.py, riga per riga", "perché ogni riga è lì: chi la impone, chi la chiama, cosa "
    "restituisce", corto="Scheletro")
t("""<p>Apri <code>sac_env.py</code>. In questo capitolo non scrivi niente: lo leggi come se l'avessi scritto tu, partendo dalle cinque
regole. Alla fine saprai perché ci sono proprio questi metodi, in quest'ordine.</p>""")
leggi(E, 1, 12)
t("""<p>La docstring del modulo è il <b>contratto</b> del file, scritto prima del codice: cosa vede l'actor, che azioni ha, su cosa si
calcola la reward, e che la V_CONTACT è la stessa per tutto un training. Quando non ricordi cosa deve fare un pezzo, torna qui.</p>""")
leggi(E, "from collections import deque", "from tissue import", [
    ("from collections import deque", "La <code>deque</code> è una coda a lunghezza fissa: quando è piena e aggiungi un elemento, il più "
     "vecchio esce dall'altra parte. Sarà la finestra degli ultimi 50 errori di forza (in <code>reset</code> e <code>step</code>)."),
    ("import gymnasium as gym", "Gymnasium: serve per la regola 1, ereditare da <code>gym.Env</code>."),
    ("import numpy as np", "numpy: ogni osservazione e ogni azione è un array numpy."),
    ("from gymnasium import spaces", "Il modulo degli spazi, per la regola 2: userai <code>spaces.Box</code>, come in Pendulum."),
    ("from admittance_control import", "Il tuo simulatore: i parametri del controllore (<code>F_DES</code>, <code>V_CONTACT</code>, il "
     "percorso) e la simulazione, con le due manopole che hai aggiunto al livello 2."),
    ("from ft_sensor import", "La funzione di <code>prof</code> che estrae il ritardo di un episodio e lo mette nella coda del sensore."),
    ("from tissue import", "Il paziente: la probabilità di un addome contratto, la mappa e la funzione che la estrae (il tuo livello 2), "
     "e la funzione di <code>prof</code> che estrae i sussulti."),
])
t("""<p>Nota cosa <b>non</b> c'è: nessuna formula fisica. Tutta la fisica è nei file di <code>prof</code> e nel tuo livello 2;
l'ambiente si limita a chiamarla. Se un giorno cambi un intervallo in <code>tissue.py</code>, il training lo vede senza toccare
questo file.</p>""")
leggi(E, "LIVELLO 3: le costanti", "TODO: R_E_SCALE", [
    ("LIVELLO 3: le costanti", "Qui andranno tutte le scelte numeriche del problema, in un posto solo e in quattro gruppi. Non le "
     "scrivi tutte adesso: ognuna arriva nel capitolo in cui serve, e prende il posto della sua riga <code>TODO</code>."),
])
leggi(E, "class AdmittanceEnv(gym.Env):", 'metadata = {"render_modes": []}', [
    ("class AdmittanceEnv(gym.Env):", "<b>Regola 1.</b> La classe eredita da <code>gym.Env</code>: riceve già fatto tutto quello che "
     "Gymnasium si aspetta, per esempio il generatore casuale <code>self.np_random</code> e la gestione del <code>seed</code>. Noi "
     "aggiungiamo solo il nostro."),
    ("metadata", "Un dizionario che Gymnasium legge per sapere se l'ambiente sa disegnarsi. Il nostro no: per guardare il robot c'è il "
     "viewer di <code>run_admittance.py</code>."),
])
leggi(E, "def __init__(self, v_contact=V_CONTACT", 'raise NotImplementedError("LIVELLO 3', [
    ("def __init__", "<b>Regola 2.</b> Il costruttore dichiarerà i due spazi. Ha due argomenti con un default preso dalle costanti: "
     "<code>AdmittanceEnv()</code> usa la V_CONTACT scritta in cima al file, <code>AdmittanceEnv(v_contact=0.05)</code> ne usa "
     "un'altra senza toccare il file (lo farà la valutazione)."),
    ("TODO: super().__init__()", "Il commento elenca cosa ci andrà: il capitolo del livello 3."),
    ('raise NotImplementedError("LIVELLO 3', "Un segnaposto: se qualcuno chiama il costruttore prima che tu l'abbia scritto, il "
     "programma si ferma con un messaggio che dice cosa manca, invece di andare avanti con un oggetto a metà."),
])
leggi(E, "def reset(self, seed=None, options=None):", 'raise NotImplementedError("LIVELLO 4: AdmittanceEnv.reset")', [
    ("def reset(self, seed=None, options=None):", "<b>Regola 3.</b> Nome e argomenti sono imposti: <code>train_sac.py</code> chiamerà "
     "<code>env.reset(seed=0)</code> e <code>check_env</code> chiamerà <code>env.reset(seed=..., options=...)</code>. Se li chiamassi "
     "diversamente, nessuno dei due funzionerebbe."),
    (("Nuovo paziente", "Restituisce (osservazione, info)"), "Cosa farà, e cosa restituisce: le due cose della regola 3. Le "
     "<code>options</code> sono nostre: per la valutazione serve poter fissare a mano paziente, ritardo e sussulti."),
])
leggi(E, "def _obs(self, dfdt):", 'raise NotImplementedError("LIVELLO 4: AdmittanceEnv._obs")', [
    ("def _obs(self, dfdt):", "Questo non è imposto da Gymnasium: è nostro. Il trattino basso davanti al nome è una convenzione che "
     "dice «uso interno»: nessuno da fuori lo chiama. Esiste perché <b>due</b> metodi devono costruire l'osservazione, "
     "<code>reset</code> e <code>step</code>: la scrivi una volta sola, così non possono mai essere diverse."),
    ("Vettore di N_WIN + 4", "I 54 numeri: la regola 5 dice che hanno sempre forma e tipo dello spazio."),
])
leggi(E, "def step(self, action):", 'raise NotImplementedError("LIVELLO 5: AdmittanceEnv.step")', [
    ("def step(self, action):", "<b>Regola 4.</b> Imposto: il training chiamerà <code>env.step(a)</code>."),
    ("Applica l'azione per N_SIM ms", "Le cinque cose, nell'ordine della regola 4."),
])
leggi(E, "def _reward(self, fn, a):", 'raise NotImplementedError("LIVELLO 6: AdmittanceEnv._reward")', [
    ("def _reward(self, fn, a):", "Nostro anche questo. Sta da solo per due motivi: è la parte che ritoccherai (i pesi), e la puoi "
     "sostituire con una finta per provare <code>step</code> prima di averla scritta (lo farai al livello 5)."),
    ("fn: forza VERA", "Riceve la forza vera dei 10 ms e l'azione; restituisce il voto e i suoi termini."),
])
t("""
<h3>Se fossi partito da un file vuoto</h3>
<p>Saresti arrivato allo stesso scheletro così. Le regole 1–4 danno la classe, il costruttore, <code>reset</code> e <code>step</code>.
Poi due principi da programmatore: «non scrivere due volte la stessa cosa» dà <code>_obs</code> (la usano reset e step), e «isola
quello che ritoccherai» dà <code>_reward</code>. L'ordine dei livelli è l'ordine delle dipendenze: il costruttore non dipende da niente;
<code>reset</code> ha bisogno di <code>_obs</code>; <code>step</code> ha bisogno di <code>_obs</code> e <code>_reward</code>.</p>
<h3>Il file, adesso, non si può nemmeno importare</h3>
""")
prova("import sac_env", fallisce=True, nota="""Perché? I valori di default di una funzione si calcolano quando Python <b>legge</b> la
riga del <code>def</code>, cioè quando importa il file, non quando chiami la funzione. Alla riga ⟦sac_env.py|def __init__(self⟧ c'è
<code>v_contact=V_CONTACT</code>, e <code>V_CONTACT</code> non esiste ancora. Quindi la prima cosa da scrivere sono le costanti che
usa il costruttore: è il prossimo capitolo.""")

# =====================================================================================================================
cap("costruttore", "3", "Le prime costanti e il costruttore", "V_CONTACT, la durata, i due orologi; la forma di azione e "
    "osservazione", corto="Costruttore")
t("""
<p><b>Dove siamo.</b> Il file non si importa perché mancano le costanti del costruttore. <b>Cosa fai in questo capitolo.</b> Scrivi
le quattro costanti del primo gruppo e il costruttore, che dichiara la forma dei dati (regola 2). Alla fine l'ambiente esiste, ma non
sa ancora fare niente.</p>
<p>Ogni costante ha la sua carta d'identità: cosa è, da dove viene il numero (misurato, deciso da te nel piano, o ricavato da altri
numeri) e dove verrà letto.</p>
""")
scrivi(E, K(E, "TODO: V_CONTACT, SCAN_LINE"),
       S(E, "# ---- il problema", "V_CONTACT = 0.02", "EPISODE_S = 27.0", "N_SIM = 10", "N_WIN = 50"),
       titolo="Il primo gruppo: il problema", spiega=[
    ("V_CONTACT = 0.02", "<b>Cosa:</b> la velocità massima verso la pelle quando la sonda è a contatto, in m/s. <b>Da dove:</b> deciso "
     "da te il 1° dicembre: è la stessa per tutto un training, non si estrae per episodio. 0.02 è il default di <code>prof</code> "
     "(<code>AdmittanceParams.V_CONTACT</code>); per il secondo training cambierai solo questa riga in 0.05. <b>Dove si legge:</b> è il "
     "default del costruttore (riga ⟦sac_env.py|def __init__(self⟧); da lì passa a <code>reset</code>, che la scrive nei parametri del "
     "controllore, che la usa a ogni millisecondo in <code>v_in_max</code>."),
    ("EPISODE_S = 27.0", "<b>Cosa:</b> quanti secondi agisce il SAC in un episodio. <b>Da dove:</b> ricavato. La diagonale va da "
     "(−0.16, −0.11) a (0.16, 0.11): √(0.32² + 0.22²) = 0.388 m; alla velocità media di scansione di <code>prof</code> (1.5 cm/s) "
     "sono 25.9 s; 27 lascia un secondo di margine. <b>Dove:</b> default del costruttore, poi in <code>step</code> per sapere quando "
     "l'episodio è finito."),
    ("N_SIM = 10", "<b>Cosa:</b> quanti millisecondi di simulazione per ogni decisione dell'actor: 10, cioè 100 decisioni al secondo. "
     "<b>Da dove:</b> deciso nel piano. Più spesso (ogni ms) il training sarebbe circa dieci volte più lento e un'azione durerebbe troppo "
     "poco per avere un effetto visibile sulla forza; più di rado l'actor reagirebbe tardi ai sussulti, che durano qualche decimo di "
     "secondo. Il controllore resta a 1 kHz. <b>Dove:</b> in <code>step</code> (il ciclo dei 10 ms) e nelle medie della forza."),
    ("N_WIN = 50", "<b>Cosa:</b> quanti errori di forza passati vede l'actor: 50, uno per passo di policy, cioè mezzo secondo di "
     "storia. <b>Da dove:</b> deciso nel piano. Un valore solo non dice se la forza sta salendo, scendendo o oscillando; mezzo secondo "
     "basta a vederlo, e a vedere l'inizio di un sussulto. <b>Dove:</b> nella forma dell'osservazione (qui sotto) e nella finestra di "
     "<code>reset</code> e <code>step</code>."),
])
t("""<p>Cancelli la riga <code>TODO</code> del gruppo «il problema» e scrivi al suo posto le cinque righe. Le altre tre righe
<code>TODO</code> restano: le sostituirai nei prossimi capitoli. La costante <code>SCAN_LINE</code>, che il TODO cita, arriva nel
prossimo capitolo, quando servirà.</p>""")
prova("""import sac_env
print(sac_env.V_CONTACT, sac_env.EPISODE_S, sac_env.N_SIM, sac_env.N_WIN)
print("passi di policy in un episodio:", round(sac_env.EPISODE_S / (sac_env.N_SIM * 0.001)))""",
      nota="""Adesso il file si importa: il costruttore ha i suoi default. 27 s diviso 10 ms fa 2700: il numero di passi di policy di
un episodio, che ritroverai nella verifica del livello 5.""")
t("<h3>Il costruttore</h3><p>Il costruttore prepara solo quello che <b>non cambia</b> da un episodio all'altro: le opzioni e la forma "
  "dei dati. Tutto quello che cambia (il paziente, la simulazione) nasce in <code>reset</code>.</p>")
scrivi(E, K(E, "TODO: super().__init__()", 'raise NotImplementedError("LIVELLO 3'),
       S(E, "super().__init__()", "self.v_contact = float(v_contact)", "self.episode_s = float(episode_s)"),
       titolo="Prima le opzioni", spiega=[
    ("super().__init__()", "Chiama il costruttore di <code>gym.Env</code>, la classe madre, così la sua parte viene preparata. In una "
     "classe che ne estende un'altra è sempre la prima riga del costruttore."),
    ("self.v_contact", "Salva sull'oggetto la V_CONTACT ricevuta (il default della riga ⟦sac_env.py|V_CONTACT = 0.02⟧, se non ne passi "
     "un'altra). Con <code>self.</code> davanti vive quanto l'ambiente: <code>reset</code> la leggerà a ogni episodio. "
     "<code>float(...)</code> la rende un numero Python normale anche se arriva come intero o come numero numpy."),
    ("self.episode_s", "Lo stesso per la durata: <code>AdmittanceEnv(episode_s=27)</code> funziona anche con un intero."),
])
scrivi(E, S(E, "self.episode_s = float(episode_s)"),
       S(E, "self.episode_s = float(episode_s)", "self.action_space = spaces.Box"),
       titolo="Lo spazio delle azioni", spiega=[
    ("self.action_space", "Due numeri fra −1 e 1, in float32. <b>Perché da −1 a 1 e non in Ns/m e newton:</b> l'actor finisce con una "
     "tanh, che dà proprio numeri in quell'intervallo. La conversione in grandezze fisiche la fa l'ambiente, in <code>step</code>, con "
     "due costanti. Così l'agente è lo stesso per qualunque problema, e la fisica sta tutta in questo file. <b>Perché float32:</b> "
     "PyTorch lavora in float32; dargli float64 lo costringerebbe a convertire a ogni passo."),
])
scrivi(E, S(E, "self.action_space = spaces.Box"),
       S(E, "self.action_space = spaces.Box", "self.observation_space = spaces.Box"),
       titolo="Lo spazio delle osservazioni", spiega=[
    ("self.observation_space", "<code>N_WIN + 4</code> = 54 numeri: i 50 errori della finestra, più dF/dt, v_in e le due azioni del "
     "passo prima. Limiti infiniti (<code>np.inf</code>) perché nessuna di queste grandezze ha un limite fisico preciso; "
     "<code>check_env</code> lo farà notare con un avviso, ed è normale. L'agente leggerà <code>observation_space.shape[0]</code> per "
     "decidere quanti ingressi hanno le sue reti: 54 per l'actor, 54 + 2 per i critic."),
])
t("""<div class="box"><b>Perché V_CONTACT non è nell'osservazione.</b> In un training è sempre la stessa: per la rete sarebbe un
ingresso costante, che non dice niente (equivale a un bias in più). Ogni training impara il suo actor, per la sua velocità.</div>""")
scrivi(E, S(E, "self.observation_space = spaces.Box"),
       S(E, "self.observation_space = spaces.Box", "self.sim = None"),
       titolo="La simulazione, che ancora non c'è", spiega=[
    ("self.sim = None", "La simulazione nasce in <code>reset</code>, una nuova per ogni episodio. Qui si dichiara solo che l'attributo "
     "esiste e per ora vale <code>None</code>, il «niente» di Python: chi lo legge prima di un <code>reset</code> trova un valore "
     "chiaro, non un errore di attributo mancante."),
])
prova("""from sac_env import AdmittanceEnv
env = AdmittanceEnv()
print(env.action_space)
print(env.observation_space.shape, env.observation_space.dtype)
print(env.v_contact, env.episode_s, env.sim)
print(AdmittanceEnv(v_contact=0.05).v_contact)
env.action_space.seed(0)
print(env.action_space.sample())""", nota="""Gli stessi due spazi di Pendulum, con le nostre forme. L'ultima riga è un'azione a
caso: il tuo training le userà per i primi 10 000 passi, prima di fidarsi dell'actor.""")
verifica(3)
t("""<p><b>Cosa hai adesso.</b> Un ambiente che esiste e dichiara cosa accetta (2 numeri fra −1 e 1) e cosa restituirà (54 numeri).
Non sa ancora iniziare un episodio: manca <code>reset</code>.</p>
<pre class="cmd">git add -A && git commit -m "Livello 3: prime costanti e costruttore"</pre>""")

# =====================================================================================================================
cap("reset", "4", "reset: un paziente nuovo e la sonda sulla pelle", "quando comincia l'episodio; il generatore, i parametri, il "
    "paziente, la discesa, la memoria fra i passi; e _obs, cosa vede l'actor", corto="reset")
t("""
<p><b>Dove siamo.</b> L'ambiente ha i suoi spazi. <b>Cosa fai.</b> Il primo metodo vero: <code>reset</code>. La regola 3 dice che
restituisce <code>(osservazione, info)</code>, e l'osservazione sono i 54 numeri dello spazio che hai appena dichiarato: 50 errori di
forza, la derivata della forza, v_in, l'azione precedente. Prima di scrivere una riga c'è una domanda che viene naturale, e va
chiarita: all'inizio la sonda è per aria. Che errore di forza c'è da mettere nella finestra? Che derivata, se non c'è ancora
niente prima?</p>

<h3>Quando comincia l'episodio</h3>
<p>«Inizio» vuol dire due cose diverse. Per la <b>simulazione</b> l'inizio è 0 s: Panda nella posa di partenza, sonda qualche
centimetro sopra la pelle. Per il <b>SAC</b> l'inizio è l'istante in cui riceve la prima osservazione, e quell'istante lo decide il
tuo <code>reset</code>: è quando restituisce. Fra i due c'è tutta la discesa, e la discesa sta <b>dentro</b> <code>reset</code>.</p>
<p>Quindi <code>reset</code> non parte dopo la scansione: <b>finisce</b> nell'istante in cui parte la scansione. Al suo interno la
simulazione gira millisecondo per millisecondo con il controllore di <code>prof</code> e le manopole a riposo (B_nom, nessuna forza
aggiunta), esattamente come in <code>run_admittance.py</code>. Ecco cosa succede lì dentro, misurato con <code>seed=5</code> (alla
fine del capitolo lo rileggi tu nel registro):</p>
<ol>
<li><b>0 s</b>: nasce <code>AdmittanceSim(p)</code>. La sonda è in aria sopra il primo punto della diagonale, la forza è zero.
Nessuno chiede niente al SAC.</li>
<li><b>da 0 a 3.331 s</b>: la sonda scende; vicino alla pelle rallenta.</li>
<li><b>3.331 s</b>: tocca. La forza <b>vera</b> supera 1 mN, la soglia con cui il registro segna il contatto
(<code>ncontact</code>).</li>
<li><b>3.677 s</b>: la forza <b>misurata</b> supera 2 N (<code>F_GATE1</code>) e <code>LineTrajectory</code> segna
<code>t_contact</code>. Arriva 0.35 s dopo il contatto perché la forza deve salire, e il sensore è in ritardo (qui 9 ms).</li>
<li><b>da 3.677 a 5.677 s</b>: <code>SCAN_DELAY</code>, 2 s fermi sul punto mentre la forza si assesta. In questi 2 s la forza vera va
da 2.08 a 5.09 N; nell'ultimo mezzo secondo sta fra 4.997 e 5.006 N.</li>
<li><b>5.678 s</b>: sono passati i 2 s e la forza misurata è sopra 1 N, quindi il clock della traiettoria si muove. Il ciclo della
discesa si ferma e <code>reset</code> restituisce. <b>Questo è l'istante zero del SAC.</b></li>
</ol>
<p>Sono 5678 chiamate a <code>sim.step()</code>, circa 1.4 s di tempo reale. Il SAC non ne vede nessuna: per lui l'episodio comincia
con la sonda già sulla pelle, a 5 N.</p>

<h3>Perché proprio lì</h3>
<p>Per la regola 3, dopo <code>reset</code> viene <code>step(a)</code>, e la prima azione l'actor la sceglie guardando l'osservazione
che <code>reset</code> ha restituito. Quell'osservazione deve quindi descrivere il mondo nell'istante in cui la prima azione verrà
applicata. Se <code>reset</code> si fermasse a 0 s, il SAC comanderebbe anche la discesa: circa 570 passi per aria, con un errore di
5 N che non dipende da nessuna manopola, su un pezzo del lavoro che non gli hai affidato. Fermandosi a 5.678 s, la discesa resta del
controllore di <code>prof</code>, che è collaudato, e il SAC lavora solo dove lo vuoi: in scansione.</p>

<h3>I 54 numeri in quell'istante</h3>
<p>Adesso la domanda di prima ha risposta. A 5.678 s la simulazione ha già 5678 millisecondi di registro, quindi ogni numero
dell'osservazione ha un valore vero. Ecco da dove viene ciascuno, con <code>seed=5</code>:</p>
""")
html("""<div class="tabw"><table class="tab">
<tr><th>posizioni</th><th>cosa</th><th>valore a 5.678 s</th><th>perché quel valore</th></tr>
<tr><td>0–49</td><td>finestra di e_F</td><td>5 − 4.995 = +0.005 N, cioè 0.026 dopo la scala, 50 volte</td><td>la forza misurata media degli
ultimi 10 ms, copiata 50 volte: la finestra nasce piena</td></tr>
<tr><td>50</td><td>dF/dt</td><td>0</td><td>un passo di policy prima non c'è; e una finestra piatta ha derivata zero, quindi i due numeri
raccontano la stessa storia</td></tr>
<tr><td>51</td><td>v_in</td><td>0.032 cm/s, cioè 0.016 dopo la scala</td><td><code>sim.adm.v</code>: l'ammettenza è quasi ferma, perché la
forza è già 5 N</td></tr>
<tr><td>52–53</td><td>azione precedente</td><td>0, 0</td><td>durante la discesa le manopole erano a riposo, che è proprio a = (0, 0):
non è una finzione, è quello che è successo</td></tr>
</table></div>""")
t("""
<h3>E la storia vera? Si potrebbe calcolare prima di partire</h3>
<p>Sì. Il registro contiene anche gli ultimi 500 ms di forza misurata: le 50 medie vere da 10 ms si potrebbero calcolare, e la
derivata vera pure. La soluzione non lo fa, e la ragione è un numero. Con <code>seed=5</code> la finestra vera sta fra −0.010 e
+0.005 N e differisce dalle 50 copie al massimo di 0.015 N (0.075 dopo la scala); la derivata vera è −0.12 N/s (−0.024 dopo la scala).
Sui semi 0, 1 e 5 la differenza massima resta sotto 0.015 N, mentre un sussulto vale circa 1 N. È il lavoro di
<code>SCAN_DELAY</code>: dopo 2 s fermi la forza è assestata, e la storia vera è quasi piatta. Le copie costano una riga, non dipendono
dal registro e sono coerenti con la derivata zero. Calcolare la storia vera resta una scelta legittima; se un giorno la volessi, la
verifica 4 andrebbe rifatta, perché controlla proprio questa.</p>

<h3>Il primo passo, e quando le copie spariscono</h3>
<p>Dopo <code>reset</code> tocca a <code>step</code> (livello 5). L'actor guarda i 54 numeri e sceglie a₀; il mondo avanza di 10 ms,
da 5.678 a 5.688 s; la nuova media della forza misurata entra nella finestra da destra e la copia più vecchia esce da sinistra; la
derivata si calcola fra la media appena letta e quella che <code>reset</code> ha salvato apposta. Dopo 50 passi, cioè 0.5 s, nella
finestra non c'è più nessuna copia: solo misure. Su 27 s di episodio le copie contano per il primo mezzo secondo, e in quel mezzo
secondo valgono quasi come la storia vera.</p>

<h3>Le sei cose che fa reset</h3>
<p>Adesso l'ordine si legge da sé. Sono sei cose, e ognuna è un pezzo di questo capitolo:</p>
<ol>
<li>preparare il generatore casuale, dal <code>seed</code>;</li>
<li>decidere i parametri del controllore: il percorso diagonale e la V_CONTACT del training;</li>
<li>creare una simulazione nuova ed estrarre il paziente: rigidezza, ritardo, sussulti;</li>
<li>solo se richiesto, fissare a mano paziente e ritardo (per la valutazione);</li>
<li>far scendere la sonda con il controllore di <code>prof</code>, finché parte la scansione: sono i 5678 ms descritti qui sopra;</li>
<li>preparare la memoria che <code>step</code> userà (la finestra piena di copie, la forza per la derivata, l'azione a riposo), e
restituire la prima osservazione.</li>
</ol>
<p>L'ultima riga di <code>reset</code> chiama <code>_obs</code>: per questo nello stesso capitolo scrivi anche <code>_obs</code>, e
provi tutto alla fine.</p>
<h3>1. Il generatore</h3>
""")
scrivi(E, K(E, "TODO: generatore, parametri", 'raise NotImplementedError("LIVELLO 4: AdmittanceEnv.reset")'),
       S(E, "super().reset(seed=seed)", "opt = options or {}", "rng = self.np_random"), spiega=[
    ("super().reset(seed=seed)", "Il <code>reset</code> di <code>gym.Env</code>: se <code>seed</code> è un numero crea (o ricrea) "
     "<code>self.np_random</code>, un generatore numpy con quel seme; se è <code>None</code> lascia quello che c'era. È l'unica riga "
     "che usa il seme."),
    ("opt = options or {}", "<code>or</code> restituisce il primo valore «vero»: <code>None or {}</code> è <code>{}</code>, un "
     "dizionario pieno resta quello. Così più sotto <code>\"k_ant\" in opt</code> funziona anche quando le opzioni non le passi."),
    ("rng = self.np_random", "Un nome corto per il generatore. <b>Tutte</b> le estrazioni dell'episodio verranno da qui."),
])
prova("""import gymnasium as gym
class Prova(gym.Env):
    pass
e = Prova()
e.reset(seed=5)
print(e.np_random.uniform(410, 560), e.np_random.uniform(410, 560))
e.reset(seed=5)
print(e.np_random.uniform(410, 560))
e.reset()
print(e.np_random.uniform(410, 560))""", nota="""Un ambiente vuoto, solo per vedere il generatore. Con <code>seed=5</code> la sequenza
riparte uguale (il primo numero si ripete); con <code>reset()</code> senza seme continua. È quello che farà il training:
<code>reset(seed=0)</code> una volta all'inizio e poi <code>reset()</code>: ogni episodio è diverso, ma tutto il training è
riproducibile. Conseguenza importante: <b>l'ordine delle estrazioni conta</b>. Se scambi due estrazioni, con lo stesso seme esce un
altro paziente.""")
t("<h3>2. I parametri del controllore</h3><p>Prima serve la costante del percorso. Va nel gruppo «il problema», sotto "
  "<code>V_CONTACT</code>.</p>")
scrivi(E, S(E, "V_CONTACT = 0.02"), S(E, "V_CONTACT = 0.02", "SCAN_LINE ="), spiega=[
    ("SCAN_LINE", "<b>Cosa:</b> il percorso del SAC, una diagonale da (−0.16, −0.11) a (0.16, 0.11) m. <b>Da dove:</b> deciso. Parte "
     "dallo stesso punto della serpentina di <code>prof</code>, quindi la posa di partenza salvata vale ancora e la discesa non cambia. "
     "Poi |y| va da 11 cm a 0 e torna a 11: fianco, raccordo, linea mediana, raccordo, fianco. In ogni episodio il SAC passa su tutte "
     "le zone della tua mappa di rigidezza, e dal torace all'addome. Con la serpentina, i primi 21 s sarebbero tutti sulla prima "
     "passata, lungo il fianco. <b>Dove:</b> qui sotto, nei parametri."),
])
scrivi(E, S(E, "rng = self.np_random"),
       S(E, "rng = self.np_random", "p = AdmittanceParams()", 'p.SCAN_PATTERN = "line"', "p.SCAN_START, p.SCAN_END = SCAN_LINE",
         "p.V_CONTACT = self.v_contact", "info = dict(v_contact=p.V_CONTACT)"), spiega=[
    ("p = AdmittanceParams()", "I parametri del controllore, con tutti i default di <code>prof</code>: F_DES 5 N, K_HAT 750 N/m, M_D "
     "0.05 kg, V_CONTACT 0.02 m/s, ... Un oggetto nuovo a ogni episodio: quello che cambi qui non resta per il prossimo."),
    ('p.SCAN_PATTERN = "line"', "Il percorso non è la serpentina ma un segmento solo: <code>LineTrajectory</code> userà i due punti "
     "qui sotto."),
    ("p.SCAN_START, p.SCAN_END = SCAN_LINE", "Assegnazione multipla da una tupla di due punti: il primo va in "
     "<code>SCAN_START</code>, il secondo in <code>SCAN_END</code>."),
    ("p.V_CONTACT = self.v_contact", "Qui la V_CONTACT del training arriva al controllore, che la legge a ogni millisecondo in "
     "<code>v_in_max</code>. Cambia solo in <b>questi</b> parametri: <code>run_admittance.py</code> continua a usare 2 cm/s."),
    ("info = dict(v_contact", "Nasce il dizionario <code>info</code>, con la prima voce. Raccoglierà tutti i valori estratti "
     "dell'episodio, e finirà nel registro del training: saprai su che pazienti ha imparato il SAC."),
])
t("""<p>I parametri vanno decisi <b>prima</b> di creare la simulazione: è nel costruttore di <code>AdmittanceSim</code> che nascono la
traiettoria (<code>LineTrajectory(p)</code>) e il punto in cui scende la sonda (il primo punto del percorso).</p>
<h3>3. La simulazione</h3>
<p>Adesso nasce il mondo dell'episodio. Una riga sola, ma da qui in avanti tutto il capitolo lavora sui pezzi che ci sono dentro.</p>""")
scrivi(E, S(E, "info = dict(v_contact=p.V_CONTACT)"),
       S(E, "info = dict(v_contact=p.V_CONTACT)", "", "sim = AdmittanceSim(p, seed="), spiega=[
    ("sim = AdmittanceSim(p, seed=", "Si legge da dentro a fuori. <code>rng.integers(2**31)</code> estrae dal generatore un intero fra 0 "
     "e 2³¹ − 1; <code>int(...)</code> lo rende un intero Python; quel numero diventa il seme del rumore del sensore, che ha un suo "
     "generatore. Così il rumore è diverso a ogni episodio, ma con lo stesso <code>seed</code> di <code>reset</code> è sempre lo "
     "stesso. <code>AdmittanceSim(p, ...)</code> costruisce una simulazione nuova con i parametri <code>p</code>: Panda nella posa di "
     "partenza, sonda per aria, ammettenza ferma, registro vuoto, sensore tarato."),
])
t("""<p>Dentro <code>sim</code> ci sono gli oggetti che il controllore di <code>prof</code> usa a ogni millisecondo. In questo capitolo
ne userai sei, sempre con questi nomi:</p>
<ul>
<li><code>sim.tissue</code>: il tessuto, cioè il paziente: la mappa di rigidezza (<code>sim.tissue.stiff</code>) e i sussulti
(<code>sim.tissue.events</code>);</li>
<li><code>sim.ft</code>: il sensore di forza, con la sua coda di ritardo;</li>
<li><code>sim.traj</code>: la traiettoria, con il suo clock (<code>sim.traj.clock</code>);</li>
<li><code>sim.adm</code>: l'ammettenza, con la sua velocità <code>sim.adm.v</code>;</li>
<li><code>sim.data</code>: lo stato di MuJoCo; <code>sim.data.time</code> è il tempo simulato, in secondi;</li>
<li><code>sim.log</code>: il registro, un dizionario di liste con un valore per millisecondo (<code>sim.log["fmeas"]</code>,
<code>sim.log["fn"]</code>, ...).</li>
</ul>
<p>Appena nata, la simulazione ha il paziente e il ritardo di default di <code>prof</code>: nessuna mappa di rigidezza e 30 ms di
ritardo. Le prossime righe li sostituiscono con valori estratti.</p>
<h3>Come funzionano le funzioni randomize_</h3>
<p>Le tre funzioni che usi adesso (<code>randomize_patient</code>, <code>randomize_delay</code>,
<code>randomize_gaussian_events</code>) lavorano tutte allo stesso modo, e conviene capirlo una volta sola. Fanno due cose:</p>
<ol>
<li><b>cambiano un oggetto</b> che gli passi: il tessuto, il sensore. È il loro effetto, quello che conta per la simulazione. In
Python, quando passi <code>sim.tissue</code> a una funzione, le passi l'oggetto stesso e non una copia: se la funzione lo cambia,
cambia quello della simulazione;</li>
<li><b>restituiscono un resoconto</b>: un dizionario con i numeri estratti. Serve solo a te, per sapere cosa è uscito. La simulazione
non lo legge mai.</li>
</ol>""")
scrivi(E, S(E, "sim = AdmittanceSim(p, seed="),
       S(E, "sim = AdmittanceSim(p, seed=", "info.update(randomize_patient(", "info.update(randomize_delay("), spiega=[
    ("randomize_patient(", "Anche questa si legge da dentro a fuori. Prima Python esegue <code>randomize_patient(sim.tissue, rng, "
     "P_CONTRACTED)</code>, il tuo livello 2: estrae k anteriore fra 410 e 560 N/m e laterale fra 620 e 1000 (con "
     "<code>P_CONTRACTED = 0</code> l'addome non è mai contratto), mette la mappa in <code>sim.tissue.stiff</code> (l'effetto) e "
     "restituisce <code>{'contratto': ..., 'k_ant': ..., 'k_lat': ...}</code> (il resoconto). Poi <code>info.update(...)</code> copia "
     "le voci del resoconto in <code>info</code>. È come scrivere due righe: <code>r = randomize_patient(...)</code> e "
     "<code>info.update(r)</code>."),
    ("randomize_delay(", "Lo stesso schema, con il sensore. La funzione di <code>prof</code> estrae il ritardo di lettura (0.3–1 ms) "
     "e quello di attuazione (1–20 ms), li somma, arrotonda ai millisecondi e chiama <code>sim.ft.set_delay(n)</code>, che rifà la coda "
     "del sensore con n + 1 posti: il valore letto è quello di n ms prima (l'effetto). Restituisce <code>read_delay_s</code>, "
     "<code>act_delay_s</code>, <code>delay_steps</code> (il resoconto), che finiscono in <code>info</code>."),
])
prova("""import numpy as np
from admittance_control import AdmittanceParams, AdmittanceSim
from ft_sensor import randomize_delay
from tissue import P_CONTRACTED, randomize_patient
rng = np.random.default_rng(5)
sim = AdmittanceSim(AdmittanceParams(), seed=0)
print("tessuto prima:", sim.tissue.stiff)
r = randomize_patient(sim.tissue, rng, P_CONTRACTED)
print("tessuto dopo: ", sim.tissue.stiff)
print("resoconto:    ", r)
print("coda del sensore prima:", sim.ft.buf.maxlen, "posti")
r = randomize_delay(sim.ft, rng)
print("coda del sensore dopo: ", sim.ft.buf.maxlen, "posti")
print("resoconto:", r)""", titolo="Prova: effetto e resoconto", nota="""Le due funzioni chiamate da sole, fuori dall'ambiente, per vedere
le due cose separate. Prima della chiamata il tessuto non ha una mappa (<code>None</code>); dopo, la mappa estratta è <b>dentro</b>
<code>sim.tissue</code>, e il dizionario restituito ripete gli stessi numeri. La coda del sensore passa dai 31 posti di default (30 ms)
a quelli del ritardo estratto più uno.""")
t("""<h3>I sussulti</h3>
<p>L'ultima estrazione sono i sussulti del paziente. Sono tre righe, e ognuna usa una cosa di Python nuova.</p>""")
scrivi(E, S(E, "info.update(randomize_delay("),
       S(E, "info.update(randomize_delay(", "ev_rng = np.random.default_rng(", "sim.tissue.events, ev = randomize_gaussian_events(",
         "info.update(ev)"), spiega=[
    ("ev_rng =", "Sceglie da quale generatore estrarre i sussulti. La forma <code>A if condizione else B</code> vale A se la "
     "condizione è vera, B altrimenti. Qui: se nelle opzioni c'è <code>events_seed</code>, un generatore nuovo con quel seme "
     "(<code>np.random.default_rng(seme)</code>); se no, <code>rng</code>, quello dell'ambiente. Serve alla valutazione: con lo stesso "
     "<code>events_seed</code> tutte le politiche ricevono gli stessi sussulti."),
    ("randomize_gaussian_events(", "La funzione di <code>prof</code> estrae la frequenza (da uno ogni 40 s a uno ogni 8 s) e l'ampiezza "
     "massima (3–15 mm), poi gli eventi, dal decimo secondo simulato in poi; <code>t_end=60.0</code> copre tutto l'episodio, che "
     "finisce a circa 33 s. Questa funzione non cambia niente: <b>restituisce</b> due cose separate da una virgola, e a sinistra "
     "dell'<code>=</code> ci sono due nomi che le ricevono in ordine. La prima, la lista degli eventi, va in "
     "<code>sim.tissue.events</code>: il modello di contatto la legge a ogni millisecondo e, durante un evento, sposta la pelle. La "
     "seconda va in <code>ev</code>: il resoconto, un dizionario con tre voci, <code>event_rate</code> (eventi al secondo), "
     "<code>event_A_max</code> (ampiezza massima, in metri) e <code>n_events</code> (quanti sono)."),
    ("info.update(ev)", "Le tre voci di <code>ev</code> vengono copiate in <code>info</code>, come i resoconti di prima."),
])
prova("""import numpy as np
from tissue import randomize_gaussian_events
eventi, ev = randomize_gaussian_events(np.random.default_rng(5), t_end=60.0)
print("ev:", ev)
print("eventi:", len(eventi))
print("il primo:", eventi[0])""", titolo="Prova: cos'è ev", nota="""<code>ev</code> è solo il riassunto: frequenza, ampiezza
massima, numero. I sussulti veri sono nella lista: ogni <code>Event</code> ha l'istante del picco (<code>t0</code>, in secondi
simulati), la durata (σ della gaussiana, in secondi) e l'ampiezza (in metri).""")
t("""<div class="box"><b>L'ordine delle estrazioni:</b> il seme del rumore, il paziente, il ritardo, i sussulti. La verifica 4 lo
controlla: con <code>seed=5</code> deve uscire esattamente il paziente atteso. E ricorda chi sa cosa: il controllore continua a usare
<code>K_HAT = 750</code>; la mappa vera la conosce solo il modello di contatto; il SAC non vede né l'una né l'altra.</div>
<h3>4. I valori fissati a mano</h3>""")
scrivi(E, S(E, "info.update(ev)"),
       S(E, "info.update(ev)", 'if "k_ant" in opt:', "sim.tissue.stiff = StiffnessMap(float(opt",
         "info.update(contratto=int(", 'if "delay_steps" in opt:', 'sim.ft.set_delay(opt["delay_steps"])',
         'info["delay_steps"] = int('), spiega=[
    ('if "k_ant" in opt:', "Se nelle opzioni c'è un paziente..."),
    ("sim.tissue.stiff = StiffnessMap(", "...si mette nel tessuto la sua mappa, al posto di quella estratta. <code>float(...)</code> "
     "rende un numero decimale Python qualunque cosa arrivi (480, 480.0, un numero numpy)..."),
    ("info.update(contratto=", "...e lo si scrive in <code>info</code>, sopra i valori estratti. Un addome contratto è una mappa con "
     "anteriore uguale a laterale; <code>int(True)</code> è 1, come in <code>randomize_patient</code>."),
    ('if "delay_steps" in opt:', "Se c'è un ritardo in millisecondi..."),
    ("sim.ft.set_delay(", "...<code>set_delay</code> rifà la coda del sensore con n + 1 posti, come ha fatto prima "
     "<code>randomize_delay</code>..."),
    ('info["delay_steps"]', "...e lo si scrive in <code>info</code>, sopra quello estratto."),
])
t("""<p><b>Perché dopo le estrazioni, e non al loro posto.</b> Così il generatore consuma sempre gli stessi numeri, con o senza
opzioni, e il resto dell'episodio (il rumore, i sussulti) resta identico. Senza questa possibilità non potresti confrontare due
politiche sullo stesso paziente.</p>
<h3>5. La discesa</h3>
<p>Questo è il pezzo da capire meglio, perché è qui che passano i 5678 ms della linea del tempo all'inizio del capitolo. Il ciclo
qui sotto non controlla e basta: <b>è</b> la discesa. Fa girare la simulazione un millisecondo alla volta, con il controllore di
<code>prof</code> e le manopole a riposo, finché parte la scansione.</p>""")
scrivi(E, S(E, 'info["delay_steps"] = int('),
       SR(E, 'info["delay_steps"] = int(', "raise RuntimeError("), spiega=[
    ("while sim.traj.clock == 0.0", "Le due condizioni, unite da <code>and</code>: il ciclo continua solo se sono vere tutte e due. "
     "<code>sim.traj.clock</code> è il clock della traiettoria: resta 0.0 finché la scansione non parte, cioè finché non c'è stato il "
     "contatto (forza misurata sopra 2 N), non sono passati i 2 s di <code>SCAN_DELAY</code> e la forza misurata non è sopra 1 N; poi "
     "cresce. <code>sim.data.time</code> è il tempo simulato, che sale di 0.001 s a ogni millisecondo. In parole: «finché la scansione "
     "non è partita, e non sono passati 15 s, fai un altro millisecondo»."),
    ("            sim.step()", "Un millisecondo di tutto quello che faceva <code>run_admittance.py</code>, in quest'ordine: il "
     "modello di contatto calcola la forza vera nella posizione attuale; il sensore la legge, in ritardo; il controllore usa la forza "
     "misurata per aggiornare il clock della traiettoria, calcolare v_in con l'ammettenza e le coppie del Panda; MuJoCo avanza di 1 ms; "
     "il registro aggiunge una riga. Con <code>seed=5</code> questa riga gira 5678 volte: la discesa, il tocco, i 2 s di "
     "assestamento. Circa 1.4 s di tempo reale."),
    ("if sim.traj.clock == 0.0:", "Il ciclo è finito. Se il clock è ancora fermo, l'unico motivo può essere che sono passati 15 s "
     "senza che la scansione partisse..."),
    ("raise RuntimeError(", "...e allora ci si ferma con un messaggio chiaro, invece di dare al SAC un episodio con la sonda per aria. "
     "Con i parametri normali non succede."),
])
t("""<p>Quando il ciclo esce, la sonda è sulla pelle a circa 5 N e la scansione è appena partita: è l'istante zero del SAC. Le
prossime tre righe salvano quello che serve dopo.</p>""")
scrivi(E, S(E, "raise RuntimeError("),
       SR(E, "raise RuntimeError(", "self.F_DES = p.F_DES"), spiega=[
    ("self.sim = sim", "Fino a qui <code>sim</code> era una variabile di <code>reset</code>, e sparirebbe alla fine del metodo. Con "
     "<code>self.sim = sim</code> la simulazione si attacca all'ambiente: <code>step</code> e <code>_obs</code> la ritroveranno."),
    ("self.t_start", "Il tempo simulato in cui comincia il lavoro del SAC (5.678 s con <code>seed=5</code>): <code>step</code> conterà "
     "i 27 s da qui."),
    ("self.F_DES = p.F_DES", "La forza desiderata, 5 N, a portata di mano per calcolare gli errori."),
])
t("""<div class="box"><b>Variabile o attributo: cosa resta dopo reset.</b> Dentro un metodo, quello che scrivi come <code>x = ...</code>
(<code>opt</code>, <code>rng</code>, <code>p</code>, <code>sim</code>, <code>info</code>, <code>ev</code>) vive solo finché il metodo
non finisce. Quello che scrivi come <code>self.x = ...</code> resta attaccato all'ambiente fino al prossimo <code>reset</code>, e lo
vedono tutti i metodi. È così che <code>reset</code> passa le cose a <code>step</code>: non gliele restituisce, le lascia in
<code>self</code>.</div>
<h3>6. La memoria fra un passo e l'altro, e la prima osservazione</h3>
<p>Ogni 10 ms <code>step</code> avrà bisogno di quattro cose del passo prima: l'ultima media della forza misurata (per la derivata),
la finestra degli errori, l'azione precedente, l'ultima forza vera (per la derivata nella reward). Al primo passo il «passo prima» è
la fine della discesa: qui nascono, con il valore che hanno in quell'istante.</p>""")
scrivi(E, S(E, "self.F_DES = p.F_DES"),
       SR(E, "self.F_DES = p.F_DES", "self.fm_prev = fm"), spiega=[
    ("fm = float(np.mean(", "L'unico calcolo di questa parte. Da dentro a fuori: <code>sim.log[\"fmeas\"]</code> è la lista della "
     "forza <b>misurata</b>, un valore per millisecondo (5678 valori, a questo punto); <code>[-N_SIM:]</code> ne prende gli ultimi 10 "
     "(gli indici negativi contano dalla fine); <code>np.mean</code> ne fa la media; <code>float</code> la rende un numero Python. "
     "Risultato: un numero solo, 4.995 N con <code>seed=5</code>. La media perché l'actor vede un valore ogni 10 ms: il rumore del "
     "sensore (6.25 mN) scende a circa 6.25/√10 ≈ 2 mN."),
    ("self.fm_prev = fm", "Salvata in <code>self</code>: in <code>step</code> la derivata sarà (media nuova − <code>fm_prev</code>) / "
     "0.01 s, e al primo passo la «media vecchia» è questa."),
])
scrivi(E, SR(E, "self.fm_prev = fm", "self.fm_prev = fm", dopo="self.F_DES = p.F_DES"),
       SR(E, "self.fm_prev = fm", "self.win = deque(", dopo="self.F_DES = p.F_DES"), spiega=[
    ("self.win = deque(", "La finestra. Da dentro a fuori: <code>self.F_DES - fm</code> è un numero, l'errore adesso (+0.005 N con "
     "<code>seed=5</code>). Le parentesi quadre ne fanno una lista di un elemento, <code>[0.005]</code>. <code>* N_WIN</code> ripete "
     "la lista 50 volte: 50 elementi uguali, <b>nessun calcolo</b>. Infine <code>deque(..., maxlen=N_WIN)</code> trasforma la lista in "
     "una coda lunga al massimo 50: quando <code>step</code> aggiungerà un errore nuovo, il più vecchio uscirà da solo. Nasce già piena "
     "perché l'actor vuole sempre 54 numeri, anche al primo passo."),
])
prova("""from collections import deque
lista = [0.005] * 3
print(lista)
w = deque(lista, maxlen=3)
w.append(0.1)
print(w)
w.append(0.2)
print(w)""", titolo="Prova: la finestra in piccolo", nota="""Con 3 posti invece di 50, per leggerla tutta. <code>[0.005] * 3</code> è
la stessa lista ripetuta. Ogni <code>append</code> mette un numero a destra e, a coda piena, ne fa uscire uno a sinistra. In
<code>step</code> succederà ogni 10 ms: dopo 50 passi le copie sono finite.""")
scrivi(E, S(E, "self.win = deque("),
       SR(E, "self.win = deque(", "self.info0 = info"), spiega=[
    ("self.a_prev = np.zeros(2", "L'azione «precedente»: un array <code>[0, 0]</code> di float32, come le azioni. a = 0 vuol dire B_nom "
     "e F_add nulla, cioè proprio le manopole usate durante la discesa: è quello che è successo davvero."),
    ('self.fn_last = sim.log["fn"][-1]', "<code>sim.log[\"fn\"]</code> è la lista della forza <b>vera</b>; <code>[-1]</code> ne prende "
     "l'ultimo valore. Al livello 6 la reward calcola la derivata della forza vera millisecondo per millisecondo, e per il primo "
     "millisecondo di un passo le serve il valore subito prima."),
    ("self.info0 = info", "Anche <code>info</code> si tiene in <code>self</code>: <code>step</code> lo ricopierà nel suo "
     "<code>info</code> a ogni passo, così ogni riga del registro del training sa di che paziente era."),
])
scrivi(E, S(E, "self.info0 = info"),
       S(E, "self.info0 = info", "return self._obs(0.0), dict(self.info0)"), spiega=[
    ("return self._obs(0.0), dict(self.info0)", "La regola 3: due cose. La prima è <code>self._obs(0.0)</code>: chiama "
     "<code>_obs</code> (riga ⟦sac_env.py|def _obs(self, dfdt)⟧), e lo <code>0.0</code> va nel suo parametro <code>dfdt</code>. "
     "<b>Non è un tempo</b>: è la derivata della forza, zero perché un passo prima non c'è. <code>_obs</code> mette insieme la "
     "finestra, la derivata, <code>self.sim.adm.v</code> e <code>self.a_prev</code> nei 54 numeri. La seconda è "
     "<code>dict(self.info0)</code>, una <b>copia</b> di <code>info</code>: chi la riceve può modificarla senza toccare quella "
     "dell'ambiente."),
])
t("""<h3>Cosa esce da reset, e dove va</h3>
<p><code>reset</code> è un metodo dell'ambiente: quello che restituisce non torna all'ambiente, va a chi lo ha chiamato. Le uscite
sono due, e vanno in due posti diversi:</p>
<ul>
<li><b>restituite</b>, l'osservazione e <code>info</code>: vanno a chi ha scritto <code>o, info = env.reset()</code>. Nel training è
<code>train_sac.py</code>, che passa <code>o</code> all'actor (<code>agent.act(o)</code>) per scegliere la prima azione, e tiene
<code>info</code> per il registro;</li>
<li><b>lasciate in <code>self</code></b>: <code>sim</code>, <code>t_start</code>, <code>F_DES</code>, <code>fm_prev</code>,
<code>win</code>, <code>a_prev</code>, <code>fn_last</code>, <code>info0</code>. Restano nell'ambiente, e le usa <code>step</code>.</li>
</ul>
<p>L'actor non vede mai la seconda lista: vede solo i 54 numeri.</p>""")
t("""<h3>Cosa vede l'actor: _obs</h3>
<p>Prima le scale, il terzo gruppo di costanti. Un errore di forza vale qualche centesimo di newton, una velocità qualche centesimo
di m/s, una derivata qualche N/s. Una rete impara male se un ingresso vale 0.001 e un altro 5: i pesi del primo strato dovrebbero avere
grandezze diversissime, e l'ottimizzatore fa passi della stessa grandezza per tutti. Dividendo ogni grandezza per la sua scala
tipica, tutti gli ingressi stanno intorno a ±1. Nel collaudo (livello 7) misurerai che è vero.</p>""")
scrivi(E, K(E, "TODO: E_SCALE, DFDT_SCALE, V_SCALE"),
       S(E, "", "# ---- scale dell'osservazione", "^E_SCALE = 0.2", "^DFDT_SCALE = 5.0", "^V_SCALE = 0.02"), spiega=[
    ("E_SCALE = 0.2", "<b>Cosa:</b> la scala dell'errore di forza, 0.2 N. Un errore di 0.2 N diventa 1. <b>Da dove:</b> dall'ordine di "
     "grandezza: errori tipici di qualche centesimo, nei sussulti fino a circa 1 N (cioè 5). <b>Dove:</b> in <code>_obs</code>."),
    ("DFDT_SCALE = 5.0", "<b>Cosa:</b> la scala della derivata della forza misurata, 5 N/s. <b>Da dove:</b> la derivata arriva a "
     "qualche N/s; il suo rumore, circa 0.28 N/s, diventa 0.06."),
    ("V_SCALE = 0.02", "<b>Cosa:</b> la scala della velocità dell'ammettenza v_in, 2 cm/s. <b>Da dove:</b> verso la pelle v_in è "
     "limitata a V_CONTACT: con 2 cm/s il massimo è 1 (con 5 cm/s è 2.5, ancora un numero piccolo)."),
])
t("""<p>Il <code>TODO</code> delle scale era sotto quello dell'azione, che è ancora lì: il gruppo dell'azione lo scriverai al livello
5, al posto suo, e alla fine i gruppi saranno nell'ordine giusto.</p>""")
scrivi(E, K(E, "TODO: finestra / E_SCALE", 'raise NotImplementedError("LIVELLO 4: AdmittanceEnv._obs")'),
       S(E, "e = np.asarray(self.win, dtype=np.float32) / E_SCALE", "extra = np.array([dfdt / DFDT_SCALE",
         "return np.concatenate([e, extra])"), spiega=[
    ("e = np.asarray(self.win", "La finestra (una <code>deque</code>) diventa un array di 50 float32, diviso per la sua scala."),
    ("extra = np.array(", "Gli altri quattro numeri, in quest'ordine: la derivata scalata; <code>self.sim.adm.v</code>, la velocità "
     "dell'ammettenza verso la pelle dopo il clamp, scalata; le due azioni del passo prima, già fra −1 e 1."),
    ("return np.concatenate(", "I 50 e i 4 attaccati in un array solo di 54 float32: la regola 5."),
])
t("""<div class="box"><b>Perché proprio questi numeri.</b> L'actor deve vedere quello che vedrebbe sul robot vero: la forza
<b>misurata</b> (ritardata e rumorosa) e la velocità comandata v_in, che il PC conosce. Non vede la forza vera, la rigidezza del
paziente, il ritardo: sul robot non ci saranno. Le due azioni precedenti gli dicono dove sono le manopole adesso: senza, non potrebbe
sapere se una nuova azione è un salto (e i salti costano, livello 6).</div>""")
prova("""from sac_env import AdmittanceEnv
env = AdmittanceEnv()
o, info = env.reset(seed=5)
for k, v in info.items():
    print(f"{k:13s} {v:.4f}")
print("t_start", round(env.t_start, 3), "  forma", o.shape, o.dtype)
print("finestra", o[:3], "...  ultimi 4:", o[50:])""", nota="""Leggila dall'alto: la V_CONTACT del training, il paziente (a
riposo, con k anteriore e laterale), il ritardo (lettura + attuazione = 9 ms), i sussulti. La scansione parte a 5.678 s simulati.
L'osservazione ha 54 float32: la finestra è tutta uguale (è nata piena dello stesso errore), la derivata è zero, v_in è piccola, le
azioni precedenti sono zero.""")
prova("""from sac_env import AdmittanceEnv
env = AdmittanceEnv()
o, info = env.reset(seed=5, options=dict(k_ant=480.0, k_lat=800.0, delay_steps=8, events_seed=7))
print(info["k_ant"], info["k_lat"], info["delay_steps"], env.sim.ft.buf.maxlen)
print(env.sim.tissue.stiff)""", nota="""Con le opzioni: il paziente e il ritardo scelti a mano arrivano davvero nel simulatore (la coda
del sensore ha 8 + 1 posti).""")
prova("""import numpy as np
from sac_env import AdmittanceEnv, N_SIM, N_WIN
env = AdmittanceEnv()
o, info = env.reset(seed=5)
t, nc, fm = np.array(env.sim.log["t"]), np.array(env.sim.log["ncontact"]), np.array(env.sim.log["fmeas"])
print("millisecondi simulati dentro reset:", len(t))
print("la forza vera supera 1 mN a       ", round(t[np.argmax(nc > 0)], 3), "s")
print("la forza misurata supera 2 N a    ", round(env.sim.traj.t_contact, 3), "s")
print("la scansione parte (t_start) a    ", round(env.t_start, 3), "s")
vere = env.F_DES - fm[-N_SIM * N_WIN:].reshape(N_WIN, N_SIM).mean(axis=1)
copie = np.array(env.win)
print("finestra: copie", round(copie[0], 4), "N, storia vera da", round(vere.min(), 4), "a", round(vere.max(), 4), "N")
print("differenza massima fra le due:", round(np.abs(vere - copie).max(), 4), "N")""",
      titolo="Prova: dentro reset", nota="""Il registro della simulazione conferma la linea del tempo dell'inizio del capitolo:
quanti millisecondi gira <code>reset</code>, quando la sonda tocca (<code>ncontact</code> è la forza vera sopra 1 mN), quando la
forza misurata passa i 2 N e quando parte la
scansione. Le ultime due righe confrontano le 50 copie con le 50 medie vere degli ultimi 500 ms: la differenza è di
centesimi di newton.""")
verifica(4)
t("""<p><b>Cosa hai adesso.</b> Ogni episodio ha un paziente nuovo, la sonda è già sulla pelle e la scansione è appena partita; l'actor
riceve la sua prima osservazione. Manca il passo: dare un'azione e far avanzare il mondo.</p>
<pre class="cmd">git add -A && git commit -m "Livello 4: reset e osservazione"</pre>""")

# =====================================================================================================================
cap("step", "5", "step: l'azione, dieci millisecondi, la nuova osservazione", "le manopole, la rampa, le due forze, terminated e "
    "truncated", corto="step")
t("""
<p><b>Dove siamo.</b> <code>reset</code> mette la sonda sulla pelle. <b>Cosa fai.</b> Il cuore dell'ambiente: <code>step</code>. Qui i
due numeri dell'actor diventano le manopole del tuo livello 2. In ordine:</p>
<ol>
<li>l'azione diventa le due manopole, <code>b_factor</code> e <code>F_add</code>;</li>
<li>10 ms di simulazione, con <code>F_add</code> a rampa;</li>
<li>si leggono le forze: quella vera per il voto, quella misurata per l'osservazione;</li>
<li>il voto, l'osservazione, la fine dell'episodio, le cinque cose della regola 4.</li>
</ol>
<h3>1. Le costanti dell'azione</h3>""")
scrivi(E, K(E, "TODO: B_RANGE, F_ADD_MAX"),
       S(E, "", "# ---- l'azione", "B_RANGE = 0.2", "F_ADD_MAX = 1.0"), spiega=[
    ("B_RANGE = 0.2", "<b>Cosa:</b> di quanto il SAC può spostare lo smorzamento: ±20 % attorno a B_nom. Con B_nom = 12.247 Ns/m, "
     "B_d va da 9.80 a 14.70 Ns/m. <b>Da dove:</b> deciso da te: una correzione del controllore, non un controllore nuovo. "
     "<b>Dove:</b> in <code>step</code>, qui sotto."),
    ("F_ADD_MAX = 1.0", "<b>Cosa:</b> la forza aggiunta massima, 1 N. <b>Da dove:</b> deciso da te (tornato a 1 N dopo che ±2 N non "
     "batteva il B costante). Basta: la forza che fa seguire perfettamente la pelle nel sussulto peggiore (15 mm con σ = 0.15 s, "
     "velocità di picco 15 mm / 0.15 s · e^(−1/2) ≈ 6.1 cm/s) con B al massimo vale 14.7 · 0.061 ≈ 0.9 N."),
])
t("<h3>2. L'azione diventa le manopole</h3>")
scrivi(E, K(E, "TODO: azione -> manopole", 'raise NotImplementedError("LIVELLO 5: AdmittanceEnv.step")'),
       S(E, "a = np.clip(np.asarray(action", "        sim = self.sim", "sim.b_factor = 1.0 + B_RANGE"), spiega=[
    ("a = np.clip(", "L'actor dà già numeri fra −1 e 1, ma <code>step</code> deve funzionare con chiunque lo chiami (azioni a caso, "
     "<code>check_env</code>, un errore): si taglia dentro lo spazio. <code>np.asarray(..., float32)</code> accetta liste, tuple, "
     "array float64."),
    ("        sim = self.sim", "Un nome corto."),
    ("sim.b_factor = 1.0 + B_RANGE", "La prima manopola: a_B = −1 dà 0.8, 0 dà 1, +1 dà 1.2. Il controllore la usa a ogni millisecondo "
     "(<code>B_d = self.B_nom * self.b_factor</code>, il tuo livello 2) e resta ferma per i 10 ms."),
])
t("<h3>3. Dieci millisecondi, con la rampa</h3>")
scrivi(E, S(E, "sim.b_factor = 1.0 + B_RANGE"),
       SR(E, "sim.b_factor = 1.0 + B_RANGE", "            sim.step()"), spiega=[
    ("F_prev, F_new", "Da dove si parte (la <code>F_add</code> alla fine del passo prima) e dove si vuole arrivare (1 N per a_F)."),
    ("for k in range(N_SIM):", "Dieci giri, uno per millisecondo."),
    ("sim.F_add = F_prev + (F_new", "La rampa: al giro k la forza ha fatto (k + 1)/10 della strada; all'ultimo giro vale esattamente "
     "<code>F_new</code>. Un gradino di 1 N ogni 10 ms sarebbe un colpo all'ammettenza (massa virtuale 50 g); la rampa lo spalma sui "
     "10 ms. Per lo smorzamento la rampa non serve: anche il salto più grande (4.9 Ns/m) a 2 cm/s cambia la forza di smorzamento di "
     "circa 0.1 N."),
    ("            sim.step()", "Un millisecondo del controllore di <code>prof</code>, con le manopole come sono adesso."),
])
t("<h3>4. Le due forze</h3>")
scrivi(E, SR(E, "sim.F_add = F_prev + (F_new", "            sim.step()"),
       SR(E, "sim.F_add = F_prev + (F_new", "self.win.append(self.F_DES - fm)"), spiega=[
    ('fn = np.asarray(sim.log["fn"]', "Le 10 forze <b>vere</b> dei 10 ms appena simulati, una per millisecondo: vanno alla reward."),
    ('fm = float(np.mean(sim.log["fmeas"]', "La forza <b>misurata</b> (ritardata e rumorosa), media sui 10 ms: va all'osservazione."),
    ("dfdt_obs =", "La derivata della forza misurata, da due medie distanti 10 ms: (fm − fm_prev) / 0.01 s. Il rumore delle due medie "
     "(circa 2 mN l'una) diventa circa 0.28 N/s."),
    ("        self.fm_prev = fm", "Per il passo dopo."),
    ("self.win.append(", "Il nuovo errore entra a destra nella finestra; quello di mezzo secondo fa esce a sinistra."),
])
t("""<div class="box"><b>Due forze, due scopi.</b> L'osservazione usa la forza misurata: sul robot l'actor avrà solo quella, e se
imparasse sulla forza vera vedrebbe sul robot un segnale diverso da quello su cui ha imparato. La reward usa la forza vera: è un voto
dato in simulazione, che sul robot non servirà, e deve contare quello che sente il paziente.</div>
<h3>5. Il voto, l'osservazione, la fine</h3>""")
scrivi(E, S(E, "self.win.append(self.F_DES - fm)"),
       S(E, "self.win.append(self.F_DES - fm)", "", "reward, terms = self._reward(fn, a)", "", "self.a_prev = a",
         "obs = self._obs(dfdt_obs)", "terminated = False", "truncated = sim.data.time - self.t_start",
         "info = dict(self.info0, **terms", "return obs, reward, terminated, truncated, info"), spiega=[
    ("reward, terms = self._reward(fn, a)", "Il voto del passo e i suoi termini (livello 6). Va calcolato <b>prima</b> di aggiornare "
     "<code>a_prev</code>, perché <code>_reward</code> confronta l'azione nuova con la precedente."),
    ("self.a_prev = a", "Adesso l'azione nuova diventa «la precedente», per l'osservazione e per il passo dopo."),
    ("obs = self._obs(dfdt_obs)", "La nuova osservazione, con la derivata appena calcolata."),
    ("terminated = False", "Nessun fallimento chiude l'episodio: anche perdendo il contatto si va avanti, con una penalità, come "
     "succederebbe sul robot. Se la perdita di contatto chiudesse l'episodio, l'agente potrebbe imparare a staccarsi apposta per smettere "
     "di pagare costi."),
    ("truncated =", "Vero quando sono passati 27 s dall'inizio della scansione. Il <code>− 1e-9</code>: il tempo di MuJoCo è una somma "
     "di 0.001, e dopo 27 000 somme può valere 26.999999999; senza tolleranza l'episodio durerebbe 2701 passi."),
    ("info = dict(self.info0, **terms", "Un dizionario nuovo: le voci di <code>info0</code> (il paziente), quelle di <code>terms</code> "
     "(i <code>**</code> «spacchettano» un dizionario) e due in più, lo smorzamento dell'ultimo millisecondo e la forza aggiunta."),
    ("return obs, reward, terminated, truncated, info", "La regola 4: cinque cose, in quest'ordine."),
])
t("""<p>Adesso <code>step</code> è scritto, ma chiama <code>self._reward</code>, che è ancora un <code>raise</code>:</p>""")
prova("""import numpy as np
from sac_env import AdmittanceEnv
env = AdmittanceEnv()
env.reset(seed=1)
env.step(np.zeros(2))""", fallisce=True)
t("""<p>Per provare <code>step</code> da solo si sostituisce <code>_reward</code> con una funzione finta, solo su questo oggetto.
Funziona perché Python, quando scrivi <code>env._reward</code>, cerca prima negli attributi dell'oggetto e solo dopo nella classe.
Con lo stesso trucco si mette una «spia» su <code>sim.step</code>, per vedere la rampa millisecondo per millisecondo.</p>""")
prova("""import numpy as np
from sac_env import AdmittanceEnv
env = AdmittanceEnv()
env.reset(seed=1, options=dict(k_ant=450.0, k_lat=700.0, delay_steps=3, events_seed=0))

def finta(fn, a):              # al posto di _reward, che scrivi al livello 6
    env.fn_last = fn[-1]
    return 0.0, {}
env._reward = finta

visti, vero_step = [], env.sim.step
def spia():                    # annota F_add prima di ogni millisecondo
    visti.append(round(env.sim.F_add, 2))
    vero_step()
env.sim.step = spia
o, r, te, tr, info = env.step(np.array([0.0, 1.0]))
print("F_add nei 10 ms:", visti)
env.sim.step = vero_step

n = 1
while not tr:
    o, r, te, tr, info = env.step(np.array([-1.0, 0.0]))
    n += 1
print("passi:", n, "  secondi:", round(env.sim.data.time - env.t_start, 3), "  B_d:", round(info["B_d"], 3))""",
      nota="""La rampa sale di 0.1 N al millisecondo. L'episodio dura esattamente 2700 passi, 27 s. Con a_B = −1 lo smorzamento è
B_nom × 0.8 = 9.798 Ns/m.""")
verifica(5)
t("""<p><b>Cosa hai adesso.</b> L'ambiente gira: azione dentro, 10 ms di simulazione, osservazione fuori, fine per tempo dopo 2700
passi. Manca il voto.</p>
<pre class="cmd">git add -A && git commit -m "Livello 5: step"</pre>""")

# =====================================================================================================================
cap("reward", "6", "_reward: il voto di ogni passo", "cinque costi sulla forza vera, scalati e pesati; da dove vengono i pesi",
    corto="reward")
t(f"""
<p><b>Dove siamo.</b> L'ambiente gira ma non dà un voto, e senza voto non c'è niente da migliorare. <b>Cosa fai.</b> L'ultimo metodo
dell'ambiente.</p>
<p>Il SAC cerca di rendere grande il <b>ritorno</b>: la somma delle reward future, ognuna scontata di γ = 0.99 a passo, più un premio
per restare curioso (l'entropia, parte B). La nostra reward è <b>meno un costo</b>: sempre ≤ 0, come quella di Pendulum. Il voto
migliore possibile è zero (forza esattamente a 5 N, ferma, manopole ferme, sempre in contatto) e non succederà mai: il SAC cerca la
reward meno negativa.</p>
<div class="box">La reward non è una loss. Una loss si porta verso zero con il gradiente; la reward è un dato che arriva
dall'ambiente, e il SAC massimizza la sua somma. Le loss del SAC sono altre tre (critic, actor, α), e le scriverai nella parte B.</div>
<p>I cinque costi del piano, tutti calcolati sulla forza <b>vera</b> dei 10 ms:</p>
<ul>
<li><b>errore</b> (e_F / 0.1 N)²: il termine principale;</li>
<li><b>sovrappressione</b> (max(0, F − F_des) / 0.1 N)²: premere troppo è peggio che premere poco, per il paziente;</li>
<li><b>oscillazione</b> ((dF/dt) / 5 N/s)²: è il modo in cui sbaglia uno smorzamento troppo basso;</li>
<li><b>scatti delle azioni</b> Δa_B² + Δa_F²: il SAC pesca le azioni a caso, e senza questo termine farebbe saltare le manopole a ogni
passo;</li>
<li><b>perdita di contatto</b>: la frazione dei 10 ms con la forza vera sotto 1 N.</li>
</ul>
<p>Perché i quadrati: un errore doppio costa quattro volte tanto. Pochi errori grandi pesano più di tanti piccoli, che è quello che
conta per il paziente.</p>
<h3>1. Le costanti della reward</h3>""")
scrivi(E, K(E, "TODO: R_E_SCALE"),
       S(E, "", "# ---- reward: scale e pesi", "R_E_SCALE = 0.1", "R_DFDT_SCALE = 5.0", "W_ERR, W_OVER, W_OSC, W_DA, W_LOSS",
         "F_LOSS = 1.0"), spiega=[
    ("R_E_SCALE = 0.1", "<b>Cosa:</b> la scala dell'errore nella reward, 0.1 N: un errore di 0.1 N costa 1, l'unità di costo. "
     "<b>Da dove:</b> deciso nel piano. È metà della scala dell'osservazione: qui non serve stare intorno a ±1, serve che un errore "
     "di un decimo di newton sia «un costo intero»."),
    ("R_DFDT_SCALE = 5.0", "<b>Cosa:</b> la scala della derivata nella reward, 5 N/s, come nell'osservazione."),
    ("W_ERR, W_OVER, W_OSC, W_DA, W_LOSS", "<b>Cosa:</b> i cinque pesi, con un'assegnazione multipla. Errore 1 (il riferimento); "
     "sovrappressione 1, quindi sopra F_des l'errore conta il doppio; oscillazione 0.1; scatti 0.1; perdita di contatto 10, più di "
     "tutto il resto insieme. <b>Da dove:</b> misurati, vedi la tabella qui sotto."),
    ("F_LOSS = 1.0", "<b>Cosa:</b> sotto 1 N di forza vera il contatto è perso. <b>Da dove:</b> è la stessa soglia "
     "<code>F_CONTACT_OK</code> che ferma il clock della traiettoria."),
])
t(f"""<p><b>Come sono stati scelti i pesi: misurando.</b> Il piano diceva di stampare i termini con politiche costanti e casuali, poi
scegliere. Queste sono le medie per passo, sulla diagonale per 27 s, sussulti con seme 0, V_CONTACT 2 cm/s:</p>
{tabella_costi()}
<ul>
<li>Quando tutto va bene (prime due righe) contano solo errore e sovrappressione, e B ×0.8 costa meno di B ×1: è l'inseguimento.</li>
<li>Quando l'anello oscilla (terza riga) il costo sale soprattutto per l'<b>errore</b>; l'oscillazione, con peso 0.1, aggiunge
circa 0.06. Serve a distinguere, a parità di errore, la politica che fa vibrare la forza.</li>
<li>Gli scatti delle azioni casuali costano circa 1.3 × 0.1 ≈ 0.13 a passo, quasi il doppio di tutto il costo di B ×0.8: abbastanza
da spingere verso azioni lisce quando l'errore è piccolo.</li>
<li>La perdita di contatto, se succede, costa 10 a passo. In queste prove non succede mai: il termine è lì per il caso che non hai
ancora visto.</li>
</ul>
<p>Sono pesi ragionevoli, non ottimi. Se il training si comporta male, sono fra le prime cose da guardare.</p>
<h3>2. Le grandezze dei 10 ms</h3>""")
scrivi(E, K(E, "TODO: errore, sovrappressione, derivata", 'raise NotImplementedError("LIVELLO 6: AdmittanceEnv._reward")'),
       S(E, "e = self.F_DES - fn", "over = np.maximum(0.0, fn - self.F_DES)", "dfdt = np.diff(np.concatenate([[self.fn_last], fn]))",
         "self.fn_last = fn[-1]"), spiega=[
    ("e = self.F_DES - fn", "I 10 errori, uno per millisecondo (numpy fa la sottrazione elemento per elemento). Positivo vuol dire "
     "«premo troppo poco»."),
    ("over = np.maximum(", "Solo l'eccesso sopra F_des: dove la forza è sotto, zero."),
    ("dfdt = np.diff(", "La derivata della forza vera, millisecondo per millisecondo. Davanti alle 10 forze si mette l'ultima del passo "
     "prima (<code>fn_last</code>): così le differenze sono 10 e non 9, e non c'è un buco fra un passo e l'altro. Si divide per "
     "<code>dt</code>, 1 ms."),
    ("self.fn_last = fn[-1]", "L'ultima forza di questo passo, per il prossimo."),
])
t("<h3>3. I cinque costi</h3>")
scrivi(E, S(E, "self.fn_last = fn[-1]"),
       S(E, "self.fn_last = fn[-1]", "c_err = float(", "c_over = float(", "c_osc = float(", "c_da = float(", "c_loss = float("),
       spiega=[
    ("c_err = float(", "La media sui 10 ms dell'errore scalato al quadrato. <code>float(...)</code> lo rende un numero Python."),
    ("c_over = float(", "Lo stesso per la sovrappressione."),
    ("c_osc = float(", "Lo stesso per la derivata, con la sua scala."),
    ("c_da = float(", "Lo scatto delle manopole: la somma (non la media) dei quadrati delle differenze fra azione nuova e precedente, "
     "Δa_B² + Δa_F². Sulle azioni normalizzate, senza unità: le due manopole pesano uguale. Per questo <code>step</code> chiama "
     "<code>_reward</code> prima di aggiornare <code>a_prev</code>."),
    ("c_loss = float(", "<code>fn &lt; F_LOSS</code> è un array di vero/falso; la media lo tratta come 1 e 0, quindi dà la frazione "
     "dei 10 ms senza contatto."),
])
t("<h3>4. Il voto</h3>")
scrivi(E, S(E, "c_loss = float("),
       S(E, "c_loss = float(", "cost = W_ERR * c_err", "terms = dict(c_err=c_err", "e_rms=float(np.sqrt(", "return -cost, terms"),
       spiega=[
    ("cost = W_ERR", "La somma pesata dei cinque costi."),
    (("terms = dict(", "e_rms=float("), "I termini, che <code>step</code> mette in <code>info</code>: li leggerai nel registro del "
     "training e nella valutazione. In più <code>e_rms</code>, l'errore quadratico medio in newton dei 10 ms: <b>non</b> entra nella "
     "reward, è la metrica che leggerai tu."),
    ("return -cost, terms", "Il voto è meno il costo."),
])
prova("""import numpy as np
from sac_env import AdmittanceEnv
env = AdmittanceEnv()
env.reset(seed=0)
zero = np.zeros(2, dtype=np.float32)
env.fn_last, env.a_prev = 4.9, zero
print("0.1 N sotto:", env._reward(np.full(10, 4.9), zero))
env.fn_last, env.a_prev = 5.1, zero
print("0.1 N sopra:", env._reward(np.full(10, 5.1), zero))
env.fn_last, env.a_prev = 5.0, zero
print("scatto di a_F da 0 a 1:", env._reward(np.full(10, 5.0), np.array([0.0, 1.0], dtype=np.float32))[0])""",
      nota="""Tre conti da fare a mente prima di guardare. 0.1 N sotto costa 1 (solo l'errore). 0.1 N sopra costa 2 (errore più
sovrappressione). Una forza perfetta con uno scatto pieno di una manopola costa 1 × 0.1 = 0.1.""")
prova("""import numpy as np
from sac_env import AdmittanceEnv
for aB in (-1.0, 0.0):
    env = AdmittanceEnv()
    env.reset(seed=0, options=dict(k_ant=485.0, k_lat=810.0, delay_steps=1, events_seed=0))
    R, T = 0.0, []
    for _ in range(300):
        o, r, te, tr, info = env.step(np.array([aB, 0.0]))
        R += r
        T.append([info[k] for k in ("c_err", "c_over", "c_osc", "c_da", "c_loss")])
    print(f"a_B = {aB:+.0f}: ritorno di 3 s {R:8.2f}   medie", np.round(np.mean(T, axis=0), 4))""",
      nota="""Tre secondi della diagonale con due azioni costanti: B ×0.8 ha un ritorno migliore di B ×1, come nella tabella.""")
verifica(6)
t("""<p><b>Cosa hai adesso.</b> L'ambiente è completo: le cinque regole sono rispettate, ogni passo ha un voto. Prima di metterci sopra
un agente lo collaudi da solo.</p>
<pre class="cmd">git add -A && git commit -m "Livello 6: reward"</pre>""")

# =====================================================================================================================
cap("collaudo", "7", "Collaudo dell'ambiente", "check_env, le scale misurate, il muro con azioni costanti, le due baseline",
    corto="Collaudo")
t("""<p><b>Dove siamo.</b> L'ambiente è scritto. <b>Cosa fai.</b> Lo collaudi come si collauda un banco prova prima di misurarci sopra:
non scrivi codice nel progetto, lanci tre prove e controlli che i risultati abbiano senso fisico.</p>
<h3>1. Le regole: check_env</h3>
<p>Gymnasium ha un controllore delle regole: chiama <code>reset</code> e <code>step</code> in vari modi e controlla forme, tipi e
riproducibilità.</p>""")
prova("""import re
import warnings
from gymnasium.utils.env_checker import check_env
from sac_env import AdmittanceEnv
with warnings.catch_warnings(record=True) as avvisi:
    warnings.simplefilter("always")
    check_env(AdmittanceEnv(), skip_render_check=True)
for a in avvisi:
    print("avviso:", re.sub(r"\\x1b\\[[0-9;]*m", "", str(a.message))[:110])
print("check_env: nessun errore")""", nota="""Nessun errore. Gli avvisi sui limiti infiniti dell'osservazione sono quelli previsti al
livello 3: li hai scelti tu, perché nessuna delle 54 grandezze ha un limite fisico preciso.""")
t("<h3>2. Le scale: i numeri dell'osservazione stanno intorno a ±1?</h3><p>Un episodio intero con un paziente medio, 11 ms di "
  "ritardo, sussulti, B ×0.8. Per ogni gruppo di ingressi, in valore assoluto: la mediana, il valore che supera il 99 % dei passi "
  "e il massimo.</p>")
prova("""import numpy as np
from sac_env import AdmittanceEnv
env = AdmittanceEnv()
o, info = env.reset(seed=0, options=dict(k_ant=485.0, k_lat=810.0, delay_steps=11, events_seed=1))
O, tr = [o], False
while not tr:
    o, r, te, tr, info = env.step(np.array([-1.0, 0.0]))
    O.append(o)
O = np.abs(np.array(O))
for nome, col in (("errore / E_SCALE", O[:, :50]), ("dF/dt / DFDT_SCALE", O[:, 50]), ("v_in / V_SCALE", O[:, 51])):
    print(f"{nome:20s} mediana: {np.median(col):5.2f}   99 %: {np.percentile(col, 99):5.2f}   massimo: {col.max():5.2f}")
print("sussulti nell'episodio:", info["n_events"])""", nota="""Quasi sempre sotto 1, nei sussulti qualche unità: per una rete sono
numeri della stessa grandezza. Se un gruppo arrivasse a centinaia, la sua scala sarebbe sbagliata.""")
t(f"""<h3>3. La fisica: il muro con azioni costanti</h3>
<p>Con un'azione fissa l'ambiente diventa il controllore di <code>prof</code> con un altro smorzamento: i risultati devono avere
senso fisico. Questa è la griglia misurata sulla diagonale (27 s, V_CONTACT 2 cm/s, sussulti con seme 0, rigidezza uniforme per vedere
il muro da solo; errore RMS della forza vera; «oscilla» quando la somma dei costi di oscillazione supera 100):</p>
{tabella_muro()}
<p>Per un addome a riposo il muro non c'è: meno smorzamento vuol dire meno errore (l'inseguimento), e B ×0.8 è il migliore. Per un
addome contratto il muro c'è, e si sposta con la rigidezza e con il ritardo: è il compromesso del tuo piano, misurato. Per questo i
pazienti contratti sono fuori dal training (<code>P_CONTRACTED = 0</code>) finché non decidi come trattarli.</p>
<div class="box"><b>Le due baseline.</b> Da qui escono gli avversari del SAC: la politica <b>nominale</b>, azione (0, 0), cioè il
controllore senza SAC; e il <b>miglior B costante</b>, azione (−1, 0), cioè B ×0.8. Battere la nominale è facile: basta scegliere
sempre ×0.8, e per farlo non serve una rete. Il SAC vale qualcosa solo se batte B ×0.8.</div>""")
verifica(7)
t("""<p><b>Cosa hai adesso.</b> Un ambiente collaudato, e due baseline con i loro numeri. Fine della parte A: adesso l'agente.</p>
<pre class="cmd">git add -A && git commit -m "Livello 7: ambiente collaudato"</pre>""")
