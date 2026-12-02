# Guida riga per riga, parte A: il simulatore (livello 2) e l'ambiente (livelli 3-7).
# Qui le voci di «Prima di cominciare»; i passi riga per riga sono in guida_a_passi.py.
# prova / errore: codice che build_guida.py ESEGUE sulla soluzione; l'uscita mostrata nella pagina e' quella vera.

from passi import passo, voce
from guida_a_passi import PASSI, PRIMA_2_IN_PIU

PRIMA = {}

PRIMA[2] = [
    voce("Attributo di un oggetto: <code>self.nome = valore</code>",
         "Dentro i metodi di una classe, <code>self</code> è l'oggetto stesso. Scrivere <code>self.b_factor = 1.0</code> nel costruttore crea un attributo che vive quanto l'oggetto: ogni metodo lo può leggere, e chiunque abbia l'oggetto lo può cambiare da fuori (<code>sim.b_factor = 1.2</code>).",
         "class Scatola:\n    def __init__(self):\n        self.x = 1.0\ns = Scatola()\nprint(s.x)\ns.x = 1.2\nprint(s.x)"),
    voce("Argomento con valore di default",
         "<code>def randomize_patient(tissue, rng, p_contracted=P_CONTRACTED)</code>: se chiami <code>randomize_patient(t, rng)</code>, <code>p_contracted</code> vale il default; se chiami <code>randomize_patient(t, rng, 1.0)</code>, vale quello che passi. Serve a dare un valore «normale» senza obbligare a scriverlo ogni volta. Lo stesso farai con <code>AdmittanceEnv(v_contact=V_CONTACT)</code> al livello 3.",
         "def f(a, p=0.0):\n    return a, p\nprint(f(1))\nprint(f(1, 1.0))"),
    voce("L'asterisco che «spacchetta»: <code>f(*tupla)</code>",
         "<code>rng.uniform(*K_ANT_RANGE)</code> con <code>K_ANT_RANGE = (410.0, 560.0)</code> è identico a <code>rng.uniform(410.0, 560.0)</code>: l'asterisco prende gli elementi della tupla e li passa come argomenti separati.",
         "def somma(a, b):\n    return a + b\nt = (2, 3)\nprint(somma(*t))"),
    voce("<code>rng.uniform(basso, alto)</code>",
         "<code>rng</code> è un generatore di numeri casuali di numpy (<code>np.random.default_rng(seme)</code>). <code>uniform(basso, alto)</code> restituisce un numero a caso fra i due, tutti con la stessa probabilità. Con lo stesso seme esce sempre la stessa sequenza.",
         "import numpy as np\nrng = np.random.default_rng(0)\nprint(rng.uniform(410.0, 560.0), rng.uniform(410.0, 560.0))\nrng = np.random.default_rng(0)\nprint(rng.uniform(410.0, 560.0))"),
]

PRIMA[3] = [
    voce("<code>import</code> e <code>from ... import ...</code>",
         "<code>import numpy as np</code> carica il modulo e lo chiama <code>np</code>. <code>from gymnasium import spaces</code> prende dal modulo <code>gymnasium</code> solo il sottomodulo <code>spaces</code>. Python cerca i moduli prima nella cartella da cui lanci lo script: per questo <code>from admittance_control import ...</code> trova il tuo file.", None),
    voce("Costanti in MAIUSCOLO",
         "Python non ha costanti vere: <code>N_SIM = 10</code> è una variabile come le altre. Il maiuscolo è una convenzione che dice «non cambiarla mentre il programma gira». Stanno in cima al file perché sono le scelte del progetto, tutte in un posto.", None),
    voce("Assegnazione multipla",
         "<code>W_ERR, W_OVER = 1.0, 1.0</code> assegna i valori nell'ordine: il primo al primo nome, il secondo al secondo.",
         "a, b, c = 1.0, 0.1, 10.0\nprint(a, b, c)"),
    voce("Una classe che ne estende un'altra: <code>class AdmittanceEnv(gym.Env)</code>",
         "La nostra classe <i>eredita</i> da <code>gym.Env</code>: ha già tutto quello che Gymnasium si aspetta da un ambiente (per esempio <code>np_random</code>) e noi aggiungiamo o riscriviamo i metodi <code>__init__</code>, <code>reset</code>, <code>step</code>. <code>super().__init__()</code> chiama il costruttore della classe madre, così la sua parte viene preparata.", None),
    voce("<code>spaces.Box(basso, alto, shape, dtype)</code>",
         "Descrive un vettore di numeri reali: quanti sono (<code>shape</code>), entro che limiti (<code>basso</code>, <code>alto</code>) e di che tipo. <code>np.inf</code> è l'infinito: nessun limite. Lo spazio serve a chi usa l'ambiente (l'agente, <code>check_env</code>) per sapere che forma hanno i dati, e a pescare azioni a caso con <code>sample()</code>.",
         "import numpy as np\nfrom gymnasium import spaces\nb = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)\nb.seed(0)\nprint(b, b.sample())"),
]

PRIMA[4] = [
    voce("<code>self.np_random</code>: il generatore dell'ambiente",
         "<code>super().reset(seed=5)</code> crea dentro l'ambiente un generatore numpy con quel seme; <code>super().reset(seed=None)</code> lascia quello che c'era. Da lì in poi ogni estrazione (<code>rng.uniform</code>, <code>rng.integers</code>) consuma numeri da quella sequenza.", None),
    voce("<code>x or {}</code>",
         "<code>or</code> restituisce il primo valore «vero». <code>None or {}</code> è <code>{}</code>; un dizionario pieno resta quello. Serve per avere sempre un dizionario, anche quando le opzioni non le passi.",
         "print(None or {})\nprint({'delay_steps': 8} or {})"),
    voce("<code>d.update(altro)</code> e <code>chiave in d</code>",
         "<code>update</code> copia nel dizionario tutte le voci di un altro (sovrascrivendo quelle con lo stesso nome). <code>'x' in d</code> dice se la chiave c'è.",
         "info = dict(v_contact=0.02)\ninfo.update(dict(k_ant=485.0, k_lat=810.0))\nprint(info, 'k_ant' in info, 'delay_steps' in info)"),
    voce("<code>deque([...], maxlen=n)</code> e <code>[x] * n</code>",
         "<code>[x] * 3</code> è la lista <code>[x, x, x]</code>. Una <code>deque</code> con <code>maxlen</code> tiene al massimo n elementi: con <code>append</code> il nuovo entra a destra e il più vecchio esce a sinistra.",
         "from collections import deque\nw = deque([0.0] * 3, maxlen=3)\nw.append(1.0); w.append(2.0)\nprint(list(w))"),
    voce("<code>np.concatenate</code> e <code>astype</code>",
         "<code>np.concatenate([a, b])</code> attacca due array in uno solo. <code>.astype(np.float32)</code> converte il tipo dei numeri.",
         "import numpy as np\nprint(np.concatenate([np.zeros(2), np.ones(3)]).astype(np.float32))"),
]

PRIMA[5] = [
    voce("<code>np.clip(x, basso, alto)</code>",
         "Taglia ogni numero dentro l'intervallo.",
         "import numpy as np\nprint(np.clip(np.array([-1.7, 0.3, 2.0]), -1.0, 1.0))"),
    voce("Indici negativi e fette: <code>lista[-10:]</code>",
         "<code>x[-1]</code> è l'ultimo elemento; <code>x[-10:]</code> sono gli ultimi 10.",
         "x = list(range(15))\nprint(x[-1], x[-10:])"),
    voce("<code>for _ in range(n)</code>",
         "Ripete n volte. Il nome <code>_</code> dice «il contatore non mi serve».", None),
    voce("<code>dict(base, **altro, chiave=valore)</code>",
         "Crea un dizionario nuovo partendo da <code>base</code>, aggiunge tutte le voci di <code>altro</code> (i due asterischi «spacchettano» un dizionario) e poi le voci scritte a mano.",
         "base = {'k_ant': 485.0}\naltro = {'c_err': 0.05}\nprint(dict(base, **altro, F_add=0.4))"),
]

PRIMA[6] = [
    voce("Operazioni su array interi",
         "Con numpy <code>5.0 - fn</code> fa la sottrazione per ogni elemento di <code>fn</code>; <code>x ** 2</code> eleva al quadrato ogni elemento; <code>np.mean</code> fa la media.",
         "import numpy as np\nfn = np.array([4.9, 5.1, 5.3])\ne = 5.0 - fn\nprint(e, (e / 0.1) ** 2, np.mean((e / 0.1) ** 2))"),
    voce("<code>np.maximum(0, x)</code> e <code>np.diff</code>",
         "<code>np.maximum(0, x)</code> tiene x dove è positivo e mette 0 dove è negativo. <code>np.diff</code> fa le differenze fra elementi vicini (un elemento in meno).",
         "import numpy as np\nx = np.array([-0.1, 0.2, 0.5])\nprint(np.maximum(0.0, x), np.diff(x))"),
    voce("Media di una condizione: <code>np.mean(fn &lt; 1.0)</code>",
         "<code>fn &lt; 1.0</code> è un array di vero/falso; la media lo tratta come 1 e 0, quindi dà la frazione di elementi veri.",
         "import numpy as np\nprint(np.mean(np.array([0.8, 1.2, 0.9, 2.0]) < 1.0))"),
]

PRIMA[2] = PRIMA[2] + PRIMA_2_IN_PIU
