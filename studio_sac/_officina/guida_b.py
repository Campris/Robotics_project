# Guida riga per riga, parte B: l'agente (sac.py, livelli 8-14).

from passi import passo, voce

PRIMA = {}
PASSI = {}

# =====================================================================================================================
PRIMA[8] = [
    voce("<code>np.zeros((righe, colonne), dtype=np.float32)</code>",
         "Una tabella di zeri di quella forma. float32 occupa 4 byte per numero (float64 ne occupa 8).",
         "import numpy as np\nt = np.zeros((3, 2), dtype=np.float32)\nprint(t, t.dtype, t.nbytes, 'byte')"),
    voce("Scrivere una riga: <code>tabella[i] = valori</code>",
         "Con un indice solo si scrive una riga intera. numpy converte da solo liste, numeri e bool nel tipo della tabella.",
         "import numpy as np\nt = np.zeros((3, 2), dtype=np.float32)\nt[1] = [0.5, -1]\nprint(t)"),
    voce("Pescare righe con un array di indici: <code>tabella[idx]</code>",
         "Se <code>idx</code> è un array di interi, <code>tabella[idx]</code> restituisce quelle righe, nell'ordine di <code>idx</code>, anche ripetute.",
         "import numpy as np\nt = np.arange(8).reshape(4, 2)\nprint(t[np.array([3, 0, 3])])"),
    voce("<code>__len__</code>",
         "Un metodo con questo nome speciale fa funzionare <code>len(oggetto)</code>.", None),
    voce("<code>torch.as_tensor(array)</code>",
         "Trasforma un array numpy in un tensore PyTorch dello stesso tipo, senza copiare i dati quando non serve.",
         "import numpy as np, torch\nx = torch.as_tensor(np.zeros((2, 3), dtype=np.float32))\nprint(x.dtype, x.shape)"),
]

PASSI[8] = [
    passo("L'inizio di sac.py", "sac.py", 1, 13,
          "Apri <code>sac.py</code>. Queste righe sono già nello scheletro: leggile e capiscile prima di scrivere sotto.",
          {(1, 5): "La docstring del modulo: un SAC con twin critic, reti target con soft update e α automatico, sul modello di CleanRL e Spinning Up.",
           6: "<code>copy</code>, per fare le copie vere dei critic (i target).",
           8: "numpy, per la memoria.",
           9: "PyTorch.",
           10: "I mattoni delle reti (<code>nn.Linear</code>, <code>nn.ReLU</code>, <code>nn.Module</code>, ...).",
           11: "Le funzioni senza parametri, come <code>F.mse_loss</code>.",
           13: "I limiti di log σ dell'actor, come costanti: −5 e 2 (livello 10)."},
          quando="Quando Python importa il file."),
    passo("Le tabelle della memoria", "sac.py", 17, 26,
          "Adesso la classe <code>ReplayBuffer</code>.",
          {17: "Una classe nuova. Non eredita da niente: è un semplice contenitore.",
           18: "La docstring: memoria circolare di transizioni.",
           20: "Il costruttore riceve le dimensioni dell'osservazione e dell'azione e quante righe tenere (di default un milione).",
           21: "Tre attributi in una riga: la dimensione, il segnalibro <code>ptr</code> (la riga dove si scriverà la prossima transizione) e <code>full</code> (se si è già fatto il giro).",
           22: "Le osservazioni: <code>size</code> righe da <code>obs_dim</code> numeri (54 per noi).",
           23: "Le azioni: righe da 2 numeri.",
           24: "Le reward: righe da 1 numero, cioè forma (size, 1).",
           25: "Le osservazioni dopo il passo.",
           26: "La «fine vera» (1.0 o 0.0), forma (size, 1)."},
          perche="Allocare tutto una volta evita di creare oggetti a ogni passo. Reward e fine hanno forma (size, 1) e non (size,): così, quando si pescano, sono tensori (256, 1) come l'uscita dei critic, e le operazioni fra loro non si «allargano» per sbaglio. Dimensione: con 300 000 passi la memoria ha 300 000 righe da 54 + 2 + 1 + 54 + 1 = 112 numeri float32 (4 byte l’uno), circa 134 MB.",
          quando="Una volta, all'inizio del training.",
          errore=("La trappola delle forme: un tensore (4,) sommato a uno (4, 1) non dà (4, 1) ma una matrice 4 × 4. Con la reward di forma sbagliata, il voto giusto dei critic diventerebbe una matrice e la loss sarebbe un numero senza senso, senza nessun errore.",
                  "import torch\nr = torch.zeros(4)\nq = torch.zeros(4, 1)\nprint((r + q).shape)")),
    passo("Scrivere una transizione", "sac.py", 28, 33,
          "Il metodo che il ciclo di training chiama a ogni passo.",
          {28: "<code>add</code> riceve le cinque parti della transizione.",
           29: "Tre scritture in una riga: osservazione, azione e reward alla riga <code>ptr</code>.",
           30: "Le altre due: osservazione dopo e fine.",
           31: "Il segnalibro avanza di uno.",
           32: "Se è arrivato in fondo...",
           33: "...torna a zero e segna che la memoria è piena: da qui in poi si sovrascrivono le transizioni più vecchie."},
          perche="Una memoria circolare tiene sempre le ultime <code>size</code> transizioni, senza mai crescere.",
          quando="A ogni passo di gioco, subito dopo <code>env.step</code>.",
          prova="import numpy as np\nfrom sac import ReplayBuffer\nb = ReplayBuffer(3, 2, size=3)\nfor i in range(4):\n    b.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 0.5), 0.0)\n    print('dopo add', i, '-> ptr', b.ptr, 'full', b.full, 'reward', b.rew[:, 0])"),
    passo("Quante righe e pescarne un mucchio", "sac.py", 35, 40,
          "Gli ultimi due metodi.",
          {35: "Il metodo speciale per <code>len(buffer)</code>.",
           36: "Se la memoria è piena le righe valide sono tutte; altrimenti sono quelle fino al segnalibro.",
           38: "<code>sample</code> pesca un mucchio di <code>batch_size</code> transizioni.",
           39: "<code>batch_size</code> indici interi a caso fra 0 e il numero di righe valide (escluso). Si possono ripetere.",
           40: "Le cinque tabelle a quegli indici, ognuna trasformata in tensore, restituite come tupla."},
          perche="Si pesca solo fra le righe già scritte: le altre sono zeri. Pescare a caso spezza la correlazione fra passi vicini (10 ms di distanza sono quasi la stessa situazione) e mescola pazienti e fasi del respiro diversi. <code>randint</code> ha un costo che non dipende dalla dimensione della memoria; <code>np.random.choice(n, k, replace=False)</code> (la tua versione della Scuola) mescola tutti gli n indici a ogni chiamata.",
          quando="A ogni aggiornamento, dentro <code>update</code>.",
          prova="import numpy as np, time\nfrom sac import ReplayBuffer\nb = ReplayBuffer(54, 2, size=1000)\nfor i in range(10):\n    b.add(np.zeros(54), np.zeros(2), float(i), np.zeros(54), 0.0)\nnp.random.seed(0)\no, a, r, o2, d = b.sample(6)\nprint(len(b), o.shape, a.shape, r.shape, d.shape, r[:, 0].tolist())\nn = 1_000_000\nt = time.time(); np.random.randint(0, n, size=256); t1 = time.time() - t\nt = time.time(); np.random.choice(n, 256, replace=False); t2 = time.time() - t\nprint(f'randint {t1 * 1000:.2f} ms   choice senza ripetizione {t2 * 1000:.2f} ms')"),
]

# =====================================================================================================================
PRIMA[9] = [
    voce("<code>nn.Module</code>",
         "La classe base di tutte le reti PyTorch. Una rete è una classe che eredita da <code>nn.Module</code>: nel costruttore crei gli strati e li salvi come attributi (PyTorch li registra e ne raccoglie i parametri), in <code>forward</code> scrivi come i dati li attraversano. Chiamare <code>rete(x)</code> chiama <code>forward(x)</code>.", None),
    voce("<code>nn.Linear(n_in, n_out)</code> e <code>nn.ReLU()</code>",
         "Uno strato lineare calcola <code>x·Wᵀ + b</code>: n_in numeri in ingresso, n_out in uscita, <code>n_in·n_out + n_out</code> parametri. La ReLU mette a zero i valori negativi: è la non linearità che permette alla rete di imparare funzioni curve.",
         "import torch, torch.nn as nn\nl = nn.Linear(3, 2)\nprint(sum(p.numel() for p in l.parameters()), nn.ReLU()(torch.tensor([-1.0, 0.5])))"),
    voce("<code>nn.Sequential(...)</code>",
         "Mette in fila degli strati: l'uscita di uno è l'ingresso del successivo.", None),
    voce("<code>torch.cat([a, b], dim=-1)</code>",
         "Attacca due tensori lungo l'ultima dimensione: da (B, 54) e (B, 2) a (B, 56). <code>dim=-1</code> vuol dire «l'ultima».",
         "import torch\nprint(torch.cat([torch.zeros(4, 54), torch.ones(4, 2)], dim=-1).shape)"),
]

PASSI[9] = [
    passo("Gli strati del critic", "sac.py", 44, 51,
          "Il critic è la rete più semplice del SAC.",
          {44: "Una classe che eredita da <code>nn.Module</code>: è una rete.",
           45: "La docstring: riceve (o, a), restituisce Q(o, a) con forma (B, 1).",
           47: "Il costruttore: dimensioni dell'osservazione e dell'azione, e quanti neuroni negli strati nascosti (256).",
           48: "Prepara la parte di <code>nn.Module</code>: senza questa riga PyTorch non registrerebbe gli strati.",
           (49, 51): "Tre strati lineari in fila: da 54 + 2 = 56 numeri a 256, ReLU, da 256 a 256, ReLU, da 256 a 1. L'istruzione va su tre righe perché è dentro le parentesi di <code>nn.Sequential</code>."},
          perche="Due strati nascosti da 256 e ReLU sono lo standard del SAC (paper, CleanRL, Spinning Up). L'ultimo strato non ha attivazione: il voto può essere qualunque numero reale, e nel nostro problema è sempre negativo.",
          quando="Il costruttore gira quattro volte all'inizio: Q1, Q2 e, per copia, i due target."),
    passo("Il forward del critic", "sac.py", 53, 54,
          "Come i dati attraversano la rete.",
          {53: "<code>forward</code> riceve un mucchio di osservazioni (B, 54) e di azioni (B, 2).",
           54: "Le attacca in (B, 56) e le fa passare per i tre strati: esce (B, 1)."},
          perche="L'azione è un <b>ingresso</b>, non un'uscita: la Q è definita per una coppia (stato, azione). È questo che permette all'actor di chiedere «e se facessi quest'altra azione, quanto varrebbe?».",
          quando="A ogni aggiornamento, molte volte: nel voto giusto (target), nella loss dei critic, nella loss dell'actor.",
          prova="import torch\nfrom sac import QNet\ntorch.manual_seed(0)\nq = QNet(54, 2)\nprint(q)\nout = q(torch.zeros(4, 54), torch.zeros(4, 2))\nprint(out.shape, 'parametri:', sum(p.numel() for p in q.parameters()))"),
]

# =====================================================================================================================
PRIMA[10] = [
    voce("<code>register_buffer(nome, tensore)</code>",
         "Salva un tensore dentro la rete senza farne un parametro: viene salvato con la rete e spostato su GPU con lei, ma l'ottimizzatore non lo tocca. Dopo, lo usi come <code>self.nome</code>.", None),
    voce("<code>torch.clamp(x, basso, alto)</code>",
         "Come <code>np.clip</code>, per i tensori. Dentro l'intervallo il gradiente passa; fuori è zero.", None),
    voce("<code>torch.distributions.Normal(mu, std)</code>",
         "Una gaussiana (anche una per elemento, se mu e std sono tensori). <code>rsample()</code> pesca un valore lasciando passare il gradiente verso mu e std; <code>sample()</code> lo stacca; <code>log_prob(x)</code> dà la log-densità in x.",
         "import torch\nmu = torch.tensor([0.0], requires_grad=True)\nN = torch.distributions.Normal(mu, torch.tensor([1.0]))\ntorch.manual_seed(0)\nprint(N.rsample().requires_grad, N.sample().requires_grad, N.log_prob(torch.tensor([0.0])))"),
    voce("<code>x.sum(dim=-1, keepdim=True)</code>",
         "Somma lungo l'ultima dimensione e tiene la dimensione (di lunghezza 1): da (B, 2) a (B, 1) invece che (B,).",
         "import torch\nx = torch.ones(3, 2)\nprint(x.sum(dim=-1).shape, x.sum(dim=-1, keepdim=True).shape)"),
]

PASSI[10] = [
    passo("Il corpo e le due teste", "sac.py", 58, 65,
          "L'actor è la rete che sceglie le azioni.",
          {58: "Una rete, come il critic.",
           59: "La docstring.",
           61: "Il costruttore riceve anche i limiti dell'azione (<code>act_low</code>, <code>act_high</code>, array di 2 numeri: −1 e 1 per noi).",
           62: "Prepara la parte di <code>nn.Module</code>.",
           63: "Il corpo comune: da 54 a 256, ReLU, da 256 a 256, ReLU.",
           64: "La testa della media μ: da 256 a 2.",
           65: "La testa di log σ: da 256 a 2."},
          perche="Corpo comune: μ e σ dipendono dalle stesse caratteristiche dello stato, non serve impararle due volte. σ esce dalla rete, quindi dipende dallo stato: l'actor può essere sicuro in certe situazioni e incerto in altre.",
          quando="Una volta, quando nasce l'agente."),
    passo("Scala e centro dell'azione", "sac.py", 66, 67,
          "Due numeri fissi che portano l'uscita della tanh (fra −1 e 1) nel range dell'azione.",
          {66: "<code>scale</code> = metà dell'ampiezza del range: (1 − (−1))/2 = 1 per noi, 2 per Pendulum.",
           67: "<code>bias</code> = centro del range: 0 per noi e per Pendulum."},
          perche="Così lo stesso actor funziona per qualunque range. Sono buffer e non parametri: non si imparano.",
          quando="Una volta."),
    passo("Il forward dell'actor", "sac.py", 69, 71,
          "Dallo stato, media e log σ.",
          {69: "<code>forward</code> riceve un mucchio di osservazioni.",
           70: "Il corpo produce 256 caratteristiche per stato.",
           71: "Restituisce μ e log σ, con log σ tagliato fra −5 e 2."},
          perche="La rete dà log σ e non σ: così σ = e^(log σ) è sempre positivo. Il taglio tiene σ fra e^−5 ≈ 0.007 (sotto, la log-probabilità esplode) ed e^2 ≈ 7.4 (sopra, l'azione è solo rumore).",
          quando="Dentro <code>sample</code>."),
    passo("La nuvola e la pescata", "sac.py", 73, 76,
          "Il cuore dell'actor: pescare un'azione in modo che il gradiente possa arrivare a μ e σ.",
          {73: "<code>sample</code> riceve un mucchio di osservazioni.",
           74: "Media e log σ dal <code>forward</code> (<code>self(o)</code> chiama <code>forward</code>).",
           75: "Una gaussiana per ogni elemento, con media μ e deviazione e^(log σ).",
           76: "La pescata <b>con il gradiente</b>: u = μ + σ·ε, con ε gaussiano standard."},
          perche="È il <i>reparameterization trick</i>: il caso sta tutto in ε, che non dipende da niente; μ e σ entrano con una somma e un prodotto, che si possono derivare. Così la loss dell'actor (livello 13) può dire a μ e σ da che parte spostarsi.",
          quando="A ogni azione giocata e a ogni aggiornamento."),
    passo("La tanh e il range", "sac.py", 77, 78,
          "u può essere qualunque numero; l'azione deve stare in [−1, 1].",
          {77: "La tanh schiaccia u fra −1 e 1.",
           78: "Scala e centro portano y nel range dell'azione."},
          quando="A ogni chiamata di <code>sample</code>."),
    passo("La log-probabilità corretta e l'azione al centro", "sac.py", 79, 82,
          "Serve sapere quanto era probabile l'azione pescata: è la misura dell'entropia.",
          {79: "La log-densità di u sotto la gaussiana, meno il logaritmo della derivata della trasformazione (da/du = scale·(1 − tanh²(u))). Il <code>+ 1e-6</code> evita il logaritmo di zero quando la tanh satura.",
           80: "Somma sulle due dimensioni dell'azione, forma (B, 1).",
           81: "L'azione al centro della nuvola, cioè con u = μ, schiacciata e portata nel range.",
           82: "Restituisce l'azione pescata, la sua log-probabilità e l'azione al centro."},
          perche="Schiacciare con la tanh cambia la densità: dove la tanh comprime, la probabilità si accumula. La formula del cambio di variabile dice che log π(a) = log N(u) − log|da/du|. Senza correzione l'entropia sarebbe sbagliata proprio vicino a ±1, dove spesso sta l'azione migliore (per esempio B ×0.8, cioè a_B = −1). Le due dimensioni sono indipendenti, quindi le log-probabilità si sommano.",
          quando="A ogni chiamata di <code>sample</code>.",
          prova="import torch, numpy as np\nfrom sac import Actor\ntorch.manual_seed(0)\npi = Actor(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\no = torch.randn(3, 54)\na, logp, a_det = pi.sample(o)\nprint(a.shape, logp.shape, a_det.shape)\nprint('azioni nel range:', bool((a.abs() <= 1).all()), ' gradiente:', a.requires_grad)\nmu, ls = pi(o)\nprint('a_det = tanh(mu):', torch.allclose(a_det, torch.tanh(mu)))",
          errore=("Con <code>sample()</code> al posto di <code>rsample()</code> l'azione non ha più il gradiente, e la loss dell'actor non può spostare μ e σ:",
                  "import torch\nmu = torch.zeros(1, requires_grad=True)\nN = torch.distributions.Normal(mu, torch.ones(1))\nu = N.sample()\n(torch.tanh(u) ** 2).sum().backward()")),
]

# =====================================================================================================================
PRIMA[11] = [
    voce("<code>copy.deepcopy(oggetto)</code>",
         "Una copia completa, con dati propri. <code>t = q</code> invece darebbe un secondo nome alla stessa rete.",
         "import copy, torch, torch.nn as nn\nq = nn.Linear(2, 1)\nt = copy.deepcopy(q)\nwith torch.no_grad():\n    q.weight.fill_(0.0)\nprint(q.weight.sum().item(), t.weight.sum().item() != 0.0)"),
    voce("<code>p.requires_grad_(False)</code>",
         "Toglie il gradiente a un tensore, sul posto (il trattino basso finale). PyTorch smette di tenere traccia delle operazioni che lo usano.", None),
    voce("<code>torch.optim.Adam(parametri, lr)</code>",
         "L'ottimizzatore: riceve la lista dei tensori da muovere. A ogni passo: <code>zero_grad()</code> azzera i gradienti, <code>backward()</code> sulla loss li calcola, <code>step()</code> sposta i tensori.", None),
    voce("<code>@property</code>",
         "Trasforma un metodo in un attributo calcolato: scrivi <code>agent.alpha</code> senza parentesi e Python esegue il metodo.", None),
    voce("<code>@torch.no_grad()</code> sopra un metodo",
         "Dentro quel metodo PyTorch non costruisce il grafo dei gradienti: più veloce, e i risultati non hanno <code>requires_grad</code>.", None),
    voce("<code>unsqueeze(0)</code>, <code>[0]</code>, <code>.numpy()</code>",
         "<code>unsqueeze(0)</code> aggiunge una dimensione in testa: da (54,) a (1, 54), un mucchio di uno. <code>[0]</code> la toglie. <code>.numpy()</code> trasforma un tensore in un array numpy.",
         "import torch\nx = torch.zeros(54)\nprint(x.unsqueeze(0).shape, x.unsqueeze(0)[0].shape, type(x.numpy()).__name__)"),
]

PASSI[11] = [
    passo("Le tre reti che imparano", "sac.py", 86, 91,
          "La classe dell'agente mette insieme i pezzi.",
          {86: "Una classe normale (non è una rete: contiene reti).",
           (87, 88): "Il costruttore, con tutti gli iperparametri e i loro default: γ 0.99, ρ 0.005, learning rate 1·10⁻³ per i critic e per α, 3·10⁻⁴ per l'actor, 256 neuroni.",
           89: "L'actor.",
           90: "Il primo critic.",
           91: "Il secondo critic: un oggetto diverso, con pesi iniziali diversi."},
          perche="Q1 e Q2 nascono con pesi casuali diversi: anche vedendo gli stessi dati restano diversi, e sbagliano in modo diverso. Su questo si regge il minimo dei due.",
          quando="Una volta, all'inizio del training o della valutazione."),
    passo("I due target", "sac.py", 92, 95,
          "Le copie lente dei critic.",
          {92: "Copia vera del primo critic.",
           93: "Copia vera del secondo.",
           94: "Per ogni parametro dei due target (le due liste attaccate con <code>+</code>)...",
           95: "...togli il gradiente."},
          perche="All'inizio target e critic coincidono. I target non si allenano con Adam: si spostano solo con il soft update (livello 14).",
          quando="Una volta."),
    passo("I due ottimizzatori delle reti", "sac.py", 96, 97,
          "Chi muove i pesi.",
          {96: "Un Adam sui parametri di Q1 e Q2 insieme (le due liste attaccate), learning rate <code>lr_q</code>.",
           97: "Un Adam sull'actor."},
          perche="Un ottimizzatore solo per i due critic perché la loss dei critic è una sola, la somma delle due MSE (livello 12).",
          quando="Una volta."),
    passo("Il termostato e gli ultimi numeri", "sac.py", 98, 101,
          "La temperatura α e gli iperparametri.",
          {98: "log α: un tensore da un elemento che parte da 0 (α = 1), con il gradiente.",
           99: "Il suo ottimizzatore.",
           100: "L'entropia bersaglio: meno la dimensione dell'azione, cioè −2.",
           101: "γ e ρ, salvati come attributi."},
          perche="Si impara log α e non α perché α deve restare positivo: log α può essere qualunque numero. −dim(A) è la scelta standard del paper con α automatico. Attenzione al nome: nei paper ρ si chiama τ, che da noi è il ritardo.",
          quando="Una volta."),
    passo("α come attributo", "sac.py", 103, 105,
          "Un modo comodo di leggere α.",
          {103: "Il decoratore che trasforma il metodo in attributo.",
           104: "Il metodo <code>alpha</code>.",
           105: "e^(log α), come numero Python (<code>.item()</code>)."},
          perche="Un float non porta gradiente: dove si usa α (voto giusto dei critic, loss dell'actor) non deve passare gradiente verso log α, che ha la sua loss.",
          quando="Ogni volta che si legge <code>agent.alpha</code>."),
    passo("Giocare un'azione", "sac.py", 107, 111,
          "Il metodo che usa il ciclo di training (e la valutazione).",
          {107: "Niente gradiente dentro questo metodo.",
           108: "Riceve un'osservazione numpy e una scelta: pescare o prendere il centro.",
           109: "La trasforma in tensore float32 e aggiunge la dimensione del mucchio: (1, 54).",
           110: "Chiede all'actor una pescata (la log-probabilità non serve: <code>_</code>).",
           111: "Sceglie l'azione pescata o quella al centro, toglie la dimensione del mucchio e la restituisce come array numpy di 2 numeri."},
          perche="Le reti lavorano sempre a mucchi, anche di uno. In training si pesca (serve esplorare); in valutazione e sul robot si usa il centro.",
          quando="A ogni passo di gioco.",
          prova="import torch, numpy as np\nfrom sac import SAC\ntorch.manual_seed(0)\nag = SAC(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\no = np.zeros(54, dtype=np.float32)\nprint('alpha', ag.alpha, 'entropia bersaglio', ag.target_entropy)\nprint('target uguali ai critic:', all(torch.equal(p, q) for p, q in zip(ag.q1.parameters(), ag.q1_t.parameters())))\nprint('pescata', ag.act(o), ag.act(o))\nprint('al centro', ag.act(o, True), ag.act(o, True))"),
]

# =====================================================================================================================
PRIMA[12] = [
    voce("<code>with torch.no_grad():</code>",
         "Come il decoratore, ma per un blocco di righe: dentro, niente grafo dei gradienti.", None),
    voce("<code>torch.min(a, b)</code>",
         "Il minimo elemento per elemento fra due tensori della stessa forma.",
         "import torch\nprint(torch.min(torch.tensor([1.0, 5.0]), torch.tensor([3.0, 2.0])))"),
    voce("<code>F.mse_loss(previsto, bersaglio)</code>",
         "La media dei quadrati delle differenze (mean squared error).",
         "import torch, torch.nn.functional as F\nprint(F.mse_loss(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0])))"),
]

PASSI[12] = [
    passo("Il voto giusto", "sac.py", 114, 118,
          "I critic imparano a dare il voto che si ottiene facendo un passo e poi fidandosi della stima del passo dopo.",
          {114: "Riceve il mucchio: osservazioni, azioni, reward, osservazioni dopo, fine.",
           115: "Tutto il voto giusto si calcola senza gradiente.",
           116: "L'actor <b>di adesso</b> pesca un'azione a2 nello stato dopo, con la sua log-probabilità.",
           117: "I due target votano (o2, a2); si prende il minimo; si toglie α·log π(a2): il premio per l'entropia del passo dopo.",
           118: "Il voto giusto: reward più γ per il valore futuro, che si azzera se il passo era una fine vera (d = 1)."},
          perche="a2 si pesca adesso, non si prende dalla memoria: così la Q impara il valore della policy di oggi, anche da transizioni giocate da quella di ieri (è questo che rende il SAC off-policy). Il minimo dei due target è pessimismo contro la sovrastima (clipped double Q, da TD3). Il gradiente non deve passare nel bersaglio: se passasse, i critic sposterebbero anche il bersaglio verso di sé.",
          quando="A ogni aggiornamento, come primo passo."),
    passo("La loss e il passo dei critic", "sac.py", 119, 123,
          "L'errore quadratico fra il voto dei critic e il voto giusto.",
          {119: "La MSE di Q1 più la MSE di Q2, tutte e due rispetto allo stesso y.",
           120: "Azzera i gradienti di Q1 e Q2 (compresi quelli lasciati dalla loss dell'actor al passo prima).",
           121: "Calcola i gradienti della loss rispetto ai parametri di Q1 e Q2.",
           122: "Adam fa un passo.",
           123: "Restituisce la loss come numero Python."},
          perche="Sommare le due MSE e usare un ottimizzatore solo equivale a due aggiornamenti separati, perché i parametri di Q1 non compaiono nella loss di Q2 e viceversa.",
          quando="A ogni aggiornamento.",
          prova="import torch, numpy as np\nfrom sac import SAC\ntorch.manual_seed(0)\nag = SAC(5, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\no, a, r, o2 = torch.randn(64, 5), torch.rand(64, 2) * 2 - 1, -torch.rand(64, 1), torch.randn(64, 5)\nd = torch.zeros(64, 1)\nfor k in range(5):\n    print('passo', k, 'loss critic', round(ag.aggiorna_critic(o, a, r, o2, d), 4))",
          errore=("Senza <code>no_grad</code> il voto giusto ha il gradiente: la loss tira anche il bersaglio verso i critic. Non dà errore, ma lo vedi dal flag:",
                  "import torch, numpy as np\nfrom sac import SAC\ntorch.manual_seed(0)\nag = SAC(5, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\no2 = torch.randn(4, 5)\na2, logp2, _ = ag.actor.sample(o2)\ny = torch.min(ag.q1_t(o2, a2), ag.q2_t(o2, a2)) - ag.alpha * logp2\nprint('y ha il gradiente:', y.requires_grad)")),
]

# =====================================================================================================================
PRIMA[13] = [
    voce("<code>x.detach()</code>",
         "Lo stesso tensore, ma staccato dal grafo: le operazioni fatte dopo non mandano gradiente indietro attraverso di lui.", None),
]

PASSI[13] = [
    passo("La loss dell'actor", "sac.py", 126, 132,
          "L'actor cerca azioni con voto alto, restando curioso.",
          {126: "Riceve solo le osservazioni del mucchio.",
           127: "Pesca azioni e log-probabilità, questa volta <b>con</b> il gradiente.",
           128: "I due critic attuali votano quelle azioni; si prende il minimo.",
           129: "La loss: media di α·log π − Q. Minimizzarla vuol dire Q alta ed entropia alta.",
           130: "Azzera i gradienti dell'actor.",
           131: "Calcola i gradienti: passano attraverso Q, poi attraverso a (grazie a rsample), fino a μ e σ.",
           132: "Adam sposta l'actor."},
          perche="Si usano i critic attuali, i più aggiornati, e il loro minimo (di nuovo pessimismo). I gradienti finiscono anche sui parametri dei critic, ma non fanno danni: questo ottimizzatore tocca solo l'actor, e quello dei critic comincia con <code>zero_grad</code>. Qui α è un numero fisso.",
          quando="A ogni aggiornamento, dopo i critic."),
    passo("La loss di α", "sac.py", 134, 138,
          "Il termostato.",
          {134: "La loss di α: meno la media di log α per (log π + H_bersaglio), con log π staccato.",
           135: "Azzera il gradiente di log α.",
           136: "Lo calcola: vale −media(log π + H_bersaglio).",
           137: "Adam sposta log α.",
           138: "Restituisce la loss dell'actor e il nuovo α."},
          perche="Se l'entropia dell'actor (−log π) è sotto il bersaglio, log π + H_bersaglio è positivo, il gradiente è negativo e log α sale: l'entropia conta di più e l'actor torna curioso. Se è sopra, succede il contrario. <code>detach</code> fa sì che questa loss muova solo log α.",
          quando="A ogni aggiornamento, subito dopo l'actor.",
          prova="import torch, numpy as np\nfrom sac import SAC\ntorch.manual_seed(0)\nag = SAC(5, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\no = torch.randn(64, 5)\nfor k in range(4):\n    lp, al = ag.aggiorna_actor_e_alpha(o)\n    print('passo', k, 'loss actor', round(lp, 4), 'alpha', round(al, 5))"),
]

# =====================================================================================================================
PRIMA[14] = [
    voce("Modifiche sul posto: <code>mul_</code>, <code>add_</code>, <code>copy_</code>",
         "I metodi con il trattino basso finale modificano il tensore stesso invece di crearne uno nuovo. <code>p.mul_(0.995).add_(0.005 * q)</code> fa p ← 0.995·p + 0.005·q.",
         "import torch\np = torch.tensor([1.0]); q = torch.tensor([0.0])\np.mul_(0.995).add_(0.005 * q)\nprint(p)"),
    voce("<code>zip(a, b)</code>",
         "Scorre due liste insieme, una coppia alla volta.", None),
    voce("<code>state_dict()</code>, <code>torch.save</code>, <code>torch.load</code>",
         "<code>state_dict()</code> è un dizionario nome → tensore con tutti i pesi di una rete. <code>torch.save(oggetto, percorso)</code> lo scrive su disco, <code>torch.load</code> lo rilegge, <code>load_state_dict</code> rimette i pesi nella rete.", None),
    voce("<code>getattr(oggetto, 'nome')</code>",
         "Legge un attributo dato il suo nome come stringa: <code>getattr(self, 'q1')</code> è <code>self.q1</code>.", None),
]

PASSI[14] = [
    passo("Il soft update", "sac.py", 141, 145,
          "I target fanno un piccolo passo verso i critic.",
          {141: "Niente gradiente: è aritmetica, non apprendimento.",
           142: "Il metodo.",
           143: "Per ognuna delle due coppie (critic, target)...",
           144: "...parametro per parametro...",
           145: "...il target diventa (1 − ρ)·target + ρ·critic, sul posto."},
          perche="Senza target il voto giusto si sposterebbe a ogni passo insieme ai critic che lo inseguono (il «bersaglio mobile» del piano). Con ρ = 0.005 i target seguono i critic con una costante di tempo di circa 1/ρ = 200 aggiornamenti, cioè 2 s di gioco. Sul posto, perché il target deve restare lo stesso oggetto.",
          quando="A ogni aggiornamento, per ultimo."),
    passo("Un aggiornamento completo", "sac.py", 147, 152,
          "L'ordine delle cose.",
          {147: "Riceve la memoria e la grandezza del mucchio.",
           148: "Un mucchio di transizioni.",
           149: "Prima i critic.",
           150: "Poi l'actor e α.",
           151: "Poi i target.",
           152: "Restituisce le due loss e α (per il registro)."},
          perche="È l'ordine di CleanRL e Spinning Up: l'actor si migliora su voti appena corretti.",
          quando="A ogni passo di gioco, dopo i primi passi casuali."),
    passo("Salvare e ricaricare", "sac.py", 154, 165,
          "I pesi su disco.",
          {154: "<code>save</code> riceve il percorso del file.",
           (155, 157): "Un dizionario con i pesi delle cinque reti e log α (staccato dal grafo), scritto su disco. Va su tre righe perché è dentro le parentesi.",
           159: "<code>load</code> riceve il percorso.",
           160: "Rilegge il dizionario.",
           161: "Rimette i pesi nell'actor.",
           162: "Per ognuno dei quattro critic, per nome...",
           163: "...rimette i pesi nella rete con quel nome.",
           164: "Senza gradiente...",
           165: "...copia il valore salvato dentro log α, sul posto."},
          perche="Si salvano anche critic, target e α, non solo l'actor: così si può riprendere un training. Per il robot basta l'actor. log α si copia sul posto perché il suo ottimizzatore conosce quel tensore, non uno nuovo.",
          quando="Ogni <code>--save-every</code> passi e alla fine del training; <code>load</code> in valutazione.",
          prova="import torch, numpy as np, tempfile, os\nfrom sac import SAC, ReplayBuffer\ntorch.manual_seed(0); np.random.seed(0)\nlow, high = np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32)\nag = SAC(5, 2, low, high)\nbuf = ReplayBuffer(5, 2, size=1000)\nfor _ in range(300):\n    buf.add(np.random.randn(5), np.random.uniform(-1, 1, 2), -np.random.rand(), np.random.randn(5), 0.0)\nprint('update:', [round(x, 4) for x in ag.update(buf, 64)])\nw = list(ag.q1.parameters())[0][0, 0].item(); wt = list(ag.q1_t.parameters())[0][0, 0].item()\nprint('un peso del critic', round(w, 6), 'e del suo target', round(wt, 6))\npath = os.path.join(tempfile.mkdtemp(), 'prova.pt'); ag.save(path)\nag2 = SAC(5, 2, low, high); ag2.load(path)\no = np.zeros(5, dtype=np.float32)\nprint('stesse azioni dopo load:', np.allclose(ag.act(o, True), ag2.act(o, True)), ' stesso alpha:', ag.alpha == ag2.alpha)"),
]


# =====================================================================================================================
# Dove si scrive ogni passo: le righe del TUO sac.py quando hai finito i passi precedenti. Lo scheletro ha gia' le righe
# fisse (descrizione, import, intestazioni dei livelli, class, def, docstring); per ogni metodo cancelli le due righe
# «# TODO ...» e «raise NotImplementedError(...)» e scrivi il corpo.
def _todo(metodo, da, a, prima=None):
    return (f"Metodo <code>{metodo}</code>: sotto il <code>def</code> trovi <code># TODO</code> e <code>raise NotImplementedError</code>"
            f" (righe {da}–{da + 1}): <b>cancellali</b> e scrivi " + (f"la riga <b>{da}</b>." if da == a else f"le righe <b>{da}–{a}</b>.")
            + (f" {prima}" if prima else ""))


DOVE = {
    "L'inizio di sac.py": "<code>sac.py</code>, righe 1–13: già scritte nello scheletro. Non scrivi niente: le leggi.",
    "Le tabelle della memoria": "Righe 16–20 già scritte (intestazione del livello 8, <code>class ReplayBuffer</code>, docstring, <code>def __init__</code>). " + _todo("__init__", 21, 26),
    "Scrivere una transizione": _todo("add", 29, 33, "La riga 28 (<code>def add</code>) c'è già."),
    "Quante righe e pescarne un mucchio": "Due metodi corti. In <code>__len__</code> (riga 35) cancella TODO e <code>raise</code> e scrivi la riga <b>36</b>; in <code>sample</code> (riga 38) cancellali e scrivi le righe <b>39–40</b>.",
    "Gli strati del critic": "Righe 43–47 già scritte (intestazione del livello 9, <code>class QNet</code>, docstring, <code>def __init__</code>). " + _todo("__init__", 48, 51),
    "Il forward del critic": _todo("forward", 54, 54, "Il corpo è una riga sola."),
    "Il corpo e le due teste": "Righe 57–61 già scritte (intestazione del livello 10, <code>class Actor</code>, docstring, <code>def __init__</code>). " + _todo("__init__", 62, 67, "Questo passo scrive le righe 62–65, il prossimo le 66–67."),
    "Scala e centro dell'azione": "Subito sotto, righe <b>66–67</b>: la fine di <code>__init__</code>.",
    "Il forward dell'actor": _todo("forward", 70, 71, "La riga 69 (<code>def forward</code>) c'è già."),
    "La nuvola e la pescata": _todo("sample", 74, 82, "Questo passo scrive le righe 74–76; i due dopo continuano fino alla 82."),
    "La tanh e il range": "Subito sotto, righe <b>77–78</b>.",
    "La log-probabilità corretta e l'azione al centro": "Subito sotto, righe <b>79–82</b>: la fine di <code>sample</code> e di <code>Actor</code>.",
    "Le tre reti che imparano": "Righe 85–88 già scritte (intestazione del livello 11, <code>class SAC</code>, la firma di <code>__init__</code> su due righe). " + _todo("__init__", 89, 101, "Questo passo scrive le righe 89–91; i tre dopo continuano fino alla 101."),
    "I due target": "Subito sotto, righe <b>92–95</b>.",
    "I due ottimizzatori delle reti": "Subito sotto, righe <b>96–97</b>.",
    "Il termostato e gli ultimi numeri": "Subito sotto, righe <b>98–101</b>: la fine di <code>__init__</code>.",
    "α come attributo": "Righe 103–104 già scritte (<code>@property</code> e <code>def alpha</code>): cancella TODO e <code>raise</code> e scrivi la riga <b>105</b>.",
    "Giocare un'azione": "Righe 107–108 già scritte (<code>@torch.no_grad()</code> e <code>def act</code>): cancella TODO e <code>raise</code> e scrivi le righe <b>109–111</b>.",
    "Il voto giusto": "Riga 113: l'intestazione del livello 12; riga 114: <code>def aggiorna_critic</code>. " + _todo("aggiorna_critic", 115, 123, "Questo passo scrive le righe 115–118, il prossimo le 119–123."),
    "La loss e il passo dei critic": "Subito sotto, righe <b>119–123</b>: la fine di <code>aggiorna_critic</code>.",
    "La loss dell'actor": "Riga 125: l'intestazione del livello 13; riga 126: <code>def aggiorna_actor_e_alpha</code>. " + _todo("aggiorna_actor_e_alpha", 127, 138, "Questo passo scrive le righe 127–132, il prossimo le 134–138."),
    "La loss di α": "Dopo una riga vuota (133), righe <b>134–138</b>: la fine del metodo.",
    "Il soft update": "Righe 140–142 già scritte (intestazione del livello 14, <code>@torch.no_grad()</code>, <code>def aggiorna_target</code>). " + _todo("aggiorna_target", 143, 145),
    "Un aggiornamento completo": _todo("update", 148, 152, "La riga 147 (<code>def update</code>) c'è già."),
    "Salvare e ricaricare": "Due metodi: in <code>save</code> (riga 154) cancella TODO e <code>raise</code> e scrivi le righe <b>155–157</b>; in <code>load</code> (riga 159) scrivi le righe <b>160–165</b>. È la fine del file.",
}
for _passi in PASSI.values():
    for _p in _passi:
        if _p["titolo"] not in DOVE:
            raise SystemExit(f"guida_b: manca il «dove» del passo {_p['titolo']}")
        _p["dove"] = DOVE[_p["titolo"]]


# =====================================================================================================================
# Livelli 8-14 da mentore: introduzioni piu' ricche, «Prima prova tu» su ogni passo di codice, prove intermedie, errori
# tipici. Collegati per titolo; il build si ferma se un titolo non esiste.
PRIMA[12] = [
    voce("Un passo di ottimizzazione: <code>zero_grad()</code>, <code>backward()</code>, <code>step()</code>",
         "È il giro che ripeterai in tutte e tre le loss. <code>opt.zero_grad()</code> azzera i gradienti rimasti dal giro prima (PyTorch li <i>somma</i>, non li sostituisce). <code>loss.backward()</code> calcola, per ogni parametro che ha contribuito alla loss, di quanto cambierebbe la loss muovendolo: il gradiente, in <code>p.grad</code>. <code>opt.step()</code> sposta i parametri che quell'ottimizzatore conosce, nella direzione che fa scendere la loss. Qui un parametro solo, w, che deve arrivare a 3:",
         "import torch\nw = torch.tensor([0.0], requires_grad=True)\nopt = torch.optim.Adam([w], lr=0.5)\nfor k in range(4):\n    loss = ((w - 3.0) ** 2).sum()\n    opt.zero_grad()\n    loss.backward()\n    print(f'giro {k}: w = {w.item():.2f}  loss = {loss.item():.2f}  gradiente = {w.grad.item():.2f}')\n    opt.step()"),
] + PRIMA[12]

_SAC = "import torch, numpy as np\nfrom sac import SAC\ntorch.manual_seed(0)\nag = SAC(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\n"
AGGIUNTE_B = {
    "L'inizio di sac.py": dict(
        intro="Comincia la tappa C: l'agente. È un file nuovo e non sa niente di MuJoCo né del tuo ambiente: riceve array di numeri e restituisce azioni. Per questo lo puoi controllare pezzo per pezzo con dati finti, senza simulazione. Le prime righe sono già nello scheletro: leggile, perché dicono quali strumenti userai (numpy per la memoria, PyTorch per le reti)."),
    "Le tabelle della memoria": dict(
        intro="La memoria è il pezzo più semplice e più indipendente: una tabella di numeri dove il ciclo di training scrive ogni passo e da cui l'aggiornamento pesca a caso. Nel costruttore la prepari tutta, vuota: cinque tabelle, una per ogni elemento della transizione (o, a, r, o2, d), più tre numeri per sapere dove scrivere.",
        prova_tu="Prima di aprire la soluzione: tre attributi (la grandezza, il prossimo posto libero <code>ptr</code>, e se ha già fatto un giro <code>full</code>) e cinque tabelle di zeri float32. Quante colonne ha ognuna? Le osservazioni <code>obs_dim</code>, le azioni <code>act_dim</code>, reward e fine una sola: scrivila come (size, 1), non (size,).",
        prova="import numpy as np\nfrom sac import ReplayBuffer\nb = ReplayBuffer(54, 2, size=5)\nprint(b.size, b.ptr, b.full)\nprint(b.obs.shape, b.act.shape, b.rew.shape, b.next_obs.shape, b.done.shape, b.obs.dtype)"),
    "Scrivere una transizione": dict(
        intro="Adesso il metodo che il ciclo di training chiamerà a ogni passo di gioco: scrive una riga nel posto <code>ptr</code> e avanza. Quando arriva in fondo ricomincia da 0, sopra le transizioni più vecchie: è una memoria <i>circolare</i>.",
        prova_tu="Prima di aprire la soluzione: scrivi o, a, r, o2, d nella riga <code>self.ptr</code> delle cinque tabelle; poi <code>ptr</code> avanza di uno; se è arrivato a <code>size</code>, torna a 0 e ricordati che la memoria ha fatto un giro (<code>full</code>)."),
    "Quante righe e pescarne un mucchio": dict(
        intro="Gli ultimi due metodi della memoria: quante righe valide ci sono, e pescarne un mucchio a caso. Il mucchio deve uscire già come tensori PyTorch, perché andrà dritto nelle reti.",
        prova_tu="Prima di aprire la soluzione: <code>__len__</code> è una riga (se ha fatto il giro sono tutte, altrimenti fino a <code>ptr</code>). <code>sample</code>: indici a caso fra 0 e <code>len(self)</code> con <code>np.random.randint</code>, poi le cinque tabelle con quegli indici, ognuna trasformata con <code>torch.as_tensor</code>, restituite come tupla.",
        dove_piu=" Poi <code>./studio_sac/verifica 8</code>: il livello è finito."),
    "Gli strati del critic": dict(
        intro="Il critic è il giudice: riceve uno stato e un'azione e dà un numero, la Q. È un percettrone a tre strati, la rete più semplice che esista, ed è la prima che scrivi: qui impari come si dichiara una rete in PyTorch (una classe che eredita da <code>nn.Module</code>, con gli strati creati nel costruttore).",
        prova_tu="Prima di aprire la soluzione: chiama il costruttore di <code>nn.Module</code>, poi crea <code>self.net</code> con <code>nn.Sequential</code>: un lineare da <code>obs_dim + act_dim</code> a <code>hidden</code>, ReLU, un lineare da <code>hidden</code> a <code>hidden</code>, ReLU, un lineare da <code>hidden</code> a 1. Perché l'ultimo strato non ha la ReLU?",
        prova="from sac import QNet\nprint(QNet(54, 2))",
        errore=("Se dimentichi <code>super().__init__()</code>, PyTorch non ha ancora preparato il modulo e non ti lascia attaccare strati:",
                "import torch.nn as nn\nclass Rete(nn.Module):\n    def __init__(self):\n        self.l = nn.Linear(2, 1)\nRete()")),
    "Il forward del critic": dict(
        intro="Il <code>forward</code> dice come i dati attraversano la rete. Il critic riceve due cose separate, stato e azione, e la rete vuole un vettore solo: le attacchi.",
        prova_tu="Prima di aprire la soluzione: una riga. Attacca <code>o</code> e <code>a</code> lungo l'ultima dimensione (prima o, poi a) e passa il risultato a <code>self.net</code>.",
        dove_piu=" Poi <code>./studio_sac/verifica 9</code>."),
    "Il corpo e le due teste": dict(
        intro="L'actor è il giocatore, e la rete più delicata del SAC: ci prendiamo tutto il livello. In questo passo la sua struttura: un corpo comune che legge lo stato, e due «teste» che da lì danno la media μ e il log σ della nuvola di azioni.",
        prova_tu="Prima di aprire la soluzione: <code>self.body</code> come nel critic ma senza l'ultimo strato (da <code>obs_dim</code> a <code>hidden</code>, ReLU, da <code>hidden</code> a <code>hidden</code>, ReLU); poi due lineari da <code>hidden</code> a <code>act_dim</code>, <code>self.mu</code> e <code>self.log_std</code>."),
    "Scala e centro dell'azione": dict(
        intro="Due numeri fissi per dimensione, che non si imparano: servono a portare l'uscita della tanh (fra −1 e 1) nel range dell'azione dell'ambiente. Per noi il range è già [−1, 1], ma Pendulum (livello 15) va da −2 a 2: con scala e centro lo stesso actor va bene per tutti e due.",
        prova_tu="Prima di aprire la soluzione: la scala è la metà dell'ampiezza, (alto − basso) / 2; il centro è (alto + basso) / 2. Registrali con <code>register_buffer</code> come tensori float32.",
        prova="import numpy as np\nfrom sac import Actor\npi = Actor(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\nprint(pi.scale, pi.bias)\npi2 = Actor(3, 1, np.array([-2.0], dtype=np.float32), np.array([2.0], dtype=np.float32))\nprint(pi2.scale, pi2.bias, '  <- Pendulum')"),
    "Il forward dell'actor": dict(
        intro="Il <code>forward</code> dell'actor dà la nuvola, non l'azione: media e log σ, con il log σ tenuto in un intervallo sicuro.",
        prova_tu="Prima di aprire la soluzione: passa lo stato nel corpo, poi restituisci due cose: la testa della media e la testa del log σ tagliata fra <code>LOG_STD_MIN</code> e <code>LOG_STD_MAX</code> (le costanti in cima al file).",
        prova="import torch, numpy as np\nfrom sac import Actor\ntorch.manual_seed(0)\npi = Actor(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))\nmu, log_std = pi(torch.zeros(3, 54))\nprint(mu.shape, log_std.shape)\nprint(log_std)",
        dove_piu=" Poi il controllo a metà livello: <code>./studio_sac/verifica 10a</code>."),
    "La nuvola e la pescata": dict(
        intro="Il cuore dell'actor. Dalla nuvola si pesca un'azione, ma in un modo speciale: deve restare attaccata a μ e σ, perché al livello 13 il gradiente della Q dovrà tornare indietro fino a loro. È il <i>reparameterization trick</i>: u = μ + σ·ε, con ε pescato a parte.",
        prova_tu="Prima di aprire la soluzione: chiama il tuo <code>forward</code> (<code>self(o)</code>), crea una <code>torch.distributions.Normal</code> con media μ e deviazione e^(log σ), e pesca u con il metodo che lascia passare il gradiente. Quale dei due, <code>sample</code> o <code>rsample</code>?",
        errore=("Con <code>sample()</code> l'azione pescata è staccata da μ: l'actor non potrebbe imparare dalla Q. Non dà errore, lo vedi dal flag del gradiente:",
                "import torch\nmu = torch.zeros(3, requires_grad=True)\nN = torch.distributions.Normal(mu, 1.0)\nprint('rsample:', N.rsample().requires_grad, '   sample:', N.sample().requires_grad)")),
    "La tanh e il range": dict(
        intro="u può essere qualunque numero reale; l'ambiente vuole un'azione fra −1 e 1. La tanh lo schiaccia, poi scala e centro lo portano nel range vero.",
        prova_tu="Prima di aprire la soluzione: due righe. y = tanh(u); a = y per la scala più il centro."),
    "La log-probabilità corretta e l'azione al centro": dict(
        intro="Ultimo pezzo dell'actor, il più matematico: quanto era probabile l'azione pescata (serve all'entropia), corretto per lo schiacciamento della tanh. Poi l'azione «al centro», quella che userai sul robot.",
        prova_tu="Prima di aprire la soluzione: la log-probabilità di u nella gaussiana (<code>normal.log_prob(u)</code>) meno il logaritmo della derivata dello schiacciamento, scala·(1 − y²), più 1e-6 per non fare log(0). Poi sommala sulle dimensioni dell'azione tenendo la forma (B, 1). L'azione al centro: tanh(μ) scalata e centrata. Restituisci (a, logp, a_det).",
        dove_piu=" Poi <code>./studio_sac/verifica 10</code>."),
    "Le tre reti che imparano": dict(
        intro="Hai i mattoni; adesso la classe <code>SAC</code> li mette insieme. Il costruttore è lungo ma non difficile: crea le cinque reti, i tre ottimizzatori e la temperatura α. Lo scrivi in quattro passi. Prima le tre reti che imparano: un actor e due critic.",
        prova_tu="Prima di aprire la soluzione: <code>self.actor</code> con le dimensioni e i limiti dell'azione; <code>self.q1</code> e <code>self.q2</code>, due <code>QNet</code> separate (due chiamate, non una rete usata due volte)."),
    "I due target": dict(
        intro="Le copie lente dei critic: partono identiche, poi si muoveranno piano (livello 14). Non imparano con un ottimizzatore, quindi il gradiente su di loro va spento.",
        prova_tu="Prima di aprire la soluzione: <code>self.q1_t</code> e <code>self.q2_t</code> come copie <b>vere</b> di q1 e q2 (<code>copy.deepcopy</code>); poi un ciclo su tutti i loro parametri che spegne il gradiente.",
        errore=("Con <code>self.q1_t = self.q1</code> non fai una copia: hai due nomi per la stessa rete, e il target si muoverebbe insieme al critic:",
                "import copy\nimport torch.nn as nn\nq1 = nn.Linear(2, 1)\nprint('assegnazione:', (q1 is q1), '   deepcopy:', (copy.deepcopy(q1) is q1))")),
    "I due ottimizzatori delle reti": dict(
        intro="Chi muove i pesi: un ottimizzatore Adam per i due critic insieme, uno per l'actor. Ognuno muove solo i parametri che gli dai.",
        prova_tu="Prima di aprire la soluzione: <code>self.q_opt</code> con i parametri di q1 <b>e</b> q2 in una lista sola, learning rate <code>lr_q</code>; <code>self.pi_opt</code> con quelli dell'actor, <code>lr_pi</code>."),
    "Il termostato e gli ultimi numeri": dict(
        intro="La temperatura α si impara come log α, con il suo ottimizzatore. Poi l'entropia bersaglio e i due numeri del ritorno scontato e del soft update.",
        prova_tu="Prima di aprire la soluzione: <code>self.log_alpha</code> un tensore con uno zero che ha il gradiente; il suo Adam (<code>lr_alpha</code>); <code>target_entropy</code> = −act_dim come float; <code>gamma</code> e <code>rho</code> salvati.",
        prova=_SAC + "print(type(ag.actor).__name__, type(ag.q1).__name__, ag.q1 is ag.q2, ag.q1_t is ag.q1)\nprint(ag.log_alpha, ag.target_entropy, ag.gamma, ag.rho)"),
    "α come attributo": dict(
        intro="Un modo comodo di leggere α come numero, senza ricordarsi ogni volta che si conserva come log α.",
        prova_tu="Prima di aprire la soluzione: una riga. e^(log α), come numero Python (<code>.item()</code>).",
        prova=_SAC + "print(ag.alpha)",
        dove_piu=" Poi il controllo a metà livello: <code>./studio_sac/verifica 11a</code>."),
    "Giocare un'azione": dict(
        intro="Il metodo che userà il ciclo di training a ogni passo (e la valutazione, e un giorno il robot): da un'osservazione numpy a un'azione numpy. Senza gradiente: qui si gioca, non si impara.",
        prova_tu="Prima di aprire la soluzione: l'osservazione diventa un tensore float32 con la dimensione del mucchio in testa (forma (1, 54)); l'actor pesca; restituisci l'azione pescata oppure quella al centro, secondo <code>deterministic</code>, togliendo la dimensione del mucchio e tornando a numpy.",
        dove_piu=" Poi <code>./studio_sac/verifica 11</code>."),
    "Il voto giusto": dict(
        intro="Da qui l'agente impara. Prima i critic, perché l'actor imparerà da loro. Il critic impara confrontando il suo voto con un «voto giusto» y, calcolato con un passo vero (r) più la stima del passo dopo. È l'equazione di Bellman soft che hai visto sopra: ora la scrivi.",
        prova_tu="Prima di aprire la soluzione, guardando la formula di y nel ragionamento: tutto dentro <code>with torch.no_grad()</code>. L'actor di adesso pesca a2 e log π(a2) nello stato o2; i due <b>target</b> votano (o2, a2) e prendi il minimo; togli α·log π; poi y = r + γ·(1 − d)·(quello che hai appena calcolato)."),
    "La loss e il passo dei critic": dict(
        intro="Il confronto e il passo: errore quadratico fra il voto dei critic e y, poi il giro di ottimizzazione che hai visto in «Prima di cominciare».",
        prova_tu="Prima di aprire la soluzione: la loss è la MSE di Q1(o, a) rispetto a y più la MSE di Q2(o, a) rispetto a y. Poi il giro <code>zero_grad</code>, <code>backward</code>, <code>step</code> con <code>self.q_opt</code>. Restituisci la loss come numero."),
    "La loss dell'actor": dict(
        intro="Adesso l'actor impara dai critic: cerca azioni a cui loro danno un voto alto, senza diventare troppo sicuro di sé (l'entropia). È qui che serve la pescata con il gradiente del livello 10.",
        prova_tu="Prima di aprire la soluzione: l'actor pesca a e log π (con il gradiente, niente <code>no_grad</code>); i due critic <b>attuali</b> votano (o, a) e prendi il minimo; loss = media di α·log π − Q. Poi il giro di ottimizzazione con <code>self.pi_opt</code>."),
    "La loss di α": dict(
        intro="L'ultima loss, la più corta: il termostato. Alza α se l'actor è più sicuro dell'entropia bersaglio, lo abbassa se è più incerto.",
        prova_tu="Prima di aprire la soluzione: loss_α = −media(log α · (log π staccato + entropia bersaglio)). Perché staccato? Poi il giro con <code>self.a_opt</code>. Restituisci la loss dell'actor e α, come due numeri.",
        dove_piu=" Poi <code>./studio_sac/verifica 13</code>."),
    "Il soft update": dict(
        intro="I target seguono i critic, piano: ogni parametro fa lo 0.5 % della strada verso il suo gemello. Va fatto <b>sul posto</b>, modificando il tensore che sta dentro la rete.",
        prova_tu="Prima di aprire la soluzione: per ognuna delle due coppie (critic, target), un ciclo sui parametri accoppiati (<code>zip</code>): θ_t ← (1 − ρ)·θ_t + ρ·θ, con <code>mul_</code> e <code>add_</code>.",
        prova=_SAC + "with torch.no_grad():\n    ag.q1.net[0].weight.add_(1.0)       # spostiamo apposta il critic\nprima = ag.q1_t.net[0].weight[0, 0].item()\nag.aggiorna_target()\ndopo = ag.q1_t.net[0].weight[0, 0].item()\nprint(f'il target si muove di {dopo - prima:.4f}  (atteso: 0.005 = rho)')",
        errore=("Se scrivi <code>p_t = (1 - rho) * p_t + rho * p</code>, crei un tensore nuovo e cambi solo il nome <code>p_t</code>: il target nella rete resta com'era.",
                "import torch, torch.nn as nn\nq, t = nn.Linear(2, 1), nn.Linear(2, 1)\nprima = t.weight.clone()\nfor p, pt in zip(q.parameters(), t.parameters()):\n    pt = 0.995 * pt + 0.005 * p\nprint('il target e\\' rimasto uguale:', torch.equal(prima, t.weight))")),
    "Un aggiornamento completo": dict(
        intro="Tutti i pezzi, nell'ordine giusto: è questa la funzione che il ciclo di training chiamerà a ogni passo.",
        prova_tu="Prima di aprire la soluzione: pesca un mucchio dalla memoria; aggiorna i critic; aggiorna actor e α; sposta i target; restituisci le tre cose (loss dei critic, loss dell'actor, α).",
        prova=_SAC + "from sac import ReplayBuffer\nbuf = ReplayBuffer(54, 2, size=1000)\nrng = np.random.default_rng(0)\nfor _ in range(300):\n    buf.add(rng.normal(size=54), rng.uniform(-1, 1, 2), -rng.uniform(), rng.normal(size=54), 0.0)\nnp.random.seed(0)\nfor k in range(3):\n    print([round(x, 4) for x in ag.update(buf, batch_size=64)])"),
    "Salvare e ricaricare": dict(
        intro="Ultimo passo di <code>sac.py</code>: i pesi su disco, e il contrario. Ti serviranno per il training (salvataggi ogni 20 000 passi) e per la valutazione.",
        prova_tu="Prima di aprire la soluzione: <code>save</code> mette in un dizionario gli <code>state_dict</code> delle cinque reti e log α (staccato) e lo scrive con <code>torch.save</code>. <code>load</code> fa il contrario, e ricopia log α <b>sul posto</b>, senza gradiente.",
        dove_piu=" Poi <code>./studio_sac/verifica 14</code>: l'agente è completo."),
}
for _passi in PASSI.values():
    for _p in _passi:
        _x = AGGIUNTE_B.pop(_p["titolo"], None)
        if _x:
            for _k in ("intro", "prova_tu", "prova", "errore"):
                if _k in _x:
                    _p[_k] = _x[_k]
            if "dove_piu" in _x:
                _p["dove"] += _x["dove_piu"]
if AGGIUNTE_B:
    raise SystemExit(f"guida_b: titoli inesistenti in AGGIUNTE_B: {list(AGGIUNTE_B)}")
