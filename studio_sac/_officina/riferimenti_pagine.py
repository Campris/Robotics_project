# Le tre pagine di riferimento della guida (dopo il livello 17): la scheda del SAC, il metodo per qualunque problema,
# cosa fare quando il training non impara. Le righe del codice citate si calcolano dalla soluzione (R(...)), cosi' non
# possono essere sbagliate: se un testo cercato non c'e' piu', il build si ferma.
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_SOL = {f: open(os.path.join(HERE, "..", "soluzione", f), encoding="utf-8").read().split("\n")
        for f in ("sac_env.py", "sac.py", "train_sac.py", "eval_sac.py", "admittance_control.py", "tissue.py")}


def _trova(f, testo, da=1):
    for i in range(da - 1, len(_SOL[f])):
        if testo in _SOL[f][i]:
            return i + 1
    raise SystemExit(f"riferimenti_pagine: «{testo}» non trovato in {f}")


def R(f, inizio, fine=None):
    """«file righe a–b» con a = prima riga che contiene inizio, b = prima riga da a in poi che contiene fine."""
    a = _trova(f, inizio)
    b = _trova(f, fine, a) if fine else a
    return f"<code>{f}</code> {a}" + (f"–{b}" if b > a else "")


# =====================================================================================================================
SCHEDA = dict(
    n=18, rif=True, titolo="Scheda del SAC", file="riferimento",
    sotto="ogni pezzo del Soft Actor-Critic: cosa fa, la formula, dove sta nel tuo codice, in che livello l'hai scritto",
    dove_siamo="""
<p>Questa non è una lezione: è la pagina da tenere aperta mentre lavori, o da rileggere prima del colloquio. Ogni concetto del SAC
in una riga, con il punto esatto del tuo codice dove vive. Le righe sono quelle dei tuoi file quando hai finito il percorso.</p>""",
    teoria=f"""
<h3>Il SAC in tre frasi</h3>
<p>Un <b>actor</b> sceglie le azioni pescandole da una nuvola gaussiana. Due <b>critic</b> imparano quanto vale ogni coppia
(stato, azione), contando le reward future e un premio per l'incertezza dell'actor (l'<b>entropia</b>). L'actor impara a spostare la
nuvola verso le azioni a cui i critic danno voto alto, senza diventare sicuro troppo presto: è un algoritmo <b>off-policy</b>, che
impara da tutto quello che ha visto, conservato in una <b>memoria</b>.</p>

<h3>I pezzi, uno per riga</h3>
<table class="tab rt"><tr><th>pezzo</th><th>cosa fa</th><th>nel tuo codice</th><th>livello</th></tr>
<tr><td>ambiente</td><td>il «gioco»: dai un'azione, restituisce osservazione, reward, fine</td><td>{R("sac_env.py", "class AdmittanceEnv", "return -cost, terms")}</td><td>3–6</td></tr>
<tr><td>spazi</td><td>la forma di azione (2 numeri in [−1, 1]) e osservazione (54 numeri)</td><td>{R("sac_env.py", "self.action_space =", "self.observation_space =")}</td><td>3</td></tr>
<tr><td>osservazione s</td><td>quello che vede l'actor: errore di forza misurato (0.5 s), dF/dt, v_in, azione precedente</td><td>{R("sac_env.py", "def _obs", "return np.concatenate")}</td><td>4</td></tr>
<tr><td>azione a</td><td>diventa le due manopole: B_d = B_nom·(1 + 0.2·a_B), F_add = 1 N·a_F a rampa</td><td>{R("sac_env.py", "sim.b_factor = 1.0 + B_RANGE", "sim.step()")}</td><td>5</td></tr>
<tr><td>reward r</td><td>meno un costo: errore, sovrappressione, oscillazione, scatti, perdita di contatto</td><td>{R("sac_env.py", "def _reward", "return -cost, terms")}</td><td>6</td></tr>
<tr><td>terminated / truncated</td><td>fine vera (mai, da noi) / fine per tempo (27 s)</td><td>{R("sac_env.py", "terminated = False", "truncated =")}</td><td>5</td></tr>
<tr><td>memoria (replay buffer)</td><td>tutte le transizioni (s, a, r, s', d); se ne pescano 256 a caso</td><td>{R("sac.py", "class ReplayBuffer", "return tuple(torch.as_tensor")}</td><td>8</td></tr>
<tr><td>critic Q1, Q2</td><td>due reti (s, a) → Q: quanto vale fare a in s e poi continuare con l'actor</td><td>{R("sac.py", "class QNet", "return self.net(torch.cat")}; {R("sac.py", "self.q1 = QNet", "self.q2 = QNet")}</td><td>9, 11</td></tr>
<tr><td>target Q1_t, Q2_t</td><td>copie lente dei critic, senza gradiente: danno un bersaglio stabile</td><td>{R("sac.py", "self.q1_t = copy.deepcopy", "p.requires_grad_(False)")}</td><td>11</td></tr>
<tr><td>actor π</td><td>rete s → (μ, log σ): una gaussiana per ogni dimensione dell'azione</td><td>{R("sac.py", "class Actor", "return self.mu(h), torch.clamp")}</td><td>10</td></tr>
<tr><td>pescata con il gradiente</td><td>u = μ + σ·ε (<code>rsample</code>): il gradiente della Q torna a μ e σ</td><td>{R("sac.py", "u = normal.rsample()")}</td><td>10</td></tr>
<tr><td>tanh e sua correzione</td><td>schiaccia u in [−1, 1] e corregge log π per lo schiacciamento</td><td>{R("sac.py", "y = torch.tanh(u)", "logp = logp.sum")}</td><td>10</td></tr>
<tr><td>azione sul robot</td><td>il centro della nuvola, tanh(μ): niente pescata, niente critic</td><td>{R("sac.py", "a_det = torch.tanh(mu)")}; {R("sac.py", "return (a_det if deterministic")}</td><td>10, 11</td></tr>
<tr><td>α e entropia bersaglio</td><td>quanto pesa l'entropia; si regola da sola verso −dim(azione) = −2</td><td>{R("sac.py", "self.log_alpha = torch.zeros", "self.target_entropy")}</td><td>11</td></tr>
<tr><td>voto giusto y</td><td>il bersaglio dei critic (Bellman soft), con il minimo dei due target</td><td>{R("sac.py", "with torch.no_grad():", "y = r + self.gamma")}</td><td>12</td></tr>
<tr><td>loss dei critic</td><td>errore quadratico fra Q1, Q2 e y; un passo di Adam</td><td>{R("sac.py", "loss = F.mse_loss", "self.q_opt.step()")}</td><td>12</td></tr>
<tr><td>loss dell'actor</td><td>cerca azioni con Q alta restando curioso; usa il minimo dei critic attuali</td><td>{R("sac.py", "def aggiorna_actor_e_alpha", "self.pi_opt.step()")}</td><td>13</td></tr>
<tr><td>loss di α</td><td>il termostato: alza α se l'actor è troppo sicuro</td><td>{R("sac.py", "loss_alpha = ", "self.a_opt.step()")}</td><td>13</td></tr>
<tr><td>soft update</td><td>ogni parametro dei target fa lo 0.5 % della strada verso il critic</td><td>{R("sac.py", "def aggiorna_target", "p_t.mul_(")}</td><td>14</td></tr>
<tr><td>un aggiornamento</td><td>pesca, critic, actor e α, target: sempre in quest'ordine</td><td>{R("sac.py", "def update", "return loss_q, loss_pi, alpha")}</td><td>14</td></tr>
<tr><td>ciclo di training</td><td>gioca, ricorda, impara: un aggiornamento per passo dopo i primi 10 000</td><td>{R("train_sac.py", "for t in range(a.steps):", "log.close()")}</td><td>15</td></tr>
<tr><td>valutazione</td><td>stessi episodi per tutte le politiche, actor deterministico, baseline</td><td>{R("eval_sac.py", "def episodio", "aF_std=")}</td><td>17</td></tr>
</table>

<h3>Le quattro formule</h3>
<p class="eq">voto giusto     y = r + γ·(1 − d)·( min(Q1_t(s', a'), Q2_t(s', a')) − α·log π(a'|s') ),   a' ~ π(·|s') pescata adesso
critic          loss_Q = MSE(Q1(s, a), y) + MSE(Q2(s, a), y)
actor           loss_π = media( α·log π(a|s) − min(Q1(s, a), Q2(s, a)) ),   a ~ π(·|s) con rsample
α               loss_α = − media( log α · (log π(a|s) + H_bersaglio) ),   H_bersaglio = −2</p>
<p>E una per i target: <code>θ_t ← (1 − ρ)·θ_t + ρ·θ</code>, con ρ = 0.005.</p>

<h3>Il ciclo, in pseudocodice</h3>
<p class="eq">s = env.reset(seed)
per t = 0 … passi − 1:
    a = azione casuale se t &lt; 10 000, altrimenti actor.pesca(s)
    s', r, terminated, truncated = env.step(a)
    memoria.aggiungi(s, a, r, s', d = terminated)          ← mai truncated
    se t ≥ 10 000:
        mucchio = memoria.pesca(256)
        critic:  y senza gradiente, loss_Q, un passo di Adam
        actor:   loss_π, un passo
        α:       loss_α, un passo
        target:  soft update
    s = s'   (o env.reset() se l'episodio è finito)</p>

<h3>Gli iperparametri: cosa sono e dove stanno</h3>
<table class="tab rt"><tr><th>nome</th><th>valore</th><th>cosa regola</th><th>dove</th></tr>
<tr><td>γ (gamma)</td><td>0.99</td><td>quanto lontano guarda: 0.99ⁿ dopo n passi; 100 passi = 1 s pesano 0.37</td><td>{R("train_sac.py", "\"--gamma\"")}</td></tr>
<tr><td>ρ (rho)</td><td>0.005</td><td>velocità dei target: costante di tempo 1/ρ = 200 aggiornamenti</td><td>{R("sac.py", "def __init__(self, obs_dim, act_dim, act_low, act_high, gamma")}</td></tr>
<tr><td>lr dei critic, dell'actor, di α</td><td>1·10⁻³, 3·10⁻⁴, 1·10⁻³</td><td>quanto grandi sono i passi di Adam</td><td>{R("sac.py", "lr_q=1e-3")}</td></tr>
<tr><td>hidden</td><td>256</td><td>neuroni per strato, in tutte le reti</td><td>{R("sac.py", "lr_q=1e-3")}</td></tr>
<tr><td>batch</td><td>256</td><td>transizioni per aggiornamento</td><td>{R("train_sac.py", "\"--batch\"")}</td></tr>
<tr><td>memoria</td><td>min(10⁶, passi)</td><td>quanta esperienza si ricorda</td><td>{R("train_sac.py", "buf = ReplayBuffer")}</td></tr>
<tr><td>passi casuali</td><td>10 000</td><td>esperienza varia prima di imparare</td><td>{R("train_sac.py", "starts = ")}</td></tr>
<tr><td>passi totali</td><td>300 000</td><td>quanto dura il training (111 episodi, circa 53 minuti)</td><td>{R("train_sac.py", "\"--steps\"")}</td></tr>
<tr><td>entropia bersaglio</td><td>−2</td><td>quanto incerto deve restare l'actor</td><td>{R("sac.py", "self.target_entropy")}</td></tr>
<tr><td>limiti di log σ</td><td>−5, 2</td><td>σ fra 0.007 e 7.4</td><td>{R("sac.py", "LOG_STD_MIN, LOG_STD_MAX =")}</td></tr>
</table>
<p>Questi sono gli iperparametri dell'<b>algoritmo</b>. Quelli del <b>problema</b> (azione, osservazione, reward, randomizzazione)
stanno in cima a <code>sac_env.py</code> ({R("sac_env.py", "V_CONTACT = ", "F_LOSS = ")}) e contano di più: la pagina «Quando il training
non impara» dice in che ordine toccarli.</p>
""",
    domande=[
        ("Quali reti servono sul robot?", "Solo l'actor, con a = tanh(μ)·scala + centro."),
        ("Dove compare il minimo dei due critic?", "Nel voto giusto (con i target) e nella loss dell'actor (con i critic attuali)."),
        ("Cosa rende il SAC off-policy?", "Il voto giusto usa un'azione a' pescata adesso dall'actor attuale: la Q impara il valore della policy di oggi anche da transizioni giocate ieri."),
    ])

# =====================================================================================================================
METODO = dict(
    n=19, rif=True, titolo="Il metodo", file="riferimento",
    sotto="i passi da seguire per mettere un SAC su qualunque problema, con le domande da farsi e l'errore tipico di ognuno",
    dove_siamo="""
<p>Nel percorso hai fatto queste cose una dopo l'altra sul tuo problema. Qui sono scritte come <b>regola generale</b>: è la sequenza
da seguire quando parti da zero su un progetto nuovo, anche più semplice. Per ogni passo: la domanda da farsi, come l'abbiamo
risolta nel tuo progetto, l'errore tipico.</p>""",
    teoria=f"""
<h3>0. Esiste già qualcosa che funziona?</h3>
<p><b>La domanda.</b> Il problema si risolve già, almeno in parte, senza reinforcement learning? Un controllore classico, una regola
fissa?<br><b>Nel tuo progetto.</b> L'ammettenza di <code>prof</code> tiene già 5 N. Il SAC le sta sopra e la regola.<br>
<b>Perché conta.</b> Ti dà la <b>baseline</b> da battere e un sistema sicuro da cui partire. Far comandare a una rete direttamente
le coppie del robot sarebbe più difficile da imparare e pericoloso.<br><b>Errore tipico.</b> Partire dal SAC senza una baseline: non
sai mai se il risultato è buono.</p>

<h3>1. Cosa decide l'agente? (l'azione)</h3>
<p><b>La domanda.</b> Qual è la decisione più piccola che può correggere il problema? Entro che limiti resta sicura?<br>
<b>Nel tuo progetto.</b> Due numeri: il fattore sullo smorzamento (±20 %) e una forza aggiunta (±1 N), entrambi dentro i limiti di
sicurezza del controllore (la F_add entra prima del clamp).<br><b>Come si scrive.</b> L'agente dà sempre numeri in [−1, 1]; la scala
fisica sta nell'ambiente ({R("sac_env.py", "B_RANGE = ", "F_ADD_MAX = ")}).<br><b>Errore tipico.</b> Troppe azioni, o range troppo larghi:
più lento da imparare, e all'inizio (azioni casuali) il sistema fa cose pericolose.</p>

<h3>2. Ogni quanto decide? (il passo di policy)</h3>
<p><b>La domanda.</b> Quanto è veloce la dinamica che devo correggere? Quanto spesso ha senso cambiare idea?<br><b>Nel tuo
progetto.</b> 100 Hz sopra un simulatore a 1 kHz: l'azione resta per 10 ms, la forza aggiunta ci arriva a rampa.<br>
<b>Errore tipico.</b> Decidere a ogni passo del simulatore: tante più decisioni per secondo, training molto più lento, e un orizzonte
(γ) che copre meno tempo reale.</p>

<h3>3. Cosa vede? (l'osservazione)</h3>
<p><b>La domanda.</b> Cosa avrà davvero a disposizione sul sistema reale? Serve una storia (ritardi, fenomeni periodici)?<br>
<b>Nel tuo progetto.</b> Solo la forza <b>misurata</b> (ritardata, rumorosa), mezzo secondo di storia, la velocità comandata e
l'azione precedente. Niente rigidezza, niente forza vera: sul robot non ci sono. Niente V_CONTACT: è costante nel training.<br>
<b>Come si scrive.</b> Tutto scalato intorno a ±1, tutto float32 ({R("sac_env.py", "E_SCALE = ", "V_SCALE = ")}).<br>
<b>Errore tipico.</b> Dare all'agente in simulazione qualcosa che sul sistema vero non avrà: impara bene, poi sul reale fallisce.</p>

<h3>4. Come lo voto? (la reward)</h3>
<p><b>La domanda.</b> Cosa voglio, cosa non voglio, e quanto conta ognuna delle due cose?<br><b>Nel tuo progetto.</b> Meno un costo
con cinque termini scalati e pesati; la reward usa la forza <b>vera</b> (il voto lo dà la simulazione), l'osservazione quella misurata.<br>
<b>Come si scelgono i pesi.</b> Misurando: stampi i termini con azioni fisse e casuali e scegli i pesi guardando gli ordini di grandezza
(livello 6).<br><b>Errore tipico.</b> Una reward che si può «imbrogliare»: per esempio, se perdere il contatto chiudesse l'episodio,
l'agente potrebbe imparare a staccarsi per smettere di pagare.</p>

<h3>5. Quando finisce? (terminated e truncated)</h3>
<p><b>La domanda.</b> L'episodio finisce perché è successo qualcosa (fine vera) o perché è scaduto il tempo?<br><b>Nel tuo
progetto.</b> Solo per tempo (27 s): <code>truncated</code>. Nella memoria si salva <code>d = terminated</code>.<br>
<b>Errore tipico.</b> Salvare <code>truncated</code> come fine: il critic crede che dopo la scadenza non ci sia futuro e impara valori
sbagliati.</p>

<h3>6. Cosa cambia da un episodio all'altro? (la randomizzazione)</h3>
<p><b>La domanda.</b> Cosa non conosco del sistema reale? Che intervalli hanno quelle grandezze, secondo i dati?<br>
<b>Nel tuo progetto.</b> Paziente (mappe da misure in vivo), ritardo, sussulti; sempre con lo stesso generatore e nello stesso ordine,
così un seme rifà lo stesso episodio; con le <code>options</code> per fissarli nella valutazione.<br><b>Errore tipico.</b> Intervalli
inventati, o troppo larghi: l'agente impara a gestire casi che non esistono, e peggio quelli veri.</p>

<h3>7. Collauda l'ambiente da solo</h3>
<p><b>Cosa fai.</b> <code>check_env</code>, poi una griglia di azioni costanti: i risultati devono avere senso fisico, e da lì escono
le baseline (nel tuo caso: azione zero, e il miglior B costante ×0.8). Livello 7.<br><b>Errore tipico.</b> Saltare questo passo e
scoprire un errore dell'ambiente dopo un'ora di training.</p>

<h3>8. Collauda l'agente su un problema noto</h3>
<p><b>Cosa fai.</b> Un training corto su un ambiente che sai risolvibile (Pendulum, 90 secondi). Se lì impara, l'algoritmo è giusto,
e qualunque problema dopo è dell'ambiente o del design. Livello 15.<br><b>Errore tipico.</b> Cercare per giorni nell'ambiente un
errore che stava in una riga di <code>sac.py</code>.</p>

<h3>9. Allena</h3>
<p><b>Cosa fai.</b> Passi casuali all'inizio, un seme fisso, un registro con una riga per episodio che contiene anche le condizioni
estratte (paziente, ritardo), file con un nome che dice cosa stai provando. Guarda le mediane, non il singolo episodio. Livello 16.</p>

<h3>10. Valuta onestamente</h3>
<p><b>Cosa fai.</b> Tutte le politiche sugli <b>stessi</b> episodi; l'actor deterministico (il centro della nuvola); le baseline
del passo 7; se puoi, un riferimento ideale. Poi <b>dividi per condizione</b>: nel tuo progetto la media diceva «il SAC perde», ma
divisa per ritardo diceva «vince sempre fino a 11 ms, perde sempre a 21 ms». Livello 17.<br><b>Errore tipico.</b> Una media sola su
tutto: nasconde dove il metodo funziona e dove no.</p>

<h3>11. Decidi cosa cambiare, una cosa alla volta</h3>
<p>Quando qualcosa non va, la pagina «Quando il training non impara» dice cosa guardare e in che ordine toccare le manopole.</p>
""",
    domande=[
        ("Su un problema nuovo, qual è la prima cosa da costruire?", "La baseline senza RL e l'ambiente, collaudato da solo con azioni fisse. L'agente viene dopo."),
        ("Perché l'osservazione e la reward possono usare segnali diversi?", "L'osservazione deve essere quella del sistema reale (misurata); la reward è un voto dato in simulazione e può usare la verità."),
        ("Perché dividere la valutazione per condizione?", "Perché una media su condizioni diverse può nascondere che il metodo funziona benissimo in alcune e fallisce in altre: nel tuo progetto, i ritardi lunghi."),
    ])

# =====================================================================================================================
DIAGNOSI = dict(
    n=20, rif=True, titolo="Quando non impara", file="riferimento",
    sotto="cosa guardare, come riconoscere il problema, e quali manopole toccare, in che ordine",
    dove_siamo="""
<p>Succederà: un training che non migliora, o che migliora e poi peggiora, o che in valutazione fa peggio della baseline. Questa
pagina è la procedura: prima come si guarda un training, poi i sintomi tipici con le cause, poi le manopole in ordine di
importanza, con il punto del tuo codice dove stanno.</p>""",
    teoria=f"""
<h3>Tre regole prima di toccare qualcosa</h3>
<ol>
<li><b>Una cosa alla volta</b>, con lo stesso seme: se ne cambi due, non sai quale ha fatto effetto.</li>
<li><b>Mediane, non episodi.</b> Il ritorno di un singolo episodio dipende dal paziente e dai sussulti molto più che dalla politica:
nel training di riferimento a 2 cm/s, due episodi vicini della stessa fase valgono −135 e −9087. Guarda la mediana a blocchi di 20
episodi (il riassunto del passo 16.4).</li>
<li><b>Il giudizio vero è la valutazione</b> (livello 17), non il registro: il registro usa la policy che pesca a caso, la valutazione
il centro della nuvola, sugli stessi episodi delle baseline. Prima di concludere che una modifica funziona, servono almeno due semi.</li>
</ol>

<h3>Com'è fatto un training sano (i tuoi training di riferimento)</h3>
<table class="tab rt"><tr><th>segnale</th><th>cosa si vede</th><th>cosa vuol dire</th></tr>
<tr><td>ritorno mediano</td><td>sale nei primi 40 episodi (2 cm/s: da −2117 a −570; 5 cm/s: da −1068 a −299), poi oscilla intorno a un valore</td><td>l'agente ha imparato il grosso presto; il resto è rifinitura e rumore dei pazienti</td></tr>
<tr><td>α</td><td>parte da 1, scende a 0.15–0.2 appena comincia l'apprendimento, poi risale e si assesta fra 0.27 e 0.44</td><td>il termostato funziona: l'entropia dell'actor resta vicina al bersaglio</td></tr>
<tr><td>loss dei critic</td><td>a 5 cm/s scende da circa 700 a circa 50; a 2 cm/s resta rumorosa (da 200 a 3000)</td><td>i sussulti che la sonda non può seguire danno costi enormi e imprevedibili: il critic non può azzeccarli</td></tr>
<tr><td>loss dell'actor</td><td>cresce da circa 30 a 140–270 e poi resta lì</td><td>è circa −Q: misura quanto costa il futuro, non quanto è bravo l'actor. Non deve scendere a zero</td></tr>
</table>

<h3>Sintomi, cause, cosa fare</h3>
<table class="tab rt"><tr><th>sintomo</th><th>causa probabile</th><th>cosa controllare o toccare</th></tr>
<tr><td data-l="sintomo">non impara nemmeno su Pendulum</td><td data-l="causa">un errore in <code>sac.py</code></td><td data-l="fare">rilancia le verifiche 8–14; i punti delicati: <code>no_grad</code> nel voto giusto, <code>rsample</code>, correzione della tanh, <code>detach</code> nella loss di α, d = terminated</td></tr>
<tr><td data-l="sintomo">impara su Pendulum, non sul tuo problema</td><td data-l="causa">ambiente, reward o osservazione</td><td data-l="fare">rifai il collaudo del livello 7; stampa i termini della reward (livello 6): uno domina gli altri di ordini di grandezza?</td></tr>
<tr><td data-l="sintomo">la loss dei critic cresce senza fermarsi, Q enormi</td><td data-l="causa">reward su una scala troppo grande, oppure il bersaglio non è fermo</td><td data-l="fare">scale della reward ({R("sac_env.py", "R_E_SCALE = ", "W_ERR, W_OVER")}); controlla <code>no_grad</code> e target; poi abbassa il learning rate dei critic</td></tr>
<tr><td data-l="sintomo">α crolla quasi a zero e ci resta</td><td data-l="causa">l'actor è diventato deterministico troppo presto: smette di esplorare</td><td data-l="fare">controlla la correzione della tanh nella log-probabilità; poi l'entropia bersaglio ({R("sac.py", "self.target_entropy")})</td></tr>
<tr><td data-l="sintomo">α sale e resta alto, le azioni restano casuali</td><td data-l="causa">la reward è piccola rispetto al premio dell'entropia</td><td data-l="fare">scale della reward più piccole (cioè costi più grandi), o pesi più grandi</td></tr>
<tr><td data-l="sintomo">in valutazione peggiora la baseline solo in certe condizioni</td><td data-l="causa">un'azione che in quelle condizioni fa danni (nel tuo progetto: la F_add con 21 ms di ritardo)</td><td data-l="fare">dividi la valutazione per condizione; azzera un'azione per volta per trovare il colpevole (come al livello 17); poi restringi quell'azione, o allena su condizioni più realistiche</td></tr>
<tr><td data-l="sintomo">le azioni saltano a ogni passo</td><td data-l="causa">nessuno le punisce abbastanza</td><td data-l="fare">peso degli scatti <code>W_DA</code>; la rampa della F_add</td></tr>
<tr><td data-l="sintomo">pochi episodi con costi enormi dominano tutto</td><td data-l="causa">eventi che nessuna politica può gestire (nel tuo progetto: sussulti rapidi a 2 cm/s)</td><td data-l="fare">non è colpa dell'agente: cambia il limite fisico (V_CONTACT), o rendi il costo meno esplosivo</td></tr>
<tr><td data-l="sintomo">l'actor sceglie sempre lo stesso estremo (a_B = −1)</td><td data-l="causa">quell'estremo è davvero il migliore, oppure il range è troppo stretto</td><td data-l="fare">confronta con la baseline costante a quell'estremo: se il SAC non fa meglio, non ha imparato niente di più</td></tr>
</table>

<h3>Le manopole, in ordine: prima il problema, poi l'algoritmo</h3>
<p>Le manopole del <b>problema</b> cambiano <i>cosa</i> l'agente deve imparare; quelle dell'<b>algoritmo</b> cambiano <i>come</i>
lo impara. Quasi sempre il guasto è nelle prime: gli iperparametri del SAC funzionano su moltissimi problemi così come sono.</p>
<table class="tab rt"><tr><th></th><th>manopola</th><th>dove</th><th>effetto</th></tr>
<tr><td>1</td><td>reward: pesi e scale</td><td>{R("sac_env.py", "R_E_SCALE = ", "F_LOSS = ")}</td><td>definisce cosa è «bene». La prima da controllare, misurando i termini</td></tr>
<tr><td>2</td><td>azione: range</td><td>{R("sac_env.py", "B_RANGE = ", "F_ADD_MAX = ")}</td><td>più stretto è più sicuro e più facile; più largo dà più libertà e più rischi</td></tr>
<tr><td>3</td><td>osservazione: finestra e scale</td><td>{R("sac_env.py", "N_WIN = ")}; {R("sac_env.py", "E_SCALE = ", "V_SCALE = ")}</td><td>cosa può sapere l'agente; numeri fuori scala rallentano tutto</td></tr>
<tr><td>4</td><td>randomizzazione: intervalli</td><td><code>randomize_patient</code>, <code>randomize_delay</code>, <code>randomize_gaussian_events</code></td><td>su quali casi impara; deve coprire quelli reali, non di più</td></tr>
<tr><td>5</td><td>passi totali</td><td>{R("train_sac.py", "\"--steps\"")}</td><td>più esperienza; il primo parametro dell'algoritmo da provare</td></tr>
<tr><td>6</td><td>γ</td><td>{R("train_sac.py", "\"--gamma\"")}</td><td>0.99 guarda circa 1 s avanti, 0.995 circa 2 s (un respiro dura circa 4 s)</td></tr>
<tr><td>7</td><td>learning rate</td><td>{R("sac.py", "lr_q=1e-3")}</td><td>più bassi: più stabili e più lenti. Si toccano quando le loss esplodono</td></tr>
<tr><td>8</td><td>entropia bersaglio, ρ, batch, hidden</td><td>{R("sac.py", "self.target_entropy")}; {R("sac.py", "def __init__(self, obs_dim, act_dim, act_low, act_high, gamma")}</td><td>raramente il problema: lasciali com'sono finché non hai escluso tutto il resto</td></tr>
</table>

<h3>Il diario degli esperimenti</h3>
<p>Per ogni training una riga in un file di testo: data, cosa hai cambiato rispetto al precedente, seme, nome dei file, risultato
(mediana degli ultimi 20 episodi, e l'errore della valutazione per condizione). Dopo dieci esperimenti è l'unico modo per sapere
cosa ha funzionato, ed è quello che porterai al prof.</p>
""".replace("com'sono", "come sono"),
    domande=[
        ("Il training non migliora: qual è la prima cosa da fare?", "Collaudare l'agente su Pendulum: se lì impara, il problema non è in sac.py ma nell'ambiente, nella reward o nell'osservazione."),
        ("Perché non giudicare un training dal singolo episodio?", "Perché il ritorno dipende dal paziente e dai sussulti molto più che dalla politica: servono mediane, la valutazione deterministica e più semi."),
        ("Cosa tocchi prima, la reward o il learning rate?", "La reward e il resto del problema: definiscono cosa l'agente deve imparare. Gli iperparametri dell'algoritmo vengono dopo."),
    ])

PAGINE = [SCHEDA, METODO, DIAGNOSI]
