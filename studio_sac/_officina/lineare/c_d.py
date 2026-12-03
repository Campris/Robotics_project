# Parte C (seguito) e parte D della guida «Costruiamo il SAC»: il training spiegato da dentro, il training vero,
# la prova, il confronto, il robot. Qui non si scrive codice: si rileggono train_sac.py, prova_sac.py e confronto_sac.py.
# ⟦tuo:file|pezzo⟧ = riga del file com'e' adesso nel progetto (sac.py e sac_env.py hanno i tuoi commenti: le righe
# non sono quelle della soluzione).
from dsl import cap, html, leggi, parte, t

T, P, C = "train_sac.py", "prova_sac.py", "confronto_sac.py"

# =====================================================================================================================
cap("dentro", "", "Il training da dentro", "un giro del ciclo seguito nei tre file; che cosa cambia dopo un giro; la linea "
    "del tempo; leggere il registro; quando non impara; quanto dura", corto="Da dentro")
t("""
<p><b>Dove siamo.</b> Il ciclo di <code>train_sac.py</code> l'hai visto pezzo per pezzo, nell'ordine in cui si scrive. Qui lo
rileggi nell'ordine in cui <b>gira</b>: prima un giro solo, seguito dentro <code>sac.py</code>, <code>sac_env.py</code> e il
controllore di prof; poi tutto il training, dal passo 0 al 700 000. I numeri sono quelli del tuo training vero (4 cm/s, ritardo
1–11 ms, seme 0, 3 dicembre).</p>
<h3>1. Un giro del ciclo, file per file</h3>
<p>Un giro è <b>un passo di policy</b>: una decisione dell'actor, 10 ms di simulazione, una riga di memoria, un aggiornamento delle
reti. Queste sono le righe del giro, con dove va il programma a ogni riga.</p>""")
leggi(T, "for t in range(a.steps):", "loss_q, loss_pi, _ = agent.update(buf, a.batch)", spiega=[
    ("for t in range(a.steps):", "<code>t</code> conta i passi di policy, non gli episodi: 700 000 giri. Gli episodi si chiudono da "
     "soli dentro il ciclo, uno ogni 2700 giri (27 s a 100 Hz)."),
    ("if t < starts:", "Nei primi 10 000 giri (circa 3.7 episodi)..."),
    ("act = env.action_space.sample()", "...un punto a caso nel quadrato [−1, 1]²: nessuna rete coinvolta, il giro non entra in "
     "<code>sac.py</code>."),
    ("act = agent.act(o)", "Dopo, il giro entra in <code>sac.py</code>. <code>act</code> (riga ⟦tuo:sac.py|def act(self⟧) "
     "trasforma <code>o</code> (54,) in un mucchio da 1 e chiama <code>actor.sample</code> (riga ⟦tuo:sac.py|def sample(self, o)⟧): "
     "tronco, μ e log σ, una pescata con <code>rsample</code>, tanh, scala. Torna <code>a</code>, l'azione <b>pescata</b>: in "
     "training si esplora sempre. Tutto sotto <code>no_grad</code>: qui non si impara niente."),
    ("o2, r, term, trunc, info2 = env.step(act)", "Il giro entra in <code>sac_env.py</code>. <code>step</code> (riga "
     "⟦tuo:sac_env.py|def step(self, action)⟧) imposta <code>b_factor</code>, raccorda F_add e chiama <b>10 volte</b> "
     "<code>sim.step()</code> di <code>admittance_control.py</code>: dieci millisecondi del controllore di prof (ammettenza, clamp, "
     "IK, PD, MuJoCo). Poi media la forza misurata, aggiorna la finestra, calcola il voto con <code>_reward</code> (riga "
     "⟦tuo:sac_env.py|def _reward(self⟧) sulla forza <b>vera</b>, e restituisce l'osservazione nuova."),
    ("buf.add(o, act, r, o2, float(term))", "La transizione va nella riga <code>ptr</code> della memoria (<code>add</code>, riga "
     "⟦tuo:sac.py|def add(self⟧). Come «fine» solo <code>term</code>, che nel tuo ambiente è sempre False: i 27 s sono un taglio "
     "dell'orologio, il futuro c'era."),
    ("o = o2", "L'osservazione nuova diventa quella da cui si decide al giro dopo."),
    ("ret += r", "Il ritorno dell'episodio, solo per il registro."),
    (('if "e_rms" in info2:', 'e2.append(info2["e_rms"] ** 2)'), "L'errore RMS di questi 10 ms, al quadrato, solo per il registro."),
    ("if t >= starts:", "Finito il riscaldamento, a <b>ogni</b> giro..."),
    ("loss_q, loss_pi, _ = agent.update(buf, a.batch)", "...il giro torna in <code>sac.py</code>: <code>update</code> (riga "
     "⟦tuo:sac.py|def update(self⟧) pesca 256 righe a caso dalla memoria, poi <code>aggiorna_critic</code> (riga "
     "⟦tuo:sac.py|def aggiorna_critic⟧), <code>aggiorna_actor_e_alpha</code> (riga ⟦tuo:sac.py|def aggiorna_actor_e_alpha⟧) e "
     "<code>aggiorna_target</code> (riga ⟦tuo:sac.py|def aggiorna_target⟧). Tre passi di Adam, uno per ottimizzatore, più il soft "
     "update."),
])
t("""<h3>2. Che cosa è cambiato dopo un giro</h3>
<p>Alla fine di un giro sono cambiate esattamente queste cose:</p>
<ul>
<li><b>la memoria</b>: una riga in più (quella appena giocata);</li>
<li><b>Q1 e Q2</b>: un passo di <code>q_opt</code> verso il bersaglio y, calcolato su 256 righe <b>vecchie</b> pescate a caso, quasi mai
su quella appena scritta;</li>
<li><b>l'actor</b>: un passo di <code>pi_opt</code>, sulle stesse 256 osservazioni, verso azioni con Q più alta e nuvola non troppo
stretta;</li>
<li><b>α</b>: un passo di <code>a_opt</code>, in su se l'entropia è sotto −2, in giù se è sopra;</li>
<li><b>i due target</b>: lo 0.5 % della distanza verso Q1 e Q2.</li>
</ul>
<p>E una cosa <b>non</b> cambia mai: l'ambiente. Il paziente, il controllore e la reward sono gli stessi dal primo all'ultimo giro;
impara solo l'agente. Nota anche che il giro <b>gioca</b> con una riga e <b>impara</b> da 256 righe diverse: è questo che vuol dire
off-policy.</p>
<h3>3. La linea del tempo del tuo training</h3>""")
html("""<div class="tabw"><table class="tab">
<tr><th>passo</th><th>che cosa succede</th></tr>
<tr><td>0</td><td><code>reset(seed=0)</code>: primo paziente, primo ritardo, primi sussulti. La discesa fino alla pelle è dentro
<code>reset</code>, prima del passo 0.</td></tr>
<tr><td>0 – 9 999</td><td>azioni a caso, nessun aggiornamento: la memoria si riempie di 10 000 situazioni varie.</td></tr>
<tr><td>10 000</td><td>primo aggiornamento; da qui uno per passo. L'actor comincia a decidere.</td></tr>
<tr><td>ogni 2 700</td><td>fine di un episodio (27 s): una riga nel registro e a schermo, <code>reset()</code> senza seme, paziente
nuovo.</td></tr>
<tr><td>ogni 20 000</td><td>i pesi vanno in <code>out_sac/sac_ammettenza_v4.pt</code> (sempre lo stesso file).</td></tr>
<tr><td>700 000</td><td>ultimo salvataggio: 259 episodi, 690 000 aggiornamenti.</td></tr>
</table></div>""")
t("""<p>Due conti che conviene saper fare. La memoria è grande <code>min(1 000 000, 700 000)</code> = 700 000 righe (riga
⟦train_sac.py|buf = ReplayBuffer(⟧): in questo training <b>non si riempie mai</b> e nessuna transizione viene sovrascritta.
Le pescate sono 690 000 × 256 ≈ 177 milioni su 700 000 righe: ogni transizione viene rivista in media circa <b>250 volte</b>.
Le prime ancora di più, perché restano in memoria più a lungo.</p>
<h3>4. Leggere il registro</h3>
<p>Il registro <code>out_sac/log_ammettenza_v4.csv</code> ha una riga per episodio. Ecco le medie del tuo training, a blocchi di 20
episodi:</p>""")
html("""<div class="tabw"><table class="tab">
<tr><th>episodi</th><th>fino al passo</th><th>e_rms [N]</th><th>ritorno</th><th>α</th><th>loss_q</th><th>loss_pi</th></tr>
<tr><td>0–19</td><td>54 000</td><td>0.0889</td><td>−7152</td><td>0.269</td><td>23.2</td><td>46.5</td></tr>
<tr><td>20–39</td><td>108 000</td><td>0.0317</td><td>−423</td><td>0.106</td><td>8.8</td><td>51.6</td></tr>
<tr><td>40–59</td><td>162 000</td><td>0.0270</td><td>−264</td><td>0.098</td><td>4.8</td><td>46.2</td></tr>
<tr><td>60–79</td><td>216 000</td><td>0.0275</td><td>−289</td><td>0.096</td><td>4.8</td><td>43.9</td></tr>
<tr><td>80–99</td><td>270 000</td><td>0.0281</td><td>−289</td><td>0.091</td><td>3.6</td><td>42.5</td></tr>
<tr><td>100–119</td><td>324 000</td><td>0.0290</td><td>−319</td><td>0.105</td><td>4.8</td><td>43.9</td></tr>
</table></div>""")
t("""<p>Colonna per colonna:</p>
<ul>
<li><b>e_rms</b> è la grandezza fisica che ti interessa: l'errore RMS della forza vera sui 27 s. Il primo blocco contiene i 3.7
episodi a caso (da soli fanno circa 0.3 N): il salto vero è fra il primo e il secondo blocco. Dopo scende piano.</li>
<li><b>ritorno</b>: la somma delle reward. Varia moltissimo da un episodio all'altro, perché ogni episodio ha paziente, ritardo e
sussulti diversi: −155 con 3 ms e nessun sussulto, −870 con 9 ms e un sussulto forte, con lo stesso actor. Mai giudicare da un
episodio solo: si guarda la media di un blocco.</li>
<li><b>α</b> parte da 1, scende in fretta mentre la nuvola si stringe, e si assesta intorno a <b>0.1</b>. Se crollasse verso 0
l'actor smetterebbe di esplorare; se salisse senza fermarsi non riuscirebbe a stringere la nuvola.</li>
<li><b>loss_q</b> scende: i critic danno voti sempre più vicini ai loro bersagli. Non va a zero, perché i bersagli cambiano con
l'actor e la reward ha rumore (sensore, sussulti).</li>
<li><b>loss_pi</b> non deve scendere a zero e non è un errore: vale circa <code>α·logp − Q</code>. Le reward sono negative, quindi
Q è negativa (circa −45) e −Q positiva. Dice quanto «costa» il futuro secondo i critic; è utile solo per vedere che non esplode.</li>
</ul>
<p>Ricorda anche che il registro usa l'azione <b>pescata</b> (esplorazione). Il giudizio vero si dà con il centro della nuvola sugli
stessi episodi: è il lavoro di <code>confronto_sac.py</code>, più avanti.</p>
<h3>5. Quando il training non impara: il bug delle forme</h3>
<p>Ti è successo davvero, ed è il tipo di errore più subdolo: Python non si ferma. Al primo collaudo su Pendulum il ritorno restava
intorno a <b>−1580</b> dopo 15 000 passi. La causa era nel replay buffer: <code>self.rew</code> e <code>self.done</code> erano
vettori piatti, forma <code>(size,)</code>. Il mucchio dava <code>r</code> (256,) contro <code>Q</code> (256, 1), e nella riga del
bersaglio PyTorch faceva il <b>broadcasting</b>: <code>y</code> diventava una matrice <b>256 × 256</b>. Ogni Q(oᵢ, aᵢ) inseguiva la
media dei bersagli di tutto il mucchio, il critic dava a tutti gli stati quasi lo stesso valore e l'actor non riceveva una direzione
utile.</p>
<p>La correzione sono due righe del tuo <code>sac.py</code> (⟦tuo:sac.py|self.rew = np.zeros⟧ e ⟦tuo:sac.py|self.done = np.zeros⟧),
che ora hanno forma <code>(size, 1)</code>. Dopo, lo stesso collaudo arriva a <b>−129</b> di media nelle ultime 10 partite. Il
segnale c'era: <code>F.mse_loss</code> stampava «Using a target size (torch.Size([256, 256])) that is different to the input size
(torch.Size([256, 1]))». La regola che ne esce: quando un training non impara su un problema facile, stampa <code>.shape</code> di
<code>r</code>, <code>d</code>, <code>Q</code> e <code>y</code>. Devono essere tutti (256, 1).</p>
<h3>6. Quanto dura, e perché sulla CPU</h3>
<p>Misurato sul tuo PC: per ogni passo circa <b>2.7 ms</b> vanno ai 10 ms di MuJoCo più l'azione, circa <b>9.3 ms</b> all'aggiornamento
delle reti. In tutto fra 92 e 115 passi al secondo, quindi 700 000 passi sono circa <b>2 ore</b>.</p>
<p>La GPU non c'entra, per due motivi. Il primo è pratico: la scheda del PC è AMD e il PyTorch installato usa solo CUDA (NVIDIA), quindi
<code>torch.cuda.is_available()</code> è False. Il secondo vale anche con una GPU: reti da 256 neuroni e mucchi da 256 sono pochi
calcoli, e il tempo andrebbe a lanciare operazioni e a copiare dati avanti e indietro; MuJoCo resta comunque sulla CPU. Al massimo il
training si dimezzerebbe. Per lo stesso motivo <code>train_sac.py</code> usa un thread solo (riga
⟦train_sac.py|torch.set_num_threads(1)⟧): con 12 core conviene far girare <b>più semi in parallelo</b>, ognuno sul suo core.</p>
""")

# =====================================================================================================================
parte("parte-D", "Dopo il training", "Il training vero, l'actor messo alla prova contro l'ammettenza sola, e il passaggio al "
      "robot. Qui il codice c'è già: si rilegge <code>prova_sac.py</code> e <code>confronto_sac.py</code>.")

cap("vero", "", "Il training vero", "le scelte, il comando, i file", corto="Il training vero")
t("""
<p>Il piano iniziale prevedeva due training (2 e 5 cm/s) e un ritardo fino a 21 ms. Le scelte finali sono diverse, e ognuna ha un
motivo:</p>
<ul>
<li><b>V_CONTACT = 0.04 m/s</b> (riga ⟦tuo:sac_env.py|V_CONTACT = 0.04⟧): a 2 cm/s il clamp di velocità faceva da collo di bottiglia
nei sussulti, e nessuna politica poteva rimediare.</li>
<li><b>Ritardo di attuazione 1–10 ms</b> invece di 1–20 (riga ⟦tuo:ft_sensor.py|def randomize_delay⟧): il prof ha detto che sul robot
il ritardo è più basso. Con la lettura (0.3–1 ms) fa 1–11 passi da 1 ms. Il SAC impara solo sulle situazioni che vede: allenarlo su
casi irrealistici (a 21 ms perdeva contro B ×0.8) gli toglie capacità sui casi veri. E se un giorno cambi il range, va rifatto il
training.</li>
<li><b>700 000 passi</b> invece di 300 000: circa 259 episodi in circa 2 ore. Il registro dice se servivano: se la media di e_rms è
piatta da un pezzo, più passi non aggiungono niente.</li>
</ul>
<pre class="cmd">$PY train_sac.py --env ammettenza --steps 700000 --seed 0</pre>
<p>Escono <code>out_sac/sac_ammettenza_v4.pt</code> e <code>out_sac/log_ammettenza_v4.csv</code>. La cartella <code>out_sac/</code>
non va su GitHub (è nel <code>.gitignore</code>): sono risultati, non codice. Chi clona il repo li rifà con lo stesso comando, dopo
<code>pip install -r requirements.txt</code>: il modello del Panda è già nel repo, in <code>mujoco_menagerie/franka_emika_panda</code>.</p>
""")

# =====================================================================================================================
cap("provasac", "", "Provare l'actor: prova_sac.py", "lo stesso episodio giocato due volte, con l'ammettenza sola e con "
    "l'actor; il viewer e il grafico", corto="La prova")
t("""
<p>La domanda è una sola: <b>sullo stesso episodio</b>, l'ammettenza con l'actor fa meglio dell'ammettenza sola? «Stesso episodio»
vuol dire stesso paziente, stesso ritardo, stessi sussulti e stesso rumore del sensore. Tutto il file è costruito per garantire
questo, e il cuore è la funzione <code>gioca</code>.</p>
<h3>L'inizio dell'episodio</h3>""")
leggi(P, "def gioca(env, opzioni, agent=None, viewer=False):", "v.cam.lookat[:]", spiega=[
    ("def gioca(env, opzioni, agent=None, viewer=False):", "<code>agent=None</code> vuol dire «ammettenza sola». Lo stesso codice "
     "gioca le due versioni: l'unica differenza possibile è chi sceglie l'azione."),
    ("o, info = env.reset(seed=0, options=opzioni)", "Il punto chiave. Il seme è sempre 0, e <code>options</code> fissa a mano "
     "paziente, ritardo e sussulti: è la stessa porta che avevi aperto nel <code>reset</code> per la valutazione. Dal seme viene anche "
     "il rumore del sensore. Due chiamate con le stesse opzioni danno lo stesso identico episodio. Discesa e attesa sono già fatte "
     "qui dentro."),
    ("sim = env.sim", "La simulazione nata in <code>reset</code>: serve per il log e per il viewer."),
    (("v = None", "v.cam.lookat[:]"), "Solo con <code>--viewer</code>: la finestra MuJoCo «passiva», che disegna ma non fa avanzare "
     "la fisica (la fa avanzare <code>env.step</code>). Inquadratura come in <code>run_admittance.py</code>."),
])
t("<h3>Il ciclo</h3>")
leggi(P, "ret, done, passi = 0.0, False, []", "passi.append((sim.data.time", spiega=[
    ("ret, done, passi = 0.0, False, []", "Ritorno, fine, e una lista con un elemento per passo di policy."),
    ("while not done:", "Fino alla fine dei 27 s (<code>truncated</code>)."),
    ("t_wall = time.time()", "L'ora vera, per il viewer in tempo reale (più sotto)."),
    ("a = np.zeros(2, dtype=np.float32) if agent is None else agent.act(o, deterministic=True)", "L'unica riga che cambia fra le "
     "due corse. Senza agente: (0, 0), cioè B_d = B_nom e F_add = 0, il controllore di prof invariato. Con l'agente: il <b>centro "
     "della nuvola</b>, <code>a_det</code>: niente esplorazione, risultato ripetibile."),
    ("o, r, term, trunc, inf = env.step(a)", "Lo stesso <code>step</code> del training: 10 ms del controllore di prof."),
    ("=ret += r", "Il ritorno."),
    ("done = term or trunc", "Qui sì, <code>trunc</code> conta: serve solo a fermare il ciclo, non c'è nessun critic da istruire."),
    ("passi.append((sim.data.time", "Per il grafico: tempo, B_d e F_add davvero applicati, e le due azioni."),
])
t("""<p>Le righe del viewer (⟦prova_sac.py|if v is not None:                               # grafica⟧–⟦prova_sac.py|time.sleep(⟧)
sono quelle di <code>run_viewer</code>: superficie del torso, punta verde se la forza è entro 1 N da F_DES, e una pausa per stare a
10 ms veri per passo. Non toccano la fisica.</p>
<h3>Le metriche</h3>""")
leggi(P, 't = np.asarray(sim.log["t"])', "entro_01=float(", spiega=[
    ('t = np.asarray(sim.log["t"])', "Il log della simulazione: un campione per millisecondo, discesa compresa."),
    ("k = t >= env.t_start", "Solo la scansione, cioè i 27 s dell'episodio: la stessa finestra su cui lavora la reward."),
    ('fn = np.asarray(sim.log["fn"])[k]', "La forza <b>vera</b> del tessuto, quella che sente il paziente. Non la misurata: quella è "
     "ritardata e rumorosa, ed è solo ciò che vede l'actor."),
    ("e = env.F_DES - fn", "L'errore, millisecondo per millisecondo."),
    ("p = np.asarray(passi)", "La lista dei passi diventa una tabella."),
    (("return dict(t=t[k]", "entro_01=float("), "Le serie per il grafico e le metriche: ritorno, <b>e_rms</b>, il picco "
     "<b>sopra</b> F_DES (troppa pressione), il picco <b>sotto</b> (sonda che si stacca), e la percentuale di tempo con |e| sotto "
     "0.1 N."),
])
t("<h3>Il main</h3>")
leggi(P, "env = AdmittanceEnv()", "con = gioca(env, opzioni, agent, a.viewer)", spiega=[
    ("env = AdmittanceEnv()", "Un ambiente solo, con la V_CONTACT di <code>sac_env.py</code>: la stessa del training."),
    ("agent = SAC(", "Un agente nuovo, con le forme lette dagli spazi..."),
    ("agent.load(a.pesi)", "...e i pesi del training. Di tutto quello che carica, qui serve solo l'actor."),
    ("opzioni = dict(", "L'episodio scelto dalla riga di comando: di default paziente medio, 8 ms, sussulti seme 7."),
    (("print(\"senza SAC ...\"", "con = gioca(env, opzioni, agent, a.viewer)"), "Le due corse, una dopo l'altra, con le stesse "
     "opzioni."),
])
t("""<p>Dalla cartella del progetto: <code>$PY prova_sac.py</code> (circa 20 s, solo numeri e grafico) oppure <code>$PY prova_sac.py
--viewer</code> (due finestre da 27 s, in tempo reale). Il grafico va in <code>out_sac/</code>: forza vera, errore, B_d e F_add nel
tempo, senza SAC in grigio e con SAC in blu.</p>
<p>Con il primo checkpoint, a soli 20 000 passi, nell'episodio di default:</p>""")
html("""<div class="tabw"><table class="tab">
<tr><th></th><th>e_rms</th><th>sopra</th><th>sotto</th><th>|e| &lt; 0.1 N</th></tr>
<tr><td>ammettenza sola</td><td>0.1342 N</td><td>0.552 N</td><td>1.184 N</td><td>91.8 %</td></tr>
<tr><td>con l'actor</td><td>0.1115 N</td><td>0.325 N</td><td>1.072 N</td><td>93.4 %</td></tr>
</table></div>""")
t("""<p>Già −17 %. Nel grafico si vedeva come: B_d tenuto circa l'8 % sopra il nominale, e F_add che contrasta il sussulto. Si
vedeva anche un difetto da actor giovane: subito dopo il sussulto F_add «trema» da un passo all'altro (<b>chattering</b>). È
quello che il termine sugli scatti della reward (<code>c_da</code>) deve smussare con più training. È la prima cosa da guardare nel
grafico dell'actor finale.</p>
""")

# =====================================================================================================================
cap("confronto", "17", "Il confronto: confronto_sac.py", "36 episodi a parità di disturbi, in parallelo; i riassunti; i numeri",
    corto="Il confronto")
t("""
<p>Un episodio solo può essere fortunato. Il confronto vero è su una <b>griglia</b> di episodi diversi, ognuno giocato due volte
con <code>gioca</code>.</p>
<h3>La griglia</h3>""")
leggi(C, "PAZIENTI = {", "POLITICHE = (", spiega=[
    ("PAZIENTI = {", "Tre pazienti a riposo, (k_ant, k_lat) in N/m: gli estremi e il centro dei dati misurati. Gli stessi tre per "
     "entrambe le politiche."),
    ("RITARDI = (2, 6, 10)", "Tre ritardi <b>dentro</b> il range del training (1–11 passi): fuori l'actor non avrebbe garanzie."),
    ("SUSSULTI = (0, 1, 7, 9)", "Il seme dei sussulti: 0 nessuno durante la scansione; 1, 7 e 9 sì, con forme diverse (il 7 è il più "
     "forte)."),
    ('POLITICHE = ("ammettenza", "SAC")', "Le due versioni da confrontare."),
])
t("<p>3 × 3 × 4 = <b>36 casi</b>, × 2 politiche = 72 episodi.</p><h3>Un episodio</h3>")
leggi(C, "def episodio(args):", "sopra=r[\"over\"]", spiega=[
    ("def episodio(args):", "Un argomento solo, una tupla: è quello che vuole <code>Pool.map</code>, più sotto."),
    ("pesi, politica, paz, delay, ev = args", "I cinque pezzi della tupla."),
    ("torch.set_num_threads(1)", "Ogni episodio gira in un processo suo: un thread a testa, così otto processi non si pestano i "
     "piedi."),
    ("env = AdmittanceEnv()", "Ogni processo si crea il suo ambiente..."),
    (("agent = None", "agent.load(pesi)"), "...e, solo per il SAC, il suo agente con i pesi."),
    ("k_ant, k_lat = PAZIENTI[paz]", "Dal nome del paziente alle due rigidezze."),
    ("r = gioca(env, dict(", "Lo stesso <code>gioca</code> di <code>prova_sac.py</code>: stesso seme, stesse opzioni, quindi stessi "
     "disturbi per le due politiche."),
    (("return dict(politica=politica", "sopra=r[\"over\"]"), "Solo le metriche, con le etichette del caso: le serie per il grafico "
     "non servono, e passare dati grossi fra processi costa."),
])
t("<h3>In parallelo, poi a coppie</h3>")
leggi(C, "lavori = [(a.pesi", "coppie.setdefault(", spiega=[
    ("lavori = [(a.pesi", "Tutte le tuple: per ogni caso della griglia (<code>itertools.product</code>), una con «ammettenza» e "
     "una con «SAC»."),
    ("print(f\"{len(lavori)} episodi", "Quanti episodi e su quanti processi."),
    ("with Pool(a.processi) as pool:", "Otto processi (di default) su dodici core..."),
    ("res = pool.map(episodio, lavori)", "...e ogni processo gioca episodi finché ce ne sono. <code>map</code> restituisce i risultati "
     "nello stesso ordine dei lavori. Circa 2 minuti invece di 15."),
    ("coppie = {}", "Le coppie (ammettenza, SAC) dello stesso caso..."),
    ("for r in res:", "...si costruiscono scorrendo i risultati:"),
    ("coppie.setdefault(", "la chiave è il caso (paziente, ritardo, sussulti); al primo incontro si crea <code>[None, None]</code>, "
     "poi la politica decide se il risultato va al posto 0 o al posto 1."),
])
t("<h3>Il totale</h3>")
leggi(C, "e_am = np.array(", "print(f\"  SAC meglio in", spiega=[
    ("e_am = np.array(", "Gli e_rms dell'ammettenza sola, uno per caso..."),
    ("e_sa = np.array(", "...e quelli dell'actor, nello stesso ordine."),
    ("vinte = int(np.sum(e_sa < e_am))", "In quanti casi l'actor ha fatto meglio: il confronto è caso per caso, sullo stesso "
     "episodio."),
    ("print(f\"\\nTOTALE su", "L'intestazione."),
    ("print(f\"  e_rms medio", "Le due medie e la differenza in percentuale."),
    ("print(f\"  SAC meglio in", "Le vittorie."),
])
t("""<p>Prima del totale ci sono la tabella caso per caso e tre riassunti (<code>riassunto</code>, riga
⟦confronto_sac.py|def riassunto(⟧): la media di e_rms per paziente, per ritardo e per sussulti. Servono a capire <b>dove</b>
l'actor aiuta. Alla fine il file scrive <code>out_sac/confronto_sac.csv</code> e <code>out_sac/confronto_sac.png</code>: a
sinistra un punto per caso (sotto la diagonale vince l'actor), a destra il miglioramento di ogni caso.</p>
<h3>I numeri</h3>
<p>Con l'actor finale (700 000 passi), e fra parentesi il checkpoint a circa 80 000 passi, poco più di un decimo del
training:</p>""")
html("""<div class="tabw"><table class="tab">
<tr><th></th><th>ammettenza sola</th><th>con l'actor finale</th><th>(checkpoint 80 000)</th></tr>
<tr><td>e_rms medio sui 36 casi</td><td>0.0670 N</td><td>0.0393 N (−41 %)</td><td>(0.0444 N, −34 %)</td></tr>
<tr><td>casi vinti dall'actor</td><td></td><td>36 su 36</td><td>(36 su 36)</td></tr>
<tr><td>picco sopra, il peggiore</td><td>0.553 N</td><td>0.267 N</td><td>(0.410 N)</td></tr>
<tr><td>picco sotto, il peggiore</td><td>1.244 N</td><td>1.175 N</td><td>(1.110 N)</td></tr>
</table></div>""")
t("""<p>Il guadagno dipende soprattutto dai sussulti: −46 % senza sussulti, −63 % con quelli brevi del seme 1, −52 % con il seme 9,
e solo −27 % con il sussulto forte del seme 7, che resta il caso difficile: lì il picco sotto (1.18 N) resta vicino a quello
dell'ammettenza (1.24 N), ed è l'unico numero peggiore del checkpoint (1.11 N). Il ritardo, dentro il range del training, quasi non conta:
−40 % a 2 ms, −41 % a 6 ms, −43 % a 10 ms. Il paziente nemmeno: −42 % per il minimo e il medio, −40 % per il massimo. Rispetto
al checkpoint, il training lungo ha abbassato soprattutto i picchi sopra il riferimento (0.41 → 0.27 N, la metà
dell'ammettenza), quelli che la reward punisce due volte. Per rifare il confronto:</p>
<pre class="cmd">$PY confronto_sac.py</pre>
<p>La verifica del livello controlla le costanti, che i ritardi stiano nel range del training, che i pesi siano quelli della tua
V_CONTACT, e che gli episodi di <code>confronto_sac.py</code> coincidano, fino all'ultima cifra, con un episodio scritto dentro la
verifica, sia con l'ammettenza sola sia con l'actor. È la prova che i disturbi sono davvero gli stessi.</p>
<pre class="cmd">./studio_sac/verifica 17</pre>
""")

# =====================================================================================================================
cap("robot", "", "Dal simulatore al robot", "che cosa porti, che cosa fai ogni 10 ms, in che ordine", corto="Il robot")
t("""
<p><b>Che cosa porti.</b> Solo l'actor: 80 900 numeri. Critic, target, α e memoria servono a imparare; sul robot la policy resta
congelata e sul paziente non si allena.</p>
<p><b>Che cosa fai ogni 10 ms.</b> Esattamente quello che fa <code>step</code>, dalla parte del robot:</p>
<ol>
<li>costruisci la <b>stessa</b> osservazione del simulatore: 50 errori di forza misurata, mediati su 10 ms; dF/dt; v_in; l'azione
precedente; con le <b>stesse scale</b> (<code>E_SCALE</code>, <code>DFDT_SCALE</code>, <code>V_SCALE</code>);</li>
<li><code>a = agent.act(o, deterministic=True)</code>;</li>
<li><code>B_d = B_nom·(1 + 0.2·a_B)</code> e <code>F_add = 1 N·a_F</code>, raccordata nei 10 ms, al controllore di ammettenza.</li>
</ol>
<p>Tre moltiplicazioni di matrici e una tanh: decine di microsecondi, ben dentro i 10 ms. Se il ciclo del Panda è in C++, l'actor si
esporta (TorchScript, ONNX) o si riscrive a mano con i pesi salvati.</p>
<p><b>Perché l'osservazione è la parte delicata.</b> L'actor conosce solo numeri: se sul robot l'errore è calcolato con un'altra
media, un'altra scala o un altro filtro, riceve ingressi mai visti e può fare qualunque cosa.</p>
<p><b>Perché è relativamente sicuro.</b> Non comanda il robot: corregge un controllore che funziona già, entro limiti fissi (B ±20 %,
F_add ±1 N), e il clamp di velocità resta. Nel caso peggiore hai un'ammettenza con B fra ×0.8 e ×1.2 e al massimo 1 N in più.</p>
<p><b>In che ordine.</b></p>
<ol>
<li>misurare il ritardo e il rumore veri, e controllare che stiano dentro la randomizzazione del training;</li>
<li><b>modalità ombra</b>: l'actor calcola e registra le azioni senza applicarle; si controlla che l'osservazione reale abbia gli
stessi ordini di grandezza di quella simulata;</li>
<li>un <b>fantoccio</b> in silicone o gel, confrontando e_rms con e senza actor, come in <code>confronto_sac.py</code>;</li>
<li>solo dopo, una persona.</li>
</ol>
""")
