# Parte C (il training, train_sac.py) della guida «Costruiamo il SAC».
from dsl import K, SR, cap, parte, prova, scrivi, t, verifica

T = "train_sac.py"

parte("parte-C", "Il training", "<code>train_sac.py</code>: il file al centro della figura del giro. Lo scrivi, lo collaudi su "
      "Pendulum, dove sai cosa aspettarti, e poi lo attacchi al tuo ambiente.")

# =====================================================================================================================
cap("training", "15", "Il ciclo di training", "giocare, ricordare, imparare; le opzioni, i semi, il registro; il collaudo su "
    "Pendulum", corto="Training")
t("""
<p><b>Dove siamo.</b> Ambiente e agente funzionano, ognuno da solo. <b>Cosa fai.</b> Il ciclo che li fa parlare: è la figura del
<a href="#quadro">giro</a>, scritta in Python. Lo scheletro ha due funzioni: <code>make_env</code>, che sceglie l'ambiente, e
<code>main</code>, che fa tutto il resto. <code>main</code> la scrivi in dieci pezzi, nell'ordine in cui girano.</p>
<h3>1. Quale ambiente</h3>""")
scrivi(T, '    # TODO\n    raise NotImplementedError("LIVELLO 15: make_env")',
       SR(T, 'if name == "pendulum":', 'return env, f"ammettenza_v'), spiega=[
    ('if name == "pendulum":', "Il collaudo: Pendulum..."),
    ('return gym.make("Pendulum-v1"), "pendulum"', "...con il nome per i file."),
    ("from sac_env import AdmittanceEnv", "Il tuo ambiente, importato solo qui: il collaudo su Pendulum non carica MuJoCo, ed è più "
     "veloce."),
    ("env = AdmittanceEnv()", "Con la V_CONTACT scritta in cima a <code>sac_env.py</code>."),
    ('return env, f"ammettenza_v', "Il nome dei file contiene la velocità in cm/s: 0.02 dà <code>ammettenza_v2</code>, 0.05 dà "
     "<code>ammettenza_v5</code>. Il secondo training non sovrascrive il primo."),
])
t("""<h3>2. Le opzioni dalla riga di comando</h3>
<p><code>argparse</code> legge le opzioni scritte dopo il nome dello script: con <code>$PY train_sac.py --env pendulum --steps
15000</code>, <code>a.env</code> vale <code>"pendulum"</code> e <code>a.steps</code> 15000; quelle non scritte prendono il default. Così
cambi un valore senza toccare il file.</p>""")
scrivi(T, K(T, "TODO: opzioni, semi, ambiente", 'raise NotImplementedError("LIVELLO 15: main")'),
       SR(T, "ap = argparse.ArgumentParser()", "starts = a.learning_starts or"), spiega=[
    ("ap = argparse.ArgumentParser()", "Il lettore delle opzioni."),
    ('ap.add_argument("--env"', "Quale ambiente: solo i due nomi ammessi, di default il tuo."),
    ('ap.add_argument("--steps"', "Quanti passi di policy in tutto: 300 000, circa 111 episodi da 2700."),
    ('ap.add_argument("--learning-starts"', "Quanti passi di sole azioni a caso prima del primo aggiornamento. <code>None</code> vuol "
     "dire «decide il programma», due righe sotto. (Il trattino nel nome diventa trattino basso: <code>a.learning_starts</code>.)"),
    ('ap.add_argument("--batch"', "Le righe di un mucchio."),
    ('ap.add_argument("--gamma"', "Lo sconto: 0.99 guarda avanti circa un secondo. Il piano propone di provare anche 0.995."),
    ('ap.add_argument("--seed"', "Il seme di tutto il training."),
    ('ap.add_argument("--save-every"', "Ogni quanti passi salvare i pesi."),
    ('ap.add_argument("--out"', "La cartella dei risultati."),
    ("a = ap.parse_args()", "Legge davvero la riga di comando."),
    ("starts = a.learning_starts or", "Se non l'hai scritto: 5000 per Pendulum, 10 000 per il tuo ambiente (circa 3.7 episodi). Le "
     "azioni a caso, uniformi in tutto lo spazio, riempiono la memoria di situazioni varie prima che l'actor cominci a decidere."),
])
t("<h3>3. I semi e la cartella</h3>")
scrivi(T, SR(T, "starts = a.learning_starts or", "starts = a.learning_starts or"),
       SR(T, "starts = a.learning_starts or", "out = Path(a.out); out.mkdir(exist_ok=True)"), spiega=[
    ("np.random.seed(a.seed)", "Il seme del generatore globale di numpy: quello che usa la memoria per pescare."),
    ("torch.manual_seed(a.seed)", "Il seme di PyTorch: pesi iniziali delle reti e pescate dell'actor."),
    ("torch.set_num_threads(1)", "Un thread solo. Con reti così piccole i thread in parallelo aiutano poco, e così puoi far girare due "
     "training insieme senza che si contendano i core."),
    ("out = Path(a.out); out.mkdir(exist_ok=True)", "La cartella dei risultati; <code>exist_ok=True</code>: se c'è già, va bene."),
])
t("<h3>4. Ambiente, agente, memoria</h3>")
scrivi(T, SR(T, "out = Path(a.out); out.mkdir(exist_ok=True)", "out = Path(a.out); out.mkdir(exist_ok=True)"),
       SR(T, "out = Path(a.out); out.mkdir(exist_ok=True)", "env.action_space.seed(a.seed)"), spiega=[
    ("env, nome = make_env(a.env)", "L'ambiente e il nome dei file."),
    ('print(f"training {nome}', "Dice subito dove finiranno pesi e registro. <code>flush=True</code> stampa subito, anche se "
     "l'uscita va in un file."),
    ("obs_dim, act_dim = env.observation_space.shape[0]", "Le due forme lette dagli spazi (regola 2): 54 e 2 per il tuo ambiente, 3 e "
     "1 per Pendulum. È così che lo stesso agente va bene per tutti e due."),
    ("agent = SAC(obs_dim, act_dim, env.action_space.low", "L'agente, con i limiti dell'azione presi dallo spazio e γ dalle opzioni."),
    ("buf = ReplayBuffer(obs_dim, act_dim, size=min(", "La memoria: mai più grande del training, al massimo un milione di righe."),
    ("env.action_space.seed(a.seed)", "Il seme delle azioni a caso dei primi passi."),
])
t("<h3>5. Il registro</h3><p>Un file CSV con una riga per episodio: lo puoi aprire mentre il training gira.</p>")
scrivi(T, SR(T, "env.action_space.seed(a.seed)", "env.action_space.seed(a.seed)"),
       SR(T, "env.action_space.seed(a.seed)", 'w.writerow(["passo"'), spiega=[
    ('log = open(out / f"log_{nome}.csv", "w", newline="")', "Il file, aperto in scrittura. <code>newline=\"\"</code> è quello che "
     "il modulo <code>csv</code> vuole."),
    ("w = csv.writer(log)", "Uno scrittore di righe CSV."),
    ('w.writerow(["passo"', "L'intestazione: il passo a cui è finito l'episodio, il numero dell'episodio, il ritorno, l'errore RMS, "
     "α, le due loss, il paziente, il ritardo, la V_CONTACT, i secondi dall'inizio."),
])
t("<h3>6. Il primo episodio</h3>")
scrivi(T, SR(T, 'w.writerow(["passo"', 'w.writerow(["passo"'),
       SR(T, 'w.writerow(["passo"', 'loss_q = loss_pi = float("nan")'), spiega=[
    ("o, info = env.reset(seed=a.seed)", "L'unico <code>reset</code> con il seme. Gli altri, senza seme, continuano la sequenza: ogni "
     "episodio diverso, tutto il training riproducibile."),
    ("ep, ret, e2, t0 = 0, 0.0, [], time.time()", "I contatori dell'episodio: numero, ritorno, i quadrati degli errori RMS di ogni "
     "passo; e l'ora di partenza."),
    ('loss_q = loss_pi = float("nan")', "Prima del primo aggiornamento le loss non esistono: «nan», not a number."),
])
t("<h3>7. Il ciclo: l'azione</h3>")
scrivi(T, SR(T, 'loss_q = loss_pi = float("nan")', 'loss_q = loss_pi = float("nan")'),
       SR(T, 'loss_q = loss_pi = float("nan")', "act = agent.act(o)"), spiega=[
    ("for t in range(a.steps):", "Un giro per passo di policy: 300 000 giri."),
    ("if t < starts:", "Nei primi passi..."),
    ("act = env.action_space.sample()", "...un'azione a caso dallo spazio."),
    ("else:", "Dopo..."),
    ("act = agent.act(o)", "...l'actor, con la pescata: in training si esplora sempre."),
])
t("<h3>8. Giocare e ricordare</h3>")
scrivi(T, SR(T, "act = agent.act(o)", "act = agent.act(o)"),
       SR(T, "act = agent.act(o)", 'e2.append(info2["e_rms"] ** 2)'), spiega=[
    ("o2, r, term, trunc, info2 = env.step(act)", "Un passo: le cinque cose della regola 4."),
    ("buf.add(o, act, r, o2, float(term))", "Una riga nella memoria. Come «fine» va solo <code>term</code>, mai <code>trunc</code>: è "
     "la differenza vista con Pendulum. Alla fine dei 27 s il futuro c'era, e il critic deve continuare a contarlo."),
    ("o = o2", "L'osservazione nuova diventa quella attuale."),
    ("ret += r", "Il ritorno dell'episodio."),
    ('if "e_rms" in info2:', "Solo il tuo ambiente ha <code>e_rms</code> (Pendulum no)..."),
    ('e2.append(info2["e_rms"] ** 2)', "...e si conserva il quadrato: per l'errore RMS di tutto l'episodio servono i quadrati."),
])
t("<h3>9. Imparare</h3>")
scrivi(T, SR(T, 'e2.append(info2["e_rms"] ** 2)', 'e2.append(info2["e_rms"] ** 2)'),
       SR(T, 'e2.append(info2["e_rms"] ** 2)', "loss_q, loss_pi, _ = agent.update(buf, a.batch)"), spiega=[
    ("if t >= starts:", "Finito il riscaldamento..."),
    ("loss_q, loss_pi, _ = agent.update(buf, a.batch)", "...un aggiornamento per ogni passo giocato: un mucchio, critic, actor, α, "
     "target."),
])
t("<h3>10. La fine di un episodio</h3>")
scrivi(T, SR(T, "loss_q, loss_pi, _ = agent.update(buf, a.batch)", "loss_q, loss_pi, _ = agent.update(buf, a.batch)"),
       SR(T, "loss_q, loss_pi, _ = agent.update(buf, a.batch)", "ep, ret, e2 = ep + 1, 0.0, []"), spiega=[
    ("if term or trunc:", "Se l'episodio è finito, in un modo o nell'altro..."),
    ("e_rms = float(np.sqrt(np.mean(e2)))", "...l'errore RMS di tutto l'episodio: la radice della media dei quadrati (i blocchi da 10 "
     "ms hanno tutti la stessa lunghezza, quindi è proprio l'RMS sui 27 s). Per Pendulum, «nan»."),
    (("w.writerow([t + 1, ep,", 'f"{time.time() - t0:.0f}"])'), "Una riga di registro. Il paziente viene da <code>info</code>, "
     "quello del <code>reset</code> di questo episodio; <code>info.get(k, \"\")</code> lascia la cella vuota per Pendulum."),
    ("log.flush()", "La riga va subito su disco: puoi leggere il registro mentre il training gira."),
    (('print(f"passo {t + 1:7d}', 'f"{time.time() - t0:.0f} s", flush=True)'), "Una riga a schermo per episodio: il passo, il "
     "ritorno, l'errore, α, il paziente, il ritardo, i secondi."),
    ("o, info = env.reset()", "Un episodio nuovo, senza seme."),
    ("ep, ret, e2 = ep + 1, 0.0, []", "I contatori ripartono."),
])
t("<h3>11. Salvare</h3>")
scrivi(T, SR(T, "ep, ret, e2 = ep + 1, 0.0, []", "ep, ret, e2 = ep + 1, 0.0, []"),
       SR(T, "ep, ret, e2 = ep + 1, 0.0, []", "log.close()"), spiega=[
    (("if (t + 1) % a.save_every == 0:", "log.close()"), "Ogni 20 000 passi i pesi si salvano (sempre nello stesso file): se il "
     "training si ferma o lo fermi tu, hai i pesi recenti. Alla fine del ciclo un ultimo salvataggio, e il registro si chiude."),
])
t("""<h3>Il collaudo su Pendulum</h3>
<p>Prima del tuo ambiente, un problema di cui conosci la risposta: Pendulum si risolve in qualche migliaio di passi. Con azioni a
caso una partita fa fra −850 e −1700; un actor che ha imparato a portare su il pendolo e a tenerlo dritto fa fra 0 e −400, secondo da
dove parte. Circa un minuto e mezzo.</p>""")
prova("$ $PY train_sac.py --env pendulum --steps 15000 --out out_prova", titolo="Il collaudo",
      nota="""Le prime 25 partite (5000 passi) sono di azioni a caso. Dal passo 5000 l'actor impara e α scende da 1 a circa 0.04;
verso il passo 7400 il salto, da −800 a valori fra 0 e −400. Non arriva sempre vicino a zero perché ogni partita parte da una
posizione a caso: se il pendolo parte in basso, tirarlo su costa per forza qualche centinaio. La verifica 15 chiede che la media delle
ultime 5 partite sia sopra −500. Se il tuo training resta fermo intorno a −1200, l'errore è in <code>sac.py</code> o nel ciclo, non
nel tuo ambiente: è per questo che il collaudo si fa qui.""")
verifica(15)
t("""<h3>Lo stesso ciclo sul tuo ambiente</h3>
<p>Una prova corta, solo per vedere che i pezzi si attaccano: 3000 passi, di cui 2500 a caso. Un episodio solo, nessun risultato da
leggere.</p>""")
prova("$ $PY train_sac.py --env ammettenza --steps 3000 --learning-starts 2500 --out out_prova", titolo="Il primo episodio vero",
      nota="""Il nome dei file viene dalla V_CONTACT (<code>ammettenza_v2</code>). La riga dell'episodio riporta il paziente e il
ritardo estratti. Con 2500 passi a caso e 200 aggiornamenti il ritorno non vuol dire ancora niente.""")
t("""<p><b>Cosa hai adesso.</b> Tutto il codice del SAC: l'ambiente, l'agente, il ciclo. Ogni pezzo collaudato.</p>
<pre class="cmd">git add -A && git commit -m "Livello 15: ciclo di training, collaudo su Pendulum"</pre>""")

# =====================================================================================================================
cap("poi", "", "E adesso: i due training e l'esame", "cosa lanciare, quanto dura, dove continua il percorso", corto="E poi")
t("""
<p>Il codice è finito. Restano i due training decisi nel piano, e il confronto con le baseline.</p>
<ol>
<li><b>Primo training, 2 cm/s.</b> Con <code>V_CONTACT = 0.02</code> in <code>sac_env.py</code>:
<code>$PY train_sac.py --env ammettenza --steps 300000</code>. Circa 53 minuti; escono <code>out_sac/sac_ammettenza_v2.pt</code> e
<code>out_sac/log_ammettenza_v2.csv</code>.</li>
<li><b>Secondo training, 5 cm/s.</b> Cambi solo la riga ⟦sac_env.py|V_CONTACT = 0.02⟧ in <code>V_CONTACT = 0.05</code> e rilanci lo
stesso comando. Escono i file <code>_v5</code>, accanto ai primi.</li>
<li><b>L'esame.</b> <code>eval_sac.py</code> fa giocare le quattro politiche (nominale, B ×0.8, oracolo, SAC) sugli stessi 36
episodi, per ogni V_CONTACT di cui esistono i pesi.</li>
</ol>
<p>Questi due passi (livelli 16 e 17) e le tre pagine di riferimento (la scheda del SAC, il metodo per qualunque problema, cosa fare
quando il training non impara) sono nella guida di prima, <code>studio_sac/guida.html</code>: le loro verifiche sono le stesse,
<code>./studio_sac/verifica 16</code> e <code>17</code>.</p>
""")
