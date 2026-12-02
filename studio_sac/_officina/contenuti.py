# Testi dei livelli della guida «Il tuo SAC». Il codice NON e' scritto qui: build_guida.py lo prende da ../soluzione/
# per intervalli di righe, cosi' guida e soluzione non possono divergere. I passi riga per riga sono in guida_a*.py,
# guida_b.py, guida_c.py. Le tabelle con numeri misurati si costruiscono da misure.json (lo scrive misura.py).
#
# Ogni livello ha la stessa forma, quella di un mentore che ti accompagna:
#   dove_siamo  cosa hai gia', cosa manca, cosa costruiamo adesso e perche' proprio adesso
#   teoria      «Il ragionamento»: le idee che servono per scrivere il codice di questo livello
#   (passi)     dove scrivere, cosa scrivere, cosa fa ogni riga, perche', una prova con l'uscita vera
#   alla_fine   «Cosa hai adesso»: il pezzo finito, come si collega al prossimo
#   verifica, domande

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_M = json.load(open(os.path.join(HERE, "misure.json"), encoding="utf-8"))
_R = {(r["nome"], r["aB"], r["vc"]): r for r in _M["res"]}
_ORC = {o["policy"]: o for o in _M["orc"]}

LIVELLI = []


def L(**kw):
    LIVELLI.append(kw)


def _n(x, d=3):
    return f"{x:.{d}f}".replace("-", "−")


def tabella_costi():
    righe = [("costi:B x0.8 riposo medio 1 ms", -1.0, "B ×0.8, paziente medio a riposo, 1 ms"),
             ("costi:B x1 riposo medio 1 ms", 0.0, "B ×1, paziente medio a riposo, 1 ms"),
             ("costi:B x0.8 contratto 1900 11 ms", -1.0, "B ×0.8, addome contratto 1.9 N/mm, 11 ms"),
             ("costi:casuali riposo medio 11 ms", 0.0, "azioni casuali, paziente medio a riposo, 11 ms")]
    h = ("<table class='tab'><tr><th>politica</th><th>errore</th><th>sovrapp.</th><th>oscill.</th>"
         "<th>scatti</th><th>contatto</th></tr>")
    for k, aB, nome in righe:
        t = _R[(k, aB, 0.02)]["terms"]
        h += f"<tr><td>{nome}</td>" + "".join(f"<td>{_n(x, 3)}</td>" for x in t) + "</tr>"
    return h + "</table>"


def tabella_muro():
    h = "<table class='tab'><tr><th>tessuto</th><th>ritardo</th><th>B ×0.8</th><th>B ×1</th><th>B ×1.2</th></tr>"
    for k, nome in ((485, "a riposo, 485 N/m"), (1600, "contratto, 1600 N/m"), (1900, "contratto, 1900 N/m"), (2200, "contratto, 2200 N/m")):
        for d in (11, 16, 21):
            if (f"muro:{k}:{d}", -1.0, 0.02) not in _R:
                continue
            cel = []
            for aB in (-1.0, 0.0, 1.0):
                r = _R[(f"muro:{k}:{d}", aB, 0.02)]
                osc = r["osc"] > 100
                cel.append(f"<td>{'<b>' if osc else ''}{_n(r['erms'])} N{', oscilla</b>' if osc else ''}</td>")
            h += f"<tr><td>{nome}</td><td>{d} ms</td>" + "".join(cel) + "</tr>"
    return h + "</table>"


def tabella_vcontact():
    h = ("<table class='tab'><tr><th>sussulti (seme)</th><th>V_CONTACT 2 cm/s: forza minima</th><th>ritorno</th>"
         "<th>V_CONTACT 5 cm/s: forza minima</th><th>ritorno</th></tr>")
    for ev in (1, 7, 9):
        a, b = _R[(f"vc:{ev}", -1.0, 0.02)], _R[(f"vc:{ev}", -1.0, 0.05)]
        h += (f"<tr><td>{ev}</td><td>{_n(a['fmin'], 2)} N</td><td>{_n(a['R'], 0)}</td>"
              f"<td>{_n(b['fmin'], 2)} N</td><td>{_n(b['R'], 0)}</td></tr>")
    return h + "</table>"


ORC_B08, ORC_ORC, ORC_NOM = _ORC["B x0.8"]["e_rms"], _ORC["oracolo"]["e_rms"], _ORC["nominale"]["e_rms"]


def tabella_eval_per_ritardo():
    """Dalla valutazione dei training di riferimento (eval_riferimento.txt = l'uscita completa di eval_sac.py)."""
    import collections
    import re
    agg = collections.defaultdict(list)
    for l in open(os.path.join(HERE, "eval_riferimento.txt"), encoding="utf-8").read().split("\n"):
        m = re.match(r"\s*(0\.0[25])\s+(.+?)\s+(\d+)\s+(\d+) \|(.*)", l)
        if m:
            cols = [c.split() for c in m.group(5).split("|")]
            agg[(float(m.group(1)), int(m.group(3)))].append([float(c[1]) for c in cols])
    h = ("<table class='tab'><tr><th>V_CONTACT</th><th>ritardo</th><th>nominale</th><th>B ×0.8</th><th>oracolo</th>"
         "<th>SAC</th><th>SAC batte B ×0.8</th></tr>")
    for (vc, d), r in sorted(agg.items()):
        m = [sum(x[i] for x in r) / len(r) for i in range(4)]
        win = sum(x[3] < x[1] for x in r)
        sac = f"<b>{_n(m[3], 4)} N</b>" if m[3] < m[1] else f"{_n(m[3], 4)} N"
        h += (f"<tr><td>{vc * 100:.0f} cm/s</td><td>{d} ms</td>" + "".join(f"<td>{_n(x, 4)} N</td>" for x in m[:3])
              + f"<td>{sac}</td><td>{win} su {len(r)}</td></tr>")
    return h + "</table>"


# =====================================================================================================================
L(n=0, titolo="Il quadro", file="", sotto="cosa costruiamo, in che ordine, e perché in quest'ordine",
  dove_siamo="""
<p><b>Da dove parti.</b> Hai un controllore di ammettenza che funziona: quello di <code>prof</code>, che sul tuo <code>main</code>
ha i tuoi commenti di studio. La sonda scende, tocca, tiene 5 N e scorre sul busto. Conosci la teoria del SAC ad alto livello:
actor, due critic, entropia. Quello che manca è <b>il passaggio dalla teoria al codice</b>: in che file si scrive cosa, in che
ordine, e come si controlla ogni pezzo prima di attaccarci sopra il successivo.</p>
<p><b>Cosa faremo insieme.</b> 17 livelli. In ognuno ti dico dove siamo, ragioniamo su cosa serve, poi scrivi il codice un passo
alla volta. Per ogni passo ti dico <b>in che file</b>, <b>a che riga</b> e <b>cosa c'è scritto adesso</b>, ti spiego ogni riga
nuova, e ti do una prova da lanciare con l'uscita che deve venire. Alla fine di ogni livello una verifica automatica ti dice se è
tutto giusto.</p>""",
  teoria="""
<h3>Il problema in tre righe</h3>
<p>Il controllore non conosce il tessuto: usa una stima fissa, <code>K_HAT = 750 N/m</code>, e una volta sola, nel costruttore,
calcola lo smorzamento <code>B_nom = 2·√(M_d·K_HAT) = 2·√(0.05·750) = 12.25 Ns/m</code>. Il tessuto vero invece cambia da punto a
punto e da paziente a paziente: anteriore 410–560 N/m, laterale 620–1000 N/m (Tran et al. 2016, Frontiers Bioeng 2024). E fra la
forza sulla pelle e il motore c'è un ritardo, che <code>randomize_delay</code> estrae fra circa 1.3 e 21 ms.
Il SAC è un secondo «cervello» che sta sopra l'ammettenza: guarda solo la forza <b>misurata</b> (quella che avresti sul robot
vero) e corregge il controllore con due manopole.</p>

<h3>Le due manopole</h3>
<p>Ogni 10 ms (100 Hz, cioè ogni 10 passi della simulazione) l'actor produce due numeri, <code>a = (a_B, a_F)</code>, tutti e
due fra −1 e 1. Diventano:</p>
<p class="eq">B_d = B_nom · (1 + 0.2 · a_B)        da 9.80 a 14.70 Ns/m, cioè ±20 %
F_add = 1 N · a_F                      sommata all'ingresso dell'ammettenza, da −1 a 1 N</p>
<p class="eq">M_d · v̇ + B_d · v = F_virt + e_F + F_add</p>
<p>Per 10 ms restano lì (la F_add ci arriva a rampa, senza gradini), poi l'actor guarda di nuovo e decide di nuovo. Tutto il resto
del controllore (soglie, clamp di velocità, IK, PD) non cambia: il SAC non comanda il robot, regola il controllore che lo comanda.</p>

<h3>Perché proprio queste due (dal tuo piano del 26/11)</h3>
<p><b>Lo smorzamento tira da due parti.</b> Con un B basso la sonda segue meglio la pelle che respira: a contatto vale circa
<code>e_F ≈ B·ż_pelle − F_add</code>, quindi meno B vuol dire meno errore. Ma con il ritardo, sotto un certo B l'anello comincia a
oscillare: è il «muro». Il muro si sposta a destra se il tessuto è più rigido e se il ritardo è più lungo. Lo misurerai al
livello 7: per un addome a riposo il muro non c'è e B ×0.8 vince sempre; per un addome contratto sì.</p>
<p><b>La forza aggiunta anticipa la pelle.</b> Il respiro è periodico: chi guarda la storia della forza può prevedere il movimento
invece di inseguirlo. La F_add «oracolo» (una formula che conosce la velocità della pelle senza ritardo) sul paziente medio, con 11 ms e
senza sussulti, porta l'errore da {b08} N (B ×0.8) a {orc} N. Non è un limite rigoroso (tiene B fisso a ×0.8 e trascura la massa
M_d), ma è un buon metro: dice quanto vale anticipare la pelle. Il SAC vede solo la forza ritardata, e deve imparare ad anticipare
da quella.</p>

<h3>V_CONTACT: due training, poi il confronto</h3>
<p>Il clamp lascia andare la sonda verso la pelle al massimo a <code>V_CONTACT</code> (2 cm/s in <code>prof</code>). Quando un sussulto
grande fa scendere la pelle più in fretta di così, la sonda resta indietro e la forza crolla, qualunque cosa faccia il SAC: è il
collo di bottiglia che avevi previsto. Misurato sugli stessi tre episodi con sussulti (paziente medio, 11 ms, B ×0.8):</p>
{vc}
<p>Leggila riga per riga. Con il seme 9 i sussulti sono lenti: la pelle non scende mai più veloce di 2 cm/s, e le due velocità danno
lo stesso identico episodio. Con il seme 1 la differenza c'è (il costo si dimezza), ma a 2 cm/s la forza resta comunque sopra 4 N. Con il seme 7 c'è un sussulto rapido: a 2 cm/s la sonda resta
indietro, la forza crolla a {f7a} N e l'episodio costa {r7a}; a 5 cm/s la forza non scende sotto {f7b} N e l'episodio costa {r7b}.
Nessuna politica del SAC può recuperare quello che il clamp non lascia fare.</p>
<p>Per questo <b>la tua scelta</b>: V_CONTACT è un valore di default nel codice (<code>V_CONTACT = 0.02</code> in
<code>sac_env.py</code>), uguale per tutti gli episodi di un training. Fai un training a 2 cm/s, cambi quella riga in 0.05, fai
un secondo training a 5 cm/s, e poi li confronti sugli stessi episodi di prova (livello 17). Niente funzioni di estrazione: è un
parametro dell'esperimento, non una cosa che il SAC deve imparare a gestire.</p>

<h3>I pezzi del SAC</h3>
<ul>
<li><b>Actor</b> (il giocatore): una rete che riceve l'osservazione (54 numeri) e restituisce una <i>nuvola</i> gaussiana di azioni
possibili, media μ e deviazione σ. In training pesca un'azione a caso dalla nuvola; sul robot usa il centro.</li>
<li><b>Due critic, Q1 e Q2</b> (i giudici): ognuno riceve osservazione e azione e stima <i>quanto vale</i> fare quell'azione in
quello stato e poi continuare con l'actor: la somma scontata delle reward future, più un premio per l'entropia. Sono due, allenati
sugli stessi dati ma partiti da pesi diversi: dove sbagliano, sbagliano in modo diverso.</li>
<li><b>Due critic target</b> (i gemelli lenti): copie di Q1 e Q2 che si muovono piano, 0.5 % per aggiornamento. Servono a calcolare
il «voto giusto» senza inseguire un bersaglio che si sposta a ogni passo.</li>
<li><b>α</b> (il termostato): quanto conta l'entropia, cioè quanto l'actor deve restare curioso. Si regola da solo.</li>
<li><b>La memoria</b> (replay buffer): tutte le transizioni (osservazione, azione, reward, osservazione dopo) viste in training. Da
qui si pescano a caso i mucchi su cui imparare.</li>
</ul>
<div class="box"><b>Chi prende il minimo delle due Q?</b> L'actor <b>non</b> guarda le Q per agire: pesca dalla sua nuvola, e sul
robot usa il centro <code>tanh(μ)</code>, senza nessun critic. Il minimo di Q1 e Q2 si usa solo in training, in due posti: nel
<b>voto giusto</b> dei critic (con i gemelli lenti, livello 12) e nella <b>loss dell'actor</b> (con Q1 e Q2 attuali, livello 13).
Tutti e due i casi servono a essere pessimisti: una sola Q, che l'actor cerca di massimizzare, tende a credere troppo alle azioni
dove sbaglia per eccesso. «Twin Q» si scrive con la Q della funzione Q (la <i>qualità</i> di un'azione), non «queue».</div>

<h3>Un episodio, dall'inizio alla fine</h3>
<ol>
<li><b>Nuovo paziente</b>: mappa di rigidezza con valori misurati, ritardo fra 1.3 e 21 ms, sussulti con frequenza e ampiezza
estratte. V_CONTACT è quella del training.</li>
<li><b>Discesa e assestamento</b> con il controllore normale, manopole neutre, finché non parte la scansione: circa 5.7 s simulati,
1.3–1.5 s reali. Qui il SAC non agisce.</li>
<li><b>2700 passi di policy</b> da 10 ms: 27 s di scansione lungo una diagonale del torso, da un fianco all'altro passando per la
linea mediana, con respiro e sussulti. A ogni passo l'actor decide, la simulazione avanza di 10 ms, l'ambiente restituisce
osservazione e reward.</li>
<li><b>Fine per tempo</b> (<i>truncated</i>): non è successo niente di male, è solo finito il tempo. Si ricomincia dal punto 1.</li>
</ol>

<h3>La strada: quattro tappe, dal basso verso l'alto</h3>
<p>Si costruisce dal basso: ogni pezzo si prova da solo prima di metterci sopra il successivo. Così, quando qualcosa non va, sai
in quale pezzo cercare.</p>
<table class="tab"><tr><th>Tappa</th><th>Livelli</th><th>File</th><th>Alla fine hai</th></tr>
<tr><td>A · il simulatore</td><td>2</td><td><code>admittance_control.py</code>, <code>tissue.py</code></td><td>un controllore con due manopole regolabili da fuori, e pazienti con mappe di rigidezza</td></tr>
<tr><td>B · l'ambiente</td><td>3–7</td><td><code>sac_env.py</code></td><td>un «gioco» Gymnasium: dai un'azione, ricevi osservazione e voto. Collaudato con azioni fisse</td></tr>
<tr><td>C · l'agente</td><td>8–14</td><td><code>sac.py</code></td><td>il SAC completo: memoria, critic, actor, le tre loss. Ogni pezzo controllato da solo</td></tr>
<tr><td>D · training e confronto</td><td>15–17</td><td><code>train_sac.py</code>, <code>eval_sac.py</code></td><td>il SAC collaudato su Pendulum, due training (2 e 5 cm/s), il confronto con le baseline</td></tr></table>
<p>Perché l'ambiente prima dell'agente: un agente si può collaudare su un ambiente noto (Pendulum), un ambiente nuovo no. Se
l'ambiente è già collaudato da solo (livello 7) e l'agente su Pendulum (livello 15), quando li metti insieme ogni problema è
davvero un problema del nostro caso, non un errore di battitura.</p>

<h3>Come si lavora in ogni livello</h3>
<ol>
<li>Leggi <b>Dove siamo</b> e <b>Il ragionamento</b>: le idee prima del codice.</li>
<li>Leggi le parole nuove di Python, se ci sono (<b>Prima di cominciare</b>).</li>
<li>Per ogni passo: vai al punto indicato in <b>Dove</b>. Se c'è il riquadro tratteggiato <b>Prima prova tu</b>, il codice è
nascosto: restano le spiegazioni di ogni riga, che ti fanno da traccia. Scrivi le tue righe, <i>poi</i> apri la soluzione e
confronta. È lì che si impara: sbagliare e vedere perché.</li>
<li>Lancia la <b>prova</b> e confronta con l'uscita attesa. Nei livelli lunghi c'è anche un controllo a metà
(<code>./studio_sac/verifica 2a</code>, ...).</li>
<li>Lancia la <b>verifica</b> del livello. Se passa, scrivi la parola d'ordine e fai un commit. Poi le <b>domande</b>: prova a
rispondere a voce, come al colloquio, prima di aprirle.</li>
</ol>
<p><b>Tre pagine di riferimento</b>, sotto la scala dei livelli: <b>R1 · Scheda del SAC</b> (ogni pezzo, la formula, dove sta nel tuo
codice), <b>R2 · Il metodo</b> (i passi per mettere un SAC su qualunque problema), <b>R3 · Quando non impara</b> (cosa guardare e
quali manopole toccare). Non sono livelli: tienile aperte mentre lavori, e rileggile alla fine.</p>
<p><b>I numeri di riga.</b> Sono quelli del <b>tuo</b> file dopo il passo. I file di <code>prof</code> che modifichi sono quelli di
<code>main</code> (con i tuoi commenti); gli scheletri dei file nuovi hanno già le righe fisse (descrizione, import, intestazioni dei
livelli, firme delle funzioni) identiche alla soluzione. Se fai i passi in ordine e scrivi le righe come sono, i numeri coincidono.</p>

<details class="app"><summary>Appendice: le 19 regole del progetto, e dove il mio lavoro può essere sbagliato</summary>
<p>Non serve leggerla per cominciare. È il registro delle decisioni: da dove viene ognuna (le tue parole, il piano del 26/11 o la
letteratura), dove sta nel codice, e se è rispettata. Tornaci quando prepari il colloquio con il prof.</p>
<table class='lg stack'><thead><tr><th>#</th><th>Regola</th><th>Da dove viene</th><th>Nel codice</th><th>Stato</th></tr></thead><tbody>
<tr><td data-l='#'>1</td><td data-l='Regola'>Twin Q: due critic Q1 e Q2 indipendenti, più due target lenti (ρ = 0.005). Minimo dei target nel voto giusto, minimo dei critic nella loss dell'actor.</td><td data-l='Da dove viene'>tu; piano §7 (26/11)</td><td data-l='Nel codice'><code>sac.py</code>: <code>SAC.__init__</code>, <code>aggiorna_critic</code>, <code>aggiorna_actor_e_alpha</code></td><td data-l='Stato' class='st ok'>rispettata (verifiche 11–14)</td></tr>
<tr><td data-l='#'>2</td><td data-l='Regola'>L'actor agisce senza guardare le Q: in training pesca dalla gaussiana, sul robot usa tanh(μ).</td><td data-l='Da dove viene'>SAC standard</td><td data-l='Nel codice'><code>Actor.sample</code>, <code>SAC.act</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>3</td><td data-l='Regola'>Entropia con α automatico, bersaglio −2 (meno la dimensione dell'azione).</td><td data-l='Da dove viene'>piano §7</td><td data-l='Nel codice'><code>SAC.__init__</code>, <code>aggiorna_actor_e_alpha</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>4</td><td data-l='Regola'>I critic ricevono la stessa osservazione dell'actor (niente asymmetric actor-critic).</td><td data-l='Da dove viene'>tua risposta del 01/12</td><td data-l='Nel codice'><code>QNet</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>5</td><td data-l='Regola'>Smorzamento: B_d = B_nom·(1 + 0.2·a_B), ±20 % attorno a B_nom = 2√(M_d·K_HAT) = 12.25 Ns/m.</td><td data-l='Da dove viene'>tu; commento in prof</td><td data-l='Nel codice'><code>admittance_control.py</code> riga 638; <code>sac_env.step</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>6</td><td data-l='Regola'>Forza aggiunta: F_add = 1 N·a_F, sommata all'ingresso dell'ammettenza prima del clamp, raccordata a rampa dentro i 10 ms.</td><td data-l='Da dove viene'>tu (1 N); piano §5 (raccordo)</td><td data-l='Nel codice'><code>admittance_control.py</code> riga 662; <code>sac_env.step</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>7</td><td data-l='Regola'>Il SAC decide a 100 Hz.</td><td data-l='Da dove viene'>piano §2</td><td data-l='Nel codice'><code>N_SIM = 10</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>8</td><td data-l='Regola'>Osservazione: 0.5 s di errore di forza misurato (50 medie da 10 ms), dF/dt, v_in, azione precedente: 54 numeri. Né la rigidezza né la forza vera.</td><td data-l='Da dove viene'>piano §7; tue risposte</td><td data-l='Nel codice'><code>sac_env._obs</code></td><td data-l='Stato' class='st fix'>corretta il 01/12: tolta V_CONTACT, che ora è fissa per tutto il training (un ingresso costante non dice niente alla rete)</td></tr>
<tr><td data-l='#'>9</td><td data-l='Regola'>Reward sulla forza vera: errore², sovrappressione², (dF/dt)², variazione delle azioni², perdita di contatto; termini scalati.</td><td data-l='Da dove viene'>piano §7 (26/11)</td><td data-l='Nel codice'><code>sac_env._reward</code></td><td data-l='Stato' class='st dec'>rispettata; i pesi (1, 1, 0.1, 0.1, 10) li ho scelti misurando i termini: da confermare</td></tr>
<tr><td data-l='#'>10</td><td data-l='Regola'>La perdita di contatto non chiude l'episodio; la fine per tempo non azzera il futuro (nella memoria d = terminated).</td><td data-l='Da dove viene'>piano §7</td><td data-l='Nel codice'><code>sac_env.step</code>; <code>train_sac.py</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>11</td><td data-l='Regola'>Controllore con K_HAT = 750 N/m fisso; sotto, pazienti con mappe di rigidezza fatte solo di valori misurati (anteriore 410–560, laterale 620–1000 N/m).</td><td data-l='Da dove viene'>tu, 01/12; Tran 2016; Frontiers 2024</td><td data-l='Nel codice'><code>tissue.py</code> righe 150–190 e 266; <code>sac_env.reset</code></td><td data-l='Stato' class='st ok'>rispettata. Il confine anteriore/laterale (8–12 cm) è un'ipotesi anatomica</td></tr>
<tr><td data-l='#'>12</td><td data-l='Regola'>Pazienti con l'addome contratto (1.6–2.2 N/mm).</td><td data-l='Da dove viene'>Tran 2016 (Valsalva)</td><td data-l='Nel codice'><code>P_CONTRACTED</code> in <code>tissue.py</code></td><td data-l='Stato' class='st dec'>esclusi per ora (P_CONTRACTED = 0): con ritardi lunghi nessun B entro ±20 % li regge</td></tr>
<tr><td data-l='#'>13</td><td data-l='Regola'>Ritardo del sensore casuale per episodio (1.3–21 ms).</td><td data-l='Da dove viene'>tu; randomize_delay</td><td data-l='Nel codice'><code>sac_env.reset</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>14</td><td data-l='Regola'>Sussulti casuali per episodio (frequenza e ampiezza).</td><td data-l='Da dove viene'>tu; randomize_gaussian_events</td><td data-l='Nel codice'><code>sac_env.reset</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>15</td><td data-l='Regola'>V_CONTACT è un default nel codice, uguale per tutto un training: un training a 2 cm/s, un secondo a 5 cm/s, poi il confronto.</td><td data-l='Da dove viene'>tu, 01/12</td><td data-l='Nel codice'><code>V_CONTACT</code> in <code>sac_env.py</code>; nomi dei file in <code>train_sac.py</code>; <code>MODELLI</code> in <code>eval_sac.py</code></td><td data-l='Stato' class='st fix'>corretta il 01/12: prima era estratta a ogni episodio con una funzione nuova, che non serve. 5 cm/s è un limite di sicurezza: da sentire con il prof</td></tr>
<tr><td data-l='#'>16</td><td data-l='Regola'>Il SAC lavora su una diagonale del torso, 27 s per episodio, dall'inizio della scansione.</td><td data-l='Da dove viene'>piano §8 (episodi corti); conseguenza delle mappe</td><td data-l='Nel codice'><code>SCAN_LINE</code>, <code>EPISODE_S</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>17</td><td data-l='Regola'>Prima si collauda l'algoritmo su Pendulum, poi il nostro ambiente.</td><td data-l='Da dove viene'>piano §8</td><td data-l='Nel codice'><code>train_sac.py</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>18</td><td data-l='Regola'>Valutazione sugli stessi episodi contro il controllore nominale, il miglior B costante e la F_add «oracolo», per ognuna delle due V_CONTACT.</td><td data-l='Da dove viene'>piano §8; oracolo chiesto da te</td><td data-l='Nel codice'><code>eval_sac.py</code></td><td data-l='Stato' class='st ok'>rispettata</td></tr>
<tr><td data-l='#'>19</td><td data-l='Regola'>Si parte dalle funzioni di prof, senza riscriverle, nei tuoi file (main con i commenti): i numeri di riga della guida sono i tuoi.</td><td data-l='Da dove viene'>tu</td><td data-l='Nel codice'><code>tutti i file</code></td><td data-l='Stato' class='st fix'>corretta il 01/12: la guida citava le righe del file di prof, senza commenti</td></tr>
</tbody></table>
<p><b>Dove il lavoro può ancora essere sbagliato.</b></p>
<ul>
<li>Il confine fra zona anteriore e laterale (8 e 12 cm dalla linea mediana) è un'ipotesi anatomica, non una misura. E non ci sono
dati sul torace: la mappa dell'addome vale su tutto il busto, come già faceva <code>prof</code> con la rigidezza uniforme.</li>
<li>Le scale e i pesi della reward sono miei: li ho scelti misurando gli ordini di grandezza dei termini, non li abbiamo discussi.</li>
<li>L'errore di forza al quadrato non ha tetto: un sussulto che la sonda non può seguire costa migliaia. È proprio quello che il
confronto fra 2 e 5 cm/s farà vedere.</li>
<li>La diagonale è un percorso solo: sul paziente vero le passate vanno in tante direzioni.</li>
<li>Nei training di riferimento, con 21 ms di ritardo la forza aggiunta del SAC fa oscillare l'anello (livello 17). Fino a 11 ms
invece il SAC a 5 cm/s batte sempre B ×0.8.</li>
</ul>
</details>
""".replace("{f7a}", _n(_R[("vc:7", -1.0, 0.02)]["fmin"], 2)).replace("{f7b}", _n(_R[("vc:7", -1.0, 0.05)]["fmin"], 2))
   .replace("{r7a}", _n(_R[("vc:7", -1.0, 0.02)]["R"], 0)).replace("{r7b}", _n(_R[("vc:7", -1.0, 0.05)]["R"], 0))
   .replace("{b08}", _n(ORC_B08)).replace("{orc}", _n(ORC_ORC)).replace("{vc}", tabella_vcontact()),
  domande=[
      ("Il SAC comanda le coppie del robot?",
       "No. Il SAC sceglie due numeri ogni 10 ms: il fattore sullo smorzamento e la forza aggiunta. Le coppie restano del PD di giunto, che insegue il riferimento prodotto da ammettenza e IK."),
      ("Sul robot vero, quali reti girano?",
       "Solo l'actor, con l'azione al centro della nuvola, tanh(μ). I critic, i target, α e la memoria servono solo ad allenarlo."),
      ("Dove si usa il minimo fra Q1 e Q2?",
       "Due posti, tutti e due in training: nel voto giusto dei critic (con i gemelli lenti) e nella loss dell'actor (con Q1 e Q2 attuali). Mai per scegliere l'azione."),
      ("Perché V_CONTACT non è nell'osservazione?",
       "Perché in un training è sempre la stessa: un ingresso costante non dà alla rete nessuna informazione (fa solo da bias). Ogni training impara il suo actor per la sua V_CONTACT."),
      ("Perché si costruisce l'ambiente prima dell'agente?",
       "Perché l'ambiente si collauda da solo con azioni fisse (livello 7) e l'agente su un ambiente noto (Pendulum, livello 15). Quando li unisci, gli errori di ognuno sono già stati tolti."),
      ("(secca) Quanti numeri escono dall'actor ogni 10 ms, e in che intervallo?",
       "Due, a_B e a_F, tutti e due fra −1 e 1."),
      ("(flusso) Segui un passo di policy, dall'azione alla reward.",
       "L'actor dà a = (a_B, a_F). L'ambiente mette b_factor = 1 + 0.2·a_B e porta F_add verso 1 N·a_F a rampa. Seguono 10 passi da 1 ms: a ogni passo l'ammettenza integra M_d·v̇ + B_d·v = F_virt + e_F + F_add, poi clamp, IK, PD. Alla fine la media della forza misurata entra nella finestra (osservazione) e la forza vera dà la reward."),
      ("(e se cambio) E se il SAC potesse scegliere B fra ×0.5 e ×1.5?",
       "Più libertà, ma scendendo sotto il muro farebbe oscillare l'anello con tessuti rigidi o ritardi lunghi, e all'inizio del training (azioni quasi casuali) succederebbe spesso. Il ±20 % è una scelta di sicurezza."),
      ("(e se cambio) E se l'actor vedesse la forza vera invece di quella misurata?",
       "In simulazione andrebbe meglio, ma imparerebbe su un segnale che sul robot non esiste: sul robot vedrebbe la forza ritardata e rumorosa e si comporterebbe diversamente da come ha imparato."),
  ])

# =====================================================================================================================
L(n=1, titolo="Il cantiere", file="git e cartelle", sotto="dove stanno i file, il Python giusto, la verifica, il primo commit",
  dove_siamo="""
<p>Sei nel tuo repository, <code>~/Scrivania/Robotics/project_1.1</code>, sul branch <code>sac</code>, che hai creato da
<code>main</code> con il commit «Scheletri SAC». <b>Tutto quello che serve sta qui dentro</b>: niente altre cartelle da aprire.</p>
<p>In questo livello non si scrive codice: si guarda il cantiere, si controlla di avere gli attrezzi giusti e si fa una foto del
punto di partenza (un commit), così ogni cambiamento dopo si vede con <code>git diff</code>.</p>""",
  teoria="""
<h3>La mappa della cartella</h3>
<table class="tab"><tr><th>cosa</th><th>dove</th><th>chi lo scrive</th></tr>
<tr><td>il controllore e il tessuto di prof (li modifichi al livello 2)</td><td><code>admittance_control.py</code>, <code>tissue.py</code></td><td>prof, poi tu</td></tr>
<tr><td>i quattro file nuovi, oggi scheletri con i <code>TODO</code></td><td><code>sac_env.py</code>, <code>sac.py</code>, <code>train_sac.py</code>, <code>eval_sac.py</code></td><td>tu</td></tr>
<tr><td>questa guida (la stessa che stai leggendo, da aprire nel browser)</td><td><code>studio_sac/guida.html</code></td><td>io</td></tr>
<tr><td>la verifica di un livello</td><td><code>./studio_sac/verifica N</code></td><td>io</td></tr>
<tr><td>la soluzione completa: guardala solo da bloccato</td><td><code>studio_sac/soluzione/</code></td><td>io</td></tr>
<tr><td>gli scheletri originali, se devi ricominciare un file</td><td><code>studio_sac/scheletri/</code></td><td>io</td></tr>
<tr><td>i pesi e i registri dei training (ignorati da git)</td><td><code>out_sac/</code></td><td>il training</td></tr></table>
<p>In <code>studio_sac/_officina/</code> ci sono i sorgenti da cui genero la guida e i numeri attesi dalla verifica: a te non servono.</p>

<h3>Gli scheletri</h3>
<p>Ogni file nuovo ha già tutto quello che non devi inventare: la descrizione, gli import, le intestazioni dei livelli, le firme
delle funzioni e le loro docstring. Dove devi scrivere tu c'è un <code># TODO</code> con un suggerimento, seguito da
<code>raise NotImplementedError("LIVELLO N: nome")</code>: se lanci qualcosa che usa un pezzo non ancora scritto, l'errore ti dice
quale livello manca. Quando un passo ti dice «al posto del TODO», cancelli quelle due righe e scrivi le nuove.</p>

<h3>Il Python giusto</h3>
<p>MuJoCo, PyTorch e Gymnasium stanno tutti nel venv di <code>ppo-minecraft</code>. Comodo averlo in una variabile (la scrivi in ogni
terminale nuovo, o una volta per tutte in <code>~/.bashrc</code>):</p>
<p class="cmd">PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python</p>
<p>Le <b>prove</b> della guida le salvi come <code>prova.py</code> nella cartella del progetto e le lanci con <code>$PY prova.py</code>.</p>

<h3>La verifica</h3>
<p class="cmd">cd ~/Scrivania/Robotics/project_1.1
./studio_sac/verifica 1</p>
<p>Controlla il livello sui <b>tuoi</b> file. Se manca qualcosa stampa <code>NON ANCORA:</code> e il motivo (spesso con il numero
del passo); se è tutto giusto stampa la parola d'ordine da scrivere in fondo al livello.</p>

<h3>Quando sei bloccato</h3>
<p class="cmd">diff sac_env.py studio_sac/soluzione/sac_env.py</p>
<p>mostra dove il tuo file è diverso dalla soluzione. Usalo dopo averci provato: la differenza la capisci solo se hai già pensato al
problema.</p>
""",
  verifica="<p>La verifica 1 controlla che tu sia sul branch <code>sac</code>, che il branch contenga le funzioni di <code>prof</code> (commit 1fe2ced di main o 1d33254 di prof), che i quattro file nuovi ci siano e che <code>ft_sensor.py</code> abbia <code>randomize_delay</code> e <code>set_delay</code>.</p>",
  alla_fine="""
<p>Sai dove sta ogni file, chi lo scrive, come si lancia una prova e come si verifica un livello. Il punto di partenza è salvato in
un commit. Dal prossimo livello si scrive codice: si comincia dal simulatore, il pezzo più in basso.</p>""",
  domande=[
      ("Cosa controlla ./studio_sac/verifica 1?",
       "Che il progetto sia sul branch sac, che sac contenga le funzioni di prof, che i quattro file nuovi ci siano e che ft_sensor.py abbia randomize_delay e set_delay."),
      ("Perché un commit alla fine di ogni livello?",
       "Perché se al livello dopo rompi qualcosa, git diff ti fa vedere esattamente cosa hai cambiato da quando funzionava, e git checkout -- file ti riporta lì."),
      ("(secca) Con che comando verifichi il livello 4?",
       "./studio_sac/verifica 4, dalla cartella del progetto."),
      ("(e se cambio) E se lanci la verifica 5 prima di aver finito il livello 4?",
       "Si ferma con «NON ANCORA: c'è ancora un TODO da scrivere (LIVELLO 4: ...)»: step usa quello che prepara reset. L'ordine dei livelli è quello in cui i pezzi dipendono l'uno dall'altro."),
  ])

# =====================================================================================================================
L(n=2, titolo="Le manopole e i pazienti", file="admittance_control.py · tissue.py",
  sotto="il controllore si fa regolare da fuori, il tessuto diventa un paziente vero, e la prova che non hai rotto niente",
  dove_siamo="""
<p>Il controllore di <code>prof</code> decide tutto da solo: <code>B_d</code> è fisso (<code>B_d = self.B_nom</code>) e nessuno può
aggiungere una forza all'ammettenza. Il tessuto ha una sola rigidezza per tutto il busto.</p>
<p>Prima di scrivere una riga del SAC servono due cose, tutte e due <b>nel simulatore</b>:</p>
<ol>
<li><b>due manopole</b> in <code>AdmittanceSim</code>, che l'ambiente potrà girare ogni 10 ms (passi 2.1–2.4);</li>
<li><b>pazienti con una mappa di rigidezza</b> in <code>tissue.py</code>, fatta solo di valori misurati (passi 2.5–2.9).</li>
</ol>
<p>Sono modifiche piccole a file che conosci: 12 righe nel controllore (8 sono commenti), 46 nel tessuto (circa metà sono fonti, commenti e docstring). La regola d'oro del livello: con le manopole
a riposo (1.0 e 0.0) e senza mappa, la simulazione deve restare <b>identica al bit</b> a quella di <code>prof</code>.</p>""",
  teoria="""
<h4>Le manopole: due attributi</h4>
<p>Il modo più semplice per far regolare il controllore da fuori è dare ad <code>AdmittanceSim</code> due attributi,
<code>self.b_factor</code> e <code>self.F_add</code>. <code>step()</code> li legge a ogni millisecondo; l'ambiente del SAC li
riscriverà ogni 10 ms. Chi usa il simulatore senza SAC (<code>run_admittance.py</code>) non li tocca mai, e trova i valori neutri.</p>
<p><b>Perché moltiplicare <code>B_nom</code> e non sostituirlo.</b> Il tuo ±20 % è definito attorno alla stima nominale: il fattore 1.0
vuol dire «nessuna correzione», e il SAC non può portare B fuori da 9.80–14.70 Ns/m.</p>
<p><b>Perché sommare <code>F_add</code> proprio dentro <code>adm.step</code>.</b> Entra nell'ammettenza <b>prima</b> del clamp di
velocità, quindi passa per la stessa dinamica (M_d, B_d) e il tetto <code>V_CONTACT</code> verso la pelle resta in vigore anche per
lei. Il SAC non può far andare la sonda più veloce di quanto il controllore permetta: è una scelta di sicurezza.</p>
<div class="box"><b>Attenzione alla F_add costante.</b> A regime l'integratore si ferma quando <code>e_F + F_add = 0</code>, cioè
<code>F_meas = F_des + F_add</code>. Una F_add costante di +0.5 N porta la forza a 5.5 N. È un canale di <b>anticipo</b>, non di
offset: deve avere media nulla. La reward sull'errore di forza (livello 6) lo punisce da sola.</div>
<p><b>Il test di regressione.</b> Moltiplicare per 1.0 e sommare 0.0 sono operazioni esatte in virgola mobile: con le manopole a
riposo ogni numero della simulazione deve essere identico a prima, fino all'ultimo bit. Se non lo è, hai cambiato qualcos'altro.
La verifica 2 lo controlla su 6 s di simulazione.</p>

<h4>I pazienti: una mappa di rigidezza</h4>
<p>La tua idea: il controllore usa sempre <code>K_HAT = 750 N/m</code>, ma sotto passano pazienti diversi, con una rigidezza che
cambia da punto a punto. La rigidezza vera serve al modello di contatto per calcolare la forza del tessuto (sul robot vero questo
modello non c'è: c'è il paziente). Il SAC non la vede.</p>
<p>Le mappe sono fatte <b>solo di valori misurati in vivo</b>: Tran et al. 2016 (sonda ecografica usata come indentatore) e
Frontiers Bioeng 2024 (macro-indentatore). Anteriore 410–560 N/m vicino alla linea mediana, laterale 620–1000 N/m sui fianchi,
raccordo liscio in mezzo. Niente categorie per peso: la letteratura non dà rigidezze per categoria.</p>
<p>Il lavoro in <code>tissue.py</code> segue lo stile delle funzioni di <code>prof</code> che già ci sono
(<code>randomize_stiffness</code>, <code>randomize_gaussian_events</code>): costanti con le fonti, una classe piccola per la mappa,
una funzione <code>randomize_patient(tissue, rng)</code> che estrae, scrive nel tessuto e restituisce un dizionario. Poi due righe
nella classe <code>Tissue</code> per usare la mappa.</p>

<div class="box"><b>E V_CONTACT?</b> Qui non si tocca. Resta <code>V_CONTACT: float = 0.02</code> in <code>AdmittanceParams</code>
(riga 123 di <code>admittance_control.py</code>): è il default di <code>prof</code>, e lo usa anche <code>run_admittance.py</code>.
La V_CONTACT dei tuoi due training la sceglierai in <code>sac_env.py</code> (livello 3), che la scrive nei parametri all'inizio di
ogni episodio. Il controllore la legge già a ogni millisecondo dentro <code>v_in_max</code> (riga 240): non serve nessuna funzione
nuova.</div>
""",
  verifica="""<p>La verifica 2 fa girare 6 s con le manopole a riposo e confronta forza misurata, forza vera, v_in e B_d con
<code>main</code>, <b>al bit</b>. Poi 4 s con <code>b_factor = 1.2</code> e <code>F_add = 0.3 N</code> e controlla B_d e v_in.
Poi la mappa (valori a varie distanze dalla linea mediana), <code>randomize_patient</code> con un generatore noto, e che il contatto
usi la mappa. Controlla anche che il default <code>AdmittanceParams().V_CONTACT</code> sia rimasto 0.02.</p>""",
  alla_fine="""
<ul>
<li><code>AdmittanceSim</code> ha due manopole: <code>sim.b_factor</code> moltiplica lo smorzamento, <code>sim.F_add</code> entra
nell'ammettenza prima del clamp. A riposo non cambiano niente, al bit.</li>
<li><code>tissue.py</code> sa fare pazienti: <code>randomize_patient(sim.tissue, rng)</code> mette nel tessuto una mappa di rigidezza
con valori misurati, e <code>Tissue.contact</code> la usa.</li>
</ul>
<p>Hai finito con i file di <code>prof</code>. Da qui in poi scrivi solo file nuovi. Il prossimo è l'ambiente: il posto dove le
manopole e i pazienti diventano un «gioco» per l'agente.</p>
<p class="cmd">git add -A && git commit -m "Livello 2: manopole del SAC e mappe dei pazienti"</p>""",
  domande=[
      ("Perché la verifica chiede l'uguaglianza al bit e non «abbastanza vicino»?",
       "Perché moltiplicare per 1.0 e sommare 0.0 sono operazioni esatte in virgola mobile. Se qualcosa cambia anche all'ultimo bit, hai cambiato qualcos'altro (un ordine di operazioni, un parametro)."),
      ("Se la F_add entrasse dopo il clamp, cosa cambierebbe?",
       "Il SAC potrebbe superare V_CONTACT verso la pelle: il limite di sicurezza non varrebbe più per la sua parte di comando."),
      ("Con F_add = +0.5 N costante, a che forza si ferma la sonda?",
       "A 5.5 N: l'integratore si ferma quando e_F + F_add = 0, cioè F_meas = F_des + F_add."),
      ("Perché randomize_patient chiama rng.uniform() anche quando P_CONTRACTED vale 0?",
       "Per consumare sempre gli stessi numeri del generatore: se un giorno cambi P_CONTRACTED, gli episodi con lo stesso seme restano confrontabili."),
      ("Perché V_CONTACT non si cambia in AdmittanceParams?",
       "Perché è il default di prof, usato anche da run_admittance.py. La V_CONTACT di un training è una scelta dell'esperimento: sta in sac_env.py, che la scrive nei parametri dell'episodio."),
      ("(secca) Quanto vale B_d con b_factor = 0.8?",
       "12.247 × 0.8 = 9.80 Ns/m."),
      ("(flusso) In che punto di step() entra la F_add, e cosa le succede dopo?",
       "BLOCCO 3: nella somma F_virt + e_F + F_add passata ad adm.step, che integra un millisecondo. Subito dopo v_in_max dà il limite e il clamp taglia la velocità fra −V_RETRACT e il limite."),
      ("(e se cambio) E se Y_ANT e Y_LAT fossero uguali, per esempio 0.10?",
       "In StiffnessMap si dividerebbe per y_lat − y_ant = 0: ZeroDivisionError. Con valori diversi ma vicini, un raccordo quasi a gradino: salti di forza quando la sonda attraversa il confine."),
      ("(e se cambio) E se P_CONTRACTED fosse 0.2?",
       "Un episodio su cinque, in media, avrebbe l'addome contratto (1.6–2.2 N/mm). Con i ritardi lunghi nessun B entro ±20 % lo regge (livello 7): il SAC vedrebbe episodi in cui l'anello oscilla qualunque cosa faccia."),
  ])

# =====================================================================================================================
L(n=3, titolo="Costanti e spazi", file="sac_env.py", sotto="i numeri del problema, la V_CONTACT del training, la forma di osservazione e azione",
  dove_siamo="""
<p>Il simulatore adesso si fa regolare da fuori. Ma un agente di reinforcement learning non sa niente di MuJoCo, di ammettenza o di
tessuti: sa solo dare un'azione e ricevere numeri. Serve un <b>adattatore</b> fra i due mondi: l'ambiente Gymnasium,
<code>sac_env.py</code>. Lo scrivi in quattro livelli (3–6) e lo collaudi al 7.</p>
<p>In questo livello la parte più semplice: le costanti (tutte le scelte del problema, in un posto) e il costruttore, che dice
<b>che forma</b> hanno azione e osservazione.</p>""",
  teoria="""
<p>Un ambiente Gymnasium è una classe con due spazi e due metodi. Gli <b>spazi</b> dicono la forma dei dati:
<code>action_space</code> cosa accetta <code>step()</code>, <code>observation_space</code> cosa restituiscono <code>reset()</code> e
<code>step()</code>. I <b>metodi</b> sono <code>reset()</code> (inizia un episodio, livello 4) e <code>step(azione)</code> (un passo,
livello 5). L'agente vede solo array di numeri.</p>
<p>Le costanti stanno in cima al file, in quattro gruppi: il problema, l'azione, le scale dell'osservazione, la reward. Ognuna è una
scelta del progetto; nei passi c'è il perché di ognuna e da dove viene.</p>
<div class="box"><b>V_CONTACT: la riga che cambierai fra i due training.</b> La prima costante è <code>V_CONTACT = 0.02</code>. È il
<b>valore di default</b> del costruttore dell'ambiente (<code>def __init__(self, v_contact=V_CONTACT, ...)</code>): ogni episodio la
usa. Per il secondo training cambi solo questa riga in <code>0.05</code> e rilanci. <code>train_sac.py</code> mette la velocità nel
nome dei file (<code>sac_ammettenza_v2.pt</code>, <code>sac_ammettenza_v5.pt</code>), così il secondo training non cancella il
primo. Per una prova veloce a un'altra velocità, senza toccare il file, basta <code>AdmittanceEnv(v_contact=0.05)</code>.</div>
<p><b>Perché l'osservazione ha 54 numeri e non 55.</b> In un training V_CONTACT è sempre la stessa: se la mettessimo
nell'osservazione sarebbe un ingresso costante, che alla rete non dice niente (per lei è come un bias in più). Ogni training impara
il suo actor, per la sua V_CONTACT. 54 = 50 errori di forza + dF/dt + v_in + le due azioni del passo prima.</p>
""",
  verifica="<p>La verifica 3 controlla il valore di ogni costante (V_CONTACT può essere 0.02 o 0.05), che non ci siano più <code>RAND_V_CONTACT</code> e <code>V_CONTACT_RANGE</code>, che il costruttore salvi <code>v_contact</code> ed <code>episode_s</code>, e la forma e il tipo dei due spazi.</p>",
  alla_fine="""
<p>L'ambiente esiste e dichiara cosa accetta (2 numeri fra −1 e 1) e cosa restituirà (54 numeri). Tutte le scelte del problema sono
in cima al file, e la V_CONTACT del training è una riga sola. Ma l'ambiente non sa ancora fare niente: manca <code>reset</code>, il
pezzo che crea il paziente e porta la sonda sulla pelle.</p>
<p class="cmd">git add -A && git commit -m "Livello 3: costanti e spazi dell'ambiente"</p>""",
  domande=[
      ("Quanti numeri vede l'actor, e quali?",
       "54: le ultime 50 medie dell'errore di forza misurato (mezzo secondo), la derivata della forza misurata, la velocità dell'ammettenza v_in, e le due azioni del passo precedente."),
      ("Come fai il secondo training a 5 cm/s?",
       "Cambi V_CONTACT = 0.02 in V_CONTACT = 0.05 in sac_env.py e rilanci train_sac.py: i file escono con il nome ammettenza_v5 e non sovrascrivono quelli a 2 cm/s."),
      ("Perché l'azione va da −1 a 1 e non direttamente in Ns/m e newton?",
       "Perché è quello che esce dalla tanh dell'actor. La conversione in grandezze fisiche la fa l'ambiente, con B_RANGE e F_ADD_MAX. Così l'agente è lo stesso per qualunque problema."),
      ("Cosa vuol dire 100 Hz per il SAC, mentre il controllore va a 1 kHz?",
       "L'actor decide ogni 10 ms; nei 10 millisecondi in mezzo l'ammettenza gira 10 volte con le stesse manopole."),
      ("(secca) Quanti passi di policy dura un episodio?",
       "2700: 27 s diviso 10 ms."),
      ("(e se cambio) E se N_SIM fosse 5?",
       "Il SAC deciderebbe a 200 Hz: il doppio delle decisioni e degli aggiornamenti per secondo simulato, training più lento; e con N_WIN = 50 la finestra coprirebbe solo 0.25 s."),
      ("(e se cambio) E se dimenticassi V_CONTACT nel nome dei file del training?",
       "Il secondo training sovrascriverebbe i pesi e il registro del primo: è per questo che train_sac.py prende il nome dall'ambiente."),
  ])

# =====================================================================================================================
L(n=4, titolo="L'inizio di un episodio", file="sac_env.py", sotto="reset: un paziente nuovo, la discesa, la prima osservazione",
  dove_siamo="""
<p>L'ambiente ha le sue costanti e i suoi spazi. Adesso il primo dei due metodi: <code>reset()</code>, che prepara un episodio e
restituisce la prima osservazione. E il metodo che costruisce l'osservazione, <code>_obs()</code>, perché <code>reset</code> ne ha
bisogno alla fine.</p>""",
  teoria="""
<p><code>reset()</code> fa quattro cose, in quest'ordine:</p>
<ol>
<li><b>i parametri</b> del controllore: quelli di <code>prof</code>, con il percorso diagonale e la V_CONTACT del training;</li>
<li><b>una simulazione nuova</b> e <b>un paziente nuovo</b>: mappa di rigidezza, ritardo, sussulti, con le funzioni
<code>randomize_*</code> (le tue del livello 2 e quelle di <code>prof</code>);</li>
<li><b>la discesa</b> con il controllore normale, finché non parte la scansione: solo da lì in poi agisce il SAC;</li>
<li><b>la memoria fra un passo e l'altro</b> (la finestra dell'errore, l'azione precedente, ...) e la prima osservazione.</li>
</ol>
<p><b>Il generatore casuale.</b> Gymnasium dà a ogni ambiente un generatore, <code>self.np_random</code>, che nasce da
<code>super().reset(seed=...)</code>. Con lo stesso seme le estrazioni sono le stesse, nello stesso ordine: l'episodio è riproducibile.
Per questo <b>l'ordine delle estrazioni conta</b>: prima il seme del rumore del sensore, poi il paziente, poi il ritardo, poi i
sussulti. Se lo cambi, lo stesso seme dà un altro paziente (e la verifica 4 se ne accorge).</p>
<p><b>Le opzioni.</b> Per valutare serve anche il contrario: fissare a mano il paziente, per confrontare politiche diverse sullo
stesso episodio (livello 17). <code>options</code> può fissare il paziente (<code>k_ant</code> e <code>k_lat</code>),
<code>delay_steps</code> ed <code>events_seed</code>. Le opzioni si applicano <b>dopo</b> le estrazioni: il generatore consuma
sempre gli stessi numeri, con o senza opzioni.</p>
<p><b>Perché una simulazione nuova a ogni episodio.</b> È il modo più sicuro di ripartire puliti: robot nella posa iniziale,
ammettenza a velocità zero, traiettoria all'inizio, registro vuoto, sensore tarato. Costa poco: il costruttore impiega circa 0.12 s;
la discesa (circa 5.7 s simulati) circa 1.3 s reali.</p>
""",
  verifica="""<p>La verifica 4 chiama <code>reset(seed=5)</code> e controlla i valori estratti (k anteriore 487.30 e laterale 728.60
N/m, ritardo 9 passi, 7 sussulti, ...), l'istante di partenza (5.678 s) e la prima osservazione. Poi chiama <code>reset</code> con
le opzioni e controlla che paziente e ritardo arrivino davvero nel simulatore, e che con <code>AdmittanceEnv(v_contact=0.05)</code>
il simulatore usi 5 cm/s.</p>""",
  alla_fine="""
<p><code>reset()</code> funziona: ogni episodio ha un paziente nuovo, la sonda è già sulla pelle e la scansione è appena partita.
L'actor riceve la sua prima osservazione di 54 numeri. Manca il passo: dare un'azione e far avanzare il mondo.</p>
<p class="cmd">git add -A && git commit -m "Livello 4: reset e osservazione"</p>""",
  domande=[
      ("Perché le opzioni a mano vengono dopo le estrazioni e non al posto loro?",
       "Per non cambiare la sequenza dei numeri casuali: con o senza opzioni il generatore consuma gli stessi numeri, e il resto dell'episodio resta uguale."),
      ("Durante la discesa il SAC agisce?",
       "No. Le manopole sono neutre (b_factor 1, F_add 0) fino a quando parte la scansione, circa 5.7 s dopo l'inizio."),
      ("Perché la forza nell'osservazione è quella misurata e non quella vera?",
       "Perché sul robot vero l'actor avrà solo quella. Se imparasse sulla forza vera, sul robot vedrebbe un segnale diverso (ritardato e rumoroso) da quello su cui ha imparato."),
      ("Dove entra la V_CONTACT del training?",
       "In reset, prima di costruire la simulazione: p.V_CONTACT = self.v_contact. Il controllore la legge poi a ogni millisecondo dentro v_in_max."),
      ("(secca) In che ordine si estraggono i numeri casuali in reset?",
       "Il seme del rumore del sensore, il paziente, il ritardo, i sussulti."),
      ("(flusso) Cosa succede fra la riga 72 (la simulazione nasce) e la riga 98 (il return)?",
       "Si estraggono paziente, ritardo e sussulti; si applicano le opzioni; la sonda scende con il controllore normale finché il clock della scansione parte (circa 5.7 s simulati); si inizializzano finestra, azione precedente e ultima forza; si costruisce la prima osservazione."),
      ("(e se cambio) E se la finestra nascesse piena di zeri invece che dell'errore attuale?",
       "L'actor vedrebbe per mezzo secondo una storia finta (errore zero) che non corrisponde alla forza vera: le prime 50 osservazioni sarebbero sbagliate."),
  ])

# =====================================================================================================================
L(n=5, titolo="Un passo di policy", file="sac_env.py", sotto="step: l'azione, 10 millisecondi, la nuova osservazione",
  dove_siamo="""
<p><code>reset</code> mette la sonda sulla pelle e dà la prima osservazione. Adesso il cuore dell'ambiente: <code>step(azione)</code>.
È qui che i due numeri dell'actor diventano le manopole del livello 2. La reward la scrivi al livello 6: per ora la verifica la
sostituisce con una finta, così controlli la dinamica da sola.</p>""",
  teoria="""
<p><code>step(azione)</code> riceve i due numeri dell'actor, li trasforma in manopole, fa girare 10 millisecondi di simulazione e
restituisce cinque cose: la nuova osservazione, la reward, <code>terminated</code>, <code>truncated</code> e un dizionario
<code>info</code>.</p>
<p><b>Due forze, due scopi.</b> L'osservazione usa la forza <b>misurata</b> (quella del robot vero: ritardata e rumorosa). La reward
usa la forza <b>vera</b> (quella che sente il paziente: in simulazione la conosciamo).</p>
<p><b>Terminated e truncated non sono la stessa cosa.</b> <code>terminated</code> vuol dire che l'episodio è finito per un motivo del
problema (per esempio un fallimento): da lì non c'è futuro. <code>truncated</code> vuol dire che è finito il tempo: il futuro c'era,
abbiamo solo smesso di guardare. Nel nostro ambiente <code>terminated</code> è sempre <code>False</code>: anche se si perde il
contatto l'episodio continua, con una penalità, come succederebbe sul robot. Se la perdita di contatto chiudesse l'episodio,
l'agente potrebbe imparare a staccarsi apposta per smettere di pagare (piano, §7).</p>
""",
  verifica="""<p>La verifica 5 fa 300 passi con azioni note (seni e coseni) e confronta tutte le osservazioni con quelle attese. Poi
controlla che la F_add salga a rampa (0.1, 0.2, ..., 1.0 N nei 10 ms) e gioca un episodio intero, che deve durare esattamente 2700 passi.</p>""",
  alla_fine="""
<p>L'ambiente gira: azione dentro, 10 ms di simulazione, osservazione fuori, fine per tempo dopo 2700 passi. Manca il voto: oggi la
reward non c'è ancora (<code>_reward</code> è un TODO).</p>
<p class="cmd">git add -A && git commit -m "Livello 5: step"</p>""",
  domande=[
      ("Perché la reward usa la forza vera e l'osservazione quella misurata?",
       "L'osservazione deve essere quella del robot vero, quindi misurata. La reward è un voto dato in simulazione, e può usare la verità: conta la forza che sente il paziente."),
      ("Perché terminated è sempre False?",
       "Nel nostro problema non c'è un fallimento che chiuda l'episodio: anche perdendo il contatto si continua, con una penalità. Chiudere l'episodio darebbe all'agente un modo per smettere di pagare costi."),
      ("Quanto rumore resta nella media su 10 ms?",
       "Circa 6.25 / √10 ≈ 2 mN. Nella derivata (differenza di due medie diviso 0.01 s) diventa circa 0.28 N/s."),
      ("(secca) Quanto vale sim.F_add dopo il quinto millisecondo di un passo che va da 0 a 1 N?",
       "0.5 N: la rampa fa un decimo della strada per millisecondo."),
      ("(flusso) Cosa restituisce step, in che ordine?",
       "Osservazione, reward, terminated, truncated, info."),
      ("(e se cambio) E se truncated fosse vero quando la forza vera scende sotto 1 N?",
       "Sarebbe un fallimento che chiude l'episodio: andrebbe in terminated, non in truncated. E l'agente potrebbe imparare a staccarsi apposta per smettere di pagare."),
  ])

# =====================================================================================================================
L(n=6, titolo="La reward", file="sac_env.py", sotto="il voto di ogni passo: cinque costi, scalati e pesati",
  dove_siamo="""
<p>L'ambiente gira, ma non dà ancora un voto. Senza voto l'agente non ha niente da migliorare. In questo livello scrivi
<code>_reward</code>, l'ultimo metodo dell'ambiente.</p>""",
  teoria=f"""
<p>La reward è il voto che l'ambiente dà a ogni passo. Il SAC cerca di rendere grande la <b>somma scontata</b> dei voti futuri (più
l'entropia). La nostra reward è sempre ≤ 0: è meno un costo. Il voto migliore possibile è zero, e non succederà mai.</p>
<div class="box"><b>Reward e loss non sono la stessa cosa</b> (piano, §7). La reward non si «porta a zero» come una loss: il SAC
massimizza il ritorno. Le loss sono altre tre (critic, actor, α) e le scriverai ai livelli 12 e 13.</div>
<p>I cinque costi, decisi nel piano del 26/11:</p>
<ul>
<li><b>Errore</b> (e_F/0.1 N)²: il termine principale.</li>
<li><b>Sovrappressione</b> (max(0, F − F_des)/0.1 N)²: premere troppo è peggio che premere poco, per la sicurezza del paziente. Con
peso 1 si somma all'errore: sopra F_des l'errore conta doppio.</li>
<li><b>Oscillazione</b> ((dF/dt)/5 N/s)²: è il modo in cui sbaglia un B troppo basso. Peso 0.1.</li>
<li><b>Scatti delle azioni</b> Δa_B² + Δa_F²: il SAC è stocastico e senza questo termine fa saltare le manopole a ogni passo. Sulle
azioni normalizzate, non su Ns/m e newton. Peso 0.1.</li>
<li><b>Perdita di contatto</b>: la frazione dei 10 ms con forza vera sotto 1 N. Peso 10.</li>
</ul>
<p><b>Come ho scelto i pesi: misurando.</b> Il piano diceva: stampare i termini con politiche costanti e casuali, poi scegliere. Ecco
le medie per passo misurate oggi sul design attuale (27 s sulla diagonale, sussulti con seme 0, V_CONTACT 2 cm/s):</p>
{tabella_costi()}
<p>(Le righe costanti sono con F_add zero; quella casuale con F_add fino a ±1 N.) Leggiamola insieme, con i pesi davanti:</p>
<ul>
<li>Quando tutto va bene (prime due righe) contano solo errore e sovrappressione, e B ×0.8 costa meno di B ×1: è l'inseguimento.</li>
<li>Quando l'anello oscilla (terza riga) il costo sale soprattutto per l'<b>errore</b> (0.75 contro 0.07): l'oscillazione, con peso 0.1,
aggiunge circa 0.06. Il termine serve a distinguere, a parità di errore, la politica che fa vibrare la forza.</li>
<li>Gli scatti delle azioni casuali costano 1.34 × 0.1 ≈ 0.13 per passo: quasi il doppio di tutto il costo di B ×0.8. Abbastanza da
spingere verso azioni lisce quando l'errore è piccolo, senza contare niente quando è grande.</li>
<li>La perdita di contatto, se succede, costa 10 per passo, più di tutto il resto insieme. Nelle prove non è mai successa: il termine
c'è per il caso che non hai ancora visto.</li>
</ul>
<p>Sono pesi ragionevoli, non ottimi: per questo nella tabella delle linee guida sono «da confermare».</p>
""",
  verifica="<p>La verifica 6 rifà i 300 passi della 5 e confronta ogni reward e ogni termine.</p>",
  alla_fine="""
<p>L'ambiente è completo: <code>reset</code>, <code>step</code>, osservazione, reward. Prima di metterci sopra un agente lo
collaudiamo da solo, con azioni fisse: è il livello 7, e non si scrive codice nuovo.</p>
<p class="cmd">git add -A && git commit -m "Livello 6: reward"</p>""",
  domande=[
      ("Perché la sovrappressione ha un termine suo, se l'errore la conta già?",
       "Perché premere troppo è peggio che premere poco, per il paziente. Con il termine in più, sopra F_des l'errore pesa il doppio."),
      ("Cosa succederebbe con W_OSC = 1 invece di 0.1?",
       "Il SAC sarebbe più spinto verso smorzamenti alti anche quando non serve, perché ogni piccola oscillazione costerebbe di più. Probabilmente perderebbe parte del guadagno sull'inseguimento."),
      ("Perché il costo degli scatti è sulle azioni normalizzate e non su B_d e F_add?",
       "Perché a ∈ [−1, 1] è già senza unità e le due azioni pesano uguale. B_d in Ns/m e F_add in newton avrebbero scale diverse."),
      ("La reward migliore possibile quanto vale?",
       "Zero: forza esattamente a 5 N, nessuna oscillazione, azioni ferme, sempre in contatto. Non succederà mai: il SAC cerca solo la meno negativa."),
      ("(secca) Quanto costa un passo con errore costante di 0.1 N sotto F_des, senza altro?",
       "1: (0.1 / 0.1)² = 1, con peso 1. La sovrappressione è zero perché si è sotto."),
      ("(e se cambio) E se l'errore costante fosse 0.1 N sopra F_des?",
       "2: 1 per l'errore e 1 per la sovrappressione. Premere troppo costa il doppio."),
      ("(e se cambio) E se W_DA fosse 0?",
       "Il SAC, che pesca a caso, farebbe saltare le manopole a ogni passo: nessuno lo punirebbe."),
  ])

# =====================================================================================================================
L(n=7, titolo="Collaudo dell'ambiente", file="nessun file nuovo", sotto="check_env e il muro misurato con azioni costanti",
  dove_siamo="""
<p>L'ambiente è scritto. Prima di affidarlo a un agente lo collaudi da solo, come si collauda un banco prova prima di misurarci
sopra. Non scrivi codice nel progetto: lanci due prove e guardi se i risultati hanno senso fisico.</p>""",
  teoria=f"""
<p><b>1. <code>check_env</code></b> di Gymnasium controlla che spazi, tipi, <code>reset</code> e <code>step</code> rispettino le regole.
Stampa due avvisi sui limiti infiniti dell'osservazione: sono attesi.</p>
<p><b>2. Azioni costanti.</b> Con un'azione fissa l'ambiente diventa il controllore di <code>prof</code> con un B diverso: i risultati
devono avere senso fisico. Questa è la griglia misurata sulla diagonale (27 s, V_CONTACT 2 cm/s, sussulti con seme 0, rigidezza
uniforme per vedere il muro da solo; errore RMS della forza vera, «oscilla» quando la somma dei costi di oscillazione supera 100):</p>
{tabella_muro()}
<p>Cosa dice. Per un addome a riposo il muro non c'è: meno smorzamento vuol dire meno errore (l'inseguimento), e B ×0.8 è il
migliore. Per un addome contratto il muro c'è e si sposta con la rigidezza e con il ritardo. È il compromesso del tuo piano,
misurato. Per questo i pazienti contratti sono fuori dal training (<code>P_CONTRACTED = 0</code>) finché non decidi come trattarli:
allargare il campo di B, misurare il ritardo vero, o accettare episodi impossibili.</p>
<p><b>Le baseline.</b> Da qui escono i due avversari del SAC: la politica <b>nominale</b> (azione zero: il controllore senza SAC) e
il <b>miglior B costante</b> (azione (−1, 0): B ×0.8). Il SAC vale qualcosa solo se batte il secondo.</p>
""",
  verifica="""<p>La verifica 7 lancia <code>check_env</code>, poi controlla due fatti fisici: con il paziente medio a riposo e 1 ms,
B ×0.8 ha un ritorno migliore di B ×1; con l'addome contratto (1.9 N/mm) e 11 ms, B ×0.8 oscilla molto più di B ×1.</p>""",
  alla_fine="""
<p>Hai un ambiente collaudato e due baseline con i loro numeri. Fine della tappa B. Adesso la tappa C: l'agente, in
<code>sac.py</code>, un pezzo per livello. Ogni pezzo si controlla da solo, senza l'ambiente.</p>
<p class="cmd">git add -A && git commit -m "Livello 7: ambiente collaudato"</p>""",
  domande=[
      ("Qual è la baseline da battere, e perché non basta battere quella nominale?",
       "Il miglior B costante, ×0.8. Battere la nominale (×1) è facile: basta scegliere sempre ×0.8, e per farlo non serve una rete."),
      ("Perché con l'addome contratto e 11 ms il B più basso è peggiore?",
       "Il ritardo sposta il muro di stabilità a destra, e un tessuto più rigido lo sposta ancora di più: con 1.9 N/mm ×0.8 è sotto il B minimo stabile e l'anello oscilla."),
      ("Perché per un addome a riposo B ×0.8 vince sempre?",
       "Perché a riposo il tessuto è morbido (410–1000 N/m): il B minimo stabile resta sotto ×0.8 anche con 21 ms di ritardo, e sotto il muro conta solo l'inseguimento, che migliora abbassando B."),
      ("(secca) Con l'addome contratto a 1.9 N/mm e 11 ms, che B costante sceglieresti?",
       "×1: ×0.8 oscilla, ×1.2 regge ma insegue peggio."),
      ("(e se cambio) E se il ritardo vero del robot fosse 5 ms?",
       "Il muro si sposterebbe a sinistra: B ×0.8 reggerebbe anche tessuti più rigidi, e i pazienti contratti potrebbero rientrare nel training."),
  ])

# =====================================================================================================================
L(n=8, titolo="La memoria", file="sac.py", sotto="il replay buffer: tutto quello che il SAC ha visto",
  dove_siamo="""
<p>Comincia la tappa C, l'agente. Si parte dal pezzo più semplice e più indipendente: la memoria. Non sa niente di reti né di
ambienti: è una tabella di numeri dove il ciclo di training scrive ogni passo, e da cui l'aggiornamento pesca a caso.</p>""",
  teoria="""
<p>Il SAC è <b>off-policy</b>: impara da transizioni giocate anche da versioni vecchie di sé stesso. Ogni passo di gioco lascia una
riga nella memoria: <code>(o, a, r, o2, d)</code>, cioè osservazione, azione, reward, osservazione dopo e «fine vera». A ogni
aggiornamento si pescano a caso 256 righe.</p>
<p><b>Perché pescare a caso.</b> Due passi consecutivi sono quasi uguali (10 ms di differenza). Imparare in ordine vorrebbe dire
imparare 256 volte la stessa situazione: i gradienti sarebbero correlati e la rete dimenticherebbe il resto. Pescando dalla memoria
intera, un mucchio contiene pazienti, ritardi e fasi del respiro diversi.</p>
<p><b>Memoria circolare.</b> Quando è piena si ricomincia a scrivere dalla riga 0, sopra le transizioni più vecchie. Servono tre
numeri: la grandezza (<code>size</code>), dove scrivere la prossima (<code>ptr</code>) e se ha già fatto un giro (<code>full</code>).</p>
<p><b>Con o senza ripetizione.</b> Per pescare si usa <code>np.random.randint</code> (con ripetizione). Scegliere senza ripetizione
costringe numpy a mescolare tutti gli indici: su un milione di righe sono millisecondi a ogni aggiornamento. Con 256 righe su
centinaia di migliaia, le ripetizioni sono rarissime.</p>
""",
  verifica="<p>La verifica 8 controlla forme e tipi, il giro della memoria circolare, che si peschi solo fra le righe scritte e che pescare da una memoria piena da un milione di righe costi meno di 5 ms.</p>",
  alla_fine="""<p>La memoria funziona: scrive, gira, pesca. È il primo pezzo dell'agente. Il prossimo è il critic, la prima rete.</p>
<p class="cmd">git add -A && git commit -m "Livello 8: replay buffer"</p>""",
  domande=[
      ("Perché il SAC può imparare da transizioni giocate da una policy vecchia?",
       "Perché il voto giusto dei critic usa un'azione a2 pescata adesso dall'actor attuale, non quella che era stata giocata: la Q che impara è quella della policy attuale."),
      ("Che forma deve avere la reward nel mucchio, e perché?",
       "(256, 1), come l'uscita dei critic. Con (256,) la somma con un (256, 1) diventerebbe una matrice 256 × 256."),
      ("(secca) In una memoria da 5 righe, dove scrive il settimo add?",
       "Nella riga 1: ptr va 0, 1, 2, 3, 4, poi torna a 0 (sesto add) e 1 (settimo)."),
      ("(e se cambio) E se la memoria fosse da 10 000 righe con 300 000 passi?",
       "Terrebbe solo gli ultimi 10 000 passi, meno di 4 episodi: il SAC imparerebbe solo dai pazienti recenti e dimenticherebbe gli altri."),
  ])

# =====================================================================================================================
L(n=9, titolo="Il critic", file="sac.py", sotto="una rete che dà un voto a una coppia (stato, azione)",
  dove_siamo="""<p>La memoria c'è. Adesso la prima rete: il critic, il giudice. È anche la più semplice: un percettrone a tre strati
che riceve stato e azione e restituisce un numero.</p>""",
  teoria="""
<p>Un critic stima la <b>Q soft</b> della policy attuale:</p>
<p class="eq">Q(s, a) = r + γ·E[ Q(s', a') − α·log π(a'|s') ]        con a' pescata dall'actor in s'</p>
<p>A parole: quanto vale fare <i>a</i> in <i>s</i>, e poi continuare con l'actor, contando le reward future scontate di γ a ogni
passo e un premio α·entropia per ogni passo in cui l'actor resta incerto. È una funzione di 56 numeri (54 di stato, 2 di azione) che
dà un numero solo.</p>
<p><b>Quanto lontano guarda.</b> Con γ = 0.99 e un passo ogni 10 ms, il peso di una reward fra n passi è 0.99ⁿ: dopo 100 passi
(1 s) vale 0.37. Il critic guarda circa un secondo avanti; un respiro dura circa 4 s. Il piano propone di provare anche γ = 0.995
(circa 2 s): è un'opzione di <code>train_sac.py</code>.</p>
""",
  verifica="<p>La verifica 9 controlla gli strati, le due ReLU, la forma dell'uscita e l'ordine dell'ingresso (prima o, poi a).</p>",
  alla_fine="""<p>Il giudice c'è. Ora il giocatore: l'actor, la rete più delicata del SAC.</p>
<p class="cmd">git add -A && git commit -m "Livello 9: critic"</p>""",
  domande=[
      ("Perché l'ultimo strato del critic non ha la ReLU?",
       "Perché la Q può essere negativa (nel nostro problema lo è sempre). Una ReLU la bloccherebbe a zero."),
      ("Con γ = 0.99 a 100 Hz, quanto guarda avanti il critic?",
       "Circa 100 passi, cioè un secondo: il peso di una reward fra 100 passi è 0.99^100 ≈ 0.37."),
      ("(secca) Quanti numeri entrano nel critic, e quanti escono?",
       "Entrano 56 (54 di osservazione e 2 di azione), esce 1."),
      ("(e se cambio) E se attaccassi prima a e poi o?",
       "La rete funzionerebbe lo stesso (impara qualunque ordine), ma i pesi salvati non sarebbero compatibili con quelli della soluzione e la verifica 9 fallirebbe: l'ordine è una convenzione da tenere uguale ovunque."),
  ])

# =====================================================================================================================
L(n=10, titolo="L'actor", file="sac.py", sotto="una nuvola gaussiana, una pescata con il gradiente, la tanh e la sua correzione",
  dove_siamo="""<p>Memoria e giudice ci sono. Adesso il giocatore, l'actor. È la rete con più matematica dentro: in questo livello
ci prendiamo il tempo che serve, un'idea alla volta.</p>""",
  teoria="""
<p>L'actor non dà un'azione: dà una <b>distribuzione</b>. Per ogni dimensione dell'azione una gaussiana con media μ e deviazione σ,
tutte e due calcolate dalla rete in funzione dello stato. In training si pesca, in uso si prende μ.</p>
<p><b>La pescata con il gradiente (rsample).</b> L'actor impara cambiando μ e σ in modo che le azioni pescate abbiano Q alta. Per far
arrivare il gradiente della Q fino a μ e σ, la pescata si scrive come <code>u = μ + σ·ε</code>, con ε pescato da una gaussiana
standard che non dipende da niente: è il <i>reparameterization trick</i>. <code>Normal.rsample()</code> fa esattamente questo.
<code>sample()</code> invece stacca il gradiente.</p>
<p><b>La tanh.</b> u può essere qualunque numero; l'azione deve stare in [−1, 1]. Si schiaccia: <code>a = tanh(u)·scale + bias</code>
(per noi scale 1, bias 0). Ma schiacciare cambia la densità: dove la tanh comprime, la probabilità si accumula. La formula del cambio
di variabile dice di quanto:</p>
<p class="eq">log π(a) = log N(u; μ, σ) − Σ log( scale · (1 − tanh²(u)) )</p>
<p>perché da/du = scale·(1 − tanh²(u)). Il <code>+ 1e-6</code> evita il logaritmo di zero quando la tanh satura. Senza questa
correzione l'entropia sarebbe sbagliata proprio vicino ai bordi, dove l'actor spinge di più.</p>
<p><b>log σ limitato.</b> La rete dà log σ, non σ: così σ = e^(log σ) è sempre positivo. Lo si limita fra −5 e 2 (σ fra 0.007 e
7.4): sotto, la log-probabilità esplode; sopra, l'azione è solo rumore.</p>
""",
  verifica="<p>La verifica 10 controlla scale e bias (anche con un range asimmetrico), le forme, che l'azione stia nel range e abbia il gradiente, che a_det sia tanh(μ) nel range, che la log-probabilità contenga la correzione della tanh e che log σ sia limitato.</p>",
  alla_fine="""<p>Hai le tre reti di base: memoria, critic, actor. Il prossimo livello le mette insieme in una classe sola, l'agente,
e gli insegna a giocare.</p>
<p class="cmd">git add -A && git commit -m "Livello 10: actor"</p>""",
  domande=[
      ("Cosa cambia fra rsample e sample?",
       "rsample scrive la pescata come μ + σ·ε, così il gradiente passa a μ e σ. sample stacca il gradiente: l'actor non potrebbe imparare dalla Q."),
      ("Perché serve la correzione della tanh nella log-probabilità?",
       "Perché la tanh comprime u verso i bordi e cambia la densità. Senza correzione la log-probabilità (e quindi l'entropia) sarebbe sbagliata, soprattutto vicino a ±1."),
      ("In uso sul robot, quale azione si dà?",
       "a_det = tanh(μ)·scale + bias: il centro della nuvola, senza pescare."),
      ("(secca) Che forma ha logp per un mucchio di 256?",
       "(256, 1): una log-probabilità per azione, sommata sulle due dimensioni."),
      ("(e se cambio) E se log σ non fosse limitato?",
       "Potrebbe scendere moltissimo (σ quasi zero, log-probabilità enormi che fanno esplodere le loss) o salire (azioni che sono solo rumore)."),
  ])

# =====================================================================================================================
L(n=11, titolo="L'agente", file="sac.py", sotto="cinque reti, tre ottimizzatori, il termostato, e la funzione che gioca",
  dove_siamo="""<p>I mattoni ci sono. Adesso la classe <code>SAC</code>, che li tiene insieme: crea le cinque reti e i tre
ottimizzatori, e sa giocare un'azione. Le tre loss (cioè come impara) arrivano nei livelli 12–14.</p>""",
  teoria="""
<p><b>I numeri</b> (quelli di CleanRL e della Scuola): learning rate 1·10⁻³ per i critic e per α, 3·10⁻⁴ per l'actor; γ = 0.99;
ρ = 0.005 per i target. Con un aggiornamento per passo, ρ = 0.005 vuol dire che i target seguono i critic con una costante di
tempo di circa 1/ρ = 200 aggiornamenti, cioè 2 s di gioco.</p>
<p><b>α si impara come log α.</b> α deve essere positivo: imparando log α (che può essere qualunque numero) e usando α = e^(log α),
la positività è garantita. Parte da log α = 0, cioè α = 1.</p>
<p><b>L'entropia bersaglio</b> è −(dimensione dell'azione) = −2, la scelta standard del paper con α automatico. Il termostato alza α
se l'actor diventa più sicuro di così, e lo abbassa se è più incerto.</p>
<div class="box"><b>Attenzione al nome ρ.</b> Nei paper il coefficiente del soft update si chiama τ. Qui τ è già il ritardo: per
questo il piano lo chiama ρ.</div>
""",
  verifica="<p>La verifica 11 controlla che i target siano copie vere senza gradiente, che i critic siano due reti diverse, che gli ottimizzatori abbiano i parametri giusti, i valori iniziali di α, dell'entropia bersaglio, di γ e ρ, e che <code>act</code> deterministico dia sempre la stessa azione.</p>",
  alla_fine="""<p>L'agente esiste e sa giocare (a caso, perché non ha ancora imparato niente). Adesso gli insegni a imparare: prima
i critic, poi actor e α, poi i target.</p>
<p class="cmd">git add -A && git commit -m "Livello 11: agente"</p>""",
  domande=[
      ("Perché si impara log α e non α?",
       "Perché α deve restare positivo: log α può essere qualunque numero, e α = e^(log α) è sempre positivo."),
      ("Cosa vuol dire ρ = 0.005 in tempo di gioco?",
       "I target seguono i critic con una costante di tempo di circa 200 aggiornamenti: con un aggiornamento per passo da 10 ms, circa 2 s."),
      ("Perché deepcopy e non target = q1?",
       "Con l'assegnazione sarebbero la stessa rete: allenando q1 si muoverebbe anche il target, e i target non servirebbero a niente."),
      ("(secca) Quante reti ha l'agente, e quante ne usa il robot?",
       "Cinque (actor, q1, q2, q1_t, q2_t); il robot usa solo l'actor."),
      ("(e se cambio) E se q1 e q2 avessero lo stesso ottimizzatore ma partissero dagli stessi pesi?",
       "Vedendo gli stessi mucchi resterebbero identiche: il minimo di due giudici uguali non frena nessuna sovrastima."),
  ])

# =====================================================================================================================
L(n=12, titolo="La loss dei critic", file="sac.py", sotto="il voto giusto e l'errore quadratico",
  dove_siamo="""<p>L'agente ha tutte le sue reti. Adesso la prima delle tre loss: come imparano i critic. È la base di tutto:
l'actor imparerà da loro, quindi devono imparare bene.</p>""",
  teoria="""
<p>I critic imparano con l'equazione di Bellman soft: il voto di (s, a) deve essere uguale a quello che si ottiene facendo un passo e
poi fidandosi della stima del passo dopo.</p>
<p class="eq">y = r + γ·(1 − d)·( min(Q1_t(s', a'), Q2_t(s', a')) − α·log π(a'|s') )      a' ~ π(·|s') pescata adesso</p>
<p class="eq">loss = MSE(Q1(s, a), y) + MSE(Q2(s, a), y)</p>
<p>Quattro dettagli, e ognuno ha un perché.</p>
<ul>
<li><b>a' è pescata adesso</b> dall'actor attuale, non presa dalla memoria: così la Q impara il valore della policy di oggi, anche da
transizioni giocate da quella di ieri (è questo che rende il SAC off-policy).</li>
<li><b>Il minimo dei due target</b> (clipped double Q, da TD3): pessimismo contro la sovrastima.</li>
<li><b>− α·log π</b>: il premio per l'entropia del passo dopo. log π è negativo quando l'actor è incerto, quindi −α·log π è un premio
positivo.</li>
<li><b>(1 − d)</b>: se il passo è una fine vera, il futuro non esiste e si tiene solo r. Nel nostro ambiente d è sempre 0, perché
salviamo solo <code>terminated</code> (sempre falso) e mai <code>truncated</code>.</li>
</ul>
""",
  verifica="<p>La verifica 12 ricalcola la loss con le formule, con lo stesso seme, e controlla che dopo il passo Q1 e Q2 siano cambiati e che target e actor non siano cambiati.</p>",
  alla_fine="""<p>I critic sanno imparare. Il prossimo livello insegna all'actor a usarli, e al termostato a regolarsi.</p>
<p class="cmd">git add -A && git commit -m "Livello 12: loss dei critic"</p>""",
  domande=[
      ("Perché a' si pesca adesso e non si prende dalla memoria?",
       "Perché la Q deve essere quella della policy attuale. L'azione salvata nella memoria era della policy di quando è stata giocata."),
      ("Cosa succederebbe salvando d = truncated nella memoria?",
       "Alla fine di ogni episodio il critic crederebbe che lo stato non abbia futuro: imparerebbe valori sbagliati per gli ultimi passi, solo perché è scaduto il tempo."),
      ("Perché il voto giusto si calcola senza gradiente?",
       "È un bersaglio: se il gradiente passasse, l'ottimizzatore sposterebbe anche il bersaglio, e l'apprendimento diventerebbe instabile."),
      ("(secca) Con r = −1, γ = 0.99, d = 0 e il valore futuro −50, quanto vale y?",
       "−1 + 0.99 × (−50) = −50.5."),
      ("(e se cambio) E se d = 1?",
       "y = r = −1: il futuro non conta."),
      ("(flusso) Cosa succede in aggiorna_critic, in ordine?",
       "Senza gradiente: a2 e log π dall'actor, minimo dei target, y. Poi la loss delle due MSE, zero_grad, backward, step di q_opt."),
  ])

# =====================================================================================================================
L(n=13, titolo="La loss dell'actor e di α", file="sac.py", sotto="cercare azioni con Q alta, restando curiosi",
  dove_siamo="""<p>I critic imparano. Adesso l'actor impara <b>dai</b> critic: chiede loro da che parte spostare l'azione perché il
voto salga. E α si regola per tenere l'actor curioso al punto giusto.</p>""",
  teoria="""
<p><b>L'actor</b> minimizza</p>
<p class="eq">loss_π = media( α·log π(a|s) − min(Q1(s, a), Q2(s, a)) )      a ~ π(·|s) pescata con rsample</p>
<p>Minimizzare −Q vuol dire cercare azioni con Q alta; minimizzare α·log π vuol dire tenere alta l'entropia. Il gradiente passa
attraverso a (grazie a rsample) dentro i critic e torna a μ e σ.</p>
<p>Qui si usano i critic <b>attuali</b>, non i target: sono i più aggiornati. Il minimo dei due è di nuovo pessimismo. I gradienti
finiscono anche sui parametri dei critic, ma non fanno danni: l'ottimizzatore dell'actor tocca solo l'actor, e la loss dei critic,
al passo dopo, comincia con <code>zero_grad</code>.</p>
<p><b>α</b> minimizza</p>
<p class="eq">loss_α = − media( log α · (log π(a|s) + H_target) )      H_target = −2</p>
<p>Se l'entropia dell'actor (−log π) è sotto il bersaglio, <code>log π + H_target</code> è positivo, il gradiente rispetto a log α è
negativo, e Adam fa salire log α: più peso all'entropia, l'actor torna più curioso. Se l'entropia è sopra il bersaglio succede il
contrario. È un termostato.</p>
""",
  verifica="<p>La verifica 13 ricalcola la loss dell'actor con lo stesso seme, controlla che cambi l'actor e non i critic, e che log α si muova nella direzione giusta.</p>",
  alla_fine="""<p>Due loss su tre. Manca l'ultimo ingranaggio: i target che seguono piano i critic, e la funzione che fa un
aggiornamento completo nell'ordine giusto.</p>
<p class="cmd">git add -A && git commit -m "Livello 13: loss dell'actor e di alpha"</p>""",
  domande=[
      ("Nella loss dell'actor si usano i critic o i target?",
       "I critic attuali Q1 e Q2, con il loro minimo. I target servono solo al voto giusto dei critic."),
      ("Se l'actor diventa troppo sicuro, cosa fa α?",
       "Sale: log π + H_target diventa positivo, la loss di α spinge log α verso l'alto, e l'entropia pesa di più nella loss dell'actor."),
      ("Perché logp.detach() nella loss di α?",
       "Perché quella loss deve cambiare solo log α. Senza detach, il gradiente arriverebbe anche all'actor."),
      ("(secca) Se log π + H_bersaglio è positivo in media, log α sale o scende?",
       "Sale: l'actor è più sicuro del bersaglio, quindi l'entropia deve pesare di più."),
      ("(e se cambio) E se α restasse fisso a 1?",
       "L'entropia peserebbe sempre uguale: all'inizio forse giusto, ma alla fine l'actor resterebbe più casuale del necessario, e sulla F_add il rumore costa."),
  ])

# =====================================================================================================================
L(n=14, titolo="Target, update, salvataggio", file="sac.py", sotto="i gemelli lenti, l'ordine di un aggiornamento, i pesi su disco",
  dove_siamo="""<p>Ultimo livello di <code>sac.py</code>. Dopo questo l'agente è completo e la tappa C è finita.</p>""",
  teoria="""
<p><b>Soft update (Polyak).</b> Dopo ogni aggiornamento ogni parametro dei target fa un piccolo passo verso il corrispondente parametro
del critic:</p>
<p class="eq">θ_t ← (1 − ρ)·θ_t + ρ·θ        ρ = 0.005</p>
<p>Senza target, il voto giusto si sposterebbe a ogni passo insieme ai critic che lo inseguono (il «bersaglio mobile» del piano).
Con i target si sposta piano, e i critic hanno qualcosa di stabile da inseguire.</p>
<p><b>Un aggiornamento</b> fa sempre la stessa sequenza: pesca un mucchio, aggiorna i critic, aggiorna actor e α, sposta i target. Un
aggiornamento per passo di gioco (dopo i primi 10 000 passi casuali).</p>
""",
  verifica="<p>La verifica 14 controlla la formula del soft update, che <code>update</code> restituisca tre numeri, e che dopo save e load l'agente dia le stesse azioni, lo stesso α e gli stessi target.</p>",
  alla_fine="""<p><code>sac.py</code> è completo: un SAC con twin Q, target lenti e α automatico. Tappa C finita. Adesso la tappa D:
il ciclo che fa giocare e imparare l'agente, prima su un problema noto (Pendulum) e poi sul tuo.</p>
<p>Adesso è il momento giusto per leggere <b>R1 · Scheda del SAC</b>: tutti i pezzi che hai scritto, in una pagina.</p>
<p class="cmd">git add -A && git commit -m "Livello 14: SAC completo"</p>""",
  domande=[
      ("Perché i target si aggiornano sul posto con mul_ e add_?",
       "Perché devono restare lo stesso oggetto: creare un tensore nuovo staccherebbe il target dalla rete che lo contiene."),
      ("Cosa serve salvare per mettere il SAC sul robot?",
       "Solo l'actor. Critic, target e α servono a continuare il training."),
      ("(secca) Dopo 200 soft update con il critic fermo, quanta strada ha fatto il target?",
       "1 − 0.995^200 ≈ 63 %: è la costante di tempo 1/ρ."),
      ("(flusso) Cosa fa update, in ordine?",
       "Pesca un mucchio, aggiorna i critic, aggiorna actor e α, sposta i target."),
  ])

# =====================================================================================================================
L(n=15, titolo="Il ciclo di training", file="train_sac.py", sotto="giocare, ricordare, imparare; e il collaudo su Pendulum",
  dove_siamo="""<p>Ambiente collaudato, agente completo. Manca il ciclo che li fa lavorare insieme: l'agente gioca, la memoria
ricorda, l'agente impara. Prima di usarlo sul tuo problema lo collaudi su <code>Pendulum-v1</code>, un ambiente noto.</p>""",
  teoria="""
<p>Il ciclo di training alterna giocare e imparare: a ogni passo l'agente gioca un'azione, la transizione finisce nella memoria e,
dopo una fase iniziale, si fa un aggiornamento.</p>
<p><b>I primi passi sono casuali</b> (<code>learning_starts</code>): 5 000 su Pendulum, 10 000 sul nostro ambiente, cioè circa 4
episodi. Servono a riempire la memoria di esperienze varie prima di cominciare a imparare.</p>
<p><b>I nomi dei file.</b> <code>make_env</code> restituisce l'ambiente e il nome da dare ai file: <code>pendulum</code>, oppure
<code>ammettenza_v2</code> / <code>ammettenza_v5</code> secondo la V_CONTACT di <code>sac_env.py</code>. Così il training a 5 cm/s
scrive <code>sac_ammettenza_v5.pt</code> e non tocca <code>sac_ammettenza_v2.pt</code>.</p>
<p><b>Il collaudo dell'agente (Pendulum).</b> Pendulum non è un obiettivo del progetto: è uno strumento, 90 secondi. Il tuo piano
(§8, passo 4) dice di provare il SAC su un problema noto prima del tuo: se lì impara, <code>sac.py</code> è giusto, e qualunque
problema dopo sta nell'ambiente o nel design. Su ogni progetto futuro farai lo stesso (R2, passo 8). Pendulum ha 3 numeri di
osservazione, un'azione fra −2 e 2, partite da 200 passi, ritorni da circa −1500 (a caso) a circa −150 (bravo).</p>
""",
  verifica="""<p>La verifica 15 lancia <code>train_sac.py --env pendulum --steps 15000</code> (circa un minuto e mezzo) e controlla
che la media delle ultime 5 partite sia sopra −500.</p>""",
  alla_fine="""<p>Il SAC impara davvero: su Pendulum passa da −1500 a qualche centinaio in 15 000 passi. L'algoritmo è collaudato.
Adesso lo metti sul tuo problema, due volte.</p>
<p class="cmd">git add -A && git commit -m "Livello 15: ciclo di training, collaudato su Pendulum"</p>""",
  domande=[
      ("Perché i primi 10 000 passi sono casuali?",
       "Per riempire la memoria di esperienze varie prima di imparare. Con poche transizioni le reti imparerebbero a memoria quelle."),
      ("Cosa si mette nella memoria come d?",
       "Solo terminated. La fine per tempo (truncated) non è una fine vera e non deve azzerare il futuro."),
      ("Se il SAC non impara su Pendulum, dove cerchi l'errore?",
       "Nell'agente (sac.py): Pendulum è un ambiente noto che funziona. Solo quando Pendulum impara ha senso guardare il nostro ambiente."),
      ("(secca) Quanti aggiornamenti fa un training da 300 000 passi?",
       "290 000: uno per passo, dopo i primi 10 000 casuali."),
      ("(e se cambio) E se salvassi d = truncated?",
       "Alla fine di ogni episodio il critic penserebbe che il futuro sia nullo: valori sbagliati sugli ultimi passi, per un motivo che non esiste sul robot."),
  ])

# =====================================================================================================================
L(n=16, titolo="I due training", file="nessun file nuovo", sotto="2 cm/s, poi 5 cm/s: il comando, il tempo, cosa guardare nel registro",
  dove_siamo="""<p>Hai tutto. Adesso i due training della tua scelta: uno con V_CONTACT 2 cm/s (il valore di <code>prof</code>), uno
con 5 cm/s. Non scrivi codice: cambi una riga fra i due e guardi il registro.</p>""",
  teoria="""
<h4>Primo training: 2 cm/s</h4>
<p>Controlla che in <code>sac_env.py</code>, riga 25, ci sia <code>V_CONTACT = 0.02</code>. Poi:</p>
<p class="cmd">cd ~/Scrivania/Robotics/project_1.1
nohup $PY train_sac.py --env ammettenza --steps 300000 --seed 0 > train_v2.txt 2>&1 &
tail -f train_v2.txt</p>
<p>La prima riga dice <code>training ammettenza_v2: pesi in out_sac/sac_ammettenza_v2.pt ...</code>: è la conferma che sta usando
2 cm/s.</p>
<h4>Secondo training: 5 cm/s</h4>
<p>Cambia la riga 25 di <code>sac_env.py</code> in <code>V_CONTACT = 0.05</code> e lancia lo stesso comando con un altro file di
uscita:</p>
<p class="cmd">nohup $PY train_sac.py --env ammettenza --steps 300000 --seed 0 > train_v5.txt 2>&1 &</p>
<p>Questa volta la prima riga dice <code>training ammettenza_v5</code>. Puoi lanciarlo anche mentre il primo gira: Python legge
<code>sac_env.py</code> all'avvio, quindi il primo training, già partito, resta a 2 cm/s. Ogni training usa un core. Quando hai finito
rimetti <code>0.02</code>, il default di <code>prof</code>.</p>
<p>Stesso seme per tutti e due: i pazienti degli episodi sono gli stessi, nello stesso ordine. L'unica differenza fra i due training
è V_CONTACT.</p>
<p><b>Quanto dura.</b> Circa 10 ms per passo (2 ms di simulazione, il resto è l'aggiornamento delle reti), più 1.5 s di reset ogni
2700 passi: i due training di riferimento, lanciati insieme, hanno impiegato 53 minuti ciascuno per 300 000 passi (111 episodi). Con
<code>nohup ... &amp;</code> gira anche se chiudi il terminale.</p>
<p><b>Cosa guardare.</b> Ogni riga è un episodio: ritorno, errore RMS, α, e il paziente (rigidezza anteriore/laterale, ritardo). Il
ritorno del registro è quello della policy <b>stocastica</b>, che pesca: sarà sempre peggio della stessa policy usata al centro,
perché la nuvola aggiunge rumore sulla F_add ogni 10 ms. Il confronto vero è il livello 17.</p>
<p>Il ritorno cambia molto da un episodio all'altro anche a parità di policy: un paziente con sussulti grandi costa decine di volte
più di uno tranquillo, soprattutto a 2 cm/s. Per capire se il SAC migliora guarda la <b>mediana</b> di molti episodi, non il singolo.</p>
""",
  verifica="""<p>La verifica 16 lancia 3000 passi (2500 casuali e 500 di apprendimento, circa 20 s) e controlla che il registro e i
pesi vengano scritti con il nome giusto per la V_CONTACT di <code>sac_env.py</code>, con le colonne del paziente. I training veri li
lanci tu, con i comandi qui sopra.</p>""",
  alla_fine="""<p>Se il ritorno non migliora, o qualcosa ti sembra strano nel registro, apri <b>R3 · Quando non impara</b>.</p>
<p>Hai due actor allenati: <code>out_sac/sac_ammettenza_v2.pt</code> e <code>out_sac/sac_ammettenza_v5.pt</code>.
Ultimo passo: metterli alla prova sugli stessi episodi, contro le baseline, e vedere quale V_CONTACT conviene.</p>""",
  domande=[
      ("Perché il ritorno del registro è peggiore di quello della valutazione?",
       "Perché in training l'actor pesca dalla nuvola: la variabilità della pescata, soprattutto sulla F_add, è rumore che costa. In valutazione si usa il centro."),
      ("Perché tutti e due i training con lo stesso seme?",
       "Perché così vedono gli stessi pazienti nello stesso ordine: l'unica differenza è V_CONTACT, e il confronto è pulito."),
      ("Cosa fa α durante il training?",
       "Parte da 1, scende rapidamente quando l'actor comincia a imparare, poi si assesta dove l'entropia dell'actor è vicina al bersaglio −2."),
      ("(secca) Cosa cambi fra il primo e il secondo training?",
       "Solo la riga 25 di sac_env.py: V_CONTACT = 0.02 diventa 0.05."),
      ("(e se cambio) E se usassi semi diversi per i due training?",
       "I pazienti sarebbero diversi e nello stesso ordine no: una parte della differenza verrebbe dai pazienti, non da V_CONTACT. Per un confronto più solido si fanno più semi per velocità."),
  ])

# =====================================================================================================================
L(n=17, titolo="La valutazione", file="eval_sac.py", sotto="i due SAC contro le baseline, sugli stessi episodi, e quale V_CONTACT conviene",
  dove_siamo="""<p>Hai due actor allenati. Adesso l'ultimo file: <code>eval_sac.py</code>, che li mette alla prova in modo onesto e
risponde alla tua domanda: <b>meglio 2 o 5 cm/s?</b></p>""",
  teoria=f"""
<p>Un confronto onesto mette tutte le politiche sugli <b>stessi</b> episodi: stesso paziente, stesso ritardo, stessi sussulti. Le
opzioni di <code>reset</code> servono a questo. L'insieme di prova: 3 pazienti a riposo (rigidezze anteriore e laterale minime, medie
e massime) × 3 ritardi (1, 11, 21 ms) × 4 semi di sussulti (0: nessun sussulto nei 27 s; 1, 7, 9: sussulti fra 12 e 25 s) = 36
episodi, <b>per ognuna delle due V_CONTACT</b>.</p>
<p>Per ogni V_CONTACT giocano quattro politiche: <b>nominale</b> (azione zero, il controllore senza SAC), <b>B ×0.8</b> (il miglior B
costante del livello 7), l'<b>oracolo</b> (B ×0.8 più la forza aggiunta che segue la pelle senza ritardo: il riferimento ideale
del piano, §5) e il <b>SAC allenato con quella V_CONTACT</b>, con l'azione al centro. Le metriche sono sulla forza vera:
ritorno, errore RMS, quanto si va sopra e sotto F_des.</p>
<p><b>Come leggere il risultato.</b> Due domande, in quest'ordine:</p>
<ol>
<li><b>Il SAC serve?</b> Per ogni V_CONTACT, il SAC vale qualcosa se batte B ×0.8. Più è vicino all'oracolo, più ha imparato ad
anticipare la pelle con la sola forza misurata. Su un episodio senza sussulti (paziente medio, 11 ms, 2 cm/s) la nominale fa
{_n(ORC_NOM)} N, B ×0.8 {_n(ORC_B08)} N, l'oracolo {_n(ORC_ORC)} N: è lo spazio di miglioramento.</li>
<li><b>Quale V_CONTACT?</b> Si confrontano gli errori assoluti dei due SAC, e quanto ognuno migliora rispetto a B ×0.8 con la sua
V_CONTACT. A 5 cm/s i sussulti costano molto meno anche senza SAC (livello 0): la domanda è se il SAC aggiunge ancora qualcosa
sopra a quel guadagno, o se il guadagno vero lo dà la velocità.</li>
</ol>
<p><code>eval_sac.py</code> valuta solo i modelli di cui trova i pesi: dopo il primo training puoi già lanciarlo, e vedrai solo 2 cm/s.</p>

<h3>Cosa dicono i training di riferimento</h3>
<p>Ho fatto girare i due training con lo stesso codice della soluzione (seme 0, 300 000 passi) e poi <code>eval_sac.py</code>. Le
medie su tutti i 36 episodi (l'uscita del passo 17.9) dicono che il SAC perde contro B ×0.8 a tutte e due le velocità. Ma le medie
nascondono la cosa più importante. Ecco l'errore RMS medio diviso per ritardo (12 episodi per riga):</p>
{tabella_eval_per_ritardo()}
<p>Leggiamola insieme.</p>
<ol>
<li><b>La velocità conta più del SAC.</b> A 2 cm/s tutte le politiche, oracolo compreso, stanno intorno a 0.15–0.17 N: il sussulto
rapido del seme 7 fa crollare la forza e nessuno può farci niente. A 5 cm/s B ×0.8 scende a 0.047 N. Sulla tua domanda, la risposta
dei training di riferimento è netta: <b>5 cm/s</b>, se il prof la accetta come limite di sicurezza.</li>
<li><b>A 5 cm/s, fino a 11 ms, il SAC funziona.</b> Batte B ×0.8 in tutti i 24 episodi, e a 1 ms arriva quasi all'oracolo (nei due episodi più facili lo supera di poco:
regola anche B, e l'oracolo è solo una formula). Il
guadagno viene dalla forza aggiunta: su un episodio (paziente medio, 11 ms, senza sussulti) il SAC intero fa 0.0143 N, lo stesso SAC
con la F_add azzerata 0.0336 N.</li>
<li><b>A 21 ms il SAC fa oscillare l'anello.</b> Perde in tutti gli episodi. Anche qui l'ho verificato: sullo stesso episodio con
21 ms, il SAC intero fa 0.0948 N, con la F_add azzerata 0.0338 N. La sua F_add reagisce a una forza vista 21 ms prima, e arriva in
ritardo: è lo stesso «muro» del livello 7, questa volta per la forza aggiunta invece che per lo smorzamento.</li>
</ol>
<div class="box"><b>Cosa farei adesso, da mentore.</b> Prima di cambiare il SAC, misurerei il ritardo vero del vostro robot:
l'intervallo 1.3–21 ms di <code>randomize_delay</code> è un'ipotesi. Se il ritardo vero sta sotto i 15 ms, il SAC a 5 cm/s è già un
risultato da portare al prof. Se arriva a 20 ms, le strade sono decisioni tue, da discutere: allenare solo sui ritardi misurati,
limitare la F_add quando l'anello oscilla, o dare al SAC più passi di training (300 000 sono 111 episodi).</div>
""",
  verifica="<p>La verifica 17 controlla <code>MODELLI</code>, <code>PAZIENTI_TEST</code> e <code>POLITICHE</code>, e gioca tre episodi di prova (nominale: paziente medio, 11 ms, sussulti 1, 2 cm/s; B ×0.8: paziente rigido, 21 ms, 5 cm/s; oracolo: paziente medio, 11 ms, senza sussulti) confrontando ritorno, errore RMS, sopra e sotto con quelli attesi.</p>",
  alla_fine="""<p>Hai costruito tutto il sistema che avevamo deciso: le manopole nel controllore, i pazienti dai dati, l'ambiente,
il SAC completo, il training e la valutazione. E hai la risposta su V_CONTACT, misurata sugli stessi episodi.</p>
<p>Le decisioni ancora aperte sono nella tabella delle linee guida (livello 0): i pesi della reward, i pazienti con l'addome
contratto, e se 5 cm/s è accettabile come limite di sicurezza. Ora puoi discuterle con il prof avendo i numeri in mano.</p>
<p>Per portare quello che hai imparato su un altro progetto: <b>R2 · Il metodo</b> mette in fila, come regola generale, i passi che
qui hai fatto sul tuo problema.</p>
<p class="cmd">git add -A && git commit -m "Livello 17: valutazione dei due training"</p>""",
  domande=[
      ("Perché valutare tutte le politiche sugli stessi episodi?",
       "Perché le differenze fra pazienti (rigidezza, ritardo, sussulti) sono molto più grandi delle differenze fra politiche. Su episodi diversi non si capirebbe cosa viene dalla politica e cosa dal paziente."),
      ("Perché il SAC a 2 cm/s si confronta con B ×0.8 a 2 cm/s, e non con quello a 5?",
       "Per separare i due effetti: quanto vale il SAC (a parità di V_CONTACT) e quanto vale la velocità (a parità di politica). Il confronto finale fra i due SAC li mette insieme."),
      ("Cosa ti dice a_B medio del SAC?",
       "Dove ha imparato a mettere lo smorzamento: vicino a −1 vuol dire «B basso», che a riposo è la scelta migliore quasi ovunque."),
      ("(secca) Quanti episodi gioca eval_sac.py con tutti e due i modelli?",
       "288: 2 velocità × 36 casi × 4 politiche."),
      ("(e se cambio) E se il ritardo vero del robot fosse 21 ms?",
       "Con il SAC di riferimento, la F_add farebbe oscillare l'anello: meglio B ×0.8 da solo, finché non si allena il SAC su quel ritardo o si limita la F_add."),
  ])


# =====================================================================================================================
# Le tre pagine di riferimento (dopo il livello 17): riferimenti_pagine.py
import riferimenti_pagine as _rp
for _pag, _et in zip(_rp.PAGINE, ("R1", "R2", "R3")):
    LIVELLI.append(dict(_pag, etichetta=_et))
