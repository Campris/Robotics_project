# Parte B (l'agente, sac.py) della guida «Costruiamo il SAC».
from dsl import K, SR, cap, html, leggi, parte, prova, scrivi, t, verifica

Q = "sac.py"

parte("parte-B", "L'agente", "<code>sac.py</code>: memoria, critic, actor e le tre loss. Prima la mappa dalle equazioni al codice, "
      "poi un pezzo per capitolo. Ogni pezzo si prova da solo, con numeri finti: l'ambiente qui non serve.")

# =====================================================================================================================
cap("sac-mappa", "", "Il SAC sul tuo codice: dalle equazioni allo scheletro", "cosa chiede il ciclo all'agente, le idee del SAC una "
    "alla volta, ogni equazione nel suo metodo", corto="Il SAC")
t("""
<h3>Cosa deve saper fare l'agente</h3>
<p>Torna alla figura del giro, nel <a href="#quadro">quadro</a>. Il ciclo di training chiede all'agente solo due cose:
<code>act(o)</code>, cioè «dammi un'azione per questa osservazione», e <code>update(buf)</code>, cioè «impara un po' da quello che
hai visto». Più <code>save</code> e <code>load</code> per i pesi. Tutto il resto di <code>sac.py</code> esiste per far funzionare
quei due metodi.</p>
<h3>Le idee del SAC, una alla volta</h3>
<ol>
<li><b>L'actor è una distribuzione, non una funzione.</b> Per ogni osservazione dà una nuvola gaussiana di azioni possibili. In
training si pesca dalla nuvola (così si esplora); in uso si prende il centro.</li>
<li><b>Il critic dà un voto a una coppia (osservazione, azione).</b> Q(s, a) stima quanto vale fare <i>a</i> adesso e poi continuare
con l'actor: la somma delle reward future, scontate di γ a ogni passo. È il critic che dice all'actor da che parte spostarsi.</li>
<li><b>«Soft»: anche la curiosità ha un valore.</b> Il SAC massimizza le reward <b>più</b> α volte l'entropia della nuvola. Una nuvola
larga (incerta) è premiata: l'actor non si chiude troppo presto su un'azione sola. α, la temperatura, dice quanto vale la curiosità
rispetto alle reward; il SAC la impara da solo, per tenere l'entropia vicina a un obiettivo.</li>
<li><b>Off-policy: si impara dalla memoria.</b> Ogni passo giocato finisce in una memoria, e ogni aggiornamento pesca a caso da lì,
anche passi giocati da versioni vecchie dell'actor.</li>
<li><b>Due critic, e si prende il minimo.</b> Un critic solo tende a sovrastimare: l'actor cerca proprio le azioni dove il critic si
sbaglia per eccesso. Il minimo di due stime indipendenti è più prudente.</li>
<li><b>Critic «target», lenti.</b> Il voto giusto che il critic insegue si calcola con copie lente dei critic. Se lo calcolassi con la
rete che stai allenando, il bersaglio si sposterebbe a ogni passo insieme a lei.</li>
</ol>
<h3>Le equazioni, costruite una alla volta</h3>
<p>Le idee sopra diventano cinque equazioni. Qui le costruiamo in ordine, ognuna dalla precedente: prima che cosa vuole il SAC, poi
come si misura il valore, poi le tre loss che lo inseguono.</p>
<p><b>Notazione.</b> s è l'osservazione (nel codice <code>o</code>), a l'azione, r la reward, s' l'osservazione dopo
(<code>o2</code>), d = 1 se l'episodio è <i>terminato</i> (non troncato). π(a|s) è la nuvola dell'actor in s. Q1 e Q2 sono i due
critic, Q1_t e Q2_t le loro copie lente (i target). Quando scrivo «media» senza dire altro è la media su un mucchio di 256 righe pescate
dalla memoria.</p>

<h3>Passo 1. Che cosa vuole il SAC</h3>
<p>Un algoritmo di RL normale vuole la somma delle reward future, scontate di γ a ogni passo. Il SAC aggiunge a ogni passo un premio
per la curiosità: α volte l'entropia della nuvola in cui si trova l'actor.</p>
<div class="eq">obiettivo = media [ r_0 + α·H(s_0)  +  γ·( r_1 + α·H(s_1) )  +  γ²·( r_2 + α·H(s_2) )  + … ]</div>
<p><b>γ = 0.99</b> dice quanto lontano guarda l'agente: un premio fra k passi vale γ^k. Lo sconto pesa davvero dopo circa
1/(1 − γ) = 100 passi, e un passo è di 10 ms: il critic guarda avanti più o meno un secondo.</p>
<p><b>L'entropia</b> misura quanto è larga la nuvola:</p>
<div class="eq">H(s) = − media sulle a pescate da π(·|s) di [ log π(a|s) ]</div>
<p>Leggila così. log π(a|s) dice quanto era probabile l'azione pescata; −log π(a|s) è la <i>sorpresa</i>: grande per un'azione rara,
piccola per un'azione scontata. L'entropia è la sorpresa media. Se la nuvola è larga, ogni pescata è un po' rara e l'entropia è
alta; se è stretta, l'actor pesca sempre la stessa cosa e l'entropia è bassa. <b>Il meno è nella definizione</b>: è lui che fa
premiare le nuvole larghe.</p>
<div class="box"><b>Densità, non probabilità.</b> Con azioni continue π(a|s) è una densità, e una densità può superare 1. Allora
log π può essere positivo, la sorpresa negativa, e anche l'entropia può scendere sotto zero. Esempio con una gaussiana, guardando il
centro della nuvola:
<div class="tabw"><table class="tab">
<tr><th>larghezza σ</th><th>π al centro</th><th>log π</th><th>sorpresa −log π</th><th>entropia ½·ln(2πe·σ²)</th></tr>
<tr><td class="num">1 (larga)</td><td class="num">0.40</td><td class="num">−0.92</td><td class="num">+0.92</td><td class="num">+1.42</td></tr>
<tr><td class="num">0.1 (stretta)</td><td class="num">3.99</td><td class="num">+1.38</td><td class="num">−1.38</td><td class="num">−0.88</td></tr>
</table></div>
Per questo l'obiettivo di entropia del passo 7, H̄ = −2, è negativo, e ha senso. (La tanh cambia un po' la densità: la correzione è al
livello 10.)</div>

<h3>Passo 2. Due misure di valore: Q e V</h3>
<p>Per scegliere bene serve sapere quanto vale ciò che si fa. Il SAC usa due misure, tutte e due nel senso del passo 1 (reward più
premi di entropia futuri):</p>
<ul>
<li><b>Q(s, a)</b>: quanto vale fare <i>proprio a</i> in s, e da lì in poi seguire l'actor. È il voto di una coppia, ed è quello che
impara il critic.</li>
<li><b>V(s)</b>: quanto vale trovarsi in s e seguire l'actor da subito, anche per la prima azione.</li>
</ul>
<p>Il legame fra le due: se la prima azione la pesca l'actor, V è la media di Q su quella pescata, più il premio di entropia di
quella prima scelta.</p>
<div class="eq">V(s) = media sulle a pescate da π(·|s) di [ Q(s, a) − α·log π(a|s) ]</div>
<p>Perché il termine −α·log π sta in V e non in Q? In Q(s, a) la prima azione la decidi tu: non è stata pescata, non c'è sorpresa da
premiare. In V la prima azione esce dalla nuvola, e la sua sorpresa conta. I premi di entropia dei passi <i>dopo</i> invece stanno
in tutte e due.</p>
<p><b>Dalla definizione al codice: una pescata sola.</b> La formula di V è una <i>definizione</i>: la media su tutte le azioni della
nuvola, pesata da quanto ognuna è probabile. Con azioni finite sarebbe una somma, Σ_a π(a|s)·[ Q(s, a) − α·log π(a|s) ], perché le
probabilità sommano a 1, e si potrebbe fare esatta. Con azioni continue π(a|s) è una densità (l'area sotto la curva fa 1) e la media
diventa un integrale, ∫ π(a|s)·[ Q(s, a) − α·log π(a|s) ] da. Quell'integrale non si può calcolare: le azioni sono infinite, e Q è
una rete, non una formula. Nel codice si fa così:</p>
<ol>
<li>l'actor dà la nuvola in s: il centro e la larghezza della gaussiana (poi c'è la tanh, al livello 10);</li>
<li>si pesca <b>una</b> azione ã da quella nuvola;</li>
<li>si calcola Q(s, ã) − α·log π(ã|s).</li>
</ol>
<div class="eq">definizione:  V(s) = media su tutte le a della nuvola di [ Q(s, a) − α·log π(a|s) ]
nel codice:   V(s) ≈ Q(s, ã) − α·log π(ã|s)        una sola ã pescata dalla nuvola</div>
<p>Quel numero <b>non è</b> V(s): è una <b>stima</b> di V(s). È rumorosa, a volte sopra e a volte sotto, ma giusta in media: se la
ripetessi tante volte, la media delle stime sarebbe proprio l'integrale. Non serve moltiplicare per π(ã|s): le azioni probabili
escono più spesso da sole, il peso è già dentro la pescata.</p>
<div class="box att"><b>ã non si gioca.</b> Questa azione non va nell'ambiente: serve solo per fare una domanda al critic, «quanto
varrebbe fare ã in s?». L'azione giocata davvero è un'altra pescata, quella di <code>act</code> nel ciclo di training, che finisce
in memoria con la sua r e il suo s'.</div>
<p><b>E la media, chi la fa?</b> Nessuno la scrive, e nessuno salva le stime per mediarle alla fine. La fa l'addestramento, in due
modi:</p>
<ul>
<li><b>Sul mucchio.</b> La «media» che vedrai nelle loss è sulle 256 righe del mucchio: 256 stati <i>diversi</i>, una pescata
ciascuno. Media gli errori di stati diversi, non le azioni di uno stato.</li>
<li><b>Nel tempo.</b> Quando lo stesso stato, o uno simile, torna in un altro mucchio, si pesca un'altra azione e arriva un'altra
stima. Ogni aggiornamento sposta il critic di poco verso la stima nuova; tante stime rumorose, ognuna con un passo piccolo, si
sommano in una media. Una rete allenata con l'errore quadratico verso bersagli rumorosi converge alla loro media.</li>
</ul>
<p>Nel nostro SAC <b>V non è una rete</b>: non c'è una V da allenare. V si stima al volo, con una pescata, ogni volta che serve (nella
y al passo 4, in L_π al passo 6). La rete che impara, e che fa la media, è il critic Q.</p>
<div class="box att"><b>Q non è il vantaggio.</b> Il vantaggio è A(s, a) = Q(s, a) − V(s): quanto <i>a</i> è meglio della media
delle azioni in s. Lo usano PPO e A2C. Nel SAC non compare: si lavora sempre con Q e con V.</div>

<h3>Passo 3. Bellman: il primo passo più il resto</h3>
<p>Prendi la somma del passo 1 partendo da (s, a). Il primo termine è r, la reward di quel passo. Tutto il resto è la stessa somma
che riparte da s', scontata una volta di γ: per definizione è V(s'). Quindi:</p>
<div class="eq">Q(s, a) = r + γ·(1 − d)·V(s')</div>
<p>Questa è l'<b>equazione di Bellman</b>, nella versione soft (V contiene l'entropia). (1 − d) spegne il futuro quando l'episodio è
terminato davvero: dopo s' non c'è niente, e Q(s, a) = r. Nel nostro ambiente <code>terminated</code> è sempre falso, quindi d = 0:
la fine per tempo è un troncamento, e lì il futuro c'era.</p>
<p>Attenzione al ruolo di questa equazione: la Q vera la rispetta, il critic no, almeno all'inizio, perché è una rete appena
inizializzata. Allenare il critic vuol dire spingerlo, coppia per coppia, a rispettarla.</p>

<h3>Passo 4. Il voto giusto y</h3>
<p>Per spingere il critic serve un numero da inseguire, un'etichetta. La si prende dal lato destro di Bellman, calcolato con quello
che abbiamo in mano. Tre sostituzioni:</p>
<ol>
<li><b>V(s') è una media su tutte le azioni possibili in s': ne usiamo una sola</b>, a' pescata <i>adesso</i> dall'actor di oggi
(la stima del passo 2; a' non si gioca, serve solo a interrogare i target).
Non si usa l'azione registrata nella memoria: quella l'ha scelta un actor vecchio, e Q deve dire quanto vale continuare con l'actor di
oggi. È questo che permette di imparare dalla memoria (off-policy).</li>
<li><b>Q(s', a') la chiediamo ai target, e prendiamo il minimo dei due</b>: il minimo per prudenza (idea 5), i target perché sono
lenti e il bersaglio non scappa (idea 6).</li>
<li><b>Tutto senza gradiente</b>: y è un'etichetta, non una previsione.</li>
</ol>
<div class="eq">y = r + γ·(1 − d)·[ min(Q1_t(s', a'), Q2_t(s', a')) − α·log π(a'|s') ]        a' pescata adesso in s'
                └──────────────────────── stima di V(s') ─────────────────────┘</div>
<p>La parentesi quadra è V(s') del passo 2, con una pescata sola e i target al posto di Q: il voto di dove sei arrivato più il premio
di curiosità di lì.</p>
<p><b>Perché y è «più giusto» di Q(s, a).</b> Q(s, a) è tutta stima. In y un pezzo è vero: r, che l'ambiente ti ha dato davvero; solo
il resto è stimato. Esempio: il critic dice Q(s, a) = 10; il passo vero ha dato r = 0.5, e i target stimano V(s') = 9.8. Allora
y = 0.5 + 0.99·9.8 ≈ 10.20: il critic aveva sottostimato di 0.2, e la loss del passo 5 lo corregge.</p>
<div class="box"><b>Tre cose che si confondono.</b> Il <b>return</b> è la somma vera delle reward fino alla fine dell'episodio: si
conosce solo dopo, e il SAC non lo usa. <b>y</b> è un passo vero più il resto chiesto ai critic stessi (si dice
<i>bootstrap</i>, o bersaglio TD): non serve aspettare la fine. Il <b>vantaggio</b> è Q − V, e qui non c'è.</div>

<h3>Passo 5. La loss dei critic</h3>
<p>Ora è un problema di regressione: per ogni riga del mucchio c'è una previsione, Q1(s, a), e un'etichetta, y. Si minimizza
l'errore quadratico medio, per tutti e due i critic:</p>
<div class="eq">L_Q = media (Q1(s, a) − y)²  +  media (Q2(s, a) − y)²</div>
<ul>
<li><b>Qui a viene dalla memoria</b>: è l'azione giocata davvero, l'unica per cui conosciamo r e s'.</li>
<li><b>È una somma.</b> Ogni critic insegue y per conto suo: il primo termine muove solo q1, il secondo solo q2. Sommarli permette
un solo <code>backward</code> e un solo ottimizzatore.</li>
<li><b>y è fermo</b> mentre si fa il passo: la loss sposta Q verso y, non y verso Q.</li>
<li><b>Il rumore della pescata non è un problema.</b> y contiene una sola a', quindi balla da un aggiornamento all'altro; ma
minimizzando l'errore quadratico il critic converge alla media di y, cioè al valore con l'integrale vero (passo 2).</li>
<li><b>Perché funziona.</b> Ogni aggiornamento porta l'informazione di una reward vera indietro di un passo. Ripetuto milioni di
volte, le reward si propagano all'indietro per tutta la catena, e Q diventa coerente con Bellman.</li>
</ul>

<h3>Passo 6. La loss dell'actor</h3>
<p>Che cosa vogliamo dall'actor? Che in ogni s scelga la nuvola che rende V(s) più grande possibile: azioni con voto alto, senza
chiudersi del tutto. V(s) l'abbiamo già scritta al passo 2; la stimiamo con una pescata ã e chiediamo il voto ai critic. Massimizzare
V è lo stesso che minimizzare −V:</p>
<div class="eq">L_π = media [ α·log π(ã|s) − min(Q1(s, ã), Q2(s, ã)) ]        ã pescata adesso in s

scritta per esteso, con i = 1 … 256 la riga del mucchio:
L_π = (1/256)·Σ_i [ α·log π(ã_i|s_i) − min(Q1(s_i, ã_i), Q2(s_i, ã_i)) ]        ã_i: una pescata dalla nuvola in s_i</div>
<div class="box"><b>Quale media? Due medie diverse, e se ne calcola una sola.</b> La media <i>sulle azioni</i>, quella dentro V(s)
(l'integrale del passo 2), <b>non si calcola</b>: per ogni stato s_i si pesca una sola ã_i, e la parentesi di quella riga, cambiata
di segno, è la stima a una pescata di V(s_i). La media <i>sugli stati</i>, sulle 256 righe del mucchio, <b>si calcola davvero</b>
(è il <code>.mean()</code> del codice): l'actor è una rete sola per tutti gli stati, e deve alzare V in tutti quelli che l'agente
incontra. Per ogni riga una pescata e un termine, poi la media dei 256 termini: la stessa struttura di L_Q.</div>
<p><b>E il rumore della pescata singola?</b> L'actor non impara un valore, impara da che parte spostare la nuvola: conta la
direzione del passo. Con la riparametrizzazione (qui sotto) il gradiente calcolato con una sola ã_i è rumoroso ma giusto in media;
la media sui 256 stati e la media mobile di Adam lo smorzano, e in centinaia di migliaia di passi piccoli l'actor si muove come se
avesse calcolato l'integrale.</p>
<p>La parentesi di ogni riga è la stessa di y, ma in s invece che in s', e con il segno cambiato. Dentro ci sono due forze che
tirano in direzioni opposte:</p>
<ul>
<li><b>−min Q</b> spinge la nuvola verso le azioni con il voto più alto, cioè a <b>stringersi</b> sull'azione migliore;</li>
<li><b>α·log π</b> premia le nuvole larghe, cioè spinge ad <b>allargarsi</b>.</li>
</ul>
<p>α decide chi vince. L'entropia non sale «per forza»: sale finché il voto perso costa meno della curiosità guadagnata.</p>
<p><b>Come arriva il gradiente all'actor.</b> L'actor non può far salire Q: i critic in questo passo sono fermi (si muove solo
l'ottimizzatore dell'actor). Quello che può fare è <i>spostare le sue azioni</i> dove Q è alto. Per questo ã si pesca con il trucco
della riparametrizzazione (livello 10): ã = tanh(centro + larghezza·ε), con ε rumore che non dipende dai pesi. Così ã è una funzione
derivabile di centro e larghezza, e il gradiente scorre da Q, attraverso ã, fino ai pesi dell'actor: il critic dice da che parte
spostare le azioni.</p>
<p><b>Critic, non target.</b> Qui si usano q1 e q2, appena aggiornati: l'actor segue la stima più fresca. I target servono solo a
tenere fermo y.</p>
<div class="box">Nel lavoro originale questa loss è scritta come una distanza (la divergenza KL) fra la nuvola e la distribuzione
proporzionale a e^(Q/α). Moltiplicata per α, è L_π più una costante che non dipende dall'actor: è la stessa loss.</div>

<h3>Passo 7. La loss della temperatura</h3>
<p>Resta α. Tenerlo fisso è scomodo: il valore giusto dipende dalla scala delle reward e da quanta esplorazione serve, e tutte e due
cambiano durante il training. È più facile dire quanta entropia vogliamo: <b>H̄ = −2</b>, cioè meno il numero di azioni (la regola
standard del SAC). Per ognuna delle 2 azioni è una gaussiana di larghezza σ ≈ 0.09 (se il centro è vicino a 0, dove la tanh quasi non
deforma): stretta, su un intervallo largo 2, ma non un punto. La loss di α si costruisce in cinque mosse.</p>
<p><b>1. Che cosa muove questa loss: α, non l'entropia.</b> L'entropia della nuvola dipende dai pesi dell'actor. α è un numero solo,
una manopola: non cambia la nuvola direttamente. La cambia <i>dopo</i>, attraverso L_π: con α più grande la curiosità vale di più, e
ai passi successivi l'actor allarga la nuvola. La loss di α deve dire soltanto come girare la manopola.</p>
<p><b>2. Perché non un errore quadratico.</b> Viene spontaneo: c'è un valore voluto, H̄, e uno misurato, Ĥ (l'entropia stimata);
minimizziamo (Ĥ − H̄)². Ma minimizzarlo rispetto a che cosa?</p>
<ul>
<li><b>Rispetto a log α:</b> Ĥ si calcola con il log π dell'actor, e lì dentro α non c'è. Il gradiente di (Ĥ − H̄)² rispetto a log α
è <b>zero</b>: la manopola non si muoverebbe mai.</li>
<li><b>Rispetto ai pesi dell'actor:</b> lì sì, si muoverebbe qualcosa, ma sarebbe un'altra cosa. L'actor verrebbe spinto
direttamente a entropia −2, anche dove la Q chiede di stringere o di allargare: non più un compromesso pesato fra voto e curiosità,
ma un vincolo forzato.</li>
<li><b>Un errore quadratico su α stesso?</b> Servirebbe un'etichetta, «l'α giusto», e nessuno la conosce: è proprio quello che
cerchiamo.</li>
</ul>
<p>Il nodo è questo: l'errore si misura su una grandezza (l'entropia), ma si può muovere solo un'altra grandezza (α), che agisce sulla
prima con ritardo, attraverso l'actor. Non è un problema di regressione: è un problema di <b>controllo</b>.</p>
<p><b>3. La regola che vogliamo: un controllo integrale.</b> Misura l'errore, e accumulalo:</p>
<div class="eq">errore  = H̄ − Ĥ                      positivo se la nuvola è troppo stretta
log α  ← log α + lr·(H̄ − Ĥ)        a ogni aggiornamento</div>
<p>Finché l'entropia è sotto l'obiettivo, log α continua a salire; finché è sopra, continua a scendere; si ferma solo quando
l'errore è zero. log α è la somma di tutti gli errori passati: è il <b>termine integrale</b> di un PID. Un termine solo
proporzionale non basterebbe: all'equilibrio serve comunque un α diverso da zero, anche con errore zero, e solo un integratore lo
trattiene.</p>
<p><b>4. Dalla regola alla loss.</b> Il codice però sa fare una cosa sola: discesa del gradiente, log α ← log α − lr·∂L/∂log α. Per
ottenere la regola del punto 3 serve una funzione L di log α la cui derivata sia <b>Ĥ − H̄</b> (con il meno della discesa diventa
+ lr·(H̄ − Ĥ)). La funzione più semplice con derivata costante è una retta. Si integra, e si sostituisce Ĥ:</p>
<div class="eq">voglio:        ∂L / ∂ log α  =  Ĥ − H̄
integro:       L  =  log α · (Ĥ − H̄)
Ĥ = − media log π(ã|s):
               L  =  log α · ( − media log π(ã|s) − H̄ )
                  =  − log α · ( media log π(ã|s) + H̄ )
                  =  − media [ log α · ( log π(ã|s) + H̄ ) ]        ← la loss del SAC, L_α</div>
<p>L'ultimo passaggio porta log α e H̄ dentro la media: sono uguali per tutte le righe, quindi si può. Ecco da dove viene la forma:
non è un errore da rendere piccolo, è una retta costruita apposta perché la sua pendenza sia l'errore di entropia. Il suo valore
non vuol dire niente; conta solo la pendenza.</p>
<p><b>5. La media di che cosa.</b> Delle 256 righe del mucchio, come nelle altre loss. Per ogni stato s_i si pesca una ã_i e si
prende log π(ã_i|s_i); la media di questi 256 numeri, cambiata di segno, è Ĥ, l'entropia stimata in media sugli stati del mucchio.
È giusto così: α è uno solo per tutti gli stati, quindi regola l'entropia media, non quella di uno stato preciso.</p>
<div class="tabw"><table class="tab">
<tr><th>situazione</th><th>errore H̄ − Ĥ</th><th>log α</th><th>effetto sull'actor, ai passi dopo</th></tr>
<tr><td>nuvola troppo larga, Ĥ &gt; −2</td><td>negativo</td><td>scende</td><td>la curiosità vale meno: la nuvola si può stringere</td></tr>
<tr><td>nuvola troppo stretta, Ĥ &lt; −2</td><td>positivo</td><td>sale</td><td>la curiosità vale di più: la nuvola si riallarga</td></tr>
<tr><td>Ĥ = −2</td><td>zero</td><td>fermo</td><td>equilibrio</td></tr>
</table></div>
<p><b>Un esempio.</b> All'inizio α = 1 (log α = 0) e la nuvola è larga: Ĥ ≈ +1.4. L'errore è −2 − 1.4 = −3.4, quindi log α scende.
Adam normalizza il passo: log α si sposta di circa lr = 0.001 ad aggiornamento, qualunque sia la grandezza dell'errore, e conta
soprattutto il segno. In 300 aggiornamenti log α scende di circa 0.3, e α passa da 1 a e^(−0.3) ≈ 0.74.</p>
<p><b>Tre dettagli.</b></p>
<ul>
<li><b>log π è staccato dal gradiente.</b> Senza il distacco, il gradiente di L_α arriverebbe anche all'actor, attraverso log π, e lo
spingerebbe a cambiare la nuvola per abbassare questa retta: non è il suo compito. L'actor sente α solo attraverso L_π.</li>
<li><b>Si impara log α, non α.</b> α = e^(log α) resta sempre positivo, e i passi diventano moltiplicativi: α può passare da 1 a 0.01
senza mai attraversare lo zero.</li>
<li><b>Nel lavoro originale</b> questa loss nasce da un problema con vincolo (massimizza le reward, con entropia media almeno H̄): α è
il moltiplicatore di Lagrange del vincolo, e la regola del punto 3 è il modo standard di aggiornarlo.</li>
</ul>

<h3>Passo 8. I target inseguono piano</h3>
<div class="eq">θ_t ← (1 − ρ)·θ_t + ρ·θ        ρ = 0.005</div>
<p>θ sono i pesi di un critic, θ_t quelli della sua copia lenta. A ogni aggiornamento il target fa lo 0.5 % della strada verso il
critic: è una media mobile, che ricorda più o meno gli ultimi 1/ρ = 200 aggiornamenti. Con ρ = 1 il target sarebbe il critic stesso
e y si sposterebbe insieme alla rete che lo insegue; con ρ = 0 non si muoverebbe mai.</p>

<h3>Passo 9. Tutto insieme: un aggiornamento</h3>
<ol>
<li>Pesca 256 righe (o, a, r, o2, d) dalla memoria.</li>
<li>Critic: calcola y (passo 4), poi L_Q (passo 5), un passo di <code>q_opt</code>.</li>
<li>Actor e temperatura: L_π (passo 6), un passo di <code>pi_opt</code>; L_α (passo 7), un passo di <code>a_opt</code>.</li>
<li>Target: il soft update (passo 8).</li>
</ol>
<p>Prima i critic, poi l'actor: così l'actor impara dai voti appena corretti.</p>

<h3>Il riassunto: le equazioni, e il metodo in cui finisce ognuna</h3>
""")
html("""<div class="tabw"><table class="tab">
<tr><th>equazione</th><th>a parole</th><th>dove</th><th>livello</th></tr>
<tr><td><div class="eq">y = r + γ·(1 − d)·[ min(Q1_t(s', a'), Q2_t(s', a')) − α·log π(a'|s') ]
    con a' pescata dall'actor in s'</div></td><td>il bersaglio dei critic: Bellman, cioè la reward vera più il valore stimato di s'</td><td><code>aggiorna_critic</code></td><td>12</td></tr>
<tr><td><div class="eq">L_Q = media (Q1(s, a) − y)² + media (Q2(s, a) − y)²</div></td><td>la loss dei due critic: ognuno insegue y</td><td><code>aggiorna_critic</code></td><td>12</td></tr>
<tr><td><div class="eq">L_π = media [ α·log π(ã|s) − min(Q1(s, ã), Q2(s, ã)) ]
    con ã pescata dall'actor in s, con il gradiente</div></td><td>la loss dell'actor: −V(s), voto alto e nuvola larga</td><td><code>aggiorna_actor_e_alpha</code></td><td>13</td></tr>
<tr><td><div class="eq">L_α = − media [ log α · (log π(ã|s) + H̄) ]      H̄ = −2</div></td><td>la loss della temperatura: il termostato dell'entropia</td><td><code>aggiorna_actor_e_alpha</code></td><td>13</td></tr>
<tr><td><div class="eq">θ_t ← (1 − ρ)·θ_t + ρ·θ      ρ = 0.005</div></td><td>i target inseguono piano i critic</td><td><code>aggiorna_target</code></td><td>14</td></tr>
</table></div>""")
t("<h3>Gli oggetti, e chi li aggiorna</h3>")
html("""<div class="tabw"><table class="tab">
<tr><th>oggetto</th><th>riceve → dà</th><th>chi lo cambia</th><th>classe</th></tr>
<tr><td><code>actor</code></td><td>o (54 numeri) → centro e larghezza della nuvola per ognuna delle 2 azioni</td><td><code>pi_opt</code>, con L_π</td><td><code>Actor</code></td></tr>
<tr><td><code>q1</code>, <code>q2</code></td><td>(o, a), 56 numeri → un numero</td><td><code>q_opt</code>, con L_Q</td><td><code>QNet</code></td></tr>
<tr><td><code>q1_t</code>, <code>q2_t</code></td><td>come q1 e q2</td><td>nessun ottimizzatore: il soft update</td><td><code>QNet</code>, copie</td></tr>
<tr><td><code>log_alpha</code></td><td>un numero solo; α = e^(log α)</td><td><code>a_opt</code>, con L_α</td><td>un tensore</td></tr>
<tr><td><code>buf</code></td><td>righe (o, a, r, o2, d)</td><td><code>add</code>, dal ciclo di training</td><td><code>ReplayBuffer</code></td></tr>
</table></div>""")
t("""<h3>Per ripassare</h3>
<p>Prova a rispondere prima di aprire la risposta.</p>
<ol>
<li>y è il vantaggio, il return o il bersaglio di Q? <details><summary>risposta</summary>Il bersaglio di Q: il lato destro di Bellman,
un passo vero (r) più il valore stimato di s'. Il return è la somma vera fino alla fine; il vantaggio è Q − V e nel SAC non c'è.</details></li>
<li>V(s) è un integrale sulle azioni: nel codice quante azioni si pescano per stato, e chi fa la media? <details><summary>risposta</summary>Una
sola: Q(s, ã) − α·log π(ã|s) è una stima rumorosa ma giusta in media. La media la fa l'addestramento: sul mucchio (256 stati
diversi) e nel tempo (il critic, con l'errore quadratico, converge alla media dei bersagli). ã non si gioca nell'ambiente.</details></li>
<li>Perché nella y l'azione a' si pesca adesso, e non si prende dalla memoria? <details><summary>risposta</summary>Q deve dire quanto
vale continuare con l'actor di oggi; l'azione in memoria l'ha scelta un actor vecchio (e comunque la memoria non contiene a').</details></li>
<li>Con d = 1 quanto vale y? E nel nostro ambiente quanto vale d? <details><summary>risposta</summary>y = r, perché dopo non c'è
futuro. Da noi d = 0 sempre: la fine per tempo è un troncamento.</details></li>
<li>Perché il meno davanti a log π nella definizione di entropia? <details><summary>risposta</summary>−log π è la sorpresa: grande
per azioni rare. Il meno fa premiare le nuvole larghe.</details></li>
<li>Perché l'entropia può essere negativa, e H̄ = −2 ha senso? <details><summary>risposta</summary>π è una densità e può superare 1:
log π può essere positivo. Una gaussiana con σ = 0.1 ha entropia −0.88.</details></li>
<li>α cresce, e in s' la nuvola è strettissima: y sale o scende? <details><summary>risposta</summary>Scende: log π(a'|s') è grande e
positivo, quindi −α·log π è più negativo, e lo è di più se α è più grande.</details></li>
<li>L_Q è una loss sola: allora i due critic imparano la stessa cosa? <details><summary>risposta</summary>Inseguono lo stesso y,
ma ognuno con i suoi pesi: il primo termine muove solo q1, il secondo solo q2. Restano diversi perché partono da pesi iniziali
diversi, ed è per questo che il minimo dei due è utile. La somma serve solo a fare un backward e un passo di ottimizzatore.</details></li>
<li>Nella loss dell'actor, su che cosa si fa la media? <details><summary>risposta</summary>Sugli stati: le 256 righe del mucchio,
un termine per riga. La media sulle azioni (l'integrale dentro V) non si fa: per ogni stato si pesca una sola ã, e il gradiente che
ne esce è giusto in media.</details></li>
<li>L_π fa salire Q? <details><summary>risposta</summary>No: i critic sono fermi. L'actor sposta le sue azioni dove Q è alto; il
gradiente passa attraverso ã grazie alla riparametrizzazione.</details></li>
<li>Perché L_π usa q1 e q2, e la y usa q1_t e q2_t? <details><summary>risposta</summary>I target servono solo a tenere fermo il
bersaglio dei critic. L'actor deve seguire la stima più fresca.</details></li>
<li>Perché la loss di α non è un errore quadratico (Ĥ − H̄)²? <details><summary>risposta</summary>Perché Ĥ non
contiene α: il gradiente rispetto a log α sarebbe zero. α è una manopola che agisce sull'entropia con ritardo, attraverso l'actor; la
regola giusta è un controllo integrale, log α ← log α + lr·(H̄ − Ĥ), e L_α è la retta la cui pendenza dà proprio quella regola.</details></li>
<li>All'inizio la nuvola è larga: α sale o scende? <details><summary>risposta</summary>Scende: l'entropia stimata (circa +1.4) è
sopra l'obiettivo −2, quindi Ĥ − H̄ &gt; 0 e log α diminuisce.</details></li>
<li>Perché in L_α log π è staccato dal gradiente? <details><summary>risposta</summary>Quella loss deve muovere solo α. Col gradiente,
cambierebbe anche l'actor per far tornare i conti.</details></li>
<li>Cosa succede con ρ = 1? E con ρ = 0? <details><summary>risposta</summary>ρ = 1: il target è il critic stesso, y si sposta
insieme alla rete che lo insegue e il training diventa instabile. ρ = 0: i target non si muovono mai e y resta quello dei critic
iniziali.</details></li>
</ol>
""")
t("""<h3>Lo scheletro di sac.py, riga per riga</h3>
<p>Apri <code>sac.py</code>. Con le due tabelle davanti, ogni riga dello scheletro ha un motivo.</p>""")
leggi(Q, "import copy", "LOG_STD_MIN, LOG_STD_MAX", [
    ("import copy", "<code>copy.deepcopy</code> farà i critic target: copie vere, con pesi propri."),
    ("import numpy as np", "La memoria è fatta di tabelle numpy."),
    ("=import torch", "PyTorch: tensori e gradienti."),
    ("import torch.nn as nn", "I mattoni delle reti: strati lineari, ReLU, la classe <code>nn.Module</code>."),
    ("import torch.nn.functional as F", "Funzioni senza pesi; useremo <code>F.mse_loss</code> per la loss dei critic."),
    ("LOG_STD_MIN, LOG_STD_MAX", "I limiti del logaritmo della larghezza della nuvola (livello 10). Costanti in cima, come in "
     "<code>sac_env.py</code>."),
])
leggi(Q, "class ReplayBuffer:", 'raise NotImplementedError("LIVELLO 8: ReplayBuffer.sample")', [
    ("class ReplayBuffer:", "La memoria (idea 4). Una classe normale, senza reti: non sa niente di PyTorch fino al momento di "
     "consegnare un mucchio."),
    ("def __init__(self, obs_dim, act_dim, size=1_000_000):", "Le forme delle tabelle vengono dalle due dimensioni; un milione di "
     "righe al massimo (il trattino basso in <code>1_000_000</code> serve solo a leggere meglio il numero)."),
    ("def add(self, o, a, r, o2, d):", "Lo chiama il ciclo di training a ogni passo: una riga in più."),
    ("def __len__(self):", "Con questo metodo <code>len(buf)</code> funziona: quante righe sono scritte."),
    ("def sample(self, batch_size):", "Lo chiama <code>update</code>: un mucchio di righe a caso, già in tensori."),
])
leggi(Q, "class QNet(nn.Module):", 'raise NotImplementedError("LIVELLO 9: QNet.forward")', [
    ("class QNet(nn.Module):", "Il critic (idea 2). Eredita da <code>nn.Module</code>, la classe madre di ogni rete PyTorch, come "
     "<code>AdmittanceEnv</code> eredita da <code>gym.Env</code>."),
    ("def __init__(self, obs_dim, act_dim, hidden=256):", "Ingressi = obs_dim + act_dim; 256 neuroni per strato nascosto."),
    ("def forward(self, o, a):", "<code>nn.Module</code> impone il nome <code>forward</code>: scrivere <code>q1(o, a)</code> chiama "
     "<code>forward(o, a)</code>."),
])
leggi(Q, "class Actor(nn.Module):", 'raise NotImplementedError("LIVELLO 10: Actor.sample")', [
    ("class Actor(nn.Module):", "L'actor (idea 1)."),
    ("def __init__(self, obs_dim, act_dim, act_low, act_high, hidden=256):", "Riceve anche i limiti dell'azione, per portare la "
     "nuvola dentro lo spazio delle azioni: per noi [−1, 1], per Pendulum [−2, 2]."),
    ("def forward(self, o):", "Dà i parametri della nuvola: centro e logaritmo della larghezza."),
    ("def sample(self, o):", "Pesca dalla nuvola e dà tre cose: l'azione pescata, la sua log-probabilità (serve alle loss) e il centro "
     "della nuvola (l'azione da usare quando non si esplora)."),
])
leggi(Q, "class SAC:", 'raise NotImplementedError("LIVELLO 14: SAC.load")', [
    ("class SAC:", "L'agente: tiene insieme reti, ottimizzatori e temperatura. Non eredita da niente: non è una rete, ne contiene "
     "cinque."),
    (("def __init__(self, obs_dim, act_dim, act_low", "lr_q=1e-3"), "Gli iperparametri, con i valori standard del SAC (quelli di "
     "CleanRL): γ = 0.99, ρ = 0.005, i passi di apprendimento dei tre ottimizzatori, 256 neuroni."),
    ("def alpha(self):", "La temperatura come numero. Il <code>@property</code> sopra permette di scrivere <code>agent.alpha</code> "
     "senza parentesi."),
    ("def act(self, o, deterministic=False):", "La prima delle due richieste del ciclo. <code>@torch.no_grad()</code> sopra: giocando "
     "non si impara, quindi niente gradienti (più veloce)."),
    ("def aggiorna_critic(self, o, a, r, o2, d):", "Le prime due righe della tabella delle equazioni."),
    ("def aggiorna_actor_e_alpha(self, o):", "La terza e la quarta: hanno bisogno solo delle osservazioni."),
    ("def aggiorna_target(self):", "La quinta. Anche lei senza gradiente."),
    ("def update(self, buf, batch_size=256):", "La seconda richiesta del ciclo: pesca un mucchio e chiama i tre metodi sopra, "
     "nell'ordine."),
    ("def save(self, path):", "I pesi su disco..."),
    ("def load(self, path):", "...e di nuovo in memoria."),
])
t("""
<p><b>Perché l'aggiornamento è spezzato in tre metodi.</b> Uno per gruppo di equazioni: ognuno si verifica da solo contro la sua
formula (le verifiche 12, 13 e 14 fanno proprio questo), e <code>update</code> si legge come l'algoritmo: pesca, critic, actor e α,
target.</p>
<p><b>Perché quest'ordine di livelli.</b> È l'ordine delle dipendenze, come nell'ambiente: memoria, critic e actor non dipendono da
niente; l'agente li mette insieme; le loss hanno bisogno dell'agente; <code>update</code> ha bisogno delle loss.</p>
""")

# =====================================================================================================================
cap("memoria", "8", "La memoria: ReplayBuffer", "tutto quello che il SAC ha visto, in cinque tabelle; e come si pesca",
    corto="Memoria")
t("""
<p><b>Dove siamo.</b> Le equazioni sono costruite (la <a href="#sac-mappa">mappa</a>). <b>Cosa fai.</b> Il primo pezzo dell'agente,
il più semplice: la memoria, cioè cinque tabelle di numeri e quattro metodi.</p>
<p><b>Perché esiste.</b> Rileggi la y del passo 4: per calcolarla servono r, s' e d, cioè <i>un passo vero</i> giocato
nell'ambiente, più la coppia (s, a) che si vuole votare. Una riga della memoria è esattamente questo: un passo giocato,
<code>(o, a, r, o2, d)</code>, con <code>o</code> = s e <code>o2</code> = s'. La memoria è il serbatoio degli ingredienti di
Bellman.</p>
<p><b>Chi la usa.</b> Due utenti, in due momenti. Il ciclo di training, a ogni passo di gioco, chiama <code>add</code>: una riga in
più. <code>update</code>, a ogni aggiornamento, chiama <code>sample(256)</code>: è il mucchio, il primo passo del flusso di un
aggiornamento. In mezzo, <code>__len__</code> dice quante righe ci sono, cioè fra quante si può pescare.</p>
<p><b>Perché le righe vecchie servono ancora.</b> Una riga l'ha giocata un actor di qualche migliaio di aggiornamenti fa. Va bene lo
stesso: (s, a, r, s') sono fatti del mondo («in s ho fatto a, è successo questo»), non dell'actor. L'actor di oggi entra solo dopo,
quando nella y si pesca a' adesso. È questo che rende il SAC <i>off-policy</i>.</p>
<p><b>Perché si pesca a caso.</b> Ogni aggiornamento pesca 256 righe <b>a caso</b>, e non le ultime 256:
due passi consecutivi distano 10 ms e sono quasi identici. Imparare in ordine vorrebbe dire imparare 256 volte la stessa situazione, e
la rete dimenticherebbe il resto. Pescando da tutta la memoria, un mucchio contiene pazienti, ritardi e momenti del respiro diversi.</p>
<p><b>Perché circolare.</b> La memoria ha un numero massimo di righe: quando è piena si ricomincia dalla riga 0, sopra le righe più
vecchie. Servono tre numeri: quante righe ci stanno (<code>size</code>), dove scrivere la prossima (<code>ptr</code>), e se ha già
fatto un giro (<code>full</code>). Nel nostro training la memoria è grande quanto il numero di passi, quindi non gira mai; il giro
serve quando si allena più a lungo.</p>
<p><b>Com'è fatta.</b> Non una lista di righe, ma cinque tabelle numpy, una per colonna, tutte con lo stesso numero di righe. La
riga i di ogni tabella è un pezzo dello stesso passo:</p>
<div class="tabw"><table class="tab">
<tr><th>tabella</th><th>nella teoria</th><th>forma</th></tr>
<tr><td><code>obs</code></td><td>s</td><td>(size, 54)</td></tr>
<tr><td><code>act</code></td><td>a, l'azione giocata</td><td>(size, 2)</td></tr>
<tr><td><code>rew</code></td><td>r</td><td>(size, 1)</td></tr>
<tr><td><code>next_obs</code></td><td>s'</td><td>(size, 54)</td></tr>
<tr><td><code>done</code></td><td>d</td><td>(size, 1)</td></tr>
</table></div>
<h3>1. Le tabelle</h3>""")
scrivi(Q, K(Q, "TODO: self.size, self.ptr, self.full", 'LIVELLO 8: ReplayBuffer.__init__")'),
       SR(Q, "self.size, self.ptr, self.full = size, 0, False", "self.done = np.zeros("), spiega=[
    ("self.size, self.ptr, self.full", "I tre numeri della memoria circolare: grandezza, prossima riga da scrivere (la 0), nessun giro "
     "ancora."),
    ("self.obs = np.zeros(", "Una tabella per le osservazioni: una riga per passo, <code>obs_dim</code> colonne, float32. Si crea "
     "tutta subito, piena di zeri, invece di allungare una lista a ogni passo: è memoria contigua, e pescare righe sparse è veloce."),
    ("self.act = np.zeros(", "Le azioni."),
    ("self.rew = np.zeros(", "Le reward, in <b>una colonna</b>: forma (size, 1) e non (size,). Così un mucchio esce con forma (256, 1), "
     "la stessa dell'uscita dei critic. Con (256,) la somma con un (256, 1) diventerebbe in silenzio una matrice 256 × 256."),
    ("self.next_obs = np.zeros(", "Le osservazioni dopo il passo."),
    ("self.done = np.zeros(", "La fine vera (<code>terminated</code>), anche lei in colonna. 1.0 vuol dire «da qui nessun futuro»."),
])
t("""<p>Quanto occupa: con 300 000 righe, le due tabelle di osservazioni sono
300 000 × 54 × 4 byte ≈ 65 MB l'una; il resto è poco.</p>
<h3>2. Scrivere una riga</h3>""")
scrivi(Q, K(Q, "TODO: scrivi la riga ptr", 'LIVELLO 8: ReplayBuffer.add")'),
       SR(Q, "self.obs[self.ptr], self.act[self.ptr]", "self.ptr, self.full = 0, True"), spiega=[
    ("self.obs[self.ptr], self.act[self.ptr]", "Scrive osservazione, azione e reward nella riga <code>ptr</code> delle loro tabelle. "
     "numpy converte da solo in float32."),
    ("self.next_obs[self.ptr], self.done[self.ptr]", "Lo stesso per osservazione dopo e fine."),
    ("self.ptr += 1", "La prossima riga."),
    ("if self.ptr == self.size:", "Se si è arrivati in fondo..."),
    ("self.ptr, self.full = 0, True", "...si torna alla riga 0 e si segna che la memoria ha fatto un giro: da qui in poi ogni "
     "<code>add</code> sovrascrive la riga più vecchia."),
])
t("<h3>3. Quante righe ci sono</h3>")
scrivi(Q, K(Q, "TODO: quante righe sono gia' scritte", 'LIVELLO 8: ReplayBuffer.__len__")'),
       SR(Q, "return self.size if self.full else self.ptr", "return self.size if self.full else self.ptr"), spiega=[
    ("return self.size if self.full", "Dopo un giro sono tutte piene; prima, sono scritte quelle da 0 a <code>ptr</code> − 1, cioè "
     "<code>ptr</code> righe."),
])
t("<h3>4. Pescare un mucchio</h3>")
scrivi(Q, K(Q, "TODO: batch_size righe a caso", 'LIVELLO 8: ReplayBuffer.sample")'),
       SR(Q, "idx = np.random.randint(0, len(self), size=batch_size)", "return tuple(torch.as_tensor(x[idx])"), spiega=[
    ("idx = np.random.randint(", "<code>batch_size</code> indici di riga a caso fra 0 e <code>len(self)</code> − 1, <b>con</b> "
     "ripetizione. Pescare senza ripetizione obbligherebbe numpy a mescolare tutti gli indici, millisecondi a ogni aggiornamento su "
     "una memoria grande; con 256 righe su centinaia di migliaia le ripetizioni sono rarissime. Il generatore è quello globale di "
     "numpy: <code>train_sac.py</code> gli darà il seme."),
    ("return tuple(torch.as_tensor(x[idx])", "Per ognuna delle cinque tabelle, <code>x[idx]</code> prende quelle righe (tutte le "
     "tabelle con gli <b>stessi</b> indici: le colonne di una riga restano insieme). <code>torch.as_tensor</code> le trasforma in "
     "tensori PyTorch float32 senza copiarle di nuovo."),
])
prova("""import numpy as np
from sac import ReplayBuffer
b = ReplayBuffer(obs_dim=3, act_dim=2, size=5)
for i in range(7):
    b.add(np.full(3, i), np.full(2, i), float(i), np.full(3, i + 0.5), 0.0)
    print(f"dopo l'add {i}: ptr {b.ptr}  full {b.full}  len {len(b)}")
print("colonna delle reward:", b.rew[:, 0])
np.random.seed(0)
o, a, r, o2, d = b.sample(4)
print(o.shape, a.shape, r.shape, o2.shape, d.shape, o.dtype)
print("reward pescate:", r[:, 0].tolist(), " o2 - o:", (o2 - o)[:, 0].tolist())""",
      nota="""Una memoria da 5 righe e 7 add: al sesto <code>ptr</code> torna a 0 e <code>full</code> diventa vero; il sesto e il
settimo add hanno sovrascritto le righe 0 e 1 (reward 5 e 6 al posto di 0 e 1). Il mucchio ha le forme attese, e
<code>o2 − o</code> vale sempre 0.5: le colonne di ogni riga pescata vengono dalla stessa transizione.""")
verifica(8)
t("""<p><b>Cosa hai adesso.</b> La memoria scrive, gira, pesca. Il prossimo pezzo è la prima rete.</p>
<pre class="cmd">git add -A && git commit -m "Livello 8: replay buffer"</pre>""")

# =====================================================================================================================
cap("critic", "9", "Il critic: QNet", "PyTorch in cinque idee; una rete che dà un voto a una coppia (osservazione, azione)",
    corto="Critic")
t("""
<p><b>Dove siamo.</b> La memoria c'è. <b>Cosa fai.</b> La prima rete. Prima il ponte con la teoria, poi le cinque idee di PyTorch
che ti servono, poi le tre righe del critic.</p>
<p><b>Dalla carta al codice.</b> Sulla carta Q(s, a) è una funzione: due argomenti, un numero. Nel codice è una classe,
<code>QNet</code>: una rete che riceve s e a attaccati (54 + 2 = 56 numeri) e restituisce un numero, il voto. La classe è una sola,
ma l'agente ne creerà <b>quattro</b> copie, con la stessa forma e pesi diversi: <code>q1</code>, <code>q2</code> e i loro target
<code>q1_t</code>, <code>q2_t</code>. E le stesse reti compaiono in tre posti delle equazioni:</p>
<div class="tabw"><table class="tab">
<tr><th>nella teoria</th><th>nel codice</th><th>dove</th></tr>
<tr><td>Q1_t(s', a'), Q2_t(s', a')</td><td><code>self.q1_t(o2, a2)</code>, <code>self.q2_t(o2, a2)</code></td><td>la y, livello 12</td></tr>
<tr><td>Q1(s, a), Q2(s, a)</td><td><code>self.q1(o, a)</code>, <code>self.q2(o, a)</code></td><td>L_Q, livello 12</td></tr>
<tr><td>Q1(s, ã), Q2(s, ã)</td><td><code>self.q1(o, a)</code> con a pescata adesso</td><td>L_π, livello 13</td></tr>
</table></div>
<p>Qui scrivi solo la classe: com'è fatta una rete che dà un voto.</p>
<h3>PyTorch in cinque idee</h3>
<ol>
<li><b>Tensore</b>: un array come quelli di numpy, che in più si ricorda le operazioni fatte, per calcolare i gradienti.</li>
<li><b><code>nn.Linear(n_in, n_out)</code></b>: uno strato, y = W·x + b, con W di forma n_out × n_in e b di n_out numeri. W e b sono i
<i>parametri</i>: è quello che l'allenamento cambia.</li>
<li><b><code>nn.ReLU()</code></b>: max(0, x) elemento per elemento. Senza qualcosa di non lineare fra uno strato e l'altro, tre strati
lineari sarebbero uno strato lineare solo.</li>
<li><b><code>nn.Sequential(...)</code></b>: mette gli strati in fila; l'uscita di uno è l'ingresso del prossimo.</li>
<li><b>Il mucchio</b>: la prima dimensione di un tensore è «quanti esempi insieme». Una rete con 56 ingressi riceve un tensore
(256, 56) e restituisce (256, 1): 256 voti in un colpo.</li>
</ol>
<p><b>Cosa stima il critic.</b> Q(s, a) è la somma delle reward future, ognuna scontata di γ = 0.99 a passo, più i premi di entropia.
Con un passo ogni 10 ms, una reward fra 100 passi (un secondo) pesa 0.99¹⁰⁰ ≈ 0.37: il critic guarda avanti circa un secondo. Nel
nostro problema le reward sono tutte negative, quindi anche Q lo è.</p>
<h3>1. Gli strati</h3>""")
scrivi(Q, K(Q, "TODO: super().__init__(); self.net: 3 strati lineari", 'LIVELLO 9: QNet.__init__")'),
       SR(Q, "super().__init__()", "nn.Linear(hidden, 1))", dopo="class QNet(nn.Module):"), spiega=[
    ("super().__init__()", "Prepara la parte di <code>nn.Module</code>: è lei che terrà il conto dei parametri degli strati che "
     "assegni a <code>self</code>. Va prima di ogni strato."),
    ("self.net = nn.Sequential(nn.Linear(obs_dim + act_dim", "Primo strato: da 56 numeri (54 di osservazione e 2 di azione) a 256, "
     "poi ReLU..."),
    ("nn.Linear(hidden, hidden), nn.ReLU(),", "...secondo strato: da 256 a 256, poi ReLU..."),
    ("nn.Linear(hidden, 1))", "...terzo strato: da 256 a un numero solo, il voto. <b>Senza</b> ReLU alla fine: Q può essere negativa "
     "(nel nostro problema lo è sempre), e una ReLU la bloccherebbe a zero."),
])
t("<h3>2. Il calcolo</h3>")
scrivi(Q, K(Q, "TODO: o e a attaccati, dentro self.net", 'LIVELLO 9: QNet.forward")'),
       SR(Q, "return self.net(torch.cat([o, a], dim=-1))", "return self.net(torch.cat([o, a], dim=-1))"), spiega=[
    ("return self.net(torch.cat(", "<code>torch.cat([o, a], dim=-1)</code> attacca osservazione e azione lungo l'ultima dimensione: "
     "da (B, 54) e (B, 2) a (B, 56). Prima o, poi a: una convenzione, ma da tenere uguale ovunque, perché i pesi salvati dipendono "
     "dall'ordine degli ingressi. Poi la fila di strati: esce (B, 1)."),
])
prova("""import torch
from sac import QNet
torch.manual_seed(0)
q = QNet(obs_dim=54, act_dim=2)
print(q)
print("parametri:", sum(p.numel() for p in q.parameters()))
o, a = torch.randn(4, 54), torch.rand(4, 2) * 2 - 1
print(q(o, a))""", nota="""<code>print(q)</code> mostra la fila di strati. I parametri: 56·256 + 256 + 256·256 + 256 + 256 + 1 =
80 641 numeri, tutti da imparare. Quattro coppie (o, a) danno quattro voti: per ora numeri a caso vicini a zero, perché la rete non sa
ancora niente.""")
verifica(9)
t("""<p><b>Cosa hai adesso.</b> Il giudice. Il prossimo è il giocatore, la rete più delicata del SAC.</p>
<pre class="cmd">git add -A && git commit -m "Livello 9: critic"</pre>""")

# =====================================================================================================================
cap("actor", "10", "L'actor: una nuvola, una pescata, la tanh", "la gaussiana, il trucco della riparametrizzazione, lo "
    "schiacciamento e la sua correzione", corto="Actor")
t("""
<p><b>Dove siamo.</b> Memoria e giudice ci sono. <b>Cosa fai.</b> L'actor, in tre metodi. È il pezzo con più matematica: un'idea alla
volta, e ogni idea con la sua prova.</p>
<p><b>Dalla carta al codice.</b> Sulla carta π(·|s) è la nuvola: per ognuna delle due azioni una gaussiana, con centro μ e
larghezza σ, tutte e due funzione dell'osservazione. Nel codice è la classe <code>Actor</code>, in tre metodi che seguono proprio
quest'ordine:</p>
<ol>
<li><code>__init__</code>: i pezzi della rete. Un corpo comune e due «teste», una per μ e una per log σ.</li>
<li><code>forward</code>: dall'osservazione ai parametri della nuvola, (μ, log σ).</li>
<li><code>sample</code>: dalla nuvola a una pescata. Restituisce tre cose: l'azione pescata, la sua log π, e il centro della
nuvola.</li>
</ol>
<p>Quelle tre uscite sono tutto ciò che le equazioni chiedono all'actor. La stessa <code>sample</code> serve in quattro posti:</p>
<div class="tabw"><table class="tab">
<tr><th>chiamata</th><th>nella teoria</th><th>dove</th></tr>
<tr><td><code>sample(o2)</code>: azione e log π</td><td>a' e log π(a'|s'), nella y</td><td>livello 12, senza gradiente</td></tr>
<tr><td><code>sample(o)</code>: azione e log π</td><td>ã e log π(ã|s), in L_π e L_α</td><td>livello 13, con gradiente</td></tr>
<tr><td><code>sample(o)</code>: azione</td><td>l'azione giocata nell'ambiente</td><td><code>act</code>, livello 11</td></tr>
<tr><td><code>sample(o)</code>: centro</td><td>l'azione senza esplorare</td><td><code>act</code> in valutazione</td></tr>
</table></div>
<h3>1. Il corpo, le due teste, la scala dell'azione</h3>""")
scrivi(Q, K(Q, "TODO: super().__init__(); corpo, due teste", 'LIVELLO 10: Actor.__init__")'),
       SR(Q, "super().__init__()", 'self.register_buffer("bias"', dopo="class Actor(nn.Module):"), spiega=[
    ("super().__init__()", "Come nel critic."),
    ("self.body = nn.Sequential(", "Il corpo: 54 → 256 → 256, con le ReLU. Lo stesso calcolo serve a tutte e due le teste."),
    ("self.mu = nn.Linear(hidden, act_dim)", "La testa del centro: 256 → 2."),
    ("self.log_std = nn.Linear(hidden, act_dim)", "La testa della larghezza: 256 → 2. Dà il <b>logaritmo</b> di σ, non σ: log σ può "
     "essere qualunque numero, e σ = e^(log σ) è sempre positivo."),
    ('self.register_buffer("scale"', "La mezza ampiezza dello spazio delle azioni, (alto − basso)/2: per noi 1, per Pendulum 2. "
     "<code>register_buffer</code> la rende parte della rete (finisce nei pesi salvati) senza essere un parametro da imparare."),
    ('self.register_buffer("bias"', "Il centro dello spazio, (alto + basso)/2: per noi 0."),
])
t("<h3>2. I parametri della nuvola</h3>")
scrivi(Q, K(Q, "TODO: (mu, log_std) con log_std limitato", 'LIVELLO 10: Actor.forward")'),
       SR(Q, "h = self.body(o)", "return self.mu(h), torch.clamp(self.log_std(h)"), spiega=[
    ("h = self.body(o)", "Il corpo: da (B, 54) a (B, 256)."),
    ("return self.mu(h), torch.clamp(", "Le due teste. log σ è tagliato fra −5 e 2, cioè σ fra 0.007 e 7.4: sotto, la log-probabilità "
     "esplode (una nuvola larga zero ha densità infinita); sopra, l'azione è solo rumore."),
])
verifica("10a")
t("""<h3>3. Pescare con il gradiente</h3>
<p>L'actor impara spostando μ e σ in modo che le azioni pescate abbiano un voto alto. Perché il gradiente del voto arrivi fino a μ e σ,
la pescata va scritta come <code>u = μ + σ·ε</code>, con ε pescato da una gaussiana standard che non dipende da niente: il caso sta
tutto in ε, e u è una funzione liscia di μ e σ. È il <i>trucco della riparametrizzazione</i>, e <code>rsample()</code> fa esattamente
questo. <code>sample()</code> invece pesca e basta, e il gradiente si ferma lì.</p>""")
prova("""import torch
mu = torch.zeros(1, requires_grad=True)
nuvola = torch.distributions.Normal(mu, torch.ones(1))
print("rsample tiene il gradiente:", nuvola.rsample().requires_grad)
print("sample  tiene il gradiente:", nuvola.sample().requires_grad)""")
t("""<h3>4. Schiacciare, e correggere la probabilità</h3>
<p>u può essere qualunque numero, l'azione deve stare in [−1, 1]: si schiaccia con <code>a = tanh(u)·scale + bias</code>. Ma
schiacciare cambia la densità: dove la tanh comprime, la probabilità si ammucchia. La formula del cambio di variabile dice di
quanto, perché da/du = scale·(1 − tanh²(u)):</p>
<div class="eq">log π(a) = log N(u; μ, σ) − log( scale·(1 − tanh²(u)) )</div>
<p>Si vede con un conto: con μ = 0 e σ = 1, l'area sotto la densità delle azioni su (−1, 1) deve fare 1. Senza correzione non fa 1.</p>""")
prova("""import torch
n = torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
a = torch.linspace(-0.9999, 0.9999, 200001)
u = torch.atanh(a)
senza = n.log_prob(u).exp()
con = (n.log_prob(u) - torch.log(1 - a ** 2)).exp()
print("area senza correzione:", round(torch.trapezoid(senza, a).item(), 3))
print("area con la correzione:", round(torch.trapezoid(con, a).item(), 3))""", nota="""Senza correzione la «probabilità totale»
sarebbe 0.61: il SAC userebbe un'entropia sbagliata, e sbagliata soprattutto vicino ai bordi, dove la tanh comprime di più. Con la
correzione fa 1 (a meno del pezzetto di coda oltre ±0.9999).""")
t("<h3>5. sample, tutto insieme</h3>")
scrivi(Q, K(Q, "TODO: (a, logp, a_det)", 'LIVELLO 10: Actor.sample")'),
       SR(Q, "mu, log_std = self(o)", "return a, logp, a_det"), spiega=[
    ("mu, log_std = self(o)", "I parametri della nuvola. <code>self(o)</code> chiama <code>forward(o)</code>."),
    ("normal = torch.distributions.Normal(", "La nuvola: una gaussiana per ogni azione di ogni riga del mucchio, con σ = e^(log σ)."),
    ("u = normal.rsample()", "La pescata con il gradiente: u = μ + σ·ε."),
    ("y = torch.tanh(u)", "Schiacciata in (−1, 1)."),
    ("a = y * self.scale + self.bias", "Portata nello spazio delle azioni (per noi resta uguale)."),
    ("logp = normal.log_prob(u) - torch.log(", "La log-probabilità di ogni componente, corretta per la tanh. Il <code>+ 1e-6</code> "
     "evita il logaritmo di zero quando la tanh satura a ±1."),
    ("logp = logp.sum(dim=-1, keepdim=True)", "Le due azioni sono pescate indipendenti: la log-probabilità della coppia è la somma "
     "delle due. <code>keepdim=True</code> tiene la forma (B, 1), come i voti dei critic."),
    ("a_det = torch.tanh(mu) * self.scale", "Il centro della nuvola, schiacciato: l'azione da usare quando non si esplora."),
    ("return a, logp, a_det", "Le tre cose."),
])
prova("""import numpy as np
import torch
from sac import Actor
torch.manual_seed(0)
pi = Actor(54, 2, np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
print("scale", pi.scale, " bias", pi.bias)
o = torch.randn(3, 54)
a, logp, a_det = pi.sample(o)
print("a     ", a.detach().numpy().round(3).tolist(), a.shape)
print("logp  ", logp.detach().numpy().round(3).tolist(), logp.shape)
print("a_det ", a_det.detach().numpy().round(3).tolist())
print("a ha il gradiente:", a.requires_grad)""", nota="""Tre osservazioni, tre coppie di azioni pescate dentro [−1, 1], tre
log-probabilità in colonna. All'inizio la nuvola è larga (σ circa 1) e il centro è vicino a zero: l'actor nuovo esplora tutto lo
spazio.""")
verifica(10)
t("""<p><b>Cosa hai adesso.</b> Il giocatore, con la sua nuvola. Adesso si mettono insieme i pezzi.</p>
<pre class="cmd">git add -A && git commit -m "Livello 10: actor"</pre>""")

# =====================================================================================================================
cap("agente", "11", "L'agente: cinque reti, tre ottimizzatori, la temperatura", "il costruttore di SAC, alpha, e act: la funzione "
    "che gioca", corto="Agente")
t("""<p><b>Dove siamo.</b> Hai le tre classi. <b>Cosa fai.</b> Il costruttore dell'agente crea gli oggetti della seconda tabella della
<a href="#sac-mappa">mappa</a>, poi i due metodi più corti.</p>
<p><b>Perché cinque reti e tre ottimizzatori.</b> I numeri vengono dalle equazioni, con una regola sola: <i>ogni loss ha il suo
ottimizzatore, e ogni ottimizzatore tocca solo i parametri che gli dai</i>.</p>
<ul>
<li>Le loss sono tre (L_Q, L_π, L_α): quindi <b>tre ottimizzatori</b>.</li>
<li>Le reti che imparano con una loss sono tre: l'actor e i due critic. I due critic stanno nella stessa loss, L_Q, quindi
condividono un ottimizzatore.</li>
<li>Le reti che non imparano con una loss sono due: i target. Nessun ottimizzatore; li muove il soft update.</li>
<li>Più log α: non è una rete, è un numero, ma ha il suo ottimizzatore.</li>
</ul>
<div class="tabw"><table class="tab">
<tr><th>oggetto</th><th>quanti numeri</th><th>lo muove</th><th>con la loss</th></tr>
<tr><td><code>actor</code></td><td>80 900</td><td><code>pi_opt</code>, passo 3e-4</td><td>L_π</td></tr>
<tr><td><code>q1</code>, <code>q2</code></td><td>80 641 ciascuno</td><td><code>q_opt</code>, passo 1e-3</td><td>L_Q</td></tr>
<tr><td><code>q1_t</code>, <code>q2_t</code></td><td>80 641 ciascuno</td><td>il soft update</td><td>nessuna</td></tr>
<tr><td><code>log_alpha</code></td><td>1</td><td><code>a_opt</code>, passo 1e-3</td><td>L_α</td></tr>
</table></div>
<p>La regola ha una conseguenza che la teoria dava per scontata. In L_π il gradiente arriva anche ai pesi dei critic, perché passa
attraverso di loro; ma <code>pi_opt.step()</code> sposta solo l'actor. È così che «i critic restano fermi» diventa vero nel
codice.</p>
<h3>1. Le tre reti che si allenano</h3>""")
scrivi(Q, K(Q, "TODO: actor, q1, q2, q1_t, q2_t (senza gradiente)", 'LIVELLO 11: SAC.__init__")'),
       SR(Q, "self.actor = Actor(obs_dim, act_dim, act_low, act_high, hidden)", "self.q2 = QNet(obs_dim, act_dim, hidden)"), spiega=[
    ("self.actor = Actor(", "Il giocatore."),
    ("self.q1 = QNet(", "Il primo critic..."),
    ("self.q2 = QNet(", "...e il secondo: stessa forma, ma pesi iniziali diversi (ogni <code>QNet</code> nasce con pesi a caso). È "
     "questo che rende le due stime indipendenti."),
])
t("<h3>2. Le due copie lente</h3>")
scrivi(Q, SR(Q, "self.q2 = QNet(obs_dim, act_dim, hidden)", "self.q2 = QNet(obs_dim, act_dim, hidden)"),
       SR(Q, "self.q2 = QNet(obs_dim, act_dim, hidden)", "p.requires_grad_(False)"), spiega=[
    ("self.q1_t = copy.deepcopy(self.q1)", "Il target del primo critic: una copia <b>vera</b>, con pesi suoi. All'inizio identica a "
     "q1. Con <code>self.q1_t = self.q1</code> avresti un secondo nome per la stessa rete, e il target non sarebbe affatto lento."),
    ("self.q2_t = copy.deepcopy(self.q2)", "Lo stesso per il secondo."),
    ("for p in list(self.q1_t.parameters())", "Per ogni parametro dei due target..."),
    ("p.requires_grad_(False)", "...niente gradiente: i target non si allenano mai con una loss, li cambia solo il soft update "
     "(livello 14). Così PyTorch non spreca tempo a calcolare gradienti che nessuno userebbe."),
])
t("""<h3>3. Gli ottimizzatori</h3>
<p>Un ottimizzatore cambia dei parametri seguendo i loro gradienti. Adam è la versione standard: per ogni parametro adatta da solo
la grandezza del passo. Si costruisce dicendogli <b>quali</b> parametri può toccare.</p>""")
scrivi(Q, SR(Q, "p.requires_grad_(False)", "p.requires_grad_(False)"),
       SR(Q, "p.requires_grad_(False)", "self.pi_opt = torch.optim.Adam("), spiega=[
    ("self.q_opt = torch.optim.Adam(", "Un ottimizzatore solo per i due critic: la loss L_Q è una somma di due termini, uno per "
     "critic, e un passo li aggiorna tutti e due. <code>list(...) + list(...)</code> mette in un'unica lista i parametri di q1 e di "
     "q2. Passo 1e-3."),
    ("self.pi_opt = torch.optim.Adam(", "Quello dell'actor, con un passo più piccolo, 3e-4: l'actor insegue i critic, ed è meglio che "
     "si muova più piano di loro."),
])
t("""<h3>4. La temperatura</h3>
<p>α deve essere positivo. Il trucco è lo stesso di σ: si impara <b>log α</b>, che può essere qualunque numero, e si usa α = e^(log α).
L'obiettivo di entropia è −2, cioè meno il numero di azioni: la regola empirica dell'articolo del SAC.</p>
<p>α compare in due ruoli diversi, e il codice li tiene separati. In L_Q e in L_π è un <b>peso fisso</b>: durante quei passi α non
deve cambiare. In L_α è <b>la cosa che si muove</b>. Per questo ci saranno due modi di leggerlo: il tensore <code>log_alpha</code>,
con il gradiente, solo in L_α; e il numero <code>alpha</code> (punto 5), senza gradiente, in tutte le altre loss.</p>""")
scrivi(Q, SR(Q, "self.pi_opt = torch.optim.Adam(", "self.pi_opt = torch.optim.Adam("),
       SR(Q, "self.pi_opt = torch.optim.Adam(", "self.gamma, self.rho = gamma, rho"), spiega=[
    ("self.log_alpha = torch.zeros(1, requires_grad=True)", "log α parte da 0, quindi α parte da 1. <code>requires_grad=True</code>: è "
     "un numero da imparare, anche se non sta in una rete."),
    ("self.a_opt = torch.optim.Adam([self.log_alpha]", "Il suo ottimizzatore, che tocca solo lui."),
    ("self.target_entropy = -float(act_dim)", "L'obiettivo di entropia H̄ = −2."),
    ("self.gamma, self.rho = gamma, rho", "Lo sconto delle reward future (0.99) e la velocità dei target (0.005)."),
])
t("<h3>5. α come numero</h3>")
scrivi(Q, K(Q, "TODO: exp(log_alpha) come numero", 'LIVELLO 11: SAC.alpha")'),
       SR(Q, "return self.log_alpha.exp().item()", "return self.log_alpha.exp().item()"), spiega=[
    ("return self.log_alpha.exp().item()", "e^(log α), e <code>.item()</code> lo trasforma in un numero Python: chi usa "
     "<code>agent.alpha</code> in una loss lo tratta come una costante, senza gradiente verso log α. È proprio quello che serve nelle "
     "loss dei critic e dell'actor."),
])
verifica("11a")
t("<h3>6. Giocare: act</h3>")
scrivi(Q, K(Q, "TODO: osservazione -> tensore", 'LIVELLO 11: SAC.act")'),
       SR(Q, "o = torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)", "return (a_det if deterministic else a)[0].numpy()"),
       spiega=[
    ("o = torch.as_tensor(", "L'osservazione arriva dall'ambiente come array numpy di 54 numeri: diventa un tensore float32, e "
     "<code>unsqueeze(0)</code> gli aggiunge la dimensione del mucchio, (54,) → (1, 54). Le reti vogliono sempre un mucchio, anche "
     "di una riga sola."),
    ("a, _, a_det = self.actor.sample(o)", "Una pescata. La log-probabilità non serve: si butta in <code>_</code>."),
    ("return (a_det if deterministic else a)[0].numpy()", "In training l'azione pescata, in valutazione il centro della nuvola. "
     "<code>[0]</code> toglie la dimensione del mucchio, <code>.numpy()</code> la riporta a numpy per l'ambiente. Funziona perché "
     "sopra c'è <code>@torch.no_grad()</code>: un tensore con il gradiente non si può convertire così."),
])
prova("""import numpy as np
import torch
from sac import SAC
torch.manual_seed(0)
ag = SAC(54, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))
o = np.random.default_rng(0).standard_normal(54).astype(np.float32)
print("alpha", ag.alpha, " target_entropy", ag.target_entropy)
print("pescate:     ", ag.act(o), ag.act(o))
print("al centro:   ", ag.act(o, deterministic=True), ag.act(o, deterministic=True))
print("q1_t è una copia di q1:", ag.q1_t is not ag.q1, all(torch.equal(p, pt) for p, pt in zip(ag.q1.parameters(), ag.q1_t.parameters())))""",
      nota="""Due pescate sulla stessa osservazione danno azioni diverse (si esplora); al centro della nuvola, sempre la stessa. I
target sono oggetti diversi dai critic, con pesi uguali all'inizio.""")
verifica(11)
t("""<p><b>Cosa hai adesso.</b> Un agente che sa giocare, ma non ancora imparare. Le prossime tre lezioni sono le tre loss.</p>
<pre class="cmd">git add -A && git commit -m "Livello 11: agente e act"</pre>""")

# =====================================================================================================================
cap("loss-critic", "12", "La loss dei critic", "il voto giusto senza gradiente, l'errore quadratico, i tre tempi di un passo "
    "PyTorch", corto="Loss Q")
t("""
<p><b>Dove siamo.</b> L'agente gioca. <b>Cosa fai.</b> Il primo metodo che impara: un passo dei critic, dal mucchio al passo di Adam. Sono
le prime due righe della tabella delle equazioni (costruite nella <a href="#sac-mappa">mappa</a>, passi 3–5).</p>
<div class="eq">y = r + γ·(1 − d)·[ min(Q1_t(s', a'), Q2_t(s', a')) − α·log π(a'|s') ]        a' pescata dall'actor in s'
L_Q = media (Q1(s, a) − y)² + media (Q2(s, a) − y)²</div>
<p><b>y a parole.</b> Quanto vale aver fatto a in s? La reward che hai preso adesso, più il valore di dove sei arrivato, scontato di γ.
Il valore di dove sei arrivato è il voto dei target per l'azione che l'actor farebbe <b>adesso</b> in s' (il più prudente dei due),
più il premio di entropia per quella scelta (−α·log π è grande quando l'azione era poco probabile, cioè la nuvola era larga).</p>
<ul>
<li><b>Perché a' si pesca adesso, e non si usa l'azione registrata.</b> La memoria contiene azioni di actor vecchi; il critic deve
votare l'actor di oggi. È questo che rende il SAC off-policy.</li>
<li><b>Perché (1 − d).</b> Se l'episodio è terminato, dopo non c'è niente: y = r. Nel nostro ambiente d è sempre 0 (terminated è
sempre falso), e la fine per tempo non entra qui: il futuro c'era.</li>
<li><b>Perché senza gradiente.</b> y è il bersaglio, un'etichetta: la loss deve spostare Q verso y, non y verso Q.</li>
</ul>
<p><b>Dalla carta al codice.</b> Ogni simbolo della formula ha il suo nome nel codice. Tutti sono tensori con 256 righe, una per riga
del mucchio: la formula si scrive una volta e vale per tutte le righe insieme.</p>
<div class="tabw"><table class="tab">
<tr><th>sulla carta</th><th>nel codice</th><th>forma</th></tr>
<tr><td>s, a, r, s', d</td><td><code>o, a, r, o2, d</code> (dal mucchio)</td><td>(256, 54), (256, 2), (256, 1), (256, 54), (256, 1)</td></tr>
<tr><td>a', log π(a'|s')</td><td><code>a2, logp2 = self.actor.sample(o2)</code></td><td>(256, 2), (256, 1)</td></tr>
<tr><td>min(Q1_t(s', a'), Q2_t(s', a'))</td><td><code>torch.min(self.q1_t(o2, a2), self.q2_t(o2, a2))</code></td><td>(256, 1)</td></tr>
<tr><td>α, γ</td><td><code>self.alpha</code>, <code>self.gamma</code></td><td>numeri</td></tr>
<tr><td>y</td><td><code>y</code></td><td>(256, 1)</td></tr>
<tr><td>media (Q1(s, a) − y)²</td><td><code>F.mse_loss(self.q1(o, a), y)</code></td><td>un numero</td></tr>
</table></div>
<p>Il codice ha due parti, nello stesso ordine del flusso: prima l'etichetta (senza gradiente), poi l'errore e il passo.</p>
<h3>1. Il voto giusto</h3>""")
scrivi(Q, K(Q, "TODO: voto giusto senza gradiente", 'LIVELLO 12: SAC.aggiorna_critic")'),
       SR(Q, "with torch.no_grad():", "y = r + self.gamma * (1.0 - d) * q_next", dopo="def aggiorna_critic"), spiega=[
    ("with torch.no_grad():", "Tutto quello che sta dentro questo blocco non tiene i gradienti."),
    ("a2, logp2, _ = self.actor.sample(o2)", "Per ogni s' del mucchio, un'azione pescata adesso dall'actor, con la sua "
     "log-probabilità."),
    ("q_next = torch.min(", "Il voto dei due target per (s', a'), il più basso dei due, meno α·log π. Forma (256, 1)."),
    ("y = r + self.gamma * (1.0 - d) * q_next", "Il voto giusto. r, d e q_next sono tutti (256, 1): per questo le tabelle della "
     "memoria hanno una colonna sola."),
])
t("""<h3>2. L'errore e un passo</h3>
<p>Ogni aggiornamento in PyTorch ha tre tempi, sempre gli stessi: <code>zero_grad()</code> azzera i gradienti rimasti dal passo prima
(PyTorch li <i>somma</i>, non li sostituisce); <code>backward()</code> calcola il gradiente della loss per ogni parametro;
<code>step()</code> sposta i parametri.</p>""")
scrivi(Q, SR(Q, "y = r + self.gamma * (1.0 - d) * q_next", "y = r + self.gamma * (1.0 - d) * q_next"),
       SR(Q, "y = r + self.gamma * (1.0 - d) * q_next", "return loss.item()", dopo="def aggiorna_critic"), spiega=[
    ("loss = F.mse_loss(self.q1(o, a), y)", "L_Q: l'errore quadratico medio di q1 rispetto a y, più quello di q2. Qui il gradiente "
     "c'è: arriva ai pesi di q1 e q2."),
    ("self.q_opt.zero_grad()", "Primo tempo: gradienti a zero."),
    ("loss.backward()", "Secondo tempo: i gradienti."),
    ("self.q_opt.step()", "Terzo tempo: un passo di Adam sui parametri di q1 e q2, e solo su quelli."),
    ("return loss.item()", "La loss come numero, per il registro del training."),
])
prova("""import numpy as np
import torch
from sac import SAC
torch.manual_seed(0)
ag = SAC(5, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))
g = torch.Generator().manual_seed(3)
o, a, r = torch.randn(64, 5, generator=g), torch.rand(64, 2, generator=g) * 2 - 1, torch.randn(64, 1, generator=g)
o2, d = torch.randn(64, 5, generator=g), torch.zeros(64, 1)
t0 = [p.clone() for p in ag.q1_t.parameters()]
for k in range(301):
    loss = ag.aggiorna_critic(o, a, r, o2, d)
    if k % 100 == 0:
        print(f"passo {k:3d}: loss {loss:.4f}")
print("i target sono fermi:", all(torch.equal(x, y) for x, y in zip(t0, ag.q1_t.parameters())))""",
      nota="""Un mucchio finto di 64 righe, sempre lo stesso, e 300 aggiornamenti: la loss scende, i critic imparano a dare a
quelle coppie il voto giusto. I target non si sono mossi: li cambia solo il soft update. (La loss non va a zero: y contiene una pescata
nuova a ogni passo.)""")
verifica(12)
t("""<p><b>Cosa hai adesso.</b> I critic imparano. Adesso l'actor, che impara dai critic.</p>
<pre class="cmd">git add -A && git commit -m "Livello 12: loss dei critic"</pre>""")

# =====================================================================================================================
cap("loss-actor", "13", "La loss dell'actor e della temperatura", "cercare azioni con un voto alto restando curiosi; e il "
    "termostato dell'entropia", corto="Loss π, α")
t("""
<p><b>Dove siamo.</b> I critic imparano. <b>Cosa fai.</b> La terza e la quarta riga della tabella (costruite nella <a href="#sac-mappa">mappa</a>, passi 6–7).</p>
<div class="eq">L_π = media [ α·log π(ã|s) − min(Q1(s, ã), Q2(s, ã)) ]        ã pescata con rsample
L_α = − media [ log α · (log π(ã|s) + H̄) ]</div>
<p><b>L'actor.</b> Rendere piccola L_π vuol dire due cose insieme: azioni con un voto alto (−Q piccolo) e nuvole larghe (log π piccolo,
cioè entropia alta), pesate da α. Il gradiente passa dai critic, attraverso ã (ecco perché serve <code>rsample</code>), fino ai pesi
dell'actor: i critic dicono all'actor in che direzione spostare le azioni. I critic qui non cambiano: l'ottimizzatore dell'actor
tocca solo l'actor.</p>
<p><b>La temperatura, un termostato.</b> Come al passo 7 della mappa: la regola che vogliamo è un controllo integrale,
log α ← log α + lr·(H̄ − Ĥ), e L_α è la retta in log α la cui pendenza dà proprio quella regola. Se l'entropia è sotto l'obiettivo,
log α <b>sale</b>: la curiosità vale di più e la nuvola si allarga. Se è sopra, α scende.</p>
<p><b>Dalla carta al codice.</b></p>
<div class="tabw"><table class="tab">
<tr><th>sulla carta</th><th>nel codice</th><th>nota</th></tr>
<tr><td>ã, log π(ã|s)</td><td><code>a, logp, _ = self.actor.sample(o)</code></td><td>con il gradiente: una pescata per riga</td></tr>
<tr><td>min(Q1(s, ã), Q2(s, ã))</td><td><code>torch.min(self.q1(o, a), self.q2(o, a))</code></td><td>i critic, non i target</td></tr>
<tr><td>α (in L_π)</td><td><code>self.alpha</code></td><td>un numero: peso fisso</td></tr>
<tr><td>media [ … ] sulle 256 righe</td><td><code>( … ).mean()</code></td><td>la media sugli stati</td></tr>
<tr><td>log α (in L_α)</td><td><code>self.log_alpha</code></td><td>il tensore: la cosa che si muove</td></tr>
<tr><td>log π staccato</td><td><code>logp.detach()</code></td><td>L_α non deve muovere l'actor</td></tr>
<tr><td>H̄</td><td><code>self.target_entropy</code></td><td>−2</td></tr>
</table></div>
<p>Le due loss usano la <b>stessa</b> pescata: prima l'actor, con un passo di <code>pi_opt</code>; poi la temperatura, con un passo
di <code>a_opt</code>.</p>
<h3>1. L'actor</h3>""")
scrivi(Q, K(Q, "TODO: loss dell'actor, un passo; loss di alpha", 'LIVELLO 13: SAC.aggiorna_actor_e_alpha")'),
       SR(Q, "a, logp, _ = self.actor.sample(o)", "self.pi_opt.step()"), spiega=[
    ("a, logp, _ = self.actor.sample(o)", "Azioni nuove per le osservazioni del mucchio, pescate con il gradiente, e la loro "
     "log-probabilità."),
    ("q = torch.min(self.q1(o, a), self.q2(o, a))", "Il voto dei critic (non dei target), il più prudente dei due."),
    ("loss_pi = (self.alpha * logp - q).mean()", "L_π. <code>self.alpha</code> è un numero (la proprietà del livello 11): qui α "
     "è una costante."),
    ("self.pi_opt.zero_grad()", "I tre tempi, con l'ottimizzatore dell'actor..."),
    ("loss_pi.backward()", "...il gradiente arriva ai pesi dell'actor passando dai critic (anche i critic ricevono un gradiente, ma "
     "<code>aggiorna_critic</code> lo azzera con <code>zero_grad</code> prima di usarlo)..."),
    ("self.pi_opt.step()", "...e si sposta solo l'actor."),
])
t("<h3>2. La temperatura</h3>")
scrivi(Q, SR(Q, "self.pi_opt.step()", "self.pi_opt.step()"),
       SR(Q, "self.pi_opt.step()", "return loss_pi.item(), self.alpha"), spiega=[
    ("loss_alpha = -(self.log_alpha * (logp.detach()", "L_α. <code>logp.detach()</code> stacca la log-probabilità dal grafo: questa "
     "loss deve cambiare solo log α, non l'actor."),
    ("self.a_opt.zero_grad()", "I tre tempi, con l'ottimizzatore di α..."),
    ("loss_alpha.backward()", "...il gradiente di log α..."),
    ("self.a_opt.step()", "...e un passo."),
    ("return loss_pi.item(), self.alpha", "La loss dell'actor e la temperatura <b>dopo</b> il passo, per il registro."),
])
prova("""import numpy as np
import torch
from sac import SAC
torch.manual_seed(0)
ag = SAC(5, 2, np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))
o = torch.randn(256, 5, generator=torch.Generator().manual_seed(3))
for k in range(1501):
    loss_pi, alpha = ag.aggiorna_actor_e_alpha(o)
    if k % 300 == 0:
        with torch.no_grad():
            _, logp, _ = ag.actor.sample(o)
        print(f"passo {k:4d}: alpha {alpha:.3f}   entropia stimata {-logp.mean().item():+.2f}   (obiettivo -2)")""",
      nota="""Il termostato al lavoro, con critic che non imparano (qui non chiamiamo <code>aggiorna_critic</code>): la nuvola è
larga, l'entropia (+1.4) è sopra l'obiettivo (−2) e α scende. Adam sposta log α di circa 0.001 a passo (il suo passo di
apprendimento): in 300 passi α si moltiplica per e^(−0.3) ≈ 0.74, come nelle righe stampate. Quando le reward vere arrivano, è l'equilibrio fra i due termini di L_π a
decidere quanto la nuvola si stringe.""")
verifica(13)
t("""<p><b>Cosa hai adesso.</b> Le tre loss: quattro delle cinque equazioni della mappa sono codice. Manca la quinta, la più corta.</p>
<pre class="cmd">git add -A && git commit -m "Livello 13: loss dell'actor e di alpha"</pre>""")

# =====================================================================================================================
cap("target", "14", "Target, update, salvataggio", "i gemelli lenti, l'ordine di un aggiornamento, i pesi su disco",
    corto="Target")
t("""<p><b>Dove siamo.</b> Le loss ci sono. <b>Cosa fai.</b> L'ultima equazione e i tre metodi di servizio.</p>
<div class="eq">θ_t ← (1 − ρ)·θ_t + ρ·θ        ρ = 0.005</div>
<p>A ogni aggiornamento ogni peso dei target fa lo 0.5 % della strada verso il peso del suo critic: una media mobile, con una
memoria di circa 1/ρ = 200 aggiornamenti. Il bersaglio y si muove, ma piano. Sulla carta θ è «i pesi»; nel codice sono i tensori di
<code>net.parameters()</code>, e la formula si applica a ognuno, elemento per elemento.</p>
<p>Poi <code>update</code>, che mette in fila tutto il flusso: pesca, critic, actor e temperatura, target. È lo schema della mappa,
passo 9, e il ciclo di training lo chiamerà una volta per ogni passo di gioco, dopo i primi 10 000.</p>
<h3>1. Il soft update</h3>""")
scrivi(Q, K(Q, "TODO: soft update dei due target", 'LIVELLO 14: SAC.aggiorna_target")'),
       SR(Q, "for net, net_t in ((self.q1, self.q1_t), (self.q2, self.q2_t)):", "p_t.mul_(1.0 - self.rho).add_(self.rho * p)"),
       spiega=[
    ("for net, net_t in", "Le due coppie (critic, target)..."),
    ("for p, p_t in zip(net.parameters(), net_t.parameters()):", "...e per ognuna i parametri, a coppie: <code>zip</code> li "
     "accoppia nell'ordine, che è lo stesso perché le due reti hanno la stessa forma."),
    ("p_t.mul_(1.0 - self.rho).add_(self.rho * p)", "θ_t ← (1 − ρ)·θ_t + ρ·θ. Le operazioni con il trattino basso finale "
     "(<code>mul_</code>, <code>add_</code>) cambiano il tensore sul posto, senza crearne uno nuovo. Si può fare grazie al "
     "<code>@torch.no_grad()</code> sopra il metodo."),
])
t("<h3>2. update: l'algoritmo in cinque righe</h3>")
scrivi(Q, K(Q, "TODO: pesca, critic, actor e alpha, target", 'LIVELLO 14: SAC.update")'),
       SR(Q, "o, a, r, o2, d = buf.sample(batch_size)", "return loss_q, loss_pi, alpha"), spiega=[
    ("o, a, r, o2, d = buf.sample(batch_size)", "Un mucchio dalla memoria."),
    ("loss_q = self.aggiorna_critic(", "Prima i critic..."),
    ("loss_pi, alpha = self.aggiorna_actor_e_alpha(o)", "...poi l'actor, con i critic appena aggiornati, e la temperatura..."),
    ("self.aggiorna_target()", "...poi i target fanno il loro mezzo per cento di strada."),
    ("return loss_q, loss_pi, alpha", "Tre numeri per il registro."),
])
t("""<h3>3. Salvare e ricaricare</h3>
<p>Ogni rete ha un <code>state_dict()</code>: un dizionario nome del parametro → tensore. Si salva un dizionario di dizionari.</p>""")
scrivi(Q, K(Q, "TODO: torch.save di un dict con i pesi e log_alpha", 'LIVELLO 14: SAC.save")'),
       SR(Q, "torch.save(dict(actor=self.actor.state_dict()", "path)", dopo="def save(self, path):"), spiega=[
    (("torch.save(dict(actor=", "path)"), "Tutte e cinque le reti, e log α (staccato dal grafo con <code>detach</code>). Per usare "
     "l'actor basterebbe il suo; con tutto il resto puoi anche riprendere un training."),
])
scrivi(Q, K(Q, "TODO: il contrario di save", 'LIVELLO 14: SAC.load")'),
       SR(Q, "sd = torch.load(path)", 'self.log_alpha.copy_(sd["log_alpha"])'), spiega=[
    ("sd = torch.load(path)", "Il dizionario dal disco."),
    ('self.actor.load_state_dict(sd["actor"])', "I pesi dell'actor dentro l'actor che esiste già (stessa forma: stessi obs_dim, "
     "act_dim e hidden)."),
    ('for k in ("q1", "q2", "q1_t", "q2_t"):', "Per le quattro reti dei critic..."),
    ("getattr(self, k).load_state_dict(sd[k])", "...<code>getattr(self, \"q1\")</code> è <code>self.q1</code>: una riga sola per "
     "quattro reti."),
    ("with torch.no_grad():", "log α ha il gradiente acceso: per sovrascriverlo sul posto bisogna spegnerlo..."),
    ('self.log_alpha.copy_(sd["log_alpha"])', "...e copiarci dentro il valore salvato. Sul posto, perché <code>a_opt</code> tiene "
     "un riferimento proprio a questo tensore: con <code>self.log_alpha = ...</code> l'ottimizzatore continuerebbe a cambiare quello "
     "vecchio."),
])
prova("""import os
import tempfile
import numpy as np
import torch
from sac import SAC, ReplayBuffer
lim = (np.array([-1.0, -1.0], dtype=np.float32), np.array([1.0, 1.0], dtype=np.float32))
torch.manual_seed(0)
ag = SAC(5, 2, *lim)
buf = ReplayBuffer(5, 2, size=1000)
rng = np.random.default_rng(0)
for _ in range(300):
    buf.add(rng.standard_normal(5), rng.uniform(-1, 1, 2), rng.standard_normal(), rng.standard_normal(5), 0.0)
np.random.seed(0)
for k in range(3):
    print("update:", [round(x, 4) for x in ag.update(buf, batch_size=64)])
diff = max((p - pt).abs().max().item() for p, pt in zip(ag.q1.parameters(), ag.q1_t.parameters()))
print("distanza massima fra q1 e q1_t:", round(diff, 6))
with tempfile.TemporaryDirectory() as cart:
    ag.save(os.path.join(cart, "prova.pt"))
    ag2 = SAC(5, 2, *lim)
    ag2.load(os.path.join(cart, "prova.pt"))
o = rng.standard_normal(5).astype(np.float32)
print("stessa azione dopo load:", ag.act(o, True), ag2.act(o, True), " alpha", round(ag.alpha, 6), round(ag2.alpha, 6))""",
      nota="""Tre aggiornamenti completi; dopo tre soft update i target sono ancora vicinissimi ai critic. Un agente nuovo, caricato
dal file, gioca esattamente le stesse azioni e ha la stessa temperatura.""")
verifica(14)
t("""<p><b>Cosa hai adesso.</b> <code>sac.py</code> è finito: le cinque equazioni sono cinque metodi, e <code>update</code> le mette in
fila. Manca solo il ciclo che fa giocare l'agente nell'ambiente.</p>
<pre class="cmd">git add -A && git commit -m "Livello 14: target, update, salvataggio"</pre>""")
