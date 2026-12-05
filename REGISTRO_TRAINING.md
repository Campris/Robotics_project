# Registro dei training del SAC

Un tentativo per sezione: cosa e' cambiato, perche', dove stanno i file, come e' andata.
I pesi stanno in `out_sac/`, che non e' in git: ogni tentativo chiuso va copiato in una sua cartella.

---

## Tentativo 1 — 700 000 passi (3 dicembre 2026)

**Impostazioni**
- V_CONTACT 4 cm/s, passo dell'actor 10 ms (100 Hz), finestra di 50 errori (0.5 s)
- pesi della reward: W_ERR 1, W_OVER 1, W_OSC 0.1, **W_DA 0.1**, W_LOSS 10
- ritardo estratto a ogni episodio: lettura 0.3-1 ms + attuazione **1-10 ms** = **1.3-11 ms**
- `python train_sac.py --steps 700000` (circa 2 h 10 min, 258 episodi)

**File**: `out_sac/v4_700k_rit11_wda01/` (pesi `sac_ammettenza_v4.pt`, log, uscita del training, confronto)

**Risultati** (`confronto_sac.py`, 36 episodi: 3 pazienti x ritardi 2/6/10 ms x 4 casi di sussulti)
- e_rms medio: ammettenza 0.0670 N, SAC 0.0393 N (-41 %); SAC meglio in 36/36
- sopra massimo: 0.553 -> 0.267 N

**Problema trovato** (analisi del 4 dicembre, sul "sotto" massimo)
- Senza sussulti, a 10 ms, il picco sotto del SAC peggiora (+92 %, +28 %, +48 % sui tre pazienti).
- Quasi tutto viene dagli ultimi 0.3 s dell'episodio (26.7-27.0 s): la riga dura 25.9 s, la sonda si ferma
  in fondo e il SAC, contrastando il picco di fine riga con F_add, rimbalza. Contando solo la scansione
  (fino a 25.5 s) il SAC vince il picco sotto in 35 casi su 36; perde solo riposo max, 10 ms, senza sussulti
  (0.080 contro 0.071 N).
- Il difetto vero: il SAC aggiunge una piccola vibrazione a 7-13 Hz che cresce col ritardo. Parte veloce
  dell'errore (sopra ~10 Hz): ammettenza ~1.5 mN a tutti i ritardi; SAC 2.7 / 3.7 / 7.2 mN a 2 / 6 / 10 ms.
- Perche': l'actor vede la forza con ~20 ms di ritardo (10 del sensore + ~5 della media su 10 ms + ~5 del
  raccordo dell'azione); a 12 Hz e' un quarto di periodo, la correzione arriva a segno cambiato.
  Gli scatti dell'azione costavano pochissimo: con W_DA 0.1 circa l'1.5 % del costo dell'errore anche
  quando l'actor vibra. E 10 ms stava sul bordo del range di training (1.3-11 ms).

---

## Tentativo 2 — 700 000 passi (4 dicembre 2026)

**Due cambiamenti rispetto al tentativo 1, nient'altro:**
1. **W_DA da 0.1 a 1.0** (`sac_env.py`, riga 41): gli scatti dell'azione da un passo all'altro costano
   10 volte di piu'. Con l'actor tranquillo valgono ~2 % del costo dell'errore, quando vibra ~15 %.
   W_OSC resta 0.1 (il suo costo e' quasi tutto respiro e sussulti, che l'actor non puo' togliere).
2. **Ritardo di attuazione da 1-10 a 1-14 ms** (`ft_sensor.py`, `randomize_delay`): ritardo totale
   1.3-15 ms, cosi' 10 ms sta dentro il range e non sul bordo. Ogni valore da 2 a 14 ms esce ~7-8 %
   delle volte (1 e 15 ms raramente, per l'arrotondamento).

**Comando**: `python train_sac.py --steps 700000` (uscita in `out_sac/train_v4.out`)

**File**: `out_sac/v4_700k_rit15_wda1/` (pesi, log, uscita del training, `confronto.txt`, `confronto_sac.csv/png`,
`analisi_picchi.txt`). Training: 2 h 6 min, 258 episodi, finito il 4/12 alle 20:35.

**Cosa aspettarsi / cosa guardare**
- I ritorni NON si confrontano con il tentativo 1: la reward e' cambiata. Si confrontano e_rms, sopra, sotto.
- Con piu' ritardo nel training l'actor potrebbe diventare piu' prudente anche a 2 ms (nei training
  vecchi a 21 ms la F_add faceva oscillare l'anello).
- Il confronto: `python confronto_sac.py` (pesi nuovi);
  quelli del tentativo 1: `python confronto_sac.py --pesi out_sac/v4_700k_rit11_wda01/sac_ammettenza_v4.pt --out out_sac/vecchio`.
- Da guardare: il picco sotto a 10 ms, la vibrazione 7-13 Hz, e se il -41 % di e_rms regge.

**Nota**: la verifica del livello 6 (`studio_sac/verifica.py`, riga 241) controlla ancora W_DA = 0.1.

**Risultati** (stessi 36 episodi del tentativo 1, azione deterministica)

| | ammettenza | tentativo 1 | tentativo 2 |
|---|---|---|---|
| e_rms medio | 0.0670 N | 0.0393 N (-41.4 %) | 0.0394 N (-41.3 %) |
| episodi vinti (e_rms) | | 36/36 | 36/36 |
| sopra massimo | 0.553 N | 0.267 N | **0.216 N** |
| sotto massimo | 1.244 N | 1.175 N | **1.044 N** |
| e_rms a 2 / 6 / 10 ms | 0.0666 / 0.0670 / 0.0675 | 0.0398 / 0.0394 / 0.0386 | 0.0384 / 0.0391 / 0.0406 |
| e_rms senza sussulti / seme 1 / seme 7 / seme 9 | 0.0333 / 0.0601 / 0.1334 / 0.0413 | 0.0179 / 0.0220 / 0.0972 / 0.0200 | 0.0205 / 0.0251 / 0.0890 / 0.0229 |
| vibrazione (errore sopra ~10 Hz) a 2 / 6 / 10 ms | 1.4 / 1.5 / 1.6 mN | 2.7 / 3.7 / 7.2 mN | 2.3 / 2.9 / 5.0 mN |
| picco sotto vinto, solo scansione (< 25.5 s) | | 35/36 | **36/36** |
| picco sotto vinto, episodio intero | | 32/36 | 33/36 |

Lettura:
- Errore medio identico, ma distribuito diversamente: l'actor nuovo e' piu' prudente. Segue un po' meno
  bene nei casi calmi (senza sussulti 0.0179 -> 0.0205 N) e a 10 ms (0.0386 -> 0.0406 N), meglio nel
  sussulto grande (seme 7: da -27 % a -33 %) e a 2 ms.
- I picchi migliorano: sopra massimo -19 %, sotto massimo -11 %; durante la scansione il SAC vince ora il
  picco sotto in tutti i 36 casi.
- La vibrazione cala (-15 / -22 / -30 % a 2 / 6 / 10 ms) ma a 10 ms resta ~3 volte quella dell'ammettenza.
- NON risolto: il picco sotto di fine riga a 10 ms senza sussulti (episodio intero: 0.083 / 0.096 / 0.131 N
  su riposo min / medio / max, contro 0.071 dell'ammettenza). I due cambiamenti non toccano la fine riga:
  l'actor la vede solo negli ultimi ~100 passi su 2700 e l'episodio la taglia a meta'.
  Prossimo tentativo possibile: EPISODE_S da 27 a ~29 s, cosi' la frenata in fondo alla riga sta tutta
  dentro l'episodio.

---

## Tentativo 3 — 700 000 passi (4-5 dicembre 2026)

Un primo t3 con il solo ritardo ridotto e' stato fermato dopo pochi minuti: il confronto fuori dal training
(sotto) ha mostrato che il problema piu' grosso sono i pazienti contratti. Rilanciato con due cambiamenti
rispetto al tentativo 2:
1. **Ritardo di attuazione da 1-14 a 1-6 ms** (`ft_sensor.py`, `randomize_delay`), ritardo totale **1.3-7 ms**.
   Non e' un esperimento: il prof ritiene che nel reale il ritardo sia piu' basso, 14 ms e' troppo.
   Ogni valore da 2 a 6 ms esce ~16-21 % delle volte (7 ms ~3 %).
2. **Pazienti contratti nel training**: `P_CONTRACTED` da 0 a **0.25** (`tissue.py`): un episodio su quattro
   ha l'addome contratto, rigidezza uniforme estratta in `K_CONTRACTED_RANGE` = 1600-2200 N/m.

W_DA resta 1. **File**: `out_sac/v4_700k_rit7_contr25/` (pesi, log, uscita). Training: 2 h 6 min, 258 episodi.
Nota: con i contratti nel training, anche l'e_rms medio del registro non si confronta piu' con t1 e t2.

---

## Confronto fuori dal training (`confronto_attori.py`, 4 dicembre 2026)

Episodi diversi da quelli di `confronto_sac.py`: 6 pazienti (riposo min/medio/max, dentro il training;
**contratto 1600/1900/2200 N/m, fuori**: `K_CONTRACTED_RANGE` di `tissue.py`) x ritardi 2/4/6/10 ms x sussulti
0/6/8/10 (semi mai usati prima) = 96 episodi per politica. Risultati in `out_sac/confronto_attori/`.

**Ammettenza, t1, t2** (e_rms medio [N])

| paziente | ammettenza | t1 | t2 |
|---|---|---|---|
| riposo min / medio / max | 0.047 | 0.021 | 0.024 |
| contratto 1600 | 0.046 | 0.092 | 0.042 |
| contratto 1900 | 0.046 | 0.365 | 0.237 |
| contratto 2200 | 0.046 | 0.721 | 0.426 |

- A riposo, anche con sussulti mai visti, entrambi vincono 48/48 (t1 -55 %, t2 -49 %).
- Addome contratto: **l'actor fa oscillare l'anello**. Vibrazione (sopra ~10 Hz) fino a 0.44 N (t1) e 0.28 N (t2)
  a 2200 N/m, contro 0.003 N dell'ammettenza; sopra massimo ~2 N. Peggiora col ritardo
  (contratti, e_rms t2: 0.035 / 0.073 / 0.202 / 0.630 N a 2 / 4 / 6 / 10 ms). t1 vince 7/48, t2 21/48.
- Lettura: l'actor ha imparato un guadagno adatto a 410-1000 N/m; su un tessuto 2-3 volte piu' rigido lo stesso
  guadagno, piu' il ritardo, porta l'anello oltre il limite. W_DA = 1 (t2) aiuta ma non basta.
- Leva principale da qui: mettere pazienti contratti nel training (`P_CONTRACTED` in `tissue.py`, oggi 0).

**t3** (stessa griglia, `out_sac/confronto_attori/t3.csv`)

| errore RMS medio [N] | ammettenza | t1 | t2 | t3 |
|---|---|---|---|---|
| ritardi 2-6 ms, tutti i 6 pazienti | 0.0463 | 0.1230 | 0.0635 | **0.0174** |
| episodi vinti a 2-6 ms | | 43/72 | 57/72 | **72/72** |
| ritardo 10 ms | 0.0468 | 0.4590 | 0.3277 | 0.0705 |
| episodi vinti a 10 ms | | 12/24 | 12/24 | 8/24 |

- Dentro il suo training t3 e' il migliore ovunque: a riposo -66/-67 %, contratti -46/-66 % rispetto all'ammettenza,
  e batte anche t1 e t2 a riposo (0.0157 contro 0.0205 e 0.0238 N).
- Fuori dal suo training (10 ms) cede: tutte le 16 sconfitte sono a 10 ms. Le azioni diventano un on-off
  (scatti medi 1.03 contro 0.03 a 2-6 ms, F_add std 0.60 N), vibrazione 34 mN a riposo e 94 mN sui contratti.
- Lezione: l'actor generalizza ai sussulti mai visti, ma NON a ritardi e rigidezze fuori dal training.
  Il range del training deve coprire il ritardo reale (da misurare) con margine, e tutti i pazienti attesi.
- Rappresentazione grafica: artifact https://claude.ai/artifact/CrzHEhbbhuDojrT1rpe9eP

---

## Pazienti veri, ritardo basso (`confronto_pazienti_veri.py`, 5 dicembre 2026)

Rigidezze misurate in vivo da Remus et al. 2024 (Front. Bioeng. Biotechnol. 12:1384062, indentatore su 10 volontari),
**fuori dal training di tutti e tre gli actor**: muscoli rilassati, tratto iniziale, 240-340 N/m (sotto K_ANT_RANGE) e
muscoli attivati 1080-1430 N/m (nel buco fra 1000, massimo a riposo, e 1600, minimo dei contratti di t3).
5 pazienti x ritardi 1-9 ms x sussulti 0/15/17/30 (semi mai usati) = 180 episodi per politica.
Grafici e tabella in `out_sac/confronto_pazienti_veri/`. Metriche solo sulla scansione (< 25.5 s).

| ritardo | | ammettenza | t1 | t2 | t3 |
|---|---|---|---|---|---|
| 1-6 ms | errore RMS medio | 48.1 mN | 21.8 mN | 24.7 mN | **15.8 mN** |
| | vince l'errore / il picco sopra | | 119 / 120 su 120 | 120 / 116 su 120 | **120 / 120 su 120** |
| | picco sopra massimo | 330 mN | 193 mN | 234 mN | **130 mN** |
| 7 ms | errore RMS medio | 48.3 mN | 27.5 mN | 26.5 mN | **19.1 mN** |
| 8-9 ms | errore RMS medio | 48.3 mN | 35.9 mN | **29.2 mN** | 38.2 mN |
| | vince l'errore | | 29/40 | 37/40 | 30/40 |

- Fino a 6 ms t3 e' il migliore su tutti i pazienti, anche su rigidezze mai viste (-66/-68 %): **sulla rigidezza
  t3 generalizza**, sia sotto il range sia nel buco fra riposo e contratti.
- t1 e t2 vibrano gia' a 5 ms sui pazienti attivati (si vede nella traccia di forza); t1 a 8-9 ms sul paziente piu'
  rigido diventa peggio dell'ammettenza.
- **Sul ritardo t3 non generalizza**: il gomito e' a 7 ms, il bordo del suo training; a 8-9 ms il vantaggio cala a
  -6/-29 % e il picco sopra torna vicino a quello dell'ammettenza.
- Scelta dell'actor, una volta misurato il ritardo in laboratorio: fino a ~6 ms t3. Sopra, t2 NON e' un ripiego
  sicuro: a riposo va bene, ma sull'addome contratto fa oscillare l'anello (10 ms, 1900 N/m: 0.81 N contro 0.046
  dell'ammettenza). Meglio un nuovo training come t3, con il range di ritardo spostato sul valore misurato + margine.
- Rappresentazione grafica: sezione "Prova finale: pazienti veri" nella stessa dashboard
  (https://claude.ai/artifact/CrzHEhbbhuDojrT1rpe9eP); PNG in `out_sac/confronto_pazienti_veri/`.

---

## Ragionamenti dopo t3 e domande per il prof (5 dicembre 2026)

**Cosa e' cambiato davvero in t3.** Solo due cose rispetto a t2: ritardo 1.3-15 -> 1.3-7 ms e 25 % di pazienti
contratti. **W_DA e' rimasto 1.0** (`sac_env.py`, riga 41), come in t2; non e' mai stato portato a 1.25.
I pesi della reward di t3 sono quindi gli stessi di t2: W_ERR 1, W_OVER 1, W_OSC 0.1, W_DA 1, W_LOSS 10.

**Training piu' lungo?** In t3 il range delle rigidezze si e' allargato molto (da 410-1000 a 410-1000 + 1600-2200 N/m),
quindi il compito e' piu' difficile e i 700 000 passi potrebbero non bastare. Pero' i log non lo mostrano:
mediana di e_rms per sesti del training (azioni pescate a caso, quindi solo un indizio)

| passi | riposo | contratti |
|---|---|---|
| 2-116k | 0.0222 N | 0.0391 N |
| 118-232k | 0.0166 N | 0.0237 N |
| 234-348k | 0.0186 N | 0.0311 N |
| 351-464k | 0.0192 N | 0.0187 N |
| 467-580k | 0.0183 N | 0.0226 N |
| 583-699k | 0.0185 N | 0.0227 N |

La curva e' piatta da circa 200-350k passi (anche in t1 e t2). Tutti i difetti trovati finora vengono da cio'
che l'actor non ha visto (ritardi oltre il range), non da poco allenamento dentro il range.
Per saperlo davvero: salvare i pesi ogni 100k passi e provarli con l'azione deterministica (oggi si salva solo la fine).

**Proposta di prossimo training (t4)**, da decidere col prof:
1. rigidezze: tutte quelle misurate in vivo, **240-2200 N/m senza buchi** (Remus 2024 rilassato/attivato, Tran 2016
   riposo/Valsalva), al posto di riposo 410-1000 + contratti 1600-2200;
2. ritardo: quello misurato in laboratorio + margine (se resta sotto ~6 ms, il range di t3 va gia' bene);
3. durata: 1 milione di passi, con i pesi salvati ogni 100k per vedere dove smette di migliorare;
4. 2-3 semi, per separare l'effetto delle impostazioni dalla fortuna del singolo training.

**Domande per il prof**
- Ha senso allenare piu' a lungo (es. 1M passi) con tutto il range di rigidezze misurato, 240-2200 N/m?
- Qual e' il ritardo di attuazione reale del setup? Da li' dipende se t3 basta (fino a ~6 ms) o serve un t4.
- Quali rigidezze aspettarsi davvero sui pazienti (riposo, muscoli attivati, contrazione volontaria)?

---

## Baseline B x0.8 (5 dicembre 2026)

Fino a qui "ammettenza" voleva dire la **nominale**: azione (0, 0), B_d = B_nom = 2 sqrt(M_d K_HAT) = 12.25 Ns/m,
smorzamento critico (zeta = 1) rispetto a K_HAT = 750 N/m. Il livello 7 della guida pero' indica come avversario vero
il **miglior B costante, B x0.8** (azione costante (-1, 0), B_d = 9.80 Ns/m): "il SAC vale qualcosa solo se batte B x0.8".
Aggiunta come politica `amm08` in `confronto_attori.py` e `confronto_pazienti_veri.py` (classe `AzioneCostante`).

| errore RMS medio | B nominale | B x0.8 | t3 | t3 batte B x0.8 |
|---|---|---|---|---|
| pazienti veri, 1-6 ms | 48.1 mN | 39.0 mN | **15.8 mN** | 120/120 |
| pazienti veri, 7 ms | 48.3 mN | 39.1 mN | **19.1 mN** | 20/20 |
| pazienti veri, 8-9 ms | 48.3 mN | 39.2 mN | 38.2 mN | 26/40 |
| confronto_attori, 2-6 ms (riposo + contratti) | 46.3 mN | 37.6 mN | **17.4 mN** | 72/72 |
| confronto_attori, 10 ms | 46.8 mN | 77.6 mN | 70.5 mN | 7/24 |

- B x0.8 toglie il 19 % dell'errore alla nominale; t3 ne toglie il 60 % a B x0.8 fino a 7 ms: **il SAC batte anche il
  miglior B costante**, in tutti i 212 episodi sotto i 7 ms.
- Picco sopra: t3 meglio di B x0.8 in 70 episodi su 72 (scansione, 2-6 ms). Le due eccezioni sono contratto 2200 N/m
  con la raffica di sussulti (seme 10) a 4 e 6 ms: 318 e 249 mN contro 197 e 200 mN.
- A 10 ms sull'addome contratto 2200 N/m B x0.8 oscilla (275 mN di errore: e' il "muro" del livello 7); la nominale no.
- Le baseline restano piatte col ritardo fino a 9 ms: tutta la sensibilita' al ritardo e' dell'actor.

---

## Tentativo 4 — 1 000 000 passi (5 dicembre 2026)

Il training "definitivo" proposto sopra. **Un solo cambiamento di impostazioni rispetto a t3: i pazienti.**
1. **Tutti i pazienti misurati in vivo, 240-2200 N/m**: `randomize_profile` (`tissue.py`, tabella `PROFILI`) pesca
   a ogni episodio uno di quattro profili con la stessa probabilita', poi k_ant e k_lat nei suoi intervalli.
   Solo coppie anteriore/laterale misurate sullo stesso addome (niente pazienti inventati):

   | profilo | anteriore [N/m] | laterale [N/m] | fonte |
   |---|---|---|---|
   | riposo | 410-560 | 620-1000 | Tran 2016, Frontiers 2024 (come t1-t3) |
   | rilassato | 240-340 | 250-260 | Remus 2024, tratto iniziale (R1-R3 / R4-R5) |
   | attivato | 1390-1430 | 1080-1360 | Remus 2024, muscoli attivati (A1-A3 / A4-A5) |
   | contratto | 1600-2200, uniforme | = anteriore | Tran 2016, Valsalva (come t3) |

   I buchi rimasti (1000-1080 e 1430-1600 N/m) stanno fra due profili: t3 ha mostrato che una rigidezza circondata
   dal training si generalizza. Rispetto a t3 i tessuti rigidi passano dal 25 % al 50 % degli episodi.
   `randomize_patient` e `P_CONTRACTED` restano nel file (servono alla guida e a rifare t3), ma l'ambiente non li usa piu'.
2. Ritardo **invariato**, 1.3-7 ms, W_DA 1, reward e osservazione come t3: se t4 va diversamente, e' merito dei pazienti.
3. **1 000 000 passi**, pesi intermedi ogni 100 000 (`train_sac.py --keep-every`, file `sac_ammettenza_v4_<k>k.pt`),
   per vedere dove smette di migliorare. Nel registro del training c'e' la colonna `profilo` (0-3; -1 = fissato a mano).
4. **Un seme solo** (0), come t1-t3: partiti tre semi in parallelo, i semi 1 e 2 sono stati fermati dopo pochi minuti
   per scelta. Quindi la fortuna del singolo training resta non separata dall'effetto delle impostazioni.

**Comando**: `python train_sac.py --steps 1000000 --seed 0 --out out_sac/v4_1M_rit7_profili_s0`
(~90 passi/s, circa 3 ore). t3 resta in `out_sac/sac_ammettenza_v4.pt`: nessuna sovrascrittura.

**Nota sui test**: i pazienti di `confronto_pazienti_veri.py` (Remus 2024) ora stanno **dentro** il training di t4
(tranne "attivato laterale", 1080 N/m anche davanti): per t4 quel confronto misura la prestazione, non la generalizzazione.
