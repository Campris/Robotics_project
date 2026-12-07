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

**Risultati di t4** (6 dicembre 2026). Training finito in ~3 ore, pesi in `out_sac/v4_1M_rit7_profili_s0/`
(finali `sac_ammettenza_v4.pt`, intermedi `sac_ammettenza_v4_<k>k.pt`). Aggiunto come `t4` in `confronto_attori.py`,
`confronto_pazienti_veri.py` e `confronto_eventi.py`.

| errore RMS medio | B nominale | B x0.8 | t3 | t4 |
|---|---|---|---|---|
| confronto_attori, 2-6 ms, tutti | 46.3 mN | 37.6 mN | **17.4 mN** | 20.5 mN |
| confronto_attori, 2-6 ms, contratti | 45.7 mN | 37.1 mN | **19.1 mN** | 21.2 mN |
| confronto_attori, 10 ms | **46.8 mN** | 77.6 mN | 70.5 mN | 65.4 mN |
| pazienti veri, 1-6 ms | 48.1 mN | 39.0 mN | **15.8 mN** | 19.5 mN |
| pazienti veri, 8-9 ms | 48.3 mN | 39.2 mN | **38.2 mN** | 42.5 mN |

- **t4 non batte t3**, nemmeno sui pazienti di Remus che ha visto in training (+23 %). Batte B x0.8 in tutti i 72 + 120
  episodi sotto i 7 ms. In cambio e' piu' calmo: meno vibrazione e scatti, picco sopra piu' basso sui contratti
  (247 contro 318 mN), e a 10 ms sui contratti regge meglio di t3 (74 contro 98 mN).
- **Pesi intermedi** (`confronto_checkpoint.py`, 72 episodi a 2-6 ms, deterministici): tutti fra 18.2 (700k) e 21.5 mN
  (200k), finale 20.5; t3 17.4. La curva e' **piatta da 100k passi**: piu' passi non servono, e il distacco da t3 non
  dipende da dove ci si ferma. Il registro del training dice lo stesso (mediana per profilo ferma da ~300k).
- Lettura: allargare il range da 410-2200 a 240-2200 N/m e mettere il 50 % di tessuti rigidi costa ~3 mN sull'addome.
  Con un seme solo non si separa dal caso.
- Grafici: `out_sac/confronto_checkpoint_t4/checkpoint.png`, `out_sac/confronto_pazienti_veri/*.png`.

---

## Prova da sforzo: eventi e pazienti mai visti (`confronto_eventi.py`, 6 dicembre 2026)

**Cosa ha visto ogni training**: respiro fisso (4 s, 5.5 mm addome, 1.5 mm torace), sussulti solo VERSO la sonda
(gaussiane, 1.5-15 mm, sigma 0.15-0.35 s, uno ogni 8-40 s), rigidezza costante per episodio. Qui si cambia tutto,
per vedere se gli actor hanno imparato a memoria il training o generalizzano.

**Ricerca in letteratura** (rigidezze del torace e movimenti della pelle):
- Rigidezza del torace con indentazioni di pochi mm: **nessuna misura in vivo trovata**. Solo riferimenti indiretti:
  torace intero 4.5 N/mm a 15 mm di compressione durante la RCP (Neurauter et al. 2009, Resuscitation, 90 pazienti);
  ISO/TS 15066 (collisioni dei cobot): torace 25 N/mm, addome 10 N/mm, quindi torace ~2.5 volte l'addome, ma i valori
  non sono mai stati verificati sperimentalmente (rapporto DGUV/IFA). Seno: E ~3.3 kPa ex vivo (Samani et al. 2007).
  Il robot di Al-Zogbi et al. 2021 (Front. Robot. AI, ecografia polmonare) sente le costole come punti dove la sonda
  affonda meno a 20 N, ma l'articolo non dà numeri.
- Respiro: 4-12 mm a 0.2-0.34 Hz sul torace; battito 0.2-0.5 mm a 1-1.34 Hz (Shafiq e Veluvolu 2014, Sci Rep 4:5093).
  Respiro forzato: parete anteriore dell'addome oltre 26 mm (Jourdan et al., ISMRM 2021).
- Tosse: parete laterale verso l'interno fino a 9.9 +- 4.1 mm, retto dell'addome variabile nei due versi
  (Jourdan et al. 2022, Comput Methods Programs Biomed 217:106667, MRI dinamica a 182 ms, 20 volontari);
  pressione addominale +58 mmHg in tosse, +46 in Valsalva (Joppin et al. 2025, arXiv 2508.12827).
- Singhiozzo: 4-60 al minuto (StatPearls); ampiezza e durata del colpo non misurate (qui stime).

**Griglia**: 6 pazienti x 12 scenari x ritardi 2 e 5 ms = 144 episodi per politica. Pazienti: addome riposo 485/810,
rilassato 290/255, molto morbido 150 N/m; torace con le costole (intercostale 800, costola 3000 N/m, passo 25 mm:
STIMA), torace rigido 3000, sterno 4500. Scenari: calmo, tosse +-8 mm (sigma 0.08 s), singhiozzo, battito, respiro
affannato (12 mm, 2 s) e profondo (26 mm, 6 s), trasalimento +20 mm in 0.08 s, si ritrae -15 mm, gradini +6/-10/+4 mm,
raffica dei due segni, Valsalva (rigidezza a 1900 N/m per 8 s durante la scansione). Per farlo, `sac_env.reset`
accetta `options["scenario"]`, una funzione che cambia il tessuto del simulatore: il training non la passa mai.

**Addome** (errore RMS medio, 3 pazienti x 2 ritardi)

| scenario | B nominale | B x0.8 | t3 | t4 | t3, t4 battono B x0.8 |
|---|---|---|---|---|---|
| calmo | 26.5 | 21.3 | **11.2** | 17.3 | 6/6, 6/6 |
| tosse, parete via / contro | 187 / 192 | 174 / 181 | **138 / 143** | 145 / 148 | tutti |
| singhiozzo | **249** | 251 | 278 | 274 | **0/6, 0/6** |
| battito | 47.0 | 42.0 | **33.0** | 38.8 | 6/6, 6/6 |
| respiro affannato / profondo | 109 / 84 | 88 / 67 | **32 / 23** | 38 / 40 | tutti |
| trasalimento | 530 | 536 | 533 | **490** | 4/6, 6/6 |
| si ritrae / si sposta | 160 / 62 | 145 / 52 | **112 / 26** | 128 / 35 | tutti |
| raffica dei due segni | 152 | 138 | **104** | 116 | 6/6, 6/6 |
| Valsalva | 134 | 123 | **94** | 97 | 6/6, 6/6 |

- **Sull'addome gli actor generalizzano agli eventi**: t3 e t4 battono B x0.8 in 11 scenari su 12, anche con eventi
  di segno opposto al training (parete che si allontana), gradini, raffiche dei due segni, respiro diverso e una
  rigidezza che cambia durante la scansione (Valsalva). Il vantaggio e' grande sugli eventi lenti (respiro: -40/-66 %)
  e piccolo su quelli rapidi (tosse: -17/-21 %).
- **Unico scenario perso: il singhiozzo** (colpi da 40 ms, piu' rapidi del minimo del training, 0.15 s): gli actor
  tagliano il picco sopra (685-729 contro 1251 mN) ma oscillano subito dopo, e l'errore resta piu' alto del 9-11 %.
- Trasalimento da 20 mm in 80 ms: tutti perdono il contatto per un attimo (1.2-1.7 %), e' un limite fisico della
  sonda; nessun controllore lo salva.

**Torace** (costole, 3000, 4500 N/m: sopra ogni training)

| paziente (media 12 scenari) | B nominale | B x0.8 | t1 | t2 | t3 | t4 |
|---|---|---|---|---|---|---|
| torace e costole | **486** | 515 | 782 | 755 | 704 | 630 |
| torace rigido 3000 | 286 | 275 | 1237 | 1102 | 359 | **250** |
| sterno 4500 | **405** | 499 | 1716 | 1640 | 1079 | 784 |

- **Sul torace nessun actor e' pronto**: fuori dal range di rigidezza gli actor vibrano (sterno 4500: vibrazione
  0.7-0.85 N per t3, 0.44-0.72 N per t4) e fanno picchi fino a ~10 N di forza vera. Con le costole la rigidezza salta
  800 -> 3000 N/m ogni ~2 s e tutti sbandano, gli actor di piu'. L'ammettenza nominale (piu' smorzata) e' la migliore.
- t1 e t2 crollano (1.1-1.7 N); **t4 regge meglio di t3** ovunque sul torace (-11/-30 %) e a 3000 N/m batte anche
  B x0.8 (2 e 5 ms): il range piu' largo di t4 serve proprio qui, fuori dal training.
- Lezione: **sugli eventi gli actor generalizzano, sulla rigidezza no**. Se il robot deve fare il torace, prima misurare
  la rigidezza vera sul setup (costole e spazi intercostali), poi allenare con quelle rigidezze e con una rigidezza che
  cambia lungo il percorso; e mettere nel training eventi piu' rapidi (sigma fino a ~0.04 s) se in laboratorio ci sono.

Grafici: `out_sac/confronto_eventi/mappa_errore.png` (tre mappe, colore = rapporto con B x0.8),
`out_sac/confronto_eventi/forza_esempi.png` (tosse, singhiozzo, Valsalva, trasalimento, costole), `tabella.txt`.
Dashboard: sezioni "t4" e "Prova da sforzo" in https://claude.ai/artifact/CrzHEhbbhuDojrT1rpe9eP

## Tentativo 5 — 1 000 000 passi, l'esame addominale (6 dicembre 2026)

Decisione: l'obiettivo e' l'ecografia **addominale**, quindi niente torace. Si tiene il range di rigidezza
dell'addome (4 profili misurati, 240-2200 N/m) e il ritardo di t4 (1.3-7 ms). Nel training entrano tutti gli eventi
di un esame vero, e la rigidezza **cambia durante l'episodio**. Tutto e' randomizzato a ogni reset, perche' l'actor non
impari nulla a memoria: quali eventi, quando, quanto forti e con quale ritardo. Un seme solo.

Cosa cambia rispetto a t4 (`tissue.randomize_esame`, chiamata da `sac_env.reset` in training):
- **30 % di episodi tranquilli** (`P_CALMO`): respiro e sussulti come t1-t4, perche' l'actor non peggiori sul calmo.
- **70 % di esami**: ogni famiglia compare con la sua probabilita', e almeno una compare sempre. Su 3000 reset:

| famiglia | prob. nell'esame | quota degli episodi | intervalli (fonte -> scelta) |
|---|---|---|---|
| respiro | sempre | 100 % | 4-12 mm a 12-20/min (Shafiq 2014) -> parete 3-12 mm, periodo 2.5-6 s |
| sussulti | 0.5 | 35 % | come t1-t4, ma dei due segni |
| tosse | 0.4 | 27 % | parete fino a ~10 mm nei due versi (Jourdan 2022) -> 1-2 raffiche di 1-4 colpi, +-3-10 mm, sigma 0.04-0.15 s |
| battito | 0.4 | 27 % | 0.2-0.5 mm a 1-1.34 Hz (Shafiq 2014) -> 0.2-0.8 mm a 0.8-1.7 Hz |
| apnea ("inspiri e trattenga") | 0.35 | 24 % | oltre 26 mm in respiro forzato (Jourdan 2021) -> 10-26 mm, sale in 1-3 s, ferma 3-10 s, scende in 1-3 s |
| irrigidimento | 0.35 | 25 % | contratto 1600-2200 N/m (Tran 2016) -> 1-2 volte rigidezza x2-4 (max 2200 N/m) per 2-8 s, rampe 0.2-0.6 s, parete verso l'interno 0-4 mm |
| si ritrae | 0.3 | 21 % | (stima) -5..-15 mm, sigma 0.1-0.35 s |
| si sposta | 0.3 | 20 % | (stima) 1-2 gradini di +-2-10 mm in 0.2-0.8 s |
| singhiozzo | 0.2 | 15 % | 4-60 al minuto (StatPearls) -> 2-6 mm, sigma 0.03-0.08 s, ogni 1-15 s per 5-20 s |
| trasalimento | 0.15 | 10 % | (stima) +8..+20 mm, sigma 0.06-0.15 s |

- La **rigidezza che cambia** passa da `StiffnessMap(x, y, t)`, avvolta da `Irrigidimento`. Il contatto Hunt-Crossley
  legge k_eq al tempo t.
- Il singhiozzo (sigma fino a 0.03 s) copre il caso perso nella prova da sforzo (colpi da 40 ms).
- Il **registro del training** ha una colonna `eventi` (es. `tosse+battito+apnea`, oppure `calmo`) per guardare
  l'errore per famiglia.
- **I confronti vecchi non cambiano**: con `events_seed` e sulla serpentina si usano gli eventi di t1-t4. Prova di
  regressione: t3 contratto 1900 4 ms seme 8 e amm08 danno gli stessi numeri fino all'ultima cifra. Gli episodi
  d'esame riproducibili per la validazione si chiedono con `esame_seed`.
- Velocita': 7-9 s per episodio da 27 s (il battito costa circa +15 %). Tutti gli episodi di prova arrivano in fondo,
  anche con azioni a caso.

**Primo lancio fermato a ~150k passi: la critica divergeva.** La causa e' il costo quadratico: con gli eventi nuovi
un passo puo' costare 4-5 ordini di grandezza piu' di un passo calmo. Con l'ammettenza nominale su 22 esami:
- episodio calmo: ritorno circa -500, passo peggiore -6;
- tosse + singhiozzo + irrigidimento: ritorno -78 000, un passo da -33 000 (quasi tutto oscillazione, dF/dt al quadrato).

| 130-180k passi | t4 | t5, costo quadratico |
|---|---|---|
| loss_q (mediana) | 11 | 10 800, in salita |
| alpha | 0.18, in discesa | 0.88, verso 1 |
| errore negli episodi calmi | 25 mN | 30 -> 134 -> 98 mN |

I pochi passi enormi, spesso inevitabili (trasalimento, colpi di singhiozzo), governavano il gradiente: l'actor
peggiorava anche sul calmo. Registro e pesi di quel lancio: `out_sac/v5_divergente_costo_quadratico/`.

**Correzione (solo da t5 in poi): costo del passo compresso**, `reward = -C log(1 + costo/C)` con `C_COST = 20`
(`sac_env._reward`; il costo grezzo resta in `info["cost"]`). Sotto ~5 il voto e' quasi uguale a prima, e il
gradiente non si annulla mai (non e' un taglio). Sugli stessi 22 episodi:
- calmi praticamente identici (-257 / -511 contro -258 / -538);
- passo peggiore negli esami da -33 000 a -145;
- ritorni degli esami fra -600 e -7 600 invece che fino a -78 000.

Le metriche dei confronti (errore RMS, picchi, vibrazione, perdita di contatto) non dipendono dal voto e restano
le stesse. I ritorni del registro di t5 invece non sono confrontabili con t1-t4.

Comando (rilanciato con il costo compresso):

    python train_sac.py --steps 1000000 --seed 0 --out out_sac/v5_1M_esame_s0      # pesi ogni 100k (--keep-every)

Controllo nei primi 150k: loss_q deve restare dell'ordine di t4 (decine), alpha in discesa, calmo vicino a 25-30 mN.

**Secondo lancio (costo compresso) fermato a 770k: alpha senza equilibrio.** Fino a ~125k era sano (loss_q 30-60,
alpha 0.25). Poi alpha e' salito senza fermarsi e loss_q con lui; l'errore sul calmo e' rimasto fermo a ~40 mN dai
50k in poi (t4: 20-25 mN). Misure sulla politica, con 10 esami fissi e azione deterministica:

| | alpha | entropia della politica (obiettivo -2) | Q medio | loss_q |
|---|---|---|---|---|
| t4 finale | 0.15 | -1.87 | -55 | ~5 |
| t5 100k | 0.27 | -2.22 | -110 | ~60 |
| t5 300k | 0.51 | -2.11 | -195 | ~300 |
| t5 500k | 0.91 | -2.17 | -337 | ~800 |
| t5 700k | 1.24 | -2.10 | -412 | ~1600 |

- Con gli esami un'azione a caso costa di piu' (soprattutto F_add durante un evento), quindi la politica resta un
  po' piu' stretta dell'obiettivo e quasi non risponde ad alpha: 5 volte alpha per 0.1 di entropia.
- L'autoregolazione allora alza alpha senza fine. Il termine alpha*log(pi) dentro Q cresce, Q scende (-110 -> -412),
  la critica insegue un bersaglio mobile e loss_q cresce circa come alpha^2.
- t4 invece stava appena sopra l'obiettivo (-1.87), con alpha fermo a 0.15.
- Niente azioni saturate, niente log_std al minimo: non e' un errore nel codice, e' l'obiettivo -2 (= -numero di
  azioni, la regola di default) che per questo compito non e' raggiungibile.
- Validazione a 300k (30 esami fissi, deterministica): t5 calmo 36.6 / esame 103 mN; t4 calmo 20.2 / esame 101;
  ammettenza 45.9 / 139; B x0.8 37.1 / 128. t4 batte l'ammettenza 30/30 anche senza aver visto gli eventi.
- Lancio conservato in `out_sac/v5_alpha_senza_equilibrio/`.

**Correzione: obiettivo di entropia -3** (nuova opzione `--target-entropy` di train_sac.py; il default resta
-act_dim, quindi Pendulum e t1-t4 sono invariati). Con la politica a -2.1, alpha ora dovrebbe scendere fino a un
equilibrio.

    python train_sac.py --steps 1000000 --seed 0 --target-entropy -3 --out out_sac/v5_1M_esame_s0

Lancio sano se: alpha si stabilizza (non sale di continuo), loss_q non cresce in modo costante, l'errore sul calmo
scende sotto i ~35 mN.

Dopo t5:
1. validazione dei pesi intermedi su episodi `esame_seed` (per famiglia di eventi);
2. test sulla serpentina intera dell'addome (`confronto_scansione.py`: 4 pazienti, 6 scenari, 2/4/6 ms) contro
   ammettenza e B x0.8;
3. nuovi grafici e dashboard centrati sull'addome. Da qui t1-t4 restano solo come riferimento.

**Terzo lancio (obiettivo di entropia -3) fermato a 591k: alpha sale lo stesso.** All'inizio alpha e' sceso (0.07),
poi e' risalito con la stessa pendenza del lancio con -2, solo piu' in basso (circa la meta' in ogni tratto: 0.15
a 125k, 0.28 a 275k, 0.53 a 590k). Anche loss_q e' salita (54 -> 245 a 300k), e l'errore sul calmo e' fermo a ~40 mN.
- La politica continua a stringersi qualunque sia l'obiettivo: **alpha e' un sintomo, non la causa**.
- In tutti e tre i lanci di t5 il calmo si blocca a ~40 mN gia' a 50k passi, prima che alpha salga. t4 a 50k era a
  28 mN e scendeva.
- Ipotesi: anche compresso, un passo d'esame costa fino a ~100 volte un passo calmo. La critica impara con l'errore
  al quadrato, quindi gli errori di stima sugli esami dominano il suo gradiente e le piccole differenze del calmo
  si perdono.
- Lancio conservato in `out_sac/v5_entropia3_alpha_sale/`.

Nota: nella validazione a 300k del secondo lancio, **t4 batte ammettenza e B x0.8 su tutte e dieci le famiglie di
eventi** (30/30 esami). Per esempio: tosse 146 contro 187/175 mN, apnea 138 contro 186/174, irrigidimento 112 contro
138/129, calmo 20 contro 46/37.

**Quarto lancio: Huber loss nella critica** (nuova opzione `--critic-loss huber` di sac.py/train_sac.py,
`F.smooth_l1_loss`: quadratica per errori sotto 1, lineare sopra; il default resta mse). Ogni passo, anche enorme,
spinge la critica al massimo con la stessa forza, quindi gli eventi contano senza schiacciare il calmo. Rispetto al
terzo lancio cambia solo questo.

    python train_sac.py --steps 1000000 --seed 0 --target-entropy -3 --critic-loss huber --out out_sac/v5_1M_esame_s0

Attenzione: con la Huber i valori di loss_q non sono confrontabili con i lanci mse. Il giudizio si da' con alpha,
loss_pi (circa -Q), errore sul calmo e validazione deterministica dei pesi intermedi contro t4.

**Controllo a 300k del quarto lancio (Huber): il training e' sano.**

| 50-300k passi | alpha | loss_pi (circa -Q) | errore sul calmo (registro) |
|---|---|---|---|
| Huber | 0.06-0.08, stabile | 44-56, stabile | 21-24 mN |
| mse, obiettivo -3 | 0.11 -> 0.28, in salita | 107 -> 187, in salita | 38-45 mN |

Validazione: 30 esami fissi (`esame_seed` 5000-5029, 6 calmi e 24 esami), azione deterministica.

| | calmo | esame | batte l'ammettenza |
|---|---|---|---|
| ammettenza | 45.9 mN | 139.0 mN | - |
| B x0.8 | 37.1 | 127.6 | 29/30 |
| t4 | 20.2 | 100.9 | 30/30 |
| t5 100k | 20.0 | 98.0 | 29/30 |
| t5 200k | 16.7 | 103.3 | 29/30 |
| t5 300k | 16.3 | 97.1 | 29/30 |

Per famiglia, t5 300k contro t4 (mN):
- meglio: calmo 16 / 20, battito 46 / 60, si sposta 57 / 70, irrigidimento 101 / 112, singhiozzo 178 / 189;
- pari: apnea 139 / 138, sussulti 114 / 115, tosse 147 / 146;
- peggio: si ritrae 144 / 136, trasalimento 480 / 426 (2 episodi; ammettenza 491, B x0.8 478).

La diagnosi era giusta: la critica era dominata dai passi enormi degli eventi, e alpha che saliva era solo una
conseguenza. Con la Huber il calmo non si blocca piu' e t5 e' il primo actor che supera t4 sull'esame addominale.

### Risultati di t5 (quarto lancio, Huber; finito il 7/12/2026, 3h07)

Training sano fino in fondo: alpha 0.06-0.07, loss_pi stabile (45-54), loss_q appena in salita (2.6 -> 3.8);
errore sul calmo nel registro ~19-20 mN dopo 500k.

Validazione dei pesi intermedi (30 esami fissi, `esame_seed` 5000-5029, azione deterministica), media e_rms in mN:

| | calmo | esame | tutti | batte l'ammettenza |
|---|---|---|---|---|
| ammettenza | 45.9 | 139.0 | 120.4 | - |
| B x0.8 | 37.1 | 127.6 | 109.5 | 29/30 |
| t4 | 20.2 | 100.9 | 84.8 | 30/30 |
| t5 100k | 20.0 | 98.0 | 82.4 | 29/30 |
| t5 300k | 16.3 | 97.1 | 81.0 | 29/30 |
| t5 500k | 17.2 | 103.8 | 86.5 | 28/30 |
| t5 800k | 16.9 | 94.8 | 79.2 | 30/30 |
| **t5 1000k** | **17.0** | **92.2** | **77.2** | 29/30 |

Per famiglia, t5 1000k contro t4 / B x0.8 / ammettenza (mN):

| famiglia | episodi | t5 1000k | t4 | B x0.8 | ammettenza |
|---|---|---|---|---|---|
| calmo | 6 | **17.0** | 20.2 | 37.1 | 45.9 |
| battito | 10 | **48.3** | 59.5 | 81.7 | 92.9 |
| si sposta | 6 | **60.4** | 69.7 | 96.9 | 108.7 |
| irrigidimento | 7 | **105.8** | 111.7 | 128.5 | 137.9 |
| sussulti | 17 | **107.1** | 114.5 | 141.9 | 152.7 |
| apnea | 7 | **126.0** | 137.7 | 173.6 | 185.9 |
| tosse | 12 | **135.5** | 145.6 | 175.4 | 187.0 |
| si ritrae | 5 | 138.2 | **135.9** | 175.0 | 189.2 |
| singhiozzo | 4 | **187.2** | 189.2 | 208.7 | 214.4 |
| trasalimento | 2 | **403.9** | 426.3 | 478.4 | 491.3 |

- **t5 1000k e' il migliore**: meglio di t4 su 9 famiglie su 10, pari su "si ritrae" (+2 mN). Sulle medie batte t4
  del 16 % sul calmo e dell'8.6 % sugli esami.
- Per esame batte t4 in 27/30, B x0.8 in 29/30 e l'ammettenza in 29/30.
- Unico esame perso contro l'ammettenza: seme 5027, sussulti + tosse + singhiozzo + si ritrae + irrigidimento,
  333 contro 327 mN (tutti tra 315 e 333: e' il limite fisico della sonda).
- I tre esami persi contro t4 (+3/+6 %) contengono tutti "si ritrae".
- Si sceglie il peso finale (1000k): e' anche il migliore della validazione, quindi non serve scegliere un peso
  intermedio guardando gli stessi esami.

Cosa ha fatto funzionare t5, in ordine: (1) costo del passo compresso (`C_COST = 20`), senza cui la critica
divergeva; (2) **Huber loss nella critica**, la correzione decisiva: con l'errore quadratico gli errori di stima
sugli esami dominavano la critica e il calmo si bloccava a 40 mN; (3) obiettivo di entropia -3 (da solo non bastava).

Pesi: `out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt` (= `_1000k.pt`).
Prossimo passo: serpentina intera dell'addome (`confronto_scansione.py`) con t5 contro t4, B x0.8 e ammettenza.

## Confronto finale (07/12/2026): solo addome, ammettenza / B x0.8 / t4 / t5

`confronto_finale.py` (episodi salvati uno per uno in `out_sac/confronto_finale/parziali/`, riparte da dove si e'
fermato) e `grafici_finale.py` (PNG e CSV per l'artefatto). Azione deterministica, stessi pazienti e stesse
realizzazioni per tutti i controllori. Pazienti: le 4 rigidezze dell'addome misurate in vivo (rilassato 290/255,
riposo 485/810, attivato 1410/1220, contratto 1900/1900 N/m). Ritardi 2, 4, 6 ms.

A) Un evento alla volta sulla diagonale (12 casi x 4 pazienti x 3 ritardi x 3 realizzazioni = 432 episodi per
controllore; semi d'esame 9000+, mai usati). Errore RMS medio (mN), ordinato per guadagno di t5:

| evento | ammettenza | B x0.8 | t4 | t5 | t5 vs amm | t5 vs t4 |
|---|---|---|---|---|---|---|
| respiro affannato | 64.0 | 51.4 | 23.9 | **19.1** | -70 % | -20 % |
| sussulti | 65.3 | 52.9 | 24.6 | **20.5** | -69 % | -17 % |
| si sposta | 43.2 | 35.0 | 21.0 | **17.1** | -60 % | -18 % |
| apnea | 35.9 | 28.8 | 21.9 | **15.8** | -56 % | -28 % |
| battito | 85.0 | 73.0 | 52.8 | **37.7** | -56 % | -29 % |
| irrigidimento | 70.5 | 60.1 | 37.2 | **31.7** | -55 % | -15 % |
| si ritrae | 83.1 | 73.5 | 54.0 | **47.7** | -43 % | -12 % |
| tosse | 131.8 | 121.4 | 86.7 | **76.5** | -42 % | -12 % |
| trasalimento | 114.8 | 105.2 | **78.7** | 82.6 | -28 % | +5 % |
| respiro tranquillo | 15.7 | 12.6 | 16.0 | **13.9** | -11 % | -13 % |
| esame misto | 187.0 | 183.0 | 171.9 | **169.3** | -9 % | -2 % |
| singhiozzo | 217.6 | 217.2 | **202.2** | 203.3 | -7 % | +1 % |
| **media** | 92.8 | 84.5 | 65.9 | **61.3** | -34 % | -7 % |

Per paziente t5 vs ammettenza: rilassato -39 %, riposo -37 %, attivato -33 %, contratto -29 %.
Per ritardo t5: 58.7 / 60.4 / 64.7 mN a 2 / 4 / 6 ms (ammettenza 90.7 / 92.8 / 95.0).
Episodi in cui t5 ha errore piu' basso: contro ammettenza 399/432, contro B x0.8 382/432, contro t4 355/432.
Celle evento x paziente in cui t5 e' peggio dell'ammettenza: solo respiro tranquillo / contratto (+4 %) e
singhiozzo / rilassato (+7 %).

B) Serpentina intera dell'addome (7 righe, 164 s; 6 scenari x 4 pazienti x 3 ritardi = 72 scansioni per controllore):

| scenario | ammettenza | B x0.8 | t4 | t5 | t5 vs amm |
|---|---|---|---|---|---|
| respiro tranquillo | 26.8 | 21.5 | 16.8 | **14.2** | -47 % |
| sussulti come in training | 72.8 | 59.2 | 24.6 | **22.0** | -70 % |
| inspiri e trattenga | 36.6 | 29.4 | 22.7 | **15.2** | -59 % |
| si irrigidisce | 43.4 | 37.0 | 26.1 | **20.5** | -53 % |
| imprevisti | 191.9 | 188.5 | 175.1 | **173.8** | -9 % |
| esame realistico | 221.8 | 214.1 | 191.6 | **189.0** | -15 % |
| **media** | 98.9 | 91.6 | 76.2 | **72.5** | -27 % |

t5 batte l'ammettenza in 72/72 scansioni, B x0.8 in 70/72, t4 in 58/72. Picco sopra i 5 N (il peggiore):
ammettenza 2018, B x0.8 1934, t4 **1210**, t5 1400 mN. Vibrazione media: 17.9 / 18.0 / **15.1** / 16.0 mN.
Tempo entro +-0.1 N: 95.0 / 95.6 / 98.2 / **98.7** %.

Conclusioni: t5 e' il migliore su errore medio e tempo entro tolleranza in tutte le prove; il guadagno e' grande
sugli eventi lenti (respiro, sussulti, apnea, irrigidimento) e piccolo sui colpi rapidi (singhiozzo, trasalimento),
dove nessun controllore insegue il tessuto: e' il limite della sonda con qualche ms di ritardo. t4 resta un po'
meglio di t5 sul picco peggiore e sulla vibrazione. Un solo seme di training.

Grafici: `out_sac/confronto_finale/0_storia_training_t5.png` ... `6_serpentina_esame_realistico.png`;
presentazione per il prof sull'artefatto "confronto sac".
