# Ecografia addominale robotica: controllo di ammettenza + SAC (simulazione MuJoCo)

Un Franka Panda con una sonda ecografica scende sull'addome di un paziente simulato, tiene una forza di contatto di
**5 N** e scansiona l'addome a serpentina, mentre il paziente respira, tossisce, trattiene il fiato o si irrigidisce.
Il controllo di base è un'**ammettenza**; sopra c'è un agente **SAC** (Soft Actor-Critic) che ogni 10 ms corregge lo
smorzamento `B_d` (da ×0.8 a ×1.2 del nominale) e somma una forza correttiva (fino a ±1 N).

```
sensore F/T (ritardo 2-6 ms) -> actor SAC (ogni 10 ms) -> ammettenza con B_d e F_add corretti -> IK differenziale -> PD di giunto
```

L'actor definitivo è **t5**: `out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt`.

## Risultati in breve

Confronto finale (`confronto_finale.py`): stessi pazienti, stessi eventi e stessi semi per tutti i controllori,
azione deterministica. Errore RMS medio della forza vera:

| prova | ammettenza | B ×0.8 | t4 | **t5** |
|---|---|---|---|---|
| un evento d'esame alla volta (432 episodi a testa) | 92.8 mN | 84.5 | 65.9 | **61.3** (−34 %) |
| serpentina intera, 164 s (72 scansioni a testa) | 98.9 mN | 91.6 | 76.2 | **72.5** (−27 %) |

t5 batte l'ammettenza in 399 episodi su 432 e in 72 scansioni su 72. Il guadagno è grande sugli eventi lenti
(respiro affannato −70 %, sussulti −69 %, apnea −56 %, irrigidimento −55 %) e piccolo sui colpi più rapidi della
sonda (singhiozzo −7 %, trasalimento −28 %). Tabelle complete e storia dei training in
[REGISTRO_TRAINING.md](REGISTRO_TRAINING.md); grafici in `out_sac/confronto_finale/`.

## Installazione

Python 3.10 o successivo. Dalla cartella del repository:

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Il modello del Panda è già in `mujoco_menagerie/` e i pesi di tutti gli actor sono in `out_sac/`: non serve
scaricare né allenare nulla per vedere i risultati. Tutti i comandi vanno lanciati dalla cartella del repository.

## Vedere il SAC in tempo reale

`prova_sac.py` gioca **lo stesso episodio due volte**: prima con l'ammettenza sola, poi con l'actor. Stesso paziente,
stesso ritardo, stessi eventi, stesso rumore del sensore: cambia solo chi sceglie l'azione. Con `--viewer` si apre la
finestra MuJoCo: la punta della sonda è **verde** se la forza vera è entro 1 N da 5 N, **gialla** altrimenti.
Alla fine stampa errore RMS, picchi e tempo entro ±0.1 N delle due corse e salva un grafico in `out_sac/`
(`prova_<actor>_k<K>_d<ritardo>_<evento>.png`) con, in una figura sola:
cosa fa il paziente sotto la sonda (pelle e rigidezza), la forza vera delle due corse attorno a 5 N,
l'errore RMS su finestre di 1 s con evidenziato **dove e quando** vince chi (e per quale % del tempo),
i quattro numeri dell'episodio a barre e lo zoom sul momento peggiore dell'ammettenza.
Chiudere la finestra salta alla corsa successiva.

### Sequenza consigliata per la presentazione

```
python prova_sac.py --viewer --evento tosse                    # tosse, paziente a riposo, 4 ms: errore da 89 a 29 mN
python prova_sac.py --viewer --evento irrigidimento            # la rigidezza triplica per qualche secondo
python prova_sac.py --viewer --evento "respiro affannato"      # respiro profondo e veloce: il guadagno più grande
python prova_sac.py --viewer --evento apnea --paziente contratto --delay 6     # paziente rigido, ritardo alto
python prova_sac.py --viewer --serpentina --scenario "esame realistico" --durata 40   # l'esame vero, primi 40 s
```

Una corsa sulla diagonale dura circa mezzo minuto; la serpentina intera circa 170 s per corsa (per questo `--durata`).

### Altri esempi

```
python prova_sac.py                                            # senza finestra: solo numeri e grafico (circa 20 s)
python prova_sac.py --viewer --solo-sac --evento tosse         # solo la corsa con il SAC
python prova_sac.py --viewer --attore t4 --evento tosse        # lo stesso episodio con l'actor precedente
python prova_sac.py --viewer --evento singhiozzo --realizzazione 2            # un'altra realizzazione dell'evento
python prova_sac.py --viewer --evento "esame misto"            # più eventi insieme, come nel training di t5
python prova_sac.py --viewer --serpentina --scenario "si irrigidisce" --paziente attivato
python prova_sac.py --viewer --k-ant 600 --k-lat 900 --delay 3 --evento battito  # rigidezze scelte a mano
python prova_sac.py --viewer --pesi out_sac/v4_700k_rit7_contr25/sac_ammettenza_v4.pt   # pesi qualsiasi
```

### Opzioni di `prova_sac.py`

| opzione | default | significato |
|---|---|---|
| `--viewer` | spento | finestra MuJoCo in tempo reale (un passo dell'actor = 10 ms) |
| `--evento NOME` | nessuno | un evento d'esame sulla diagonale, come nel confronto finale: `respiro tranquillo`, `respiro affannato`, `sussulti`, `tosse`, `singhiozzo`, `battito`, `si sposta`, `si ritrae`, `trasalimento`, `apnea`, `irrigidimento`, `esame misto` |
| `--realizzazione N` | 0 | quale realizzazione dell'evento (il confronto finale usa 0, 1, 2) |
| `--serpentina` | spento | tutta la serpentina dell'esame (7 righe, 164 s) al posto della diagonale del training |
| `--scenario NOME` | nessuno | con `--serpentina`: `respiro tranquillo`, `sussulti come in training`, `inspiri e trattenga`, `si irrigidisce`, `imprevisti`, `esame realistico` |
| `--durata S` | tutto | secondi di scansione per corsa (prova ridotta) |
| `--paziente NOME` | riposo | rigidezza misurata in vivo: `rilassato` 290/255, `riposo` 485/810, `attivato` 1410/1220, `contratto` 1900/1900 N/m |
| `--k-ant`, `--k-lat` | 485, 810 | rigidezza anteriore e laterale a mano [N/m] |
| `--delay MS` | 4 | ritardo totale di sensore e attuazione [ms]; il training copre 1.3–7 |
| `--attore tN` | t5 | quale actor: `t1` … `t5` |
| `--pesi FILE` | t5 | un file di pesi qualsiasi (alternativa a `--attore`) |
| `--solo-sac` | spento | salta la corsa con l'ammettenza sola |
| `--events-seed N` | 7 | senza `--evento`/`--scenario`: i sussulti casuali dei training t1–t4 |
| `--out DIR` | `out_sac` | dove salvare il grafico |

## Solo il controllo di ammettenza

```
python run_admittance.py --viewer                    # finestra MuJoCo: discesa e serpentina completa
python run_admittance.py                             # simulazione completa, grafici e CSV in out/
python run_admittance.py --scan-pattern line         # una sola linea
python run_admittance.py --no-scan --duration 12     # solo discesa e mantenimento della forza
python run_admittance.py --plot-schedule             # anche K_d in funzione della distanza
python run_admittance.py --events-seed -1            # senza sussulti
```

Tutte le opzioni (percorso, velocità, sensore, parametri del controllore) sono in testa a `run_admittance.py`
e in `python run_admittance.py --help`.

## Rifare il confronto finale

```
python confronto_finale.py --processi 8          # 2016 episodi (circa un'ora); riparte da dove si era fermato
python confronto_finale.py --solo-grafici        # rifà solo i grafici dai risultati salvati
python confronto_finale.py --rifai --processi 8  # rigioca tutto da zero
python grafici_slide.py                          # i grafici della presentazione, in out_sac/confronto_finale/slide/
```

Prova A: 12 eventi × 4 pazienti × ritardi 2, 4, 6 ms × 3 realizzazioni, sulla diagonale.
Prova B: la serpentina intera, 6 scenari × 4 pazienti × 3 ritardi. Controllori: ammettenza, B ×0.8, t4, t5.
Ogni episodio è salvato subito in `out_sac/confronto_finale/parziali/`, quindi un'interruzione non perde nulla.
Escono `eventi.csv`, `scansione.csv`, le serie temporali (`tracce_*.npz`) e i grafici `0_…png`–`6_…png`.
Con più di 8 processi il PC può bloccarsi: meglio restare a 8 o meno.

Per lanciarlo staccato dal terminale (continua anche se si chiude la sessione):

```
setsid nohup python confronto_finale.py --processi 8 > out_sac/confronto_finale_run.out 2>&1 &
```

## Allenare un actor

```
python train_sac.py --env pendulum --steps 15000      # collaudo dell'algoritmo su Pendulum-v1 (pochi minuti)
python train_sac.py --steps 1000000 --seed 0 --target-entropy -3 --critic-loss huber --out out_sac/v5_1M_esame_s0   # t5
```

t5 ha richiesto circa 3 ore e un quarto (circa 19 minuti ogni 100 000 passi). Nella cartella `--out` escono i pesi (`sac_ammettenza_v4.pt`, aggiornati ogni
`--save-every` passi), una copia ogni `--keep-every` passi (`sac_ammettenza_v4_<k>k.pt`) e il registro degli
episodi (`log_ammettenza_v4.csv`: ritorno, errore, alpha, loss, paziente, ritardo, eventi). Per seguirlo:
`tail -f` sull'output del training, oppure il registro.

| opzione | default | significato |
|---|---|---|
| `--env` | `ammettenza` | `ammettenza` (il problema) o `pendulum` (collaudo) |
| `--steps` | 300000 | passi di training (t4 e t5: 1 000 000) |
| `--seed` | 0 | seme |
| `--target-entropy` | −2 | entropia obiettivo di alpha; t5: −3 |
| `--critic-loss` | `mse` | `mse` o `huber`; t5: `huber` (la correzione decisiva) |
| `--batch`, `--gamma` | 256, 0.99 | iperparametri del SAC |
| `--learning-starts` | 10000 | passi casuali prima di imparare |
| `--save-every`, `--keep-every` | 20000, 100000 | ogni quanto salvare i pesi e tenerne una copia |
| `--out` | `out_sac` | cartella dei risultati |

Cosa randomizza il training di t5 a ogni episodio (`sac_env.py`, `tissue.py`): uno dei 4 profili di paziente
misurati, il ritardo (1.3–7 ms), gli eventi d'esame (tipo, istante, ampiezza, durata) e la rigidezza che cambia
durante l'episodio. Il costo di ogni passo è compresso (`-C log(1 + c/C)`, `C_COST = 20`) perché gli eventi violenti
non dominino il training.

## I training

Tutti in `out_sac/<cartella>/`, con pesi finali, registro degli episodi e output del training.
Il ragionamento dietro ogni scelta è in [REGISTRO_TRAINING.md](REGISTRO_TRAINING.md).

| actor | cartella | cosa cambia |
|---|---|---|
| t1 | `v4_700k_rit11_wda01` | ritardo 1.3–11 ms, peso sugli scatti dell'azione W_DA 0.1, pazienti a riposo, 700k passi |
| t2 | `v4_700k_rit15_wda1` | ritardo 1.3–15 ms, W_DA 1 |
| t3 | `v4_700k_rit7_contr25` | ritardo 1.3–7 ms, 25 % di pazienti contratti |
| t4 | `v4_1M_rit7_profili_s0` | 4 profili di pazienti misurati (240–2200 N/m), 1M passi, senza eventi d'esame |
| **t5** | **`v5_1M_esame_s0`** | **eventi d'esame addominale, costo compresso, Huber loss, entropia −3, 1M passi** |
| t5, lancio a | `v5_divergente_costo_quadratico` | costo quadratico: la critica diverge |
| t5, lancio b | `v5_alpha_senza_equilibrio` | costo compresso: alpha sale senza fermarsi, errore sul calmo bloccato a 40 mN |
| t5, lancio c | `v5_entropia3_alpha_sale` | + entropia −3: alpha risale comunque |
| t4, primo lancio | `v4_1M_rit7_profili_s0_interrotto_407k` | interrotto a 407k passi |

## Altri confronti

```
python confronto_attori.py --processi 8                    # t1-t5 e le due ammettenze sui sussulti, 96 episodi a testa
python confronto_attori.py --politiche t5 --processi 8     # aggiunge una sola politica
python confronto_scansione.py --processi 8                 # solo la serpentina, t1-t5 e ammettenze (lungo: 504 scansioni)
python confronto_sac.py --pesi out_sac/v5_1M_esame_s0/sac_ammettenza_v4.pt --processi 8   # livello 17 della guida
```

## File

| file | contenuto |
|---|---|
| `prova_sac.py` | demo: lo stesso episodio senza e con SAC, viewer in tempo reale |
| `confronto_finale.py` | il confronto definitivo (ammettenza, B ×0.8, t4, t5) |
| `grafici_finale.py`, `grafici_slide.py` | grafici del confronto e della presentazione |
| `confronto_scansione.py` | serpentina intera e i suoi 6 scenari (usato anche dal confronto finale) |
| `confronto_attori.py` | elenco degli actor (`POLITICHE`), metriche, confronto sui sussulti |
| `confronto_sac.py` | confronto del livello 17 della guida di studio |
| `train_sac.py` | training del SAC |
| `sac.py` | l'agente: actor, due critici, alpha automatico, replay buffer |
| `sac_env.py` | l'ambiente Gymnasium: osservazione, azione, costo, randomizzazione |
| `run_admittance.py` | simulazione dell'ammettenza sola, con viewer, grafici e CSV |
| `admittance_control.py` | controllore: ammettenza, traiettoria, IK differenziale, PD di giunto |
| `tissue.py` | tessuto: geometria, respiro, eventi d'esame, rigidezze, contatto Hunt-Crossley |
| `ft_sensor.py` | sensore ATI Nano17 con box Net F/T e ritardo |
| `panda_scene.py` | scena MuJoCo: Panda, sonda, sensore, grafica del torso |
| `REGISTRO_TRAINING.md` | diario dei training: decisioni, tentativi falliti, risultati |
| `studio_sac/` | guida di studio per costruire il SAC da zero (apri `studio_sac/costruiamo_il_sac.html`) |
| `out_sac/` | pesi e registri dei training, risultati del confronto finale |

Il contatto non è calcolato da MuJoCo: la forza del tessuto viene dal modello Hunt-Crossley in `tissue.py` ed è
applicata alla sonda come forza esterna, così la misura anche il sensore alla flangia. Le metriche usano sempre la
forza vera del tessuto, non quella letta dal sensore in ritardo.
