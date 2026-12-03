# studio_sac — il percorso per costruire il SAC

Apri **`costruiamo_il_sac.html`** nel browser (doppio clic, o `xdg-open studio_sac/costruiamo_il_sac.html`): è la guida
lineare dal livello 3 al 17 (ambiente, agente, training; poi il training spiegato da dentro, la prova, il confronto e il passaggio
al robot). Parte dagli scheletri e ricava ogni metodo dalle regole di Gymnasium e
dalle equazioni del SAC; ogni costante arriva nel capitolo in cui serve.
La guida di prima, `guida.html`, resta per il livello 16 (il training) e per le pagine di riferimento R1–R3.

**Livello 17 (cambiato il 3 dicembre).** Al posto di `eval_sac.py` (le quattro politiche e i due training a 2 e 5 cm/s, come lo
descrive ancora `guida.html`) ci sono due file, spiegati riga per riga nella parte D di `costruiamo_il_sac.html`:
- `prova_sac.py`: un episodio giocato due volte, con l'ammettenza sola e con l'actor allenato, più grafico e viewer MuJoCo
  (`--viewer`);
- `confronto_sac.py`: 36 episodi (3 pazienti × ritardi 2, 6, 10 ms × sussulti 0, 1, 7, 9), ognuno con l'ammettenza sola e con
  l'actor, a parità di disturbi; scrive tabella, riassunti, `out_sac/confronto_sac.csv` e `out_sac/confronto_sac.png`.

`./studio_sac/verifica 17` controlla questi due file: costanti, ritardi dentro il range del training, pesi della V_CONTACT di
`sac_env.py`, e che i loro episodi coincidano con un episodio scritto nella verifica (ammettenza sola e actor).

| cosa | dove |
|---|---|
| la guida lineare (livelli 3–17) | `studio_sac/costruiamo_il_sac.html` |
| la guida di prima (livelli 0–2, 16, R1–R3) | `studio_sac/guida.html` |
| la teoria: equazioni, gradiente e Adam, il flusso di un aggiornamento | `studio_sac/teoria_sac.html` |
| la verifica di un livello (dalla cartella del progetto) | `./studio_sac/verifica N` (N da 1 a 17) |
| la soluzione completa: guardala solo da bloccato, con `diff` | `studio_sac/soluzione/` |
| gli scheletri originali dei quattro file nuovi | `studio_sac/scheletri/` |
| i numeri attesi dalla verifica | `studio_sac/riferimenti.npz` |
| i sorgenti della guida (a te non servono) | `studio_sac/_officina/` |

I file del SAC sono nella cartella del progetto: `sac_env.py`, `sac.py`, `train_sac.py`, `prova_sac.py`, `confronto_sac.py`,
più le modifiche del livello 2 a `admittance_control.py` e `tissue.py`.

Python: `PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python` (l'unico venv con MuJoCo, PyTorch e Gymnasium).
Su un altro PC: `pip install -r requirements.txt`; il modello del Panda è già nel repo (`mujoco_menagerie/franka_emika_panda`).

## Per chi rigenera la guida lineare (`_officina/lineare/`)
- `python3 build.py` parte dagli scheletri, applica i passi di `c_a.py`, `c_b.py`, `c_c.py` uno dopo l'altro; `c_d.py` (il
  training da dentro e la parte D) non scrive codice: rilegge `train_sac.py`, `prova_sac.py` e `confronto_sac.py` del progetto, e
  `⟦tuo:file|pezzo⟧` dà le righe dei file del progetto com'è adesso (i numeri di riga
  sono quelli del file in quel punto), controlla che ogni riga nuova sia spiegata e che alla fine i file siano la soluzione, esegue
  prove e verifiche nel punto in cui la guida le chiede (in `_banco/`), e scrive `../../costruiamo_il_sac.html`.

## Per chi rigenera la guida di prima (`_officina/`)
Attenzione: questi script (`genera_scheletri.py`, `misura.py`, `build_guida.py`) partono ancora dalla soluzione con `eval_sac.py`
e non conoscono `prova_sac.py` e `confronto_sac.py`.
- `python3 genera_scheletri.py` ricava `../scheletri/` dalla soluzione (`--progetto` li copia anche nel progetto, sovrascrivendo).
- `python3 genera_riferimenti.py` rifà `../riferimenti.npz` (girando main originale e la soluzione).
- `cd _cantiere && $PY ../misura.py ../misure.json` rifà le tabelle misurate della guida.
- `$PY build_guida.py` controlla gli scheletri e la copertura riga per riga, esegue ogni prova e scrive `../guida.html`.
