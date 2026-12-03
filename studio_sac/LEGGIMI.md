# studio_sac — il percorso per costruire il SAC

Apri **`costruiamo_il_sac.html`** nel browser (doppio clic, o `xdg-open studio_sac/costruiamo_il_sac.html`): è la guida
lineare dal livello 3 al 15 (ambiente, agente, training). Parte dagli scheletri e ricava ogni metodo dalle regole di Gymnasium e
dalle equazioni del SAC; ogni costante arriva nel capitolo in cui serve.
La guida di prima, `guida.html`, resta per i livelli 16–17 (i due training e la valutazione) e per le pagine di riferimento R1–R3.

| cosa | dove |
|---|---|
| la guida lineare (livelli 3–15) | `studio_sac/costruiamo_il_sac.html` |
| la guida di prima (livelli 0–2, 16–17, R1–R3) | `studio_sac/guida.html` |
| la teoria: equazioni, gradiente e Adam, il flusso di un aggiornamento | `studio_sac/teoria_sac.html` |
| la verifica di un livello (dalla cartella del progetto) | `./studio_sac/verifica N` (N da 1 a 17) |
| la soluzione completa: guardala solo da bloccato, con `diff` | `studio_sac/soluzione/` |
| gli scheletri originali dei quattro file nuovi | `studio_sac/scheletri/` |
| i numeri attesi dalla verifica | `studio_sac/riferimenti.npz` |
| i sorgenti della guida (a te non servono) | `studio_sac/_officina/` |

I file che scrivi tu sono nella cartella del progetto: `sac_env.py`, `sac.py`, `train_sac.py`, `eval_sac.py`,
più le modifiche del livello 2 a `admittance_control.py` e `tissue.py`.

Python: `PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python` (l'unico venv con MuJoCo, PyTorch e Gymnasium).

## Per chi rigenera la guida lineare (`_officina/lineare/`)
- `python3 build.py` parte dagli scheletri, applica i passi di `c_a.py`, `c_b.py`, `c_c.py` uno dopo l'altro (i numeri di riga
  sono quelli del file in quel punto), controlla che ogni riga nuova sia spiegata e che alla fine i file siano la soluzione, esegue
  prove e verifiche nel punto in cui la guida le chiede (in `_banco/`), e scrive `../../costruiamo_il_sac.html`.

## Per chi rigenera la guida di prima (`_officina/`)
- `python3 genera_scheletri.py` ricava `../scheletri/` dalla soluzione (`--progetto` li copia anche nel progetto, sovrascrivendo).
- `python3 genera_riferimenti.py` rifà `../riferimenti.npz` (girando main originale e la soluzione).
- `cd _cantiere && $PY ../misura.py ../misure.json` rifà le tabelle misurate della guida.
- `$PY build_guida.py` controlla gli scheletri e la copertura riga per riga, esegue ogni prova e scrive `../guida.html`.
