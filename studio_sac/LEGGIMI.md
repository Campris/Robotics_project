# studio_sac — il percorso per costruire il SAC

Apri **`guida.html`** nel browser (doppio clic, o `xdg-open studio_sac/guida.html`): è la guida passo per passo.

| cosa | dove |
|---|---|
| la guida | `studio_sac/guida.html` |
| la verifica di un livello (dalla cartella del progetto) | `./studio_sac/verifica N` (N da 1 a 17) |
| la soluzione completa: guardala solo da bloccato, con `diff` | `studio_sac/soluzione/` |
| gli scheletri originali dei quattro file nuovi | `studio_sac/scheletri/` |
| i numeri attesi dalla verifica | `studio_sac/riferimenti.npz` |
| i sorgenti della guida (a te non servono) | `studio_sac/_officina/` |

I file che scrivi tu sono nella cartella del progetto: `sac_env.py`, `sac.py`, `train_sac.py`, `eval_sac.py`,
più le modifiche del livello 2 a `admittance_control.py` e `tissue.py`.

Python: `PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python` (l'unico venv con MuJoCo, PyTorch e Gymnasium).

## Per chi rigenera la guida (`_officina/`)
- `python3 genera_scheletri.py` ricava `../scheletri/` dalla soluzione (`--progetto` li copia anche nel progetto, sovrascrivendo).
- `python3 genera_riferimenti.py` rifà `../riferimenti.npz` (girando main originale e la soluzione).
- `cd _cantiere && $PY ../misura.py ../misure.json` rifà le tabelle misurate della guida.
- `$PY build_guida.py` controlla gli scheletri e la copertura riga per riga, esegue ogni prova e scrive `../guida.html`.
