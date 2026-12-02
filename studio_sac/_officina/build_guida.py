"""
Costruisce ../guida.html: la guida passo per passo.
    python3 build_guida.py
1. prende i testi dei livelli da contenuti.py, e «Prima di cominciare» e i passi da guida_a/b/c.py;
2. CONTROLLA che gli scheletri (../scheletri/) siano quelli generati dalla soluzione, che ogni riga di codice dei passi
   abbia la sua spiegazione, e che ogni riga di sac_env.py, sac.py, train_sac.py ed eval_sac.py stia in un passo;
   per i file di prof che si modificano (admittance_control.py, tissue.py) mostra le righe com'erano in main;
3. ESEGUE ogni esempio, ogni prova e ogni errore tipico sulla soluzione (in _cantiere/, i file di main con sopra
   ../soluzione/) e mette nella pagina l'uscita vera. Le uscite sono in cache (prove_cache.json).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import contenuti as C
import guida_a
import guida_b
import guida_c
import genera_scheletri

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.normpath(os.path.join(HERE, "..", "soluzione"))
CANT = os.path.join(HERE, "_cantiere")
PROG = os.path.normpath(os.path.join(HERE, "..", ".."))
PY = os.path.expanduser("~/Scrivania/Robotics/ppo-minecraft/venv/bin/python")
CACHE_P = os.path.join(HERE, "prove_cache.json")
TUTTO = ("sac_env.py", "sac.py", "train_sac.py", "eval_sac.py")

PRIMA = {**guida_a.PRIMA, **guida_b.PRIMA, **guida_c.PRIMA}
PASSI = {**guida_a.PASSI, **guida_b.PASSI, **guida_c.PASSI}
FILES = {f: open(os.path.join(SOL, f), encoding="utf-8").read().split("\n")
         for f in TUTTO + ("admittance_control.py", "tissue.py")}
import difflib


def _mappa(a, b):
    """riga di a (1-based) -> riga di b, per le righe rimaste uguali"""
    m = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            m.update({i1 + k + 1: j1 + k + 1 for k in range(i2 - i1)})
    return m


MAIN = {f: subprocess.run(["git", "-C", PROG, "show", f"main:{f}"], capture_output=True, text=True, check=True).stdout.split("\n")
        for f in ("admittance_control.py", "tissue.py")}
MAPPA = {f: _mappa(MAIN[f], FILES[f]) for f in MAIN}


def errore(msg):
    print("ERRORE:", msg)
    sys.exit(1)


# ---------------------------------------------------------------- 2. scheletri e copertura riga per riga
for f in TUTTO:
    sk = open(os.path.join(HERE, "..", "scheletri", f), encoding="utf-8").read()
    if sk != genera_scheletri.scheletro(f):
        errore(f"scheletri/{f} non e' quello generato dalla soluzione: rilancia python3 genera_scheletri.py")
def coperte(righe):
    s = set()
    for k in righe:
        s.update(range(k[0], k[1] + 1) if isinstance(k, tuple) else [k])
    return s


da_coprire = {f: set() for f in TUTTO}
for n, passi in PASSI.items():
    for p in passi:
        if not p["f"]:
            continue
        cop = coperte(p["righe"])
        for k in cop:
            if not p["a"] <= k <= p["b"]:
                errore(f"livello {n}, passo «{p['titolo']}»: la spiegazione della riga {k} è fuori dal passo ({p['a']}-{p['b']})")
        for i in range(p["a"], p["b"] + 1):
            t = FILES[p["f"]][i - 1].strip()
            if t and not t.startswith("#") and i not in cop:
                errore(f"livello {n}, passo «{p['titolo']}»: la riga {i} di {p['f']} non ha spiegazione: {t[:70]}")
        if p["f"] in da_coprire:
            da_coprire[p["f"]].update(range(p["a"], p["b"] + 1))
for f in TUTTO:
    for i, t in enumerate(FILES[f], 1):
        if t.strip() and not t.strip().startswith("#") and i not in da_coprire[f]:
            errore(f"{f}, riga {i}: non sta in nessun passo: {t.strip()[:70]}")
print("copertura: ogni riga di codice ha la sua spiegazione")

# ---------------------------------------------------------------- 3. esecuzione degli esempi
firma_sol = hashlib.sha256("".join("".join(v) for v in FILES.values()).encode()).hexdigest()[:12]
cache = json.load(open(CACHE_P, encoding="utf-8")) if os.path.exists(CACHE_P) else {}


def prepara_cantiere():
    if not os.path.isdir(CANT):
        os.makedirs(CANT)
        a = subprocess.run(["git", "-C", PROG, "archive", "main"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", CANT], input=a, check=True)
    for f in os.listdir(SOL):
        if f.endswith(".py"):
            shutil.copy(os.path.join(SOL, f), CANT)


def esegui(codice, deve_fallire=False):
    key = hashlib.sha256((firma_sol + "|" + str(deve_fallire) + "|" + codice).encode()).hexdigest()
    if key in cache:
        return cache[key]
    if ("out_sac" in codice or "eval_sac.py |" in codice) and not os.path.isdir(os.path.join(CANT, "out_sac")):
        print("  SALTATO (mancano i training di riferimento in _cantiere/out_sac):", codice.split("\n")[0][:50])
        return "(uscita dei training di riferimento: in arrivo)"
    env = dict(os.environ, PY=PY, PYTHONWARNINGS="ignore", SAC_PROGETTO=CANT)
    if codice.startswith("$ "):
        cmd = ["bash", "-c", codice[2:]]
    else:
        path = os.path.join(CANT, "_esempio.py")
        open(path, "w", encoding="utf-8").write(codice + "\n")
        cmd = [PY, "_esempio.py"]
    r = subprocess.run(cmd, cwd=CANT, capture_output=True, text=True, env=env, timeout=900)
    if deve_fallire:
        if r.returncode != 0:
            righe = [l for l in r.stderr.strip().split("\n") if l.strip()]
            out = righe[-1] if righe else "(errore senza messaggio)"
        else:
            out = r.stdout.rstrip()
    else:
        if r.returncode != 0:
            errore(f"l'esempio è fallito:\n{codice}\n--- stderr:\n{r.stderr[-1500:]}")
        out = r.stdout.rstrip()
    out = out.replace(CANT, PROG)
    cache[key] = out
    json.dump(cache, open(CACHE_P, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("  eseguito:", codice.split("\n")[0][:60])
    return out


def parola(n):
    return hashlib.sha256(f"sac-progetto-{n}".encode()).hexdigest()[:5].upper()


prepara_cantiere()
ris = {}
rp = os.path.join(HERE, "risultati.json")
if os.path.exists(rp):
    ris = json.load(open(rp, encoding="utf-8"))

livelli = []
for lv in C.LIVELLI:
    n = lv["n"]
    d = dict(n=n, titolo=lv["titolo"], file=lv["file"], sotto=lv["sotto"], teoria=lv.get("teoria", ""),
             dove_siamo=lv.get("dove_siamo", ""), alla_fine=lv.get("alla_fine", ""),
             verifica=lv.get("verifica", ""), domande=[list(x) for x in lv.get("domande", [])],
             parola=parola(n) if n > 0 and not lv.get("rif") else "", rif=bool(lv.get("rif")), etichetta=lv.get("etichetta", ""))
    d["prima"] = [dict(termine=v["termine"], spiegazione=v["spiegazione"], codice=v["codice"],
                       uscita=esegui(v["codice"]) if v["codice"] else None) for v in PRIMA.get(n, [])]
    passi = []
    for k, p in enumerate(PASSI.get(n, []), 1):
        q = dict(num=f"{n}.{k}", titolo=p["titolo"], f=p["f"], a=p["a"], b=p["b"], intro=p["intro"],
                 perche=p["perche"], quando=p["quando"], dove=p["dove"], prova_tu=p.get("prova_tu", ""), righe=[])
        if p["prima"]:
            # le righe di main come sono nel TUO file prima di questo passo: spostate delle righe aggiunte dai passi
            # precedenti (che stanno piu' in alto: i passi vanno dall'alto in basso), cioe' di quanto si e' spostata
            # l'ultima riga rimasta uguale prima del blocco
            a0, b0 = p["prima"]
            m = MAPPA[p["f"]]
            k = max(i for i in m if i <= a0)
            dk = m[k] - k
            q["prima"] = dict(a=a0 + dk, b=b0 + dk, righe=[dict(n=i + dk, code=MAIN[p["f"]][i - 1]) for i in range(a0, b0 + 1)])
        if p["f"]:
            fine = {}
            for key, txt in p["righe"].items():
                fine[key[1] if isinstance(key, tuple) else key] = txt
            for i in range(p["a"], p["b"] + 1):
                q["righe"].append(dict(n=i, code=FILES[p["f"]][i - 1], ann=fine.get(i)))
        if p["prova"]:
            q["prova"] = dict(code=p["prova"][2:] if p["prova"].startswith("$ ") else p["prova"],
                              shell=p["prova"].startswith("$ "), out=esegui(p["prova"]))
        if p["errore"]:
            desc, cod = p["errore"]
            q["errore"] = dict(desc=desc, code=cod, out=esegui(cod, deve_fallire=True) if cod else None)
        passi.append(q)
    d["passi"] = passi
    if lv.get("risultati_training"):
        d["extra"] = ris.get("training_html", "<p class='muted'>Risultati del training di riferimento: in arrivo.</p>")
    if lv.get("risultati_eval"):
        d["extra"] = ris.get("eval_html", "<p class='muted'>Risultati della valutazione: in arrivo.</p>")
    livelli.append(d)

tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
page = tpl.replace("__DATI__", json.dumps(livelli, ensure_ascii=False).replace("</", "<\\/"))
out = os.path.normpath(os.path.join(HERE, "..", "guida.html"))
open(out, "w", encoding="utf-8").write(page)
nr = sum(len(p["righe"]) for x in livelli for p in x["passi"])
print(f"scritto {out}: {len(page) // 1024} KB, {len(livelli)} livelli, {sum(len(x['passi']) for x in livelli)} passi, "
      f"{nr} righe spiegate, {sum(len(x['prima']) for x in livelli)} voci «Prima di cominciare»")
