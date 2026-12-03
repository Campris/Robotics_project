"""
Costruisce ../../costruiamo_il_sac.html, la guida lineare.      PY=~/Scrivania/Robotics/ppo-minecraft/venv/bin/python
    python3 build.py
1. parte dagli SCHELETRI (../../scheletri/, uguali ai file del progetto al livello 2) e applica i blocchi di contenuto.py
   uno dopo l'altro: ogni numero di riga della pagina e' quello del file com'e' in quel momento della guida;
2. controlla che ogni riga nuova di codice abbia la sua spiegazione e che alla fine i file siano uguali alla soluzione;
3. esegue ogni prova e ogni verifica sui file com'erano in quel punto (in _banco/: main + il livello 2 della soluzione).
   Le uscite sono in cache (cache.json).
"""
import difflib
import hashlib
import html as H
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STUDIO = os.path.normpath(os.path.join(HERE, "..", ".."))
PROG = os.path.dirname(STUDIO)
SK, SOL = os.path.join(STUDIO, "scheletri"), os.path.join(STUDIO, "soluzione")
BANCO = os.path.join(HERE, "_banco")
PY = os.path.expanduser("~/Scrivania/Robotics/ppo-minecraft/venv/bin/python")
CACHE_P = os.path.join(HERE, "cache.json")
FILES = ("sac_env.py", "sac.py", "train_sac.py")
FINITI = ("sac_env.py", "sac.py", "train_sac.py")      # alla fine della guida devono essere uguali alla soluzione
GIA_SCRITTI = ("prova_sac.py", "confronto_sac.py")     # si leggono soltanto (blocchi «leggi»), presi dal progetto

sys.path.insert(0, HERE)
import dsl  # noqa: E402
import contenuto  # noqa: E402,F401  (riempie dsl.BLOCCHI)


def errore(msg):
    print("ERRORE:", msg)
    sys.exit(1)


STATE = {f: open(os.path.join(SK, f), encoding="utf-8").read() for f in FILES}
STATE.update({f: open(os.path.join(PROG, f), encoding="utf-8").read() for f in GIA_SCRITTI})
for f in FILES:
    if STATE[f] != open(os.path.join(PROG, f), encoding="utf-8").read():
        print(f"attenzione: {f} del progetto non e' piu' lo scheletro (la guida parte dallo scheletro)")


# ------------------------------------------------------------------------------------------------ righe
def righe_con(f, pezzo, stato=None):
    s = (stato or STATE)[f].split("\n")
    idx = [i + 1 for i, l in enumerate(s) if pezzo in l]
    if len(idx) != 1:
        errore(f"«{pezzo}» in {f}: {len(idx)} righe la contengono (ne serve una sola): {idx[:6]}")
    return idx[0]


TUOI = {}       # ⟦tuo:file|pezzo⟧: la riga del file com'e' ADESSO nel progetto (i tuoi commenti spostano le righe)


def risolvi(x):
    def r(m):
        f, pezzo = m.group(1).split("|", 1)
        if f.startswith("tuo:"):
            f = f[4:]
            if f not in TUOI:
                TUOI[f] = open(os.path.join(PROG, f), encoding="utf-8").read()
            return str(righe_con(f, pezzo, TUOI))
        return str(righe_con(f, pezzo))
    return re.sub(r"⟦(.+?)⟧", r, x)


# ------------------------------------------------------------------------------------------------ colori del codice
KW = set("def class return for in if elif else while import from as with not and or is None True False raise lambda pass "
         "break continue try except finally yield global assert del".split())
BI = set("self super print len range float int str dict list tuple min max sum abs zip isinstance open getattr".split())
TOK = re.compile(r'''(?P<com>\#[^\n]*)|(?P<str>[rRbBfFuU]{0,2}(?:"""[\s\S]*?(?:"""|$)|\'\'\'[\s\S]*?(?:\'\'\'|$)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|(?P<num>\b\d[\d_]*\.?\d*(?:[eE][-+]?\d+)?\b)|(?P<name>[A-Za-z_]\w*)|(?P<ws>\s+)|(?P<op>.)''')


def colora(testo):
    """Restituisce una lista di righe HTML (una per riga di testo), con le classi dei colori."""
    righe, cur = [], []
    for m in TOK.finditer(testo):
        k, v = m.lastgroup, m.group()
        cls = {"com": "k-com", "str": "k-str", "num": "k-num"}.get(k)
        if k == "name":
            cls = "k-kw" if v in KW else ("k-bi" if v in BI else None)
        parti = v.split("\n")
        for j, p in enumerate(parti):
            if j > 0:
                righe.append("".join(cur))
                cur = []
            if p:
                cur.append(f'<span class="{cls}">{H.escape(p)}</span>' if cls else H.escape(p))
    righe.append("".join(cur))
    return righe


def codice_html(righe, primo, tipi, file="", titolo=""):
    col = colora("\n".join(righe))
    out = []
    for i, (l, tp) in enumerate(zip(col, tipi)):
        n = "" if primo is None else str(primo + i)
        out.append(f'<span class="r {tp or ""}"><span class="n">{n}</span><span class="l">{l or " "}</span></span>')
    testa = f'<div class="ct"><span class="cf">{H.escape(file)}</span>{titolo}</div>' if (file or titolo) else ""
    return f'<figure class="code">{testa}<pre>{"".join(out)}</pre></figure>'


def spiega_html(f, spiega, righe, primo, nuove=None):
    """spiega: [(pezzo | (pezzo1, pezzo2), testo)] sulle righe `righe` che nel file partono da `primo`."""
    coperte, out = set(), []
    for chiave, testo in spiega:
        if isinstance(chiave, tuple):
            i0 = [i for i, l in enumerate(righe) if chiave[0] in l]
            if not i0:
                errore(f"{f}: spiegazione per «{chiave[0]}»: riga non trovata nel blocco")
            i0 = i0[0]
            i1 = [i for i, l in enumerate(righe) if i >= i0 and chiave[1] in l]
            if not i1:
                errore(f"{f}: spiegazione fino a «{chiave[1]}»: riga non trovata nel blocco")
            i1 = i1[0]
        else:
            idx = ([i for i, l in enumerate(righe) if l.strip() == chiave[1:]] if chiave.startswith("=")
                   else [i for i, l in enumerate(righe) if chiave in l])
            if len(idx) != 1:
                errore(f"{f}: spiegazione per «{chiave}»: {len(idx)} righe del blocco la contengono")
            i0 = i1 = idx[0]
        coperte.update(range(i0, i1 + 1))
        rn = f"{primo + i0}" if i0 == i1 else f"{primo + i0}–{primo + i1}"
        out.append(f'<div class="sp"><span class="rn">{rn}</span><div>{risolvi(testo)}</div></div>')
    if nuove is not None:
        for i in nuove:
            l = righe[i].strip()
            if l and not l.startswith("#") and i not in coperte:
                errore(f"{f}, riga {primo + i}: riga nuova senza spiegazione: {l[:80]}")
    return f'<div class="spiega">{"".join(out)}</div>' if out else ""


# ------------------------------------------------------------------------------------------------ esecuzione
cache = json.load(open(CACHE_P, encoding="utf-8")) if os.path.exists(CACHE_P) else {}


def prepara_banco():
    if not os.path.isdir(BANCO):
        os.makedirs(BANCO)
        a = subprocess.run(["git", "-C", PROG, "archive", "main"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", BANCO], input=a, check=True)
    for f in ("admittance_control.py", "tissue.py"):
        shutil.copy(os.path.join(SOL, f), BANCO)


def scrivi_stato():
    for f in FILES:
        open(os.path.join(BANCO, f), "w", encoding="utf-8").write(STATE[f])


def chiave(*x):
    return hashlib.sha256(("|".join(STATE[f] for f in FILES) + "|" + "|".join(map(str, x))).encode()).hexdigest()


def esegui(codice, fallisce=False):
    k = chiave("prova", fallisce, codice)
    if k in cache:
        return cache[k]
    scrivi_stato()
    env = dict(os.environ, PYTHONWARNINGS="ignore", PY=PY)
    if codice.startswith("$ "):
        r = subprocess.run(["bash", "-c", codice[2:]], cwd=BANCO, capture_output=True, text=True, env=env, timeout=3600)
    else:
        open(os.path.join(BANCO, "_prova.py"), "w", encoding="utf-8").write(codice + "\n")
        r = subprocess.run([PY, "_prova.py"], cwd=BANCO, capture_output=True, text=True, env=env, timeout=1800)
    if fallisce:
        if r.returncode == 0:
            errore(f"la prova doveva fermarsi con un errore e invece e' andata:\n{codice}")
        righe = [l for l in r.stderr.strip().split("\n") if l.strip()]
        out = (r.stdout.rstrip() + "\n" if r.stdout.strip() else "") + (righe[-1] if righe else "")
    else:
        if r.returncode != 0:
            errore(f"la prova e' fallita:\n{codice}\n--- stderr:\n{r.stderr[-2500:]}")
        out = r.stdout.rstrip()
    out = out.replace(BANCO, PROG)
    cache[k] = out
    json.dump(cache, open(CACHE_P, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("  eseguita:", codice.strip().split("\n")[0][:70])
    return out


def esegui_verifica(n):
    k = chiave("verifica", n, open(os.path.join(STUDIO, "verifica.py"), encoding="utf-8").read())
    if k in cache:
        return cache[k]
    scrivi_stato()
    env = dict(os.environ, SAC_PROGETTO=BANCO, PYTHONWARNINGS="ignore")
    r = subprocess.run([PY, os.path.join(STUDIO, "verifica.py"), n], capture_output=True, text=True, env=env, timeout=3600)
    out = (r.stdout + r.stderr).strip().replace(BANCO, PROG)
    if r.returncode != 0 or "SUPERATO" not in out:
        errore(f"la verifica {n} non passa in questo punto della guida:\n{out[-2500:]}")
    cache[k] = out
    json.dump(cache, open(CACHE_P, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("  verifica:", n)
    return out


# ------------------------------------------------------------------------------------------------ i blocchi
prepara_banco()
corpo, indice, capitoli = [], [], []
cap_cur, parte_cur = None, "0"
n_scrivi = n_righe = 0
for b in dsl.BLOCCHI:
    k = b["k"]
    if k == "parte":
        corpo.append(f'<section class="parte" id="{b["id"]}"><p class="pt-l">{H.escape(b["id"].replace("parte-", "Parte "))}</p>'
                     f'<h2>{b["titolo"]}</h2><p class="pt-s">{b["sotto"]}</p></section>')
        indice.append(("parte", b["id"], b["titolo"], ""))
        parte_cur = b["id"].replace("parte-", "")
    elif k == "cap":
        if cap_cur:
            corpo.append(f'<label class="fatto"><input type="checkbox" data-cap="{cap_cur}"> Ho finito questo capitolo</label></section>')
        cap_cur = b["id"]
        liv = f'<span class="liv">livello {b["liv"]}</span>' if b["liv"] else ""
        corpo.append(f'<section class="cap" id="{b["id"]}"><header class="cap-h">{liv}<h2>{b["titolo"]}</h2>'
                     f'<p class="cap-s">{b["sotto"]}</p></header>')
        indice.append(("cap", b["id"], b["titolo"], b["liv"]))
        capitoli.append(dict(id=b["id"], titolo=b["titolo"], liv=b["liv"], corto=b["corto"], parte=parte_cur))
    elif k == "t":
        corpo.append(f'<div class="prosa">{risolvi(b["html"])}</div>')
    elif k == "html":
        corpo.append(risolvi(b["html"]))
    elif k == "leggi":
        f = b["file"]
        a = b["da"] if isinstance(b["da"], int) else righe_con(f, b["da"])
        z = b["a"] if isinstance(b["a"], int) else [i + 1 for i, l in enumerate(STATE[f].split("\n")) if i + 1 >= a and b["a"] in l][0]
        righe = STATE[f].split("\n")[a - 1:z]
        corpo.append(codice_html(righe, a, [None] * len(righe), f, f' · righe {a}–{z}, ci sono già' if z > a else f' · riga {a}'))
        corpo.append(spiega_html(f, b["spiega"], righe, a))
    elif k == "scrivi":
        f, trova, con = b["file"], b["trova"], b["con"]
        s = "\n" + STATE[f] + "\n"
        cerca = "\n" + trova + "\n"
        if s.count(cerca) != 1:
            errore(f"{f}: il testo da sostituire compare {s.count(cerca)} volte:\n{trova}")
        i = s.index(cerca)
        a0 = s[:i + 1].count("\n")                     # riga (1-based) dove comincia «trova»
        vecchie, nuove = trova.split("\n"), con.split("\n")
        b0 = a0 + len(vecchie) - 1
        tv, tn, idx_nuove = [None] * len(vecchie), [None] * len(nuove), []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, vecchie, nuove, autojunk=False).get_opcodes():
            for x in range(i1, i2):
                tv[x] = "gia" if tag == "equal" else "via"
            for x in range(j1, j2):
                tn[x] = "gia" if tag == "equal" else "nuova"
                if tag != "equal":
                    idx_nuove.append(x)
        prima_html = ""
        tolte = [x for x in tv if x == "via"]
        rng = f"riga {a0}" if a0 == b0 else f"righe {a0}–{b0}"
        if tolte:
            prima_html = (f'<p class="lab">Adesso, {rng}:</p>' + codice_html(vecchie, a0, tv, f, ""))
        STATE[f] = s[1:i + 1] + con + s[i + len(cerca) - 1:-1]
        b1 = a0 + len(nuove) - 1
        rn = f"riga {a0}" if a0 == b1 else f"righe {a0}–{b1}"
        dopo_lab = "Diventano" if tolte else "Scrivi"
        nota = " (le righe in grigio ci sono già: servono a trovare il punto)" if "gia" in tn else ""
        tit = f'<p class="pz">{risolvi(b["titolo"])}</p>' if b["titolo"] else ""
        corpo.append(f'<div class="scrivi">{tit}{prima_html}<p class="lab">{dopo_lab}, {rn}{nota}:</p>'
                     + codice_html(nuove, a0, tn, f, "") + spiega_html(f, b["spiega"], nuove, a0, idx_nuove) + "</div>")
        n_scrivi += 1
        n_righe += len(idx_nuove)
    elif k == "prova":
        out = esegui(b["codice"], b["fallisce"])
        nota = f'<p class="pn">{risolvi(b["nota"])}</p>' if b["nota"] else ""
        cls = "out err" if b["fallisce"] else "out"
        if b["codice"].startswith("$ "):
            testa = f'<p class="lab">{b["titolo"]} · nel terminale, dalla cartella del progetto:</p><pre class="cmd">{H.escape(b["codice"])}</pre>'
        else:
            testa = (f'<p class="lab">{b["titolo"]} · salvala come <code>prova.py</code> nella cartella del progetto e lancia '
                     f'<code>$PY prova.py</code></p>' + codice_html(b["codice"].split("\n"), None, [None] * (b["codice"].count("\n") + 1)))
        corpo.append(f'<div class="prova">{testa}<p class="lab">Esce:</p><pre class="{cls}">{H.escape(out)}</pre>{nota}</div>')
    elif k == "verifica":
        out = esegui_verifica(b["n"])
        corpo.append(f'<div class="verif"><p class="lab">Verifica, dalla cartella del progetto:</p>'
                     f'<pre class="cmd">./studio_sac/verifica {b["n"]}</pre><pre class="out ok">{H.escape(out)}</pre></div>')
if cap_cur:
    corpo.append(f'<label class="fatto"><input type="checkbox" data-cap="{cap_cur}"> Ho finito questo capitolo</label></section>')

for f in FINITI:
    sol = open(os.path.join(SOL, f), encoding="utf-8").read()
    if STATE[f] != sol:
        d = "\n".join(list(difflib.unified_diff(sol.split("\n"), STATE[f].split("\n"), "soluzione", "guida", lineterm=""))[:40])
        errore(f"alla fine della guida {f} non e' uguale alla soluzione:\n{d}")
print("alla fine della guida i file sono uguali alla soluzione:", ", ".join(FINITI))

# ------------------------------------------------------------------------------------------------ la pagina
toc = []
for tipo, id_, tit, liv in indice:
    if tipo == "parte":
        toc.append(f'<li class="tp"><a href="#{id_}">{tit}</a></li>')
    else:
        lv = f'<span class="tl">{liv}</span>' if liv else '<span class="tl">·</span>'
        toc.append(f'<li class="tc" data-cap="{id_}"><a href="#{id_}">{lv}{tit}</a></li>')
tpl = open(os.path.join(HERE, "pagina.html"), encoding="utf-8").read()
page = (tpl.replace("__CORPO__", "\n".join(corpo)).replace("__INDICE__", "".join(toc))
        .replace("__CAPITOLI__", json.dumps(capitoli, ensure_ascii=False)))
out = os.path.join(STUDIO, "costruiamo_il_sac.html")
open(out, "w", encoding="utf-8").write(page)
print(f"scritto {out}: {len(page) // 1024} KB, {len(capitoli)} capitoli, {n_scrivi} modifiche, {n_righe} righe nuove spiegate")
