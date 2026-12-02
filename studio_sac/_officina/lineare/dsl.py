"""Mattoni della guida «Costruiamo il SAC». Ogni chiamata aggiunge un blocco a BLOCCHI, nell'ordine in cui si legge.

parte(id, titolo, sotto)            inizio di una parte (A ambiente, B agente, C training)
cap(id, liv, titolo, sotto)         un capitolo; liv e' il numero della verifica (o "" se non c'e')
t(html)                             prosa; ⟦file|pezzo⟧ diventa il numero della riga del TUO file che contiene «pezzo»
                                    in quel momento della guida
scrivi(file, trova, con, spiega)    una modifica: «trova» e' il testo che c'e' adesso (unico nel file), «con» quello che
                                    lo sostituisce; spiega = [(pezzo o (pezzo_inizio, pezzo_fine), spiegazione), ...]:
                                    ogni riga nuova di codice deve avere la sua spiegazione
leggi(file, da, a, spiega)          righe che ci sono gia' (da e a sono pezzi di riga), spiegate
prova(codice, fallisce=False)       eseguita davvero sui file com'erano in quel punto; nella pagina c'e' l'uscita vera
verifica(n)                         ./studio_sac/verifica n, eseguita sui file com'erano in quel punto
html(x)                             HTML grezzo (figure, tabelle)
"""

BLOCCHI = []


def parte(id, titolo, sotto=""):
    BLOCCHI.append(dict(k="parte", id=id, titolo=titolo, sotto=sotto))


def cap(id, liv, titolo, sotto="", corto=""):
    BLOCCHI.append(dict(k="cap", id=id, liv=liv, titolo=titolo, sotto=sotto, corto=corto or titolo))


def t(x):
    BLOCCHI.append(dict(k="t", html=x))


def html(x):
    BLOCCHI.append(dict(k="html", html=x))


def scrivi(file, trova, con, spiega=(), titolo=""):
    BLOCCHI.append(dict(k="scrivi", file=file, trova=trova, con=con, spiega=list(spiega), titolo=titolo))


def leggi(file, da, a, spiega=(), titolo=""):
    BLOCCHI.append(dict(k="leggi", file=file, da=da, a=a, spiega=list(spiega), titolo=titolo))


def prova(codice, fallisce=False, titolo="Prova", nota=""):
    BLOCCHI.append(dict(k="prova", codice=codice, fallisce=fallisce, titolo=titolo, nota=nota))


def verifica(n):
    BLOCCHI.append(dict(k="verifica", n=str(n)))


# ---------------------------------------------------------------- righe esatte dalla soluzione e dagli scheletri
import os as _os

_D = _os.path.dirname(_os.path.abspath(__file__))
_CART = dict(sol=_os.path.join(_D, "..", "..", "soluzione"), sk=_os.path.join(_D, "..", "..", "scheletri"))


def _righe(dove, f):
    return open(_os.path.join(_CART[dove], f), encoding="utf-8").read().split("\n")


def _una(r, pezzo, f):
    if pezzo == "":
        return ""
    idx = [l for l in r if l.startswith(pezzo[1:])] if pezzo.startswith("^") else [l for l in r if pezzo in l]
    if len(idx) != 1:
        raise SystemExit(f"ERRORE contenuto: «{pezzo}» in {f}: {len(idx)} righe la contengono")
    return idx[0]


def S(f, *pezzi):
    """Le righe della SOLUZIONE che contengono questi pezzi ("" = riga vuota), unite: il testo esatto da scrivere."""
    r = _righe("sol", f)
    return "\n".join(_una(r, p, f) for p in pezzi)


def SR(f, da, a, dopo=None):
    """Le righe della SOLUZIONE dalla riga che contiene «da» alla prima dopo che contiene «a». Con «dopo», «da» si cerca
    (la prima volta) a partire dalla riga, unica, che contiene «dopo»: serve quando «da» compare piu' volte nel file."""
    r = _righe("sol", f)
    if dopo is None:
        i = r.index(_una(r, da, f))
    else:
        i0 = r.index(_una(r, dopo, f))
        i = next(k for k in range(i0, len(r)) if da in r[k])
    j = next(k for k in range(i, len(r)) if a in r[k])
    return "\n".join(r[i:j + 1])


def K(f, *pezzi):
    """Le righe dello SCHELETRO che contengono questi pezzi: il testo esatto che c'e' adesso."""
    r = _righe("sk", f)
    return "\n".join(_una(r, p, f) for p in pezzi)
