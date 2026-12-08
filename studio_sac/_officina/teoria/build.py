"""Costruisce ../../teoria_sac.html da parte1.html + parte2.html, con parte_a.html (l'ammettenza) al posto di <!--@PARTE_A@-->.

Nei sorgenti le formule stanno fra $…$ e si scrivono in testo semplice:
  una lettera sola è una variabile (corsivo), le parole (log, min, media) restano dritte,
  _x o _{…} è un pedice, ^x o ^{…} un apice, ~Q mette la barra (la copia lenta), ' diventa ′.
"""
import html
import re
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

QUI = Path(__file__).parent
DRITTE = {"Σ"}  # lettere sole che restano dritte


def formula(src):
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c == "~":
            out.append(f'<i class="bar">{html.escape(src[i + 1])}</i>')
            i += 2
            continue
        if c in "_^":
            tag = "sub" if c == "_" else "sup"
            if src[i + 1] == "{":
                j, liv = i + 2, 1
                while liv:
                    liv += {"{": 1, "}": -1}.get(src[j], 0)
                    j += 1
                dentro, i = src[i + 2:j - 1], j
            else:
                dentro, i = src[i + 1], i + 2
            out.append(f"<{tag}>{formula(dentro)}</{tag}>")
            continue
        if c.isalpha():
            j = i
            while j < len(src) and (src[j].isalpha() or unicodedata.category(src[j]) == "Mn"):
                j += 1
            parola = src[i:j]
            lettere = sum(1 for x in parola if x.isalpha())
            out.append(f"<i>{parola}</i>" if lettere == 1 and parola not in DRITTE else parola)
            i = j
            if parola == "log" and src[i:i + 1] == " ":
                out.append("\u00a0")
                i += 1
            continue
        out.append("′" if c == "'" else html.escape(c))
        i += 1
    return "".join(out)


def costruisci():
    testo = (QUI / "parte1.html").read_text() + (QUI / "parte2.html").read_text()
    if testo.count("<!--@PARTE_A@-->") != 1:
        sys.exit("in parte1.html manca il segnaposto <!--@PARTE_A@--> (o ce n'è più di uno)")
    testo = testo.replace("<!--@PARTE_A@-->", (QUI / "parte_a.html").read_text())   # la teoria dell'ammettenza, prima del SAC
    def conv(m):
        return f'<span class="m">{formula(re.sub(r" {2,}", "\u2003\u2003", m.group(1)).replace(" ]", "\u00a0]"))}</span>'
    testo = re.sub(r'<span class="m">([^<]*)</span>', conv, testo)
    testo = re.sub(r"\$([^$\n]+)\$", conv, testo)
    if "$" in testo:
        sys.exit("c'è un $ rimasto solo: " + testo[testo.index("$") - 80:testo.index("$") + 20])

    class Controllo(HTMLParser):
        VUOTI = {"meta", "link", "br", "wbr", "img", "input", "hr", "path", "rect", "line", "circle", "polygon", "stop"}

        def __init__(self):
            super().__init__()
            self.pila = []

        def handle_starttag(self, tag, attrs):
            if tag not in self.VUOTI:
                self.pila.append((tag, self.getpos()))

        def handle_startendtag(self, tag, attrs):
            pass

        def handle_endtag(self, tag):
            if tag in self.VUOTI:
                return
            if not self.pila or self.pila[-1][0] != tag:
                sys.exit(f"tag chiuso male: </{tag}> alla riga {self.getpos()[0]}, aperto: {self.pila[-3:]}")
            self.pila.pop()

    p = Controllo()
    p.feed(testo)
    if p.pila:
        sys.exit(f"tag rimasti aperti: {p.pila}")
    ids = re.findall(r'id="([^"]+)"', testo)
    for ref in set(re.findall(r'href="#([^"]+)"', testo)):
        if ref not in ids:
            sys.exit(f"link a una sezione che non c'è: #{ref}")
    dest = QUI.parent.parent / "teoria_sac.html"
    dest.write_text(testo)
    print(f"scritto {dest} ({len(testo.encode()) // 1024} KB)")


if __name__ == "__main__":
    costruisci()
