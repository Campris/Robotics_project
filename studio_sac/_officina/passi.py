"""Mattoni dei contenuti della guida riga per riga (usati da guida_a.py, guida_a_passi.py, guida_b.py, guida_c.py)."""


def passo(titolo, f, a, b, intro, righe, perche="", quando="", prova=None, errore=None, dove="", prima=None, prova_tu=""):
    """Un passo della guida.
    f, a, b   le righe a..b del file f della SOLUZIONE: sono i numeri che avrai nel tuo file dopo questo passo
    intro     cosa facciamo adesso e perche' proprio adesso (la voce del mentore)
    dove      in che punto del tuo file si scrive: la riga da cercare, cosa c'e' scritto, cosa fare
    prima     (a0, b0): per i file di prof che modifichi, le righe a0..b0 come sono ADESSO in main (prima del passo)
    righe     {riga o (prima, ultima): spiegazione}: ogni riga di codice deve averne una
    perche, quando, prova (codice eseguito davvero sulla soluzione), errore (descrizione, codice che lo mostra o None)
    prova_tu  se c'e': il codice del passo resta nascosto (restano le spiegazioni riga per riga, come traccia) e questo
              testo dice cosa provare a scrivere da solo; la soluzione si apre con un bottone."""
    return dict(titolo=titolo, f=f, a=a, b=b, intro=intro, righe=righe, perche=perche, quando=quando,
                prova=prova, errore=errore, dove=dove, prima=prima, prova_tu=prova_tu)


def voce(termine, spiegazione, codice=None):
    """Una voce di «Prima di cominciare»: un costrutto di Python o PyTorch, spiegato da zero, con un esempio eseguito."""
    return dict(termine=termine, spiegazione=spiegazione, codice=codice)
