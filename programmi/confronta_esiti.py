"""I tuoi numeri (esiti/) contro i nostri (esiti_attesi/): un file alla volta, voce per voce.

  python confronta_esiti.py                tutti i file che hai prodotto
  python confronta_esiti.py articolo       uno solo

Le fasi a caso hanno un seme fisso, quindi sullo stesso tipo di computer i numeri tornano quasi identici. Se hai rifatto solo alcune figure si confrontano quelle.
"""
import glob
import json
import os
import sys

QUI = os.path.dirname(os.path.abspath(__file__))
TOLLERANZA = 0.02                                   # sulle somiglianze, che vanno da -1 a 1


def voci(x, nome=""):
    """Tutti i numeri di un JSON, con il loro percorso."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from voci(v, f"{nome}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from voci(v, f"{nome}/{i}")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield nome, float(x)


def leggi(cartella, f):
    return dict(voci(json.load(open(os.path.join(QUI, cartella, f), encoding="utf-8"))))


if __name__ == "__main__":
    nomi = [v + ".json" for v in sys.argv[1:]] or sorted(os.path.basename(v) for v in glob.glob(os.path.join(QUI, "esiti", "*.json")))
    if not nomi:
        sys.exit("in esiti/ non c'e' ancora niente: lancia prima un programma")
    for f in nomi:
        if not all(os.path.exists(os.path.join(QUI, c, f)) for c in ("esiti", "esiti_attesi")):
            print(f"{f}: manca in esiti/ o in esiti_attesi/")
            continue
        tuoi, nostri = leggi("esiti", f), leggi("esiti_attesi", f)
        comuni = [k for k in tuoi if k in nostri]
        if not comuni:
            print(f"{f}: nessuna voce in comune")
            continue
        scarto = {k: abs(tuoi[k] - nostri[k]) / max(1.0, abs(nostri[k])) for k in comuni}         # assoluto fino a 1, relativo oltre
        fuori = sorted((k for k in comuni if scarto[k] > TOLLERANZA + 1e-9), key=lambda k: -scarto[k])
        print(f"{f}: {len(comuni)} numeri a confronto su {len(nostri)}, {len(comuni) - len(fuori)} entro {TOLLERANZA}" + ("" if fuori else "  TORNA"))
        for k in fuori[:8]:
            print(f"    {k}: tu {tuoi[k]:g}, noi {nostri[k]:g}")
