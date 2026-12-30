"""Tutte le mappe pubblicate sopra le stesse rifatte dalla sola fotografia radar della superficie: con la catena e con la formula.

  python insieme.py        -> esiti/insieme.png      (legge i file scritti da `riproduci.py articolo`, `vesuvio.py` e `lettura.py`)

I colori sono quelli degli articoli; ogni riquadro ha la sua scala, presa sotto il primo ventesimo della mappa, con il fondo tagliato in modo che la
mediana abbia lo stesso colore della pubblicata (riproduci.colori).
"""
import json
import os

import numpy as np

import articolo as a
import vesuvio as v
from riproduci import ESITI, colori, virgola

RIGHE = {"pubblicata": "pubblicata", "nostro": "rifatta con la catena", "formula": "rifatta con la formula"}


def carica():
    """(nome, titolo di ogni riga, {pubblicata, nostro, formula}) di ogni mappa."""
    letture, F = json.load(open(os.path.join(ESITI, "lettura.json"))), np.load(os.path.join(ESITI, "lettura.npz"))
    for serie, nomi in (("articolo", {k: f"Cheope {k}b" for k in a.FIGURE}), ("vesuvio", {k: "Vesuvio " + n[5:] for k, n in v.NOME.items()})):
        numeri = json.load(open(os.path.join(ESITI, f"{serie}.json")))
        for k, nome in nomi.items():
            with np.load(os.path.join(ESITI, f"{serie}_fig{k}.npz")) as m:
                M = {q: np.where(np.isfinite(m["pubblicata"]), m[q], np.nan).astype(float) for q in ("pubblicata", "nostro")}
            f = letture[nome]["formula"]["formula"]
            yield {"pubblicata": nome, "nostro": f"catena, r {virgola(numeri[k].get('mappa', numeri[k])['r'])}", "formula": f"formula, {100 * f:.0f}%"}, M | {"formula": F[nome].astype(float)}


def disegna(casi, file, colonne=9):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    righe = int(np.ceil(len(casi) / colonne))
    fig, ax = plt.subplots(len(RIGHE) * righe, colonne, figsize=(17, 6.9 * righe), constrained_layout=True, squeeze=False)
    for x in ax.flat:
        x.set_axis_off()                                                                              # riaccesi sotto, dove c'e' una mappa
    for i, (titoli, mappe) in enumerate(casi):
        for j, (q, a_lato) in enumerate(RIGHE.items()):
            x, M = ax[len(RIGHE) * (i // colonne) + j, i % colonne], mappe[q]
            x.set_axis_on()
            lo, hi = colori(*(m[:, m.shape[1] // 20:] for m in (M, mappe["pubblicata"])))
            x.imshow(M.T, cmap="jet", vmin=lo, vmax=hi, aspect="auto", interpolation="antialiased")
            x.set_xticks([]), x.set_yticks([])
            x.set_title(titoli[q], fontsize=11, loc="left", fontweight="bold" if j == 0 else "normal")
            if i % colonne == 0:
                x.set_ylabel(a_lato, fontsize=11)
    fig.suptitle("I tomogrammi degli articoli e gli stessi rifatti dalla sola fotografia radar della superficie, con niente sotto terra\n"
                 "r = somiglianza; % = parte delle variazioni della mappa spiegata dalla formula; bianco = oltre il bordo della fotografia stampata; colori regolati sulla mediana della pubblicata",
                 fontsize=13, x=0.01, ha="left")
    fig.savefig(file, dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    disegna(list(carica()), os.path.join(ESITI, "insieme.png"))
