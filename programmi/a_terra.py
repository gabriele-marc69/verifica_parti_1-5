"""Riporta a terra i tomogrammi pubblicati (articolo RITIRATO): se la "profondita'" e' distanza in azimut, stesa sulla superficie accanto alla
linea la mappa deve ridisegnare gli oggetti veri che stanno a sud della piramide.

  python a_terra.py [figure est-ovest: 29 36 35]     -> esiti/a_terra.png, esiti/a_terra.json
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates

import articolo as a

SUD = {"29": -1, "36": -1, "35": 1}                     # verso delle colonne che porta a sud nel pannello
# parte del pannello (a) da mostrare: righe da, a; colonne da, a
RIQUADRO = {"29": (180, 760, 40, 700), "36": (180, 760, 40, 700), "35": (180, 760, 560, 1200)}


def stendi(k):
    """Il tomogramma k sulla griglia del pannello (a): valore di T nel punto (riga, colonna) dal lato sud della linea, nan altrove."""
    A = a.pannello(k).astype(float)                     # linea non aggiustata sulla mappa e asse come stampato: qui niente e' adattato
    P = np.asarray(a.D[f"trovata{k}"] if f"trovata{k}" in a.D and str(a.D[f"trovata_imm{k}"]) == k else a.D[f"disegnata{k}"], float)
    T = a.D[f"T{k}"].astype(float)
    y, x = np.mgrid[:A.shape[0], :A.shape[1]].astype(float)
    u = (y - P[0, 0]) / (P[1, 0] - P[0, 0])
    z = (x - (P[0, 1] + (P[1, 1] - P[0, 1]) * u)) * SUD[k] * a.zoom(k)
    prof = a.D[f"assi{k}"][1]
    ok = (u >= 0) & (u <= 1) & (z >= 0) & (z <= prof)
    G = map_coordinates(T, [z / prof * T.shape[0] - 0.5, u * T.shape[1] - 0.5], order=1, mode="nearest")
    return A, np.where(ok, G, np.nan), P


if __name__ == "__main__":
    os.makedirs(os.path.join(a.QUI, "esiti"), exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure = sys.argv[1:] or ["29", "36", "35"]
    fig, ax = plt.subplots(len(figure), 2, figsize=(14, 6.1 * len(figure)), constrained_layout=True, squeeze=False)
    ris = {}
    for i, k in enumerate(figure):
        A, G, P = stendi(k)
        r0, r1, c0, c1 = RIQUADRO[k]
        ok = np.isfinite(G)
        ris[k] = round(float(np.corrcoef(np.log1p(A[ok]), G[ok])[0, 1]), 2)
        for x in ax[i]:
            x.imshow(A, cmap="gray", vmin=0, vmax=235)
            x.plot(P[:, 1], P[:, 0], color="#ffd400", lw=2)
            x.set_xlim(c0, c1), x.set_ylim(r1, r0)
            x.set_xticks([]), x.set_yticks([])
        lo, hi = np.nanpercentile(G, [2, 99.5])
        ax[i, 1].imshow(G, cmap="jet", vmin=lo, vmax=hi, interpolation="antialiased")
        ax[i, 0].set_title(f"Fig. {k}a: la superficie vista dal radar (linea tomografica in giallo)", fontsize=12, loc="left")
        ax[i, 1].set_title(f"Fig. {k}b: il tomogramma pubblicato, steso a terra a sud della linea", fontsize=12, loc="left")
    fig.savefig(os.path.join(a.QUI, "esiti", "a_terra.png"), dpi=85)
    print("correlazione fra tomogramma steso a terra e immagine radar (nessun parametro adattato, andamenti non tolti):", ris)
    json.dump(ris, open(os.path.join(a.QUI, "esiti", "a_terra.json"), "w"), indent=1)
