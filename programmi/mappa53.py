"""Fig. 53b = 51b (articolo RITIRATO), che non ha ne' immagine radar ne' linea: e' un pezzo della sezione della 24b, con la catena intera dalla sola Fig. 23a.

Quale pezzo (tratto di linea e fascia di distanze) l'ha detto il confronto fra la 53b e la 24b PUBBLICATA: non dipende quindi dalla nostra catena.
Caso: la stessa catena con la linea spostata in altri posti della fotografia.

  python mappa53.py      -> esiti/mappa53.json, esiti/mappa53.png     (dati/figura_53.npz: mappa T, finestra)
"""
import json
import os

import cv2
import matplotlib
import numpy as np

import articolo as a
import catena as c

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = np.load(os.path.join(a.QUI, "dati", "figura_53.npz"))
T, (U0, FU, Z0, FZ), NU, NZ = D["T"] / np.float32(255), D["finestra"], 286, 149
INIZIO, PROF = a.D["asse24"]
Z = INIZIO + (Z0 + FZ * (np.arange(NZ) + 0.5) / NZ) * PROF                             # distanze delle righe della mappa, in pixel di azimut
PUBBLICATA = cv2.resize(T, (NU, NZ), interpolation=cv2.INTER_AREA)
NERO, BIANCO = float((T <= 0.004).mean()), float((T >= 0.996).mean())                  # quanta mappa e' fuori dalla scala dei colori
LINEA = a.linea_usata("24")[1] * a.zoom("23")


def linea(sposta=(0, 0)):
    n = int(round(NU / FU))
    return c.linea(*(LINEA + sposta), n=n)[np.clip(((U0 + FU * (np.arange(NU) + 0.5) / NU) * n).astype(int), 0, n - 1)]


def come_stampata(M, z):
    """(linea, distanza) -> griglia della 53b, con la media mobile delle altre mappe e lo stesso taglio della scala dei colori."""
    G = np.stack([np.interp(Z, z, q) for q in M], 1).astype(np.float32)
    G = cv2.blur(G, (max(1, round(25 / 900 * NU / FU)), max(1, round(14 / 1170 * NZ / FZ))))
    lo, hi = np.quantile(G, [NERO, 1 - BIANCO])
    return np.clip((G - lo) / (hi - lo), 0, 1)


def somiglia(M):
    return float(np.corrcoef(M.ravel(), PUBBLICATA.ravel())[0, 1])


if __name__ == "__main__":
    os.makedirs(os.path.join(a.QUI, "esiti"), exist_ok=True)
    margine = (3130 - 2 * a.D["A23"].shape[1]) // 2                                     # la linea esce dal pannello: attorno, luminosita' media
    scene = [a.scena("23", j, margine)[0] for j in range(4)]
    N, kw = scene[0].shape[1], dict(zmax=Z[-1] + 20, banda=1.0, circolare=True, larghezza=a.FILTRO["24"])
    ris, tavola = dict(tratto_di_linea=[round(float(U0), 3), round(float(U0 + FU), 3)], distanze_px=[round(float(Z[0])), round(float(Z[-1]))]), {}
    for quale in ("luce", "azimut"):
        for d in (1, 2, 10):
            M = 0
            for s in scene:
                q, z, _ = c.esegui(s, linea() + [0, margine], quali=(quale,), distanza=d / N, **kw)
                M = M + q[quale]
            tavola[quale, d] = come_stampata(M, z)
            ris[f"{quale}, distanza {d}"] = round(somiglia(tavola[quale, d]), 3)
            print(quale, d, ris[f"{quale}, distanza {d}"], flush=True)
    rng, caso, p0 = np.random.default_rng(3), [], linea()
    while len(caso) < 40:
        p = p0 + rng.uniform(-900, 900, 2).round().astype(int)
        if np.abs(p[0] - p0[0]).max() < 150 or p[:, 0].min() < 12 or p[:, 0].max() > len(scene[0]) - 12 or p[:, 1].min() < 0 or p[:, 1].max() >= N - 2 * margine:
            continue
        q, z, _ = c.esegui(scene[0], p + [0, margine], quali=("luce",), distanza=1 / N, **kw)
        caso.append(somiglia(come_stampata(q["luce"], z)))
    ris["caso, linea in altri 40 posti"] = {"95%": round(float(np.percentile(caso, 95)), 2), "massimo": round(max(caso), 2)}
    print(ris)
    json.dump(ris, open(os.path.join(a.QUI, "esiti", "mappa53.json"), "w"), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
    for x, M, t in ((ax[0], PUBBLICATA, "Fig. 53b (= 51b) pubblicata"), (ax[1], tavola["luce", 1], f"rifatta, filtri a 1 campione: r = {ris['luce, distanza 1']:.2f}"),
                    (ax[2], tavola["luce", 2], f"rifatta, filtri a 2 campioni: r = {ris['luce, distanza 2']:.2f}")):
        x.imshow(M, cmap="jet", vmin=0, vmax=1, aspect="auto", extent=(0, 1, Z[-1], Z[0]), interpolation="antialiased")
        x.set_title(t.replace(".", ",").replace("Fig,", "Fig."), fontsize=11, loc="left"), x.set_xticks([])
        x.set_xlabel("posizione lungo la linea"), x.set_ylabel("distanza in azimut (pixel)")
    fig.savefig(os.path.join(a.QUI, "esiti", "mappa53.png"), dpi=100)
