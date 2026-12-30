"""Fig. 48b (articolo RITIRATO): per gli autori una "top-side view", con assi "Range" (0-490) e "Azimuth" (0-220). E' un tomogramma come gli altri?

La linea e' la "Southern tomographic line" disegnata nella 48a, senza ritocchi. Con 220 posizioni la trasformata, disegnata per intero, copre un periodo di
distanza (il migliore e' 674 pixel di azimut) e poi ricomincia: le distanze si ripiegano. Tre letture della mappa, con la stessa misura:
  linea     la fotografia lungo la riga, distanze ripiegate e pesate come fa la catena con i due filtri a DISTANZA campioni
  catena    la catena intera sul solo pannello (a), fasi a caso;     pianta    la fotografia fra le due linee disegnate, cioe' una vera vista dall'alto
Caso: la stessa linea in altri 40 posti del pannello, col periodo e la distanza migliori fra ventiquattro coppie.

  python vista48.py      -> esiti/vista48.json, esiti/vista48.png     (dati/figura_48.npz: pannello A, mappa T con nan sulle scritte, le due linee)
"""
import json
import os

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

import articolo as a
import catena as c

D = np.load(os.path.join(a.QUI, "dati", "figura_48.npz"))
A, LINEE = D["A"], {1: D["linea1"], 2: D["linea2"]}
POSIZIONI, PASSO, NU = 220, 3, 245                                 # NU: punti lungo la linea, uno ogni due dei 490 stampati
PERIODO, DISTANZA = 674, 3                                         # pixel della SLC (il pannello e' la SLC al 50%) e campioni di spettro: i migliori fra 13 periodi e 30 distanze
LISCIA, BORDO = (13, 14), 8                                        # 25 punti (di 490) x 14 righe, come le altre mappe
M = D["T"].astype(float)                                           # (linea, distanza)
OK = np.isfinite(M)
I = uniform_filter(np.where(A >= 0.965 * A.max(), A * 2.5, np.maximum(A.astype(float), 1)) ** 2, 5)     # i pixel bianchi stampati sono tagliati: valevano di piu'


def ripiegata(P, periodo, distanza=DISTANZA):
    """Luminosita' delle righe toccate dalla linea P, dai due lati, sommata su tutti i giri del periodo [pixel della SLC], ognuno col peso che gli danno i due filtri."""
    p = P[0] + (P[1] - P[0]) * ((np.arange(NU) + 0.5) / NU)[:, None]
    r, y, out, N = np.rint(p[:, 0]).astype(int), (np.arange(POSIZIONI) + 0.5) / POSIZIONI * periodo, 0, 2 * A.shape[1]
    giri = int(N // periodo) + 1
    for lato in (1, -1):
        for m in range(-giri, giri + 1):
            z = y + m * periodo
            x = np.rint(p[:, 1, None] + lato * z / 2).astype(int)
            w = np.where(np.abs(z) <= N / 2, np.sin(np.pi * distanza * z / N) / np.sin(np.pi * z / N), 0) ** 2
            out = out + w * np.where((x >= 0) & (x < A.shape[1]), I[r[:, None], np.clip(x, 0, A.shape[1] - 1)], np.median(I))
    return uniform_filter(np.sqrt(out), LISCIA, mode="nearest")


def pianta():
    """La fotografia fra le due linee: linea 2 -> linea 1 al posto della distanza."""
    u, v = np.meshgrid((np.arange(NU) + 0.5) / NU, (np.arange(POSIZIONI) + 0.5) / POSIZIONI, indexing="ij")
    y, x = ((1 - v) * ((1 - u) * LINEE[2][0, i] + u * LINEE[2][1, i]) + v * ((1 - u) * LINEE[1][0, i] + u * LINEE[1][1, i]) for i in (0, 1))
    return uniform_filter(cv2.remap(np.sqrt(I).astype(np.float32), x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR), LISCIA, mode="nearest")


def catena(semi=4):
    """La catena sul pannello: scena larga quanto il pannello, 220 posizioni, trasformata intera."""
    X = np.maximum(cv2.resize(a.apri_toni(A), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR), 1)
    pts, T = c.linea(*(LINEE[2] * 2.0), n=NU), 0
    f = c.Filtri(X.shape[1], 1.0, 0.09, 2 / X.shape[1], posizioni=POSIZIONI, passo=PASSO, circolare=True)
    for seme in range(semi):
        S = c.spettro(a.fasi_a_caso(X / np.median(X), seme)[pts[:, 0].min() - 7:pts[:, 0].max() + 8])
        T = T + np.array([np.abs(np.fft.fft(c.serie(S, r - pts[:, 0].min() + 7, x, f, spostamento=False)["luce"])) for r, x in pts])
    return uniform_filter(T, LISCIA, mode=("nearest", "wrap"))


def misure(X):
    """r cosi' com'e'; r tolte la media di ogni colonna e l'andamento medio con la distanza; r del solo dettaglio (tolto cio' che supera 30 x 40 celle)."""
    b = (slice(BORDO, -BORDO),) * 2
    r = lambda p, q: float(np.corrcoef(p[b][OK[b]], q[b][OK[b]])[0, 1])  # noqa: E731
    N = np.where(OK, M, 0)
    w = np.maximum(uniform_filter(OK.astype(float), (30, 40), mode="nearest"), 1e-3)
    fine = lambda v: v - uniform_filter(np.where(OK, v, 0), (30, 40), mode="nearest") / w  # noqa: E731

    def piatta(v):
        v = np.where(OK, v, np.nan)[b]
        v = v - np.nanmean(v, 1, keepdims=True)
        return v - uniform_filter(np.nanmean(v, 0), 21, mode="nearest")
    x, m = piatta(X), piatta(M)
    q = np.isfinite(x) & np.isfinite(m)
    return dict(r=round(r(X, N), 3), senza_medie=round(float(np.corrcoef(x[q], m[q])[0, 1]), 3), dettaglio=round(r(fine(X), fine(N)), 3))


if __name__ == "__main__":
    os.makedirs(os.path.join(a.QUI, "esiti"), exist_ok=True)
    mappe = {"linea": ripiegata(LINEE[2], PERIODO), "catena": catena(), "pianta": pianta(), "linea 1 (Northern)": ripiegata(LINEE[1], PERIODO)}
    ris = {k: misure(v) for k, v in mappe.items()}
    rng, caso, P = np.random.default_rng(0), [], LINEE[2]
    while len(caso) < 40:
        d = np.array([rng.uniform(-P[:, i].min(), A.shape[i] - 1 - P[:, i].max()) for i in (0, 1)])
        if np.hypot(*d) > 50:
            caso.append(max(misure(ripiegata(P + d, q, e))["senza_medie"] for q in (680, 742, 800) for e in (1, 2, 3, 5, 7, 10, 14, 20)))
    ris["caso, senza medie"] = {"95%": round(float(np.percentile(caso, 95)), 2), "massimo": round(max(caso), 2), "posti": len(caso)}
    for k, v in ris.items():
        print(k, v)
    json.dump(ris, open(os.path.join(a.QUI, "esiti", "vista48.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4), constrained_layout=True)
    B = cv2.resize(A, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    ax[0].imshow(B, cmap="gray", vmax=200)
    ax[0].plot(LINEE[2][:, 1] * 0.7, LINEE[2][:, 0] * 0.7, color="#ffd400", lw=2.5)
    ax[0].set_title("Fig. 48a e la linea «Southern»", fontsize=11, loc="left"), ax[0].set_xticks([]), ax[0].set_yticks([])
    for x, k, t in ((ax[1], None, "Fig. 48b pubblicata"), (ax[2], "linea", f"La superficie lungo la linea: r = {ris['linea']['r']:.2f}".replace(".", ",")),
                    (ax[3], "catena", f"Catena sul solo pannello: r = {ris['catena']['r']:.2f}".replace(".", ","))):
        X = M if k is None else np.where(OK, mappe[k], np.nan)
        lo, hi = np.nanpercentile(X, [3, 98])
        x.imshow(X.T, cmap="jet", vmin=lo, vmax=hi, aspect="auto", extent=(0, 490, 220, 0), interpolation="antialiased")
        x.set_title(t, fontsize=11, loc="left"), x.set_xlabel("posizione lungo la linea («Range»)"), x.set_ylabel("distanza («Azimuth»)")
    fig.savefig(os.path.join(a.QUI, "esiti", "vista48.png"), dpi=100)
