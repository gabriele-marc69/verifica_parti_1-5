"""Prova del museo: un esperimento naturale che sta dentro l'articolo stesso (RITIRATO).

I pannelli 29a e 36a sono due riprese radar con la stessa geometria e quasi la stessa linea tomografica, ma di date diverse: in 36a (e 32a)
lungo il lato sud della piramide c'e' il Museo della Barca Solare, in 29a (e 30a) l'edificio e' gia' stato demolito (fra ottobre 2021 e gennaio 2022).
Se i tomogrammi mostrassero l'interno della piramide sarebbero uguali. Se sono la superficie letta di lato, la "struttura" alla distanza in azimut
del museo deve esserci in 36b e 32b e mancare in 29b. In 32b (= 40b) quella struttura ha un nome: "Western ascending ramp", tag 2.

  python museo.py        -> esiti/museo.json, esiti/museo.png, dati/museo.json (perimetro del museo in metri est/nord)
"""
import json
import os

import cv2
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label

import articolo as a

ESITI = os.path.join(a.QUI, "esiti")


def registra(mobile, fissa, scale=(0.93, 0.95, 1.0)):
    """Affinita' (2 x 3) che porta i punti (colonna, riga) di "fissa" su "mobile"; massimizza la correlazione fra i logaritmi lisciati."""
    g = lambda M: cv2.GaussianBlur(np.log1p(M), (0, 0), 2)  # noqa: E731
    F, M = g(fissa), g(mobile)
    prove = []
    for s in scale:
        for dx in range(-40, 41, 20):
            for dy in range(-40, 41, 20):
                w = np.array([[1 / s, 0, dx], [0, 1 / s, dy]], np.float32)
                q = cv2.warpAffine(M, w, F.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=float("nan"))
                ok = np.isfinite(q)
                prove.append((np.corrcoef(q[ok], F[ok])[0, 1], w))
    prove.sort(key=lambda p: -p[0])
    esiti = []
    for _, w in prove[:3]:
        try:
            esiti.append(cv2.findTransformECC(F, M, w.copy(), cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5))
        except cv2.error:
            pass
    r, w = max(esiti, key=lambda e: e[0])
    return w, float(r)


def porta(M, w, forma, inversa=False, modo=cv2.INTER_LINEAR):
    """Con w: griglia di 29a -> pannello k. Porta M dal pannello k alla griglia di 29a, o viceversa (inversa)."""
    return cv2.warpAffine(M, w, forma[::-1], flags=modo | (0 if inversa else cv2.WARP_INVERSE_MAP), borderValue=0)


def edificio(A29, A36):
    """Maschera, sulla griglia di 29a, della zona a sud della piramide che e' brillante in 36a e non lo e' piu' in 29a."""
    g = lambda M: gaussian_filter(M.astype(float), 3)  # noqa: E731
    ok = gaussian_filter((A36 > 0).astype(float), 5) > 0.9
    p, q = np.percentile(g(A29)[ok], [20, 50, 80]), np.percentile(g(A36)[ok], [20, 50, 80])
    B = (g(A36) - q[1]) / (q[2] - q[0]) * (p[2] - p[0]) + p[1]                   # stessi toni nelle due date
    m = binary_closing(binary_opening(ok & (B - g(A29) > 70)), iterations=5)
    lab, n = label(m)
    macchie = [(int((lab == i).sum()), i) for i in range(1, n + 1) if np.argwhere(lab == i)[:, 1].mean() < 460]
    M = lab == max(macchie)[1]
    return M, float(B[M].mean()), float(g(A29)[M].mean())


def di_lato(M, P, z, nu, d=(0, 0)):
    """Lettura della superficie M verso sud (colonne decrescenti nelle viste da ovest) alla distanza z dai punti della linea P."""
    pts = P[0] + (P[1] - P[0]) * np.linspace(0, 1, nu)[:, None]
    x = pts[:, 1, None] - (z[None] + d[1]) / a.zoom("29")
    r = np.clip(np.rint(pts[:, 0] + d[0]).astype(int), 0, M.shape[0] - 1)
    ok = (x >= 0) & (x <= M.shape[1] - 1)
    return np.where(ok, M[np.broadcast_to(r[:, None], x.shape), np.clip(np.rint(x).astype(int), 0, M.shape[1] - 1)], np.nan)


def toni(M):
    M = cv2.blur(M.astype(np.float32), (5, 5))
    lo, hi = np.percentile(M, [5, 97])
    return np.clip((M - lo) / (hi - lo), 0, 1.2)


def prova(k, P, superfici, edif, propria, nu=400, prove=1000):
    """Confronto della mappa k con le superfici delle due date, nella fascia dell'edificio, e contrasto della mappa sull'edificio."""
    z = np.arange(20, min(1300, a.D[f"assi{k}"][1]), 4.0)
    pub = a.pubblicata(k, nu, z)
    sopra = di_lato(edif, P, z, nu) > 0
    # allineamento fine sui soli oggetti fermi: l'edificio e' escluso, quindi non puo' aiutare
    _, dr, dz = max((a.somiglianza(np.where(sopra, np.nan, di_lato(superfici[propria], P, z, nu, (r, q))), pub, z), r, q)
                    for r in range(-12, 13, 3) for q in range(-30, 31, 6))
    sopra = di_lato(edif, P, z, nu, (dr, dz)) > 0
    u, v = np.where(sopra.any(1))[0], np.where(sopra.any(0))[0]
    fascia = np.zeros_like(sopra)
    fascia[max(0, u.min() - 20):u.max() + 21, max(0, v.min() - 15):v.max() + 16] = True
    T = a.senza_andamento(pub)
    T = T / np.nanstd(T)
    out = {}
    for nome, M in superfici.items():
        L = di_lato(M, P, z, nu, (dr, dz))
        l0 = a.senza_andamento(L)
        ok = fascia & np.isfinite(l0) & np.isfinite(T)
        out[nome] = dict(mappa_intera=round(a.somiglianza(L, pub, z), 2), fascia_edificio=round(float(np.corrcoef(l0[ok], T[ok])[0, 1]), 2))
    vicino = fascia & ~sopra
    contrasto = float(np.nanmean(T[sopra]) - np.nanmean(T[vicino]))
    rng = np.random.default_rng(1)
    caso = []
    for _ in range(prove):
        t = np.roll(T, (rng.integers(0, nu), rng.integers(0, len(z))), (0, 1))
        caso.append(np.nanmean(t[sopra]) - np.nanmean(t[vicino]))
    p = (1 + (np.array(caso) >= contrasto).sum()) / (1 + prove)
    return dict(profondita_px=[float(z[v.min()]), float(z[v.max()])], somiglianza=out, contrasto_sd=round(contrasto, 2), p=round(float(p), 3),
                allineamento=[int(dr), int(dz)]), sopra, z


def figura(pannelli, mappe, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 2, figsize=(13.5, 14.2), constrained_layout=True)
    for i, (k, data) in enumerate((("29", "dopo la demolizione"), ("36", "prima della demolizione"), ("32", "prima della demolizione"))):
        A, M = pannelli[k]
        ax[i, 0].imshow(A[190:760, 60:900], cmap="gray", vmin=0, vmax=235)
        ax[i, 0].contour(M[190:760, 60:900].astype(float), [0.5], colors="#ffd400", linewidths=1.6)
        ax[i, 0].set_title(f"Fig. {k}a, immagine radar: {data} del Museo della Barca", fontsize=11, loc="left")
        ax[i, 0].set_xticks([]), ax[i, 0].set_yticks([])
        T, sopra, z = mappe[k]
        n = int(np.searchsorted(z, 1200))
        lo, hi = np.nanpercentile(T[:, :n], [2, 99.5])
        ax[i, 1].imshow(T[:, :n].T, cmap="jet", vmin=lo, vmax=hi, aspect="auto", extent=(0, 100, z[n - 1], z[0]))
        ax[i, 1].contour(np.linspace(0, 100, T.shape[0]), z[:n], sopra[:, :n].T.astype(float), [0.5], colors="white", linewidths=1.6)
        ax[i, 1].set_title(f"Fig. {k}b, tomogramma pubblicato; contorno: distanza in azimut del museo", fontsize=11, loc="left")
        ax[i, 1].set_xlabel("posizione lungo la linea (%)")
        ax[i, 1].set_ylabel("«profondità» (pixel)")
    # la freccia degli autori sulla stessa mappa, letta nella loro Fig. 40b: colonna 314 di 585, profondita' 357
    ax[2, 1].annotate("«rampa ascendente ovest»\n(tag 2, freccia della Fig. 40b)", xy=(100 * 314 / 585, 357), xytext=(62, 170), color="white", fontsize=11,
                      arrowprops=dict(arrowstyle="->", color="white", lw=1.8))
    fig.savefig(file, dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    A = {k: a.pannello(k).astype(np.float32) for k in ("29", "32", "36")}
    W = {"29": np.eye(2, 3, dtype=np.float32)}
    for k in ("32", "36"):
        W[k], r = registra(A[k], A["29"])
        print(f"{k}a registrata su 29a: correlazione {r:.2f}, ingrandimento {np.sqrt(abs(np.linalg.det(W[k][:, :2]))):.4f}")
    forma = A["29"].shape
    M, prima, dopo = edificio(A["29"], porta(A["36"], W["36"], forma))
    print(f"edificio: {int(M.sum())} pixel; luminosita' media {prima:.0f} con il museo, {dopo:.0f} dopo")
    # perimetro in metri est/nord dal centro della piramide
    t = json.load(open(os.path.join(a.QUI, "dati", "linee.json")))["terra_29"]
    q = cv2.boxPoints(cv2.minAreaRect(np.argwhere(M)[:, ::-1].astype(np.float32)))
    EN = (q - np.array(t["origine"])) @ np.array(t["matrice"])
    json.dump(dict(poligono_EN=EN.round(1).tolist(), centro_EN=EN.mean(0).round(1).tolist()), open(os.path.join(a.QUI, "dati", "museo.json"), "w"), indent=1)
    print("perimetro (est, nord):", EN.round(0).tolist())
    ris, pannelli, mappe = {}, {}, {}
    for k, propria in (("29", "museo demolito"), ("36", "museo intero"), ("32", "museo intero")):
        qui = A[k].shape
        su = lambda X, da: X if da == k else porta(porta(X, W[da], forma) if da != "29" else X, W[k], qui, inversa=True)  # noqa: E731,B023
        superfici = {"museo demolito": toni(su(A["29"], "29")), "museo intero": toni(su(A["36"], "36"))}
        e = M.astype(np.uint8) if k == "29" else porta(M.astype(np.uint8), W[k], qui, inversa=True, modo=cv2.INTER_NEAREST)
        P = np.asarray(a.linea_usata(k, rifinita=False)[1], float)                    # non quella aggiustata sulla mappa: la prova dev'essere indipendente
        r, sopra, z = prova(k, P, superfici, e, propria)
        ris[k] = dict(data_della_ripresa=propria, **r)
        print(f"Fig {k}b ({propria}): sull'edificio {r['contrasto_sd']:+.2f} deviazioni standard rispetto ai punti vicini (p = {r['p']}); "
              + "; ".join(f"superficie con {n}: r nella fascia {v['fascia_edificio']:.2f}, intera {v['mappa_intera']:.2f}" for n, v in r["somiglianza"].items()))
        pannelli[k], mappe[k] = (A[k], e), (a.pubblicata(k, 400, z), sopra, z)
    json.dump(ris, open(os.path.join(ESITI, "museo.json"), "w"), indent=1)
    figura(pannelli, mappe, os.path.join(ESITI, "museo.png"))
