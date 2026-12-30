"""Le strutture dell'articolo (RITIRATO) e gli oggetti in superficie: le misure che stanno dietro alla parte 5.

  python strutture.py        -> esiti/strutture.json, esiti/strutture.png

1 rampe    pendenza delle "rampe" nelle mappe pubblicate. Un oggetto fermo in superficie disegna una riga a 45 gradi: un pixel di distanza per ogni pixel di linea
2 linee    da quale linea viene la mappa? La fotografia letta di lato lungo la linea disegnata dagli autori e lungo quella che usiamo noi (Fig. 30, 33, 34)
3 mastabe  i "denti" del tag 9 (Fig. 33b, copiata in 46b) contro la fila di mastabe a sud della piramide, alla stessa distanza. Caso: la stessa striscia di
           fotografia presa a tutte le altre distanze
4 copie    la Fig. 24b (Zed, Camera della Regina, Grotta) e' la meta' alta della 37b, specchiata?
"""
import json
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

import articolo as a

ESITI = os.path.join(a.QUI, "esiti")
# estremi della striscia chiara: posizione lungo la linea e profondita', in frazione della mappa; mezza altezza della fascia in cui cercarla
RAMPE = {"31b, striscia in alto (tag 1)": ("31", (0.95, 0.035), (0.03, 0.39), 0.035), "31b, striscia rossa (tag 1)": ("31", (0.90, 0.165), (0.03, 0.505), 0.025),
         "32b, striscia rossa (tag 2)": ("32", (0.10, 0.09), (0.75, 0.27), 0.022)}
DENTI, N = (0.56, 0.64), 600                        # fascia di profondita' con i denti, in frazione della mappa 33b; punti lungo la linea


def pendenza(k, p, q, larga):
    """Segue la cresta della mappa pubblicata vicino alla retta p-q e ci adatta una retta. In pixel di mappa stampata: 1 = 45 gradi."""
    T, (lungo, fondo) = gaussian_filter(a.D[f"T{k}"].astype(np.float32), (2, 3)), a.D[f"assi{k}"]
    (H, W), ((u0, z0), (u1, z1)) = T.shape, sorted((p, q))
    X, Z = [], []
    for i in range(int(u0 * W), int(u1 * W)):
        u = (i + 0.5) / W
        c = z0 + (z1 - z0) * (u - u0) / (u1 - u0)
        r0, r1 = int(max(0, c - larga) * H), int(min(1, c + larga) * H)
        X.append(u * lungo), Z.append((r0 + T[r0:r1, i].argmax() + 0.5) / H * fondo)
    X, Z = np.array(X), np.array(Z)
    buoni = np.ones(len(X), bool)
    for _ in range(6):                                                                                # retta robusta
        m, b = np.polyfit(X[buoni], Z[buoni], 1)
        e = np.abs(Z - m * X - b)
        buoni = e < max(3 * 1.48 * np.median(e[buoni]), 4)
    return dict(pendenza=round(float(m), 2), gradi=round(float(np.degrees(np.arctan(abs(m)))), 1))


def di_lato(imm, P, z, lato, n=N):
    """La fotografia imm letta alla distanza z (pixel di azimut) dagli n punti della linea P: (z, linea); nan fuori."""
    A, t = a.pannello(imm).astype(np.float32), (np.arange(n) + 0.5) / n
    P = np.asarray(P, float)
    r, c = P[0, 0] + (P[-1, 0] - P[0, 0]) * t, P[0, 1] + (P[-1, 1] - P[0, 1]) * t
    return map_coordinates(A, np.broadcast_arrays(r[None], c[None] + lato * z[:, None] / a.zoom(imm)), order=1, cval=np.nan)


def somiglia(k, imm, P):
    """La fotografia letta di lato, dai due lati insieme, contro la mappa pubblicata k; r migliore vicino al posto giusto e livello del caso."""
    z = np.arange(20.0, min(a.profondita(k), 1200), 4)
    v = np.stack([di_lato(imm, P, z, s, 200) for s in (1, -1)])
    M = np.where(np.isfinite(v).any(0), np.sqrt((np.nan_to_num(v) ** 2).sum(0)), np.nan).T
    e = a.prova_spostamenti(cv2.blur(M, (5, 5)), a.pubblicata(k, 200, z), 4.0, 8, 60)
    return {q: e[q] for q in ("r", "caso95", "caso_massimo")}


def linee():
    fuori = {}
    for k, altra in (("30", None), ("33", "34"), ("34", "33")):
        e = fuori[f"{k}b"] = dict(disegnata=somiglia(k, k, a.D[f"disegnata{k}"]), usata=somiglia(k, *a.linea_usata(k)))
        if altra:
            e[f"disegnata in {altra}a"] = somiglia(k, altra, a.D[f"disegnata{altra}"])
    return fuori


def striscia(f):
    """Profilo lungo la linea senza l'andamento lento: restano i denti."""
    return (gaussian_filter1d(f, 4) - gaussian_filter1d(f, 45))[20:-20]


def periodo(p, lunga):
    """Passo dei denti in pixel della fotografia: primo massimo dell'autocorrelazione fra 22 e 80."""
    p = p - gaussian_filter1d(p, 60)
    c, passi = np.correlate(p, p, "full")[N - 1:] / (p @ p), np.arange(N) * lunga / N
    ok = (passi > 22) & (passi < 80)
    return round(float(passi[ok][c[ok].argmax()]), 1)


def mastabe():
    """Lato +1: verso sud nelle viste da est."""
    imm, P = a.linea_usata("33")
    T, (inizio, prof) = a.D["T33"].astype(np.float32), a.D["asse33"]
    H = len(T)
    denti = cv2.resize(T[round(DENTI[0] * H):round(DENTI[1] * H)].mean(0)[None], (N, 1), interpolation=cv2.INTER_AREA)[0]
    z0, z1 = (inizio + v * prof for v in DENTI)
    leggi = lambda sposta: di_lato(imm, P, np.arange(z0, z1, 2) + sposta, 1)  # noqa: E731
    qui, r = np.nanmean(leggi(0), 0), {}
    for d in range(-int(z0), 1200, 20):                                                               # pixel di azimut, cioe' 10 pixel della fotografia
        s = leggi(d)
        if np.isfinite(s).mean() > 0.95:
            r[d] = float(np.corrcoef(striscia(denti), striscia(np.nanmean(s, 0)))[0, 1])
    migliore, lontane = max(r, key=r.get), [v for d, v in r.items() if abs(d) > 180]
    lunga = float(abs(P[-1][0] - P[0][0]))
    return dict(r=round(max(v for d, v in r.items() if abs(d) <= 40), 2), distanza_prevista_px=round(float(z0) / 2), distanza_del_massimo_px=round((float(z0) + migliore) / 2),
                altre_fasce=len(lontane), r_altre_massimo=round(max(lontane), 2), passo_dei_denti_px=periodo(denti, lunga), passo_delle_mastabe_px=periodo(qui, lunga)), denti, qui


def copia():
    """La 24b intera contro la parte alta della 37b, specchiata: si cerca quanta parte (atteso circa meta')."""
    M = cv2.resize(a.D["T24"].astype(np.float32), (400, 300), interpolation=cv2.INTER_AREA)
    T = a.D["T37"].astype(np.float32)
    prova = lambda B, q: float(np.corrcoef(M.ravel(), cv2.resize(B[:round(q * len(B))], (400, 300), interpolation=cv2.INTER_AREA).ravel())[0, 1])  # noqa: E731
    parti = np.arange(0.30, 1.001, 0.01)
    r, q = max((prova(T[:, ::-1], q), q) for q in parti)
    return dict(r_specchiata=round(r, 2), parte_della_37b=round(float(q), 2), r_non_specchiata=round(max(prova(T, q) for q in parti), 2))


def disegna(e, denti, qui, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), constrained_layout=True, width_ratios=[1, 1.5])
    H = len(a.D["T33"])
    ax[0].imshow(a.D["T33"].astype(np.float32), cmap="jet", aspect="auto", extent=(0, 100, H, 0))
    ax[0].axhspan(DENTI[0] * H, DENTI[1] * H, fill=False, ec="white", lw=2)
    ax[0].set_title("Fig. 33b pubblicata: la fascia con i «denti» del tag 9", fontsize=11, loc="left"), ax[0].set_yticks([])
    x = np.linspace(0, 100, N)[20:-20]
    for f, col, nome in ((denti, "#257de0", "tomogramma pubblicato"), (qui, "#f47230", "fotografia: la fila di mastabe a sud")):
        s = striscia(f)
        ax[1].plot(x, s / s.std(), color=col, lw=2, label=nome)
    ax[1].legend(frameon=False, loc="lower left", ncols=2), ax[1].spines[["top", "right"]].set_visible(False), ax[1].set_yticks([])
    m = e["mastabe"]
    ax[1].set_title(f"I denti e le mastabe: r = {m['r']:.2f}; alle altre {m['altre_fasce']} distanze al massimo {m['r_altre_massimo']:.2f}".replace(".", ","), fontsize=11, loc="left")
    for q in ax:
        q.set_xlabel("posizione lungo la linea (%)")
    fig.savefig(file, dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    m, denti, qui = mastabe()
    ris = dict(rampe={n: pendenza(*v) for n, v in RAMPE.items()}, linee=linee(), mastabe=m, copia_24b_37b=copia())
    for nome, e in ris.items():
        print(nome)
        for k, v in e.items():
            print(f"   {k}: {v}")
    json.dump(ris, open(os.path.join(ESITI, "strutture.json"), "w"), indent=1)
    disegna(ris, denti, qui, os.path.join(ESITI, "strutture.png"))
