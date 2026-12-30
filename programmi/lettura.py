"""La sola fotografia radar della superficie, letta di lato, senza catena: quanto spiega dei tomogrammi pubblicati?

  python lettura.py        -> esiti/lettura.json, esiti/lettura.png, esiti/lettura.npz

Tre prove per ogni mappa:
1. direzione: da ogni punto della linea si legge la fotografia alla distanza z, dai due lati, in una direzione qualunque; 0 gradi = azimut (volo del
   satellite), 90 = distanza (dove guarda il radar). Se l'asse verticale fosse una quota nessuna direzione dovrebbe vincere.
2. formula: mappa = peso(z) x [A(x + z) + A(x - z)]^b / A(x)^c. Il peso e' quello del calcolo con master e slave a 2 campioni; si adattano b e c.
   Quota di varianza spiegata (sui logaritmi), contro la stessa linea messa in altri 40 posti dell'immagine.
3. dettaglio fine: via tutto cio' che e' piu' largo di una cinquantina di pixel (un cono o una rampa qualunque si somigliano gia' cosi'), la mappa
   somiglia alla superficie al suo posto piu' che altrove?
Linee nella prova 1: quelle disegnate dagli autori, senza ritocchi, dove la mappa le segue; in 33b e 34b la disegnata dell'altra figura; se no la
trovata cercando sull'immagine. Nelle prove 2 e 3 la stessa della catena, cioe' quella rifinita sulla mappa.
"""
import json
import os

import cv2
import numpy as np

import articolo as a
import vesuvio as v
from riproduci import ESITI, LINEE

GRADI, NU = np.arange(-90, 91, 1.0), 240
DISEGNATE = {"29": "29", "31": "31", "32": "32", "35": "35", "36": "36", "33": "34", "34": "33"}       # mappa -> figura da cui viene la linea disegnata


def casi():
    """Una scheda per mappa; lunghezze in pixel dell'immagine A. zero: dove il peso del calcolo si annulla, cioe' a meta' della scena in azimut; per il
    Vesuvio e' nota, per Cheope no e si sceglie fra 24 valori (da 300 a 3000 m). giro: l'immagine e' tutta la scena, quindi oltre un bordo si rientra
    dall'altro (la DFT e' circolare)."""
    for k in a.FIGURE:
        (imm, P), (prima, linea), z = a.linea_usata(k), a.linea_usata(k, rifinita=False), np.arange(0, a.profondita(k), 4.0)
        d, q = DISEGNATE.get(k), a.zoom(imm)
        T = np.where(z >= 16, a.pubblicata(k, NU, z), np.nan)
        yield dict(nome=f"Cheope {k}b", A=a.pannello(imm), P=P, T=T, z=z / q, zero=np.geomspace(300, 3000, 24) / LINEE[f"passo_{k}"] / q, giro=False,
                   tipo="disegnata" if d == k or k in a.A_V else "disegnata nell'altra figura" if d else "trovata",
                   direzione=(a.pannello(d), a.D[f"disegnata{d}"]) if d else (a.pannello(prima), linea))
    for k in v.NOME:
        A, P = v.D["A"], v.D[f"linea{k}"]
        T = cv2.resize(v.D[f"T{k}"].astype(np.float32), (NU, v.NZ), interpolation=cv2.INTER_AREA).T
        T[:, :6] = np.nan
        yield dict(nome="Vesuvio " + v.NOME[k][5:], A=A, P=P, T=T, z=(np.arange(v.NZ) + 0.5) / v.NZ * A.shape[1] / 2, zero=A.shape[1] / 2, giro=True,
                   tipo="disegnata" if k in ("7", "13") else "trovata", direzione=(A, P))


def leggi(A, P, z, nu, gradi=0.0, giro=False):
    """L'immagine alla distanza z da ogni punto della linea nella direzione data, somma dei due lati. Un lato fuori dall'immagine vale la mediana, come
    nei margini della catena; nan se sono fuori tutti e due. giro: oltre il bordo si rientra dall'altro (solo per letture in azimut)."""
    P = np.asarray(P, float)
    t = np.r_[0, np.cumsum(np.abs(np.diff(P, axis=0)).max(1))]
    y, x = (np.interp(np.linspace(0, t[-1], nu), t, q)[:, None] for q in P.T)
    dy, dx = np.sin(np.deg2rad(gradi)) * z[None], np.cos(np.deg2rad(gradi)) * z[None]
    if giro:
        A = np.hstack([A, A[:, :1]])
        lati = [cv2.remap(A, ((x + g * dx) % (A.shape[1] - 1)).astype(np.float32), np.broadcast_to(y, (nu, len(z))).astype(np.float32), cv2.INTER_LINEAR) for g in (1, -1)]
    else:
        lati = [cv2.remap(A, (x + g * dx).astype(np.float32), (y + g * dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0) for g in (1, -1)]
    return np.where((lati[0] < 0) & (lati[1] < 0), np.nan, sum(np.where(q < 0, np.median(A), q) for q in lati))


def direzione(e):
    A, P = cv2.GaussianBlur(e["direzione"][0].astype(np.float32), (0, 0), 2.5), e["direzione"][1]
    prova = lambda g: a.somiglianza(leggi(A, P, e["z"], NU, g), e["T"], e["z"], zmin=0)  # noqa: E731
    r = np.array([prova(g) for g in GRADI])
    fini = np.arange(GRADI[r.argmax()] - 2, GRADI[r.argmax()] + 2.01, 0.1)
    rf = np.array([prova(g) for g in fini])
    lontano = np.abs(GRADI - fini[rf.argmax()]) > 20
    return dict(linea=e["tipo"], migliore=round(float(fini[rf.argmax()]), 1), r_migliore=round(float(rf.max()), 2), r_azimut=round(float(r[90]), 2),
                r_distanza=round(float(r[0]), 2), massimo_oltre_20_gradi=round(float(r[lontano].max()), 2), r=[round(float(q), 3) for q in r])


def formula(e, altrove=40, seme=5):
    """Costante, b e c dai minimi quadrati sui logaritmi, fra il 4 e il 95% della scala. Restituisce i numeri e la mappa prevista."""
    A, z, T, zeri = e["A"].astype(np.float32), e["z"], e["T"], np.atleast_1d(e["zero"])
    largo, stretto = cv2.GaussianBlur(A, (0, 0), 3), cv2.GaussianBlur(A, (0, 0), 2.5)
    pesi = np.log(np.abs(np.cos(np.pi / 2 * z[:, None] / zeri)) + 0.1)                                   # (z, zeri)
    y = np.where((z > 0.04 * z[-1]) & (z < 0.95 * z[-1]), np.log(np.maximum(T, 0) + 0.03), np.nan)

    def adatta(P):
        q = np.log(leggi(stretto, P, z, NU, giro=e["giro"]) + 1)
        pixel = np.broadcast_to(np.log(leggi(largo, P, np.zeros(1), NU) + 1), q.shape)
        ok = np.isfinite(y) & np.isfinite(q)
        t, G = y[ok][:, None] - pesi[np.where(ok)[1]], np.stack([q, -pixel, np.ones_like(q)], -1)
        x = np.linalg.lstsq(G[ok], t, rcond=None)[0]
        solo, tutta = (1 - np.var(v, 0) / np.var(y[ok]) for v in (t, t - G[ok] @ x))
        i = tutta.argmax()
        return solo.max(), tutta[i], x[:, i], zeri[i], np.exp(pesi[:, i] + G @ x[:, i])
    P, rng, guadagni = np.asarray(e["P"], float), np.random.default_rng(seme), []
    while len(guadagni) < altrove:
        d = np.array([rng.uniform(-P[:, i].min(), A.shape[i] - 1 - P[:, i].max()) for i in (0, 1)])
        if np.abs(d).max() > 40:
            solo, tutta, x = adatta(P + d)[:3]
            guadagni.append(tutta - solo if x[0] > 0 else 0.0)
    solo, tutta, x, zero, M = adatta(P)
    return dict(b=round(float(x[0]), 2), c=round(float(x[1]), 2), zero_px=round(float(zero)), zero_su_fondo_scala=round(float(zero / z[-1]), 2), solo_peso=round(float(solo), 2),
                formula=round(float(tutta), 2), guadagno=round(float(tutta - solo), 2), guadagno_altrove_massimo=round(float(max(guadagni)), 2)), M


def dettaglio(e, piccolo=5.0, grande=25.0):
    """Superficie e mappa, tutt'e due sui logaritmi e senza le forme larghe (gaussiana di 5 pixel meno gaussiana di 25)."""
    passo = np.abs(np.diff(np.asarray(e["P"], float), axis=0)).max(1).sum() / NU, e["z"][1] - e["z"][0]

    def fine(M):
        M = np.log(np.maximum(M, 0) + 0.03 * np.nanmax(M)).astype(np.float32)
        ok = np.isfinite(M).astype(np.float32)
        sfuma = lambda s: (cv2.GaussianBlur(np.nan_to_num(M), (0, 0), sigmaX=s / passo[1], sigmaY=s / passo[0])  # noqa: E731
                           / np.maximum(cv2.GaussianBlur(ok, (0, 0), sigmaX=s / passo[1], sigmaY=s / passo[0]), 1e-3))
        return np.where(ok > 0, sfuma(piccolo) - sfuma(grande), np.nan)
    S = leggi(e["A"].astype(np.float32), e["P"], e["z"], NU, giro=e["giro"])
    return a.prova_spostamenti(fine(np.where(np.isfinite(e["T"]), S, np.nan)), fine(e["T"]), 1.0, max(2, round(5 / passo[0])), max(2, round(5 / passo[1])),
                               escluso=[2 * grande / q for q in passo])


def disegna(ris, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    R = np.array([e["direzione"]["r"] for e in ris.values()])
    ax.plot(GRADI, R.T, color="#c9c9c9", lw=1)
    ax.plot([], [], color="#c9c9c9", lw=1, label="le singole mappe")
    ax.plot(GRADI, np.median(R, 0), color="#257de0", lw=2.6, label="mediana delle diciassette mappe")
    ax.axhline(0, color="#8a8a8a", lw=0.8)
    ax.set_xlim(-90, 90), ax.set_ylim(min(-0.4, R.min() - 0.05), 1)
    ax.set_xticks(range(-90, 91, 30), ["−90°", "−60°", "−30°", "0°\nazimut:\ndirezione di volo", "30°", "60°", "90°\ndistanza: dove\nguarda il radar"])
    ax.set_ylabel("somiglianza r con la mappa pubblicata")
    ax.grid(color="#e8e8e8", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=10.5)
    ax.set_title("La fotografia radar della superficie ridà le mappe quando la si legge lungo il volo del satellite\n"
                 "Direzione di lettura lasciata libera; undici mappe di Cheope e sei del Vesuvio", loc="left", fontsize=12.5)
    fig.savefig(file, dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    ris, mappe = {}, {}
    for e in casi():
        n = e["nome"]
        f, M = formula(e)
        ris[n] = dict(direzione=direzione(e), formula=f, dettaglio=dettaglio(e))
        mappe[n], mappe[n + " pubblicata"] = M.astype(np.float16), e["T"].astype(np.float16)
        d, t = ris[n]["direzione"], ris[n]["dettaglio"]
        print(f"{n:12s} direzione {d['migliore']:+5.1f} gradi (linea {d['linea']}), r {d['r_azimut']:.2f} in azimut, {d['r_distanza']:+.2f} in distanza | formula: varianza spiegata "
              f"{f['formula']:.2f} (il solo peso {f['solo_peso']:.2f}), guadagno {f['guadagno']:.2f}, altrove al massimo {f['guadagno_altrove_massimo']:.2f}, b {f['b']:.2f}, c {f['c']:.2f}, "
              f"zero a {f['zero_su_fondo_scala']:.2f} del fondo scala | "
              f"dettaglio fine r {t['r']:.2f} (caso 95% {t['caso95']:.2f}, massimo {t['caso_massimo']:.2f})", flush=True)
    sue = [abs(e["direzione"]["migliore"]) for e in ris.values() if e["direzione"]["linea"] == "disegnata"]
    print(f"linee degli autori, senza ritocchi: {sum(q <= 1 for q in sue)} mappe su {len(sue)} entro 1 grado dall'azimut")
    json.dump(ris, open(os.path.join(ESITI, "lettura.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(ESITI, "lettura.npz"), **mappe)
    disegna(ris, os.path.join(ESITI, "lettura.png"))
