"""Quale grandezza trasformano davvero gli autori (articolo RITIRATO), e quanto ci si puo' avvicinare partendo da una fotografia stampata.

  python grandezza.py        -> esiti/grandezza.json

L'articolo dichiara lo spostamento dei pixel fra master e slave. Qui lo si confronta con tre differenze di luminosita' fra gli stessi due riquadri
(catena.differenze_di_luce), con due misure:
1. la somiglianza con la mappa pubblicata;
2. il peso della luminosita' locale: in mappa = lontana^b / locale^c, il rapporto c/b dice quanto la mappa si spegne dove il pixel della linea e'
   brillante. Uno spostamento non cambia se tutta la scena raddoppia di luminosita', quindi c/b vale circa 1; per una differenza di |.|^p vale 1 - p.
Controllo su otto riprese vere (ICEYE e Umbra, le linee dell'articolo): la mappa "vera" si calcola dalla SLC con ognuna delle quattro grandezze, poi si
stampa la fotografia come nell'articolo (meta' risoluzione, 1% dei pixel tagliato, 8 bit, JPEG, stessi margini) e da quella sola la si rifa', con fasi a
caso. Dice se il confronto riconosce la grandezza giusta e quanto puo' somigliare al massimo una mappa rifatta cosi'.
"""
import json
import os
import time

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

import articolo as a
import catena as c
from riproduci import ESITI, LINEE, dal_pannello, linea_vera, ricetta, ritaglio

NOMI = {"azimut": "spostamento (dichiarato)", "luce": "differenza di |.|^0,5", "luce piena": "differenza di |.|", "luce log": "differenza di log|.|"}
RIPRESE = {"iceye": ("31", "33", "34", "35"), "umbra0308": ("29", "30", "32", "36")}
OGNI, SEMI = 3, 2                       # un punto della linea ogni 3; scene con fasi diverse


def stampa(A):
    """Fotografia radar come nei pannelli (a)."""
    A = cv2.resize(A, (A.shape[1] // 2, A.shape[0] // 2), interpolation=cv2.INTER_AREA)
    B = np.clip(A / np.quantile(A, 0.99) * 255, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", B, [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_GRAYSCALE)


def peso_locale(T, A, pts, z, lato, ok):
    """c/b di una mappa (linea, z) rispetto alle ampiezze A della superficie: log T = fondo(z) + b log(lontana) - c log(locale), minimi quadrati."""
    I, x = uniform_filter(np.asarray(A, np.float32) ** 2, (11, 15)), np.rint(z).astype(int)
    lati = [pts[:, 1, None] + verso * x for verso in (1, -1)]
    lontana = sum(np.where((q >= 0) & (q < A.shape[1]), I[pts[:, 0, None], np.clip(q, 0, A.shape[1] - 1)], 0) for q in lati)
    locale = uniform_filter(I[pts[:, 0], pts[:, 1]], lato[0], mode="nearest")
    X = np.stack([np.log(uniform_filter(lontana, lato, mode="nearest") + 1e-9) / 2, np.broadcast_to(-np.log(locale)[:, None] / 2, lontana.shape)], -1)
    ok = ok & np.isfinite(T) & (np.nan_to_num(T) > 1e-6)
    y, X = np.where(ok, np.log(np.where(ok, T, 1)), np.nan), np.where(ok[..., None], X, np.nan)
    v = ok & (ok.sum(0) > 1)
    y, X = (y - np.nanmean(y, 0))[v], (X - np.nanmean(X, 0))[v]
    b, q = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(q / b)


def lisciate(s, pts, opz, k, metri):
    """Le quattro mappe con la media mobile degli autori, e z in colonne. metri: metri per pixel dell'articolo / metri per colonna di s."""
    T, z, f = c.esegui(s, pts, **opz)
    parte, righe = a.media(k)
    lato = (max(1, round(parte * len(pts))), max(1, round(righe * metri / f.scala)))
    return {q: c.liscia(T[q], lato) for q in NOMI}, z, lato


def pubblicata(k):
    """Somiglianza della mappa pubblicata k con la nostra, per ogni grandezza, e pesi della luminosita' locale."""
    n, dp, R = int(a.D[f"assi{k}"][0] / OGNI), LINEE[f"passo_{k}"], {q: [] for q in NOMI}
    for j in range(SEMI):
        s, pts, m = dal_pannello(k, n, j)
        T, z, lato = lisciate(s, pts, dict(quali=tuple(NOMI), zmax=a.profondita(k)) | ricetta(k, s.shape[1], dp, finta=True), k, 1)
        dentro = (pts[:, 1, None] + z < s.shape[1] - m) | (pts[:, 1, None] - z >= m)
        P = np.where(dentro, a.pubblicata(k, n, z), np.nan)
        for q in NOMI:
            R[q].append(a.somiglianza(T[q], P, z * dp, 4))
    ok, A = dentro & (z * dp > 8), np.abs(s)
    return dict(r={q: round(float(np.mean(v)), 3) for q, v in R.items()}, peso=round(peso_locale(P + 1e-3, A, pts, z, lato, ok & (np.nan_to_num(P) > 0.02)), 2),
                peso_nostre={q: round(peso_locale(T[q], A, pts, z, lato, ok), 2) for q in NOMI})


def controllo(chiave, k):
    """Riprese vere: somiglianza r[grandezza vera][grandezza usata], e peso della luminosita' locale di ogni mappa vera letto sulla fotografia stampata."""
    n, dp = int(a.D[f"assi{k}"][0] / OGNI), LINEE[f"passo_{k}"]
    s, pts, passo, _ = ritaglio(chiave, linea_vera(k), n)
    N, scala, (imm, P) = s.shape[1], dp / passo, a.linea_usata(k)
    sinistra, larga = a.zoom(imm) * P[:, 1].mean() * scala, a.zoom(imm) * a.D[f"A{imm}"].shape[1] * scala
    x0 = int(max(0, pts[:, 1].mean() - sinistra))
    x1 = int(min(N, pts[:, 1].mean() - sinistra + larga))                                             # dove comincia e finisce il pannello dell'articolo
    opz = dict(quali=tuple(NOMI), zmax=min(a.profondita(k) * scala, N // 2 - 2)) | ricetta(k, N, passo)
    vere, z, lato = lisciate(s, pts, opz, k, scala)
    B = np.maximum(cv2.resize(a.apri_toni(stampa(np.abs(s[:, x0:x1]))), (x1 - x0, len(s)), interpolation=cv2.INTER_LINEAR), 1)
    A = np.full(s.shape, float(np.median(B)), np.float32)
    A[:, x0:x1] = B
    dentro = (pts[:, 1, None] + z < x1) | (pts[:, 1, None] - z >= x0)
    R = {v: {q: 0.0 for q in NOMI} for v in NOMI}
    for j in range(SEMI):
        T = lisciate(a.fasi_a_caso(A / np.median(B), j), pts, opz, k, scala)[0]
        for v in NOMI:
            for q in NOMI:
                R[v][q] += a.somiglianza(T[q], np.where(dentro, vere[v], np.nan), z * passo, 4) / SEMI
    ok = dentro & (z * passo > 8)
    return dict(ripresa=chiave, r={v: {q: round(x, 3) for q, x in e.items()} for v, e in R.items()}, peso={v: round(peso_locale(vere[v], A, pts, z, lato, ok), 2) for v in NOMI})


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    ris = dict(pubblicate={}, vere={})
    for chiave, figure in RIPRESE.items():
        for k in figure:
            t0 = time.time()
            ris["pubblicate"][k], ris["vere"][k] = pubblicata(k), controllo(chiave, k)
            print(f"{k}: pubblicata {ris['pubblicate'][k]}; {ris['vere'][k]} [{time.time() - t0:.0f} s]", flush=True)
    pub, vere, in_media = ris["pubblicate"].values(), ris["vere"].values(), lambda x: round(float(np.mean(list(x))), 3)
    ris["media"] = dict(pubblicate={q: in_media(e["r"][q] for e in pub) for q in NOMI}, vere={v: {q: in_media(e["r"][v][q] for e in vere) for q in NOMI} for v in NOMI},
                        peso_pubblicate=in_media(e["peso"] for e in pub), peso_vere={v: in_media(e["peso"][v] for e in vere) for v in NOMI},
                        riconosciute={v: sum(max(("azimut", "luce"), key=e["r"][v].get) == v for e in vere) for v in ("azimut", "luce")})
    print("\nsomiglianza media (colonne: grandezza usata)  " + "  ".join(NOMI.values()) + "  | peso della luminosita' locale")
    for nome, r, p in [("mappe pubblicate", ris["media"]["pubblicate"], [e["peso"] for e in pub])] + [("vera: " + NOMI[v], ris["media"]["vere"][v], [e["peso"][v] for e in vere]) for v in NOMI]:
        print(f"{nome:34s} " + "  ".join(f"{r[q]:.3f}" for q in NOMI) + f"  | {np.mean(p):+.2f} (da {min(p):+.2f} a {max(p):+.2f})")
    print(f"fra spostamento e differenza di |.|^0,5 vince quella vera in {ris['media']['riconosciute']} casi su {len(vere)}")
    json.dump(ris, open(os.path.join(ESITI, "grandezza.json"), "w"), indent=1)
