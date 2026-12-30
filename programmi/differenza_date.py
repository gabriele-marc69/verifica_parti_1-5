"""Dove la fotografia cambia fra le due date, cambia anche la mappa? Fig. 36 (museo intero) contro Fig. 29 (museo demolito), articolo RITIRATO.

  python differenza_date.py        -> esiti/differenza_date.json

La differenza fra le mappe pubblicate 36b e 29b si confronta con la differenza fra le fotografie 36a e 29a, lette di lato. Caso: le stesse due linee messe in altri
300 posti della fotografia. Si fa due volte: su tutta l'area, e senza la zona del museo. Se le mappe mostrassero l'interno non dovrebbe esserci somiglianza.
"""
import json
import os

import cv2
import numpy as np

import articolo as a
import museo as m

NU, POSTI = 200, 300
Z = np.arange(20, 1600, 8.0)
DR, DZ = np.arange(-12, 13, 6), np.arange(-30, 31, 10)          # allineamento fine: righe del pannello, pixel di profondita'


def leggi(M, P, dr=0, dz=0):
    """Fotografia M ai due lati della linea P (riga, colonna nel pannello 29a), somma delle intensita'."""
    p = P[0] + (P[1] - P[0]) * np.linspace(0, 1, NU)[:, None]
    y = np.broadcast_to(p[:, :1] + dr, (NU, len(Z))).astype(np.float32)
    v = [cv2.remap(M, (p[:, 1:] + g * (Z[None] + dz) / 2).astype(np.float32), y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan) for g in (1, -1)]
    return np.where(np.isfinite(v[0]) | np.isfinite(v[1]), np.sqrt(np.nan_to_num(v[0]) ** 2 + np.nan_to_num(v[1]) ** 2), np.nan)


def norma(T, ok):
    T = a.senza_andamento(np.where(ok, T, np.nan))
    return T / np.nanstd(T)


def allineata(M, P, T, ok):
    """La lettura con l'allineamento fine che somiglia di piu' alla mappa T."""
    prove = []
    for dr in DR:
        for dz in DZ:
            L = leggi(M, P, dr, dz)
            k = ok & np.isfinite(L)
            prove.append((np.corrcoef(norma(L, k)[k], norma(T, k)[k])[0, 1], dr, dz))
    return leggi(M, P, *max(prove)[1:])


def erre(Ta, Tb, La, Lb, ok):
    """Somiglianza fra la differenza delle mappe e la differenza delle fotografie."""
    ok = ok & np.isfinite(La) & np.isfinite(Lb)
    d, s = norma(Ta, ok) - norma(Tb, ok), norma(La, ok) - norma(Lb, ok)
    return float(np.corrcoef(d[ok], s[ok])[0, 1])


if __name__ == "__main__":
    os.makedirs(os.path.join(a.QUI, "esiti"), exist_ok=True)
    A = {k: a.pannello(k).astype(np.float32) for k in ("29", "36")}
    W, _ = m.registra(A["36"], A["29"])
    forma = A["29"].shape
    B36 = m.porta(A["36"], W, forma)
    museo = m.edificio(A["29"], B36)[0].astype(np.float32)
    vuoto = m.porta(np.ones_like(A["36"]), W, forma) < 0.99
    F29, F36 = cv2.blur(A["29"], (5, 5)), np.where(vuoto, np.nan, cv2.blur(B36, (5, 5))).astype(np.float32)
    P29, P36 = (np.asarray(a.linea_usata(k, rifinita=False)[1], float) for k in ("29", "36"))         # linee senza ritocchi: la prova dev'essere indipendente
    P36 = (np.c_[P36[:, ::-1], np.ones(2)] @ cv2.invertAffineTransform(W).T)[:, ::-1]                 # pannello 36 -> griglia di 29
    Ms = (np.nan_to_num(leggi(museo, P36)) > 0.1) | (np.nan_to_num(leggi(museo, P29)) > 0.1)
    Ms = cv2.dilate(Ms.astype(np.uint8), np.ones((17, 9), np.uint8)) > 0
    T36, T29 = a.pubblicata("36", NU, Z * float(W[0, 0])), a.pubblicata("29", NU, Z)
    ris, lo, hi = {}, np.minimum(P36.min(0), P29.min(0)), np.maximum(P36.max(0), P29.max(0))
    for che, ok in (("tutta l'area", np.ones_like(Ms)), ("senza il museo", ~Ms)):
        ok = ok & np.isfinite(T36) & np.isfinite(T29)
        prova = lambda d: erre(T36, T29, allineata(F36, P36 + d, T36, ok), allineata(F29, P29 + d, T29, ok), ok)  # noqa: E731,B023
        r, rng, caso = prova(0), np.random.default_rng(3), []
        while len(caso) < POSTI:
            d = np.array([rng.uniform(15 - lo[i], forma[i] - 15 - hi[i]) for i in (0, 1)])
            if np.hypot(*d) >= 40:
                caso.append(prova(d))
        caso = np.array(caso)
        ris[che] = dict(r=round(r, 3), caso95=round(float(np.quantile(caso, 0.95)), 3), caso_massimo=round(float(caso.max()), 3),
                        p=round(float((1 + (caso >= r).sum()) / (1 + len(caso))), 4))
        print(che, ris[che], flush=True)
    json.dump(ris, open(os.path.join(m.ESITI, "differenza_date.json"), "w"), indent=1)
