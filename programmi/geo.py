"""Geometria comune: dove stanno i file radar, ellissoide, piramidi, assi est-nord-alto."""
import os

import numpy as np

QUI = os.path.dirname(os.path.abspath(__file__))
# I file radar stanno tutti nella cartella "radar", accanto a "programmi", con il loro nome originale. Per tenerli altrove: variabile d'ambiente RADAR
RADAR = os.environ.get("RADAR") or os.path.join(os.path.dirname(QUI), "radar")
ICE = os.path.join(RADAR, "ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC")
C = 299792458.0
A_, F_ = 6378137.0, 1 / 298.257223563
E2 = F_ * (2 - F_)
GEOIDE = 15.34  # m, EGM2008 a Cheope

# nome: lat, lon, lato di base [m], altezza attuale [m], quota della base s.l.m. [m], pendenza [gradi]
PIRAMIDI = {
    "Cheope": (29.979235, 31.134202, 230.33, 138.5, 60.0, 51.84),
    "Chefren": (29.976111, 31.130833, 215.25, 136.4, 70.0, 53.13),
    "Micerino": (29.972500, 31.128056, 102.20, 61.0, 66.0, 51.34),
}


def ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    n = A_ / np.sqrt(1 - E2 * np.sin(la) ** 2)
    return np.stack([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - E2) + h) * np.sin(la)], -1)


def geodetiche(P):
    P = np.asarray(P, float)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(8):
        n = A_ / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - E2 * n / (n + h)))
    n = A_ / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(lon), p / np.cos(lat) - n


def enu(lat, lon):
    """Righe: est, nord, alto (in ECEF)."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def centro(nome="Cheope", h=0.0):
    """ECEF del centro della base (h = quota sopra la base)."""
    la, lo, _, _, q, _ = PIRAMIDI[nome]
    return ecef(la, lo, q + GEOIDE + h)
