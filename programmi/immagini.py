"""Apertura a finestre delle quattro immagini complesse e proiezione terra -> (riga, colonna).

Convenzione unica: riga = distanza (cresce allontanandosi dal radar), colonna = azimut, come nel file SICD (Capella, Umbra)
e nel file ICEYE. Sola lettura.

  im = apri("cap0916")            # cap0916, cap1004, iceye, umbra0308
  im.leggi(r0, r1, c0, c1)        # complex64
  im.pixel(E, N, H)               # metri est, nord, quota dal centro della base di Cheope -> riga, colonna (float)
"""
import json
import os
import sys

import numpy as np
import rasterio
from rasterio.transform import RPCTransformer
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geo as g  # noqa: E402

FILES = {k: os.path.join(g.RADAR, v) for k, v in {
    "cap0916": "CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743.ntf",
    "cap1004": "CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012.ntf",
    "iceye": os.path.basename(g.ICE) + ".tif",                                                        # accanto serve anche il .json con lo stesso nome
    "umbra0308": "2023-03-08-07-57-53_UMBRA-04_SICD.nitf",
}.items()}
NOMI = {"cap0916": "Capella 16/09/2024", "cap1004": "Capella 04/10/2024", "iceye": "ICEYE 02/06/2025", "umbra0308": "Umbra 08/03/2023"}
# Capella: lo SICD mette i bersagli piu' vicini al radar [m, distanza obliqua], misurato confrontandolo con il .cphd
VICINO = {"cap0916": 1.55, "cap1004": 1.67}
SCARTO_ICEYE = (1.5, 10.5)  # E, N [m]: posizione ICEYE = posizione vera + scarto, misurato confrontandola con le due Capella
LA, LO, LATO, ALT, QB, PEND = g.PIRAMIDI["Cheope"]
ENU = g.enu(LA, LO)
P0 = g.centro("Cheope")
# Posizione fine misurata per correlazione con la forma della piramide (rientro RIENTRO): metri di distanza obliqua e di azimut da aggiungere
FINE = {"cap0916": (3.55, -4.55), "cap1004": (-1.75, -4.15), "iceye": (-0.50, 4.90), "umbra0308": (5.45, -1.40)}
RIENTRO = 1.5  # m: spigoli visibili oggi rispetto al rivestimento originale (lato 227,3 m invece di 230,33)


def fine(im, E, N, H):
    """Come im.pixel, con lo spostamento fine misurato sull'immagine."""
    r, c = im.pixel(E, N, H)
    a, b = FINE.get(im.k, (0.0, 0.0))
    return r + a / im.dr, c + b / im.dc


class Sicd:
    def __init__(self, k):
        from sarpy.io.complex.converter import open_complex
        self.k = k
        self.rd = open_complex(FILES[k])
        self.s = s = self.rd.sicd_meta
        self.forma = (int(s.ImageData.NumRows), int(s.ImageData.NumCols))
        self.dr, self.dc = float(s.Grid.Row.SS), float(s.Grid.Col.SS)
        self.fc = {"cap0916": 9.65e9, "cap1004": 9.6e9}.get(k)

    def leggi(self, r0, r1, c0, c1):
        return np.asarray(self.rd[r0:r1, c0:c1]).astype(np.complex64)

    def pixel(self, E, N, H, corretto=True):
        E, N, H = np.broadcast_arrays(*[np.asarray(v, float) for v in (E, N, H)])
        P = P0 + np.stack([E, N, H], -1).reshape(-1, 3) @ ENU
        rc = self.s.project_ground_to_image(P)[0]
        r, c = rc[:, 0].astype(float), rc[:, 1].astype(float)
        if corretto and self.fc:
            s, i = self.s, self.s.ImageData
            R = float(s.SCPCOA.SlantRange)
            rr, cc = r.copy(), c.copy()
            for _ in range(4):  # inverte pixel_vero di cphd_slc.py
                y, x = (rr - i.SCPPixel.Row) * self.dr, (cc - i.SCPPixel.Col) * self.dc
                a = rr - (x ** 2 + y ** 2) / 2 / R / self.dr
                b = cc + (x * (s.Grid.Row.KCtr * g.C / 2 / self.fc - 1) + x * y / R) / self.dc
                rr, cc = rr + r - a, cc + c - b
            r, c = rr - VICINO[self.k] / self.dr, cc
        return r.reshape(E.shape), c.reshape(E.shape)


class Iceye:
    def __init__(self, k="iceye"):
        self.k = k
        self.ds = rasterio.open(FILES[k])
        self.p = json.load(open(g.ICE + ".json", encoding="utf-8"))["properties"]
        self.forma = self.ds.shape
        self.dr, self.dc = self.p["sar:pixel_spacing_range"], self.p["sar:pixel_spacing_azimuth"]
        self.rpc = RPCTransformer(self.ds.rpcs)

    def leggi(self, r0, r1, c0, c1):
        w = Window(c0, r0, c1 - c0, r1 - r0)
        s, o = self.ds.scales, self.ds.offsets
        a = self.ds.read(1, window=w).astype(np.float32) * np.float32(s[0]) + np.float32(o[0])
        f = self.ds.read(2, window=w).astype(np.float32) * np.float32(s[1]) + np.float32(o[1])
        return (np.clip(a, 0, None) ** 4 * np.exp(1j * f)).astype(np.complex64)

    def pixel(self, E, N, H, corretto=True):
        E, N, H = np.broadcast_arrays(*[np.asarray(v, float) for v in (E, N, H)])
        sc = SCARTO_ICEYE if corretto else (0.0, 0.0)
        P = P0 + np.stack([E + sc[0], N + sc[1], H], -1).reshape(-1, 3) @ ENU
        la, lo, h = g.geodetiche(P)
        r, c = self.rpc.rowcol(lo, la, zs=h, op=lambda v: v)
        return np.asarray(r, float).reshape(E.shape) - 0.5, np.asarray(c, float).reshape(E.shape) - 0.5


def apri(k):
    return Iceye(k) if k == "iceye" else Sicd(k)


def media(im, r0, r1, c0, c1, br, bc, blocco=16):
    """Intensita' mediata su blocchi br x bc pixel, letta a strisce di blocco*br righe."""
    nr, nc = (r1 - r0) // br, (c1 - c0) // bc
    out = np.empty((nr, nc), np.float32)
    for k in range(0, nr, blocco):
        m = min(blocco, nr - k)
        x = im.leggi(r0 + k * br, r0 + (k + m) * br, c0, c0 + nc * bc)
        i = x.real ** 2 + x.imag ** 2
        out[k:k + m] = i.reshape(m, br, nc, bc).mean((1, 3))
    return out


# punti di Cheope: (E, N, H) in metri dal centro della base
S2 = LATO / 2 - RIENTRO
VERTICE = (0.0, 0.0, ALT)
ANGOLI = {"NO": (-S2, S2, 0.0), "NE": (S2, S2, 0.0), "SE": (S2, -S2, 0.0), "SO": (-S2, -S2, 0.0)}
# centro della faccia: meta' altezza attuale, sulla linea di massima pendenza al centro del lato
_h = ALT / 2
_d = S2 - _h / np.tan(np.radians(PEND))
CENTRI = {"N": (0.0, _d, _h), "E": (_d, 0.0, _h), "S": (0.0, -_d, _h), "O": (-_d, 0.0, _h)}


if __name__ == "__main__":
    for k in FILES:
        im = apri(k)
        print("==", NOMI[k], "forma", im.forma, "passi", im.dr, im.dc)
        for n, p in [("vertice", VERTICE), *ANGOLI.items(), *[("faccia " + a, b) for a, b in CENTRI.items()]]:
            r, c = im.pixel(*p)
            r2, c2 = im.pixel(*p, corretto=False)
            print("   %-9s riga %9.1f colonna %9.1f   (senza correzioni %9.1f %9.1f)" % (n, r, c, r2, c2))
        if k == "iceye":
            print("   scale", im.ds.scales, "offset", im.ds.offsets, "blocchi", im.ds.block_shapes, "tipi", im.ds.dtypes)
