"""I numeri in dati/figure_articolo.npz vengono davvero dal PDF pubblicato? Si rileggono da capo e si confrontano.

  python controlla_figure.py articolo.pdf        (Remote Sens. 2022, 14, 5231, RITIRATO; va bene sia la versione originale sia quella "RETRACTED")

Dal PDF si prendono le figure 23, 24 e 29-38 cosi' come sono memorizzate, alla loro risoluzione. Pannello (a): la fotografia radar, in grigi. Pannello (b): il
tomogramma, riportato in numeri con la barra dei colori stampata accanto (0 in basso, 1 in alto).
Una figura si riconosce dalla sua misura in pixel. Riquadri in pixel: x0, y0, x1, y1; barra: x, y0, y1.
"""
import sys

import numpy as np
from pypdf import PdfReader

import articolo as a

Q24, Q37 = 2720 / 2576, 2740 / 2576                 # queste due figure erano state misurate su una copia larga 2576 pixel
FIGURE = {                                          # figura: (larghezza, altezza), pannello (a), mappa (b), barra, la profondita' e' in verticale?
    "23": ((2432, 1070), (95, 89, 1205, 964), None, None, True),
    "24": ((2720, 1244), None, [v * Q24 for v in (1491, 173, 2442, 1021)], [v * Q24 for v in (2484, 171, 1024)], True),
    "29": ((2596, 1018), (80, 71, 1353, 922), (1497, 92, 2473, 890), (2509, 92, 890), False),
    "30": ((2494, 1028), (80, 73, 1356, 925), (1500, 118, 2375, 931), (2407, 118, 931), True),
    "31": ((2560, 1046), (80, 82, 1328, 930), (1453, 109, 2435, 945), (2466, 110, 945), True),
    "32": ((2614, 1022), (81, 70, 1354, 913), (1486, 64, 2493, 913), (2532, 64, 913), True),
    "33": ((2680, 1032), (76, 73, 1352, 922), (1522, 123, 2547, 923), (2590, 123, 925), True),
    "34": ((2520, 980), (2, 24, 1273, 880), (1421, 46, 2361, 874), (2412, 46, 874), True),
    "35": ((2484, 1052), (86, 68, 1334, 916), (1446, 101, 2344, 922), (2391, 101, 922), False),
    "36": ((2478, 1034), (91, 70, 1361, 911), (1486, 77, 2362, 905), (2402, 77, 905), False),
    "37": ((2740, 936), None, [v * Q37 for v in (1071, 91, 2411, 793)], [v * Q37 for v in (2452, 101, 788)], True),
    "38": ((2438, 994), (78, 76, 1295, 897), (1408, 74, 2325, 902), (2355, 74, 901), True),
}


def immagini(pdf):
    """Le immagini del PDF che servono: figura -> (altezza, larghezza, RGB)."""
    misure, fuori = {v[0]: k for k, v in FIGURE.items()}, {}
    for pagina in PdfReader(pdf).pages:
        for nome, o in pagina["/Resources"].get_object().get("/XObject", {}).items():
            o = o.get_object()
            k = misure.get((o.get("/Width"), o.get("/Height")))
            if o.get("/Subtype") == "/Image" and k and k not in fuori:
                fuori[k] = np.asarray(pagina.images[nome].image.convert("RGB"), np.float32)
    return fuori


def in_numeri(im, riquadro, barra):
    """Ogni pixel della mappa prende il valore del colore piu' vicino sulla barra stampata nella stessa figura."""
    x0, y0, x1, y1 = (int(round(v)) for v in riquadro)
    x, b0, b1 = (int(round(v)) for v in barra)
    scala = im[b0 + 3:b1 - 3, x][::4]
    valori = np.linspace(1, 0, b1 - b0 - 6)[::4]
    P = im[y0:y1, x0:x1].reshape(-1, 3)
    i = np.concatenate([((P[j:j + 20000, None] - scala[None]) ** 2).sum(-1).argmin(1) for j in range(0, len(P), 20000)])
    return valori[i].reshape(y1 - y0, x1 - x0)


def confronta(nome, mia, loro, fondo_scala):
    """Uguale: almeno 97 pixel su 100 entro il 2% della scala. La 24b nel PDF e' un JPEG: programmi diversi lo aprono con differenze minime, che si vedono solo
    sulle righe sottili disegnate dagli autori sopra la mappa."""
    if mia.shape != loro.shape:
        print(f"  {nome:16s} misure diverse: {mia.shape} e {loro.shape}")
        return False
    uguali = float((np.abs(mia - loro.astype(np.float32)) <= 0.02 * fondo_scala).mean())
    print(f"  {nome:16s} {loro.shape[0]:4d} x {loro.shape[1]:4d} pixel   uguali {100 * uguali:5.1f}%   {'coincide' if uguali >= 0.97 else 'DIVERSA'}", flush=True)
    return uguali >= 0.97


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    trovate, esiti = immagini(sys.argv[1]), []
    for k, (_, pannello, mappa, barra, verticale) in FIGURE.items():
        print(f"Fig. {k}")
        if k not in trovate:
            print("  NON TROVATA nel PDF")
            esiti.append(False)
            continue
        if pannello:
            x0, y0, x1, y1 = pannello
            esiti.append(confronta("(a) fotografia", trovate[k][y0:y1, x0:x1].mean(-1), a.D[f"A{k}"], 255))
        if mappa:
            T = in_numeri(trovate[k], mappa, barra)
            esiti.append(confronta("(b) tomogramma", T if verticale else T.T[::-1], a.D[f"T{k}"], 1))
    print(f"\n{sum(esiti)} su {len(esiti)} coincidono con dati/figure_articolo.npz")
    sys.exit(0 if all(esiti) else 1)
