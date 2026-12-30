"""Le figure pubblicate in forma numerica e il confronto con i nostri tomogrammi.

dati/figure_articolo.npz: T<k> mappa pubblicata (profondita' x linea), A<k> pannello SAR (a), disegnata<k> linea gialla (riga, colonna nel
pannello), trovata<k> linea trovata cercando sull'immagine, rifinita<k> la stessa aggiustata di pochi pixel sulla mappa (e' quella usata), con
rifinita_imm<k> il pannello su cui sta; assi<k> lunghezze degli assi stampati (linea, profondita'), asse<k> dove comincia e quanto copre davvero
l'asse di profondita', in pixel di azimut della SLC.
I pannelli (a) sono la SLC mostrata al 50%: 1 pixel del pannello = 2 pixel della SLC (scala misurata 1,99-2,00). La 38a e' ingrandita di piu'.
"""
import functools
import os

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

QUI = os.path.dirname(os.path.abspath(__file__))
_d = np.load(os.path.join(QUI, "dati", "figure_articolo.npz"))
D = {k: _d[k] for k in _d.files}
FIGURE = ["29", "30", "31", "32", "33", "34", "35", "36", "38", "24", "37"]
# posizioni del filtro divise per le colonne della scena, misurate: dove manca, tutte. E' anche il numero di righe stampate per pixel di azimut;
# la 38b ne stampa una si' e una no (0,28 righe per pixel)
PASSI = {"33": 0.69, "34": 0.72, "30": 0.36, "38": 0.56}
# larghezza del filtro, in parti dello spettro: misurata sulla riga periodica che il filtro lascia nelle mappe (periodo = 1 / larghezza, in pixel di
# azimut). Nella 30b la riga non si vede: valore di mezzo
FILTRO = {"29": 0.080, "30": 0.090, "31": 0.097, "32": 0.104, "33": 0.106, "34": 0.106, "35": 0.097, "36": 0.104, "38": 0.074, "24": 0.080, "37": 0.080}
SATURI = 2.5                                    # luminosita' vera dei punti che la stampa ha tagliato al bianco (1-1,5% dei pixel): un fattore solo per tutti
# linea a V sul pannello della Fig. 23a: la 24b la percorre in un verso, la 37b nell'altro. I loro assi non hanno numeri: le lunghezze, in pixel
# della SLC (linea in azimut, profondita'), sono quelle che spiegano le mappe
A_V = {"24": 1, "37": -1}
D.update(assi24=np.array([900.0, 1170.0]), assi37=np.array([900.0, 2190.0]))


def zoom(k):
    """Pixel della SLC per pixel del pannello k."""
    return 1.421 if k == "38" else 2


def linea_usata(k, rifinita=True):
    """(immagine, punti riga-colonna nel suo pannello). rifinita=False: la linea di prima dei ritocchi, trovata alla cieca o disegnata dagli autori."""
    if rifinita or k == "38":                                                                             # per la 38b le due coincidono
        return str(D[f"rifinita_imm{k}"]), D[f"rifinita{k}"]
    if k in A_V:
        return "23", D["disegnata23"][::A_V[k]]
    if f"trovata{k}" in D:
        return str(D[f"trovata_imm{k}"]), D[f"trovata{k}"]
    return k, D[f"disegnata{k}"]


def profondita(k):
    """Pixel di azimut della SLC coperti dall'asse di profondita' della mappa k."""
    return float(D[f"asse{k}"][1])


def media(k):
    """Lati della media mobile degli autori: parte della linea, pixel di azimut della SLC. Misurati: 25 punti e 14 righe dell'asse stampato (nella
    38b, stampata una riga si' e una no, 7)."""
    linea, righe = D[f"assi{k}"]
    return 25 / linea, (7 if k == "38" else 14) / righe * profondita(k)


@functools.lru_cache(None)
def pannello(k, riga=11, alone=15):
    """Il pannello (a) senza la riga gialla e le scritte stampate dagli autori: nella SLC non ci sono, e la catena le prende per oggetti brillanti
    accanto alla linea. Al loro posto vanno i pixel veri piu' vicini, riflessi attraverso il bordo."""
    A = D[f"A{k}"]
    M = np.zeros(A.shape, np.uint8)
    cv2.polylines(M, [np.rint(D[f"disegnata{k}"][:, ::-1]).astype(np.int32)], False, 1, riga)              # la riga stampata e' larga al piu' 10 pixel
    n, et, st, _ = cv2.connectedComponentsWithStats((A > 250).astype(np.uint8), connectivity=8)
    scritte = [i for i in range(1, n) if 140 <= st[i, cv2.CC_STAT_AREA] <= 3000]                          # cifre, lettere, freccia; il museo arriva a 34
    M |= cv2.dilate(np.isin(et, scritte).astype(np.uint8), np.ones((alone, alone), np.uint8))
    y, x = distance_transform_edt(M, return_distances=False, return_indices=True)
    r, c = np.mgrid[:A.shape[0], :A.shape[1]]
    r, c = np.clip(2 * y - r, 0, A.shape[0] - 1), np.clip(2 * x - c, 0, A.shape[1] - 1)
    return np.where(M == 0, A, np.where(M[r, c] == 0, A[r, c], A[y, x]))


def apri_toni(A, saturi=SATURI):
    """Immagine stampata -> ampiezze: ai punti in cima alla scala dei grigi, tagliati dalla stampa, si restituisce luminosita'."""
    A = np.asarray(A, np.float32)
    return np.maximum(np.where(A >= 0.965 * A.max(), A * saturi, A), 1)


def fasi_a_caso(A, seme):
    """SLC finta: modulo A, fasi uniformi e indipendenti. Lo spettro e' tutto occupato: con zone vuote il fondo delle mappe viene diverso."""
    return (A * np.exp(2j * np.pi * np.random.default_rng(seme).random(A.shape, dtype=np.float32))).astype(np.complex64)


def scena(k, seme=0, margine=1200, saturi=SATURI):
    """SLC finta dal solo pannello (a): modulo della superficie, fasi casuali, nessun moto, niente in profondita'."""
    A = np.maximum(cv2.resize(apri_toni(pannello(k), saturi), None, fx=zoom(k), fy=zoom(k), interpolation=cv2.INTER_LINEAR), 1)
    P = np.full((A.shape[0], A.shape[1] + 2 * margine), float(np.median(A)), np.float32)
    P[:, margine:margine + A.shape[1]] = A
    return fasi_a_caso(P / np.median(A), seme), margine


def pubblicata(k, nu, z):
    """La mappa pubblicata sulla nostra griglia: (nu pixel di linea, profondita' z in pixel di azimut della SLC); nan fuori dalla mappa."""
    T = D[f"T{k}"].astype(np.float32)
    inizio, prof = D[f"asse{k}"]
    y = ((z - inizio) / prof * T.shape[0] - 0.5).astype(np.float32)
    x = ((np.arange(nu) + 0.5) / nu * T.shape[1] - 0.5).astype(np.float32)
    M = cv2.remap(T, *np.meshgrid(x, y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).T
    return np.where((z[None] >= inizio) & (z[None] <= inizio + prof), M, np.nan)


def senza_andamento(M):
    """Toglie la media per profondita' (lisciata) e la media per colonna: si somiglierebbero comunque."""
    p = np.nanmean(M, 0)
    p = np.where(np.isfinite(p), p, np.nanmean(M))
    M = M - gaussian_filter1d(p, max(1, M.shape[1] * 0.05))[None]
    return M - np.nanmean(M, 1, keepdims=True)


def somiglianza(A, B, z, zmin=15):
    """Correlazione fra due mappe (linea, profondita') dopo aver tolto gli andamenti medi."""
    ok = np.isfinite(A) & np.isfinite(B) & (z[None] >= zmin)
    a, b = senza_andamento(np.where(ok, A, np.nan)), senza_andamento(np.where(ok, B, np.nan))
    ok &= np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def prova_spostamenti(A, B, dz, du_max, dz_max, escluso=None):
    """Due mappe (linea, profondita') si somigliano nel posto giusto piu' che altrove?

    Si concede un piccolo riallineamento (du_max passi di linea, dz_max in unita' di z, dz = passo di z) e si ripete la stessa ricerca
    in tutte le altre posizioni della mappa, anche ribaltata nei due sensi: e' il livello del caso, con la stessa trama e la stessa liberta'.
    escluso: (linea, z) in celle, quanto attorno alla posizione giusta non conta come caso; di norma tre volte il riallineamento.
    Restituisce r senza riallineamento, r migliore vicino a zero, lo spostamento (linea, z), il 95% e il massimo del caso, p."""
    ok = np.isfinite(A) & np.isfinite(B)
    a, b = (np.where(ok, senza_andamento(np.where(ok, M, np.nan)), 0) for M in (A, B))
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    m = ok.astype(float)
    n, k = a.shape
    wu, wz = int(du_max), int(round(dz_max / dz))
    vu, vz = escluso or (3 * wu + 1, 3 * wz + 1)

    def mappa(x):
        f = np.fft.rfft2
        g = lambda p, q: np.fft.irfft2(f(p) * np.conj(f(q)), s=(n, k))  # noqa: E731
        mm = m if x is a else m[::su, ::sz]
        return g(x, b) / np.sqrt(np.maximum(g(x ** 2, m) * g(mm, b ** 2), 1e-9))
    su = sz = 1
    C = mappa(a)
    finestra = [(u, v) for u in range(-wu, wu + 1) for v in range(-wz, wz + 1)]
    r, u, v = max((C[u % n, v % k], u, v) for u, v in finestra)
    caso = []
    for su, sz in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        Q = C if su == sz == 1 else mappa(a[::su, ::sz])
        for cu in range(0, n - 2 * wu, 2 * wu + 1):
            for cz in range(0, max(1, k - 2 * wz), 2 * wz + 1):                     # mappa piu' bassa del riallineamento: una fascia sola
                if su == sz == 1 and min(cu + wu, n - cu - wu) < vu and min(cz + wz, k - cz - wz) < vz:
                    continue                                                        # troppo vicino alla posizione giusta
                caso.append(Q[cu:cu + 2 * wu + 1, cz:cz + 2 * wz + 1].max())
    caso = np.array(caso)
    return dict(r_fermo=round(float(C[0, 0]), 3), r=round(float(r), 3), spostamento=[int(u), round(v * dz, 2)], caso95=round(float(np.percentile(caso, 95)), 3),
                caso_massimo=round(float(caso.max()), 3), p=round(float((1 + (caso >= r).sum()) / (1 + len(caso))), 4), prove=len(caso))


def prova_colonne(A, B, scarto=0.02):
    """Le colonne chiare e scure di due mappe (linea, profondita') coincidono? La luminosita' di ogni colonna e' tolta da tutti gli altri
    confronti, quindi e' una prova a parte: la posizione giusta (piu' o meno scarto) contro tutte le altre, anche ribaltate."""
    n = len(A)
    ok = np.isfinite(A) & np.isfinite(B)
    x, y = (np.nanmedian(np.where(ok, M, np.nan), 1) for M in (A, B))
    x, y = (q - gaussian_filter1d(q, n * 0.25) for q in (x, y))
    w = max(2, round(scarto * n))
    dritta, ribaltata = (np.array([np.corrcoef(np.roll(q, j), y)[0, 1] for j in range(n)]) for q in (x, x[::-1]))
    r = dritta[np.arange(-w, w + 1)].max()
    caso = np.array([dritta[j:j + 2 * w + 1].max() for j in range(3 * w + 1, n - 3 * w - 1, 2 * w + 1)]
                    + [ribaltata[j:j + 2 * w + 1].max() for j in range(0, n, 2 * w + 1)])
    return dict(r=round(float(r), 3), caso95=round(float(np.percentile(caso, 95)), 3), caso_massimo=round(float(caso.max()), 3),
                p=round(float((1 + (caso >= r).sum()) / (1 + len(caso))), 4))
