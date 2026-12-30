"""La catena di Biondi e Malanga (Remote Sens. 2022, 14, 5231, RITIRATO il 10/08/2026) per intero, passi non dichiarati compresi.

  SLC -> DFT in azimut -> coppia di sotto-aperture Doppler che scorre lungo la banda -> confronto fra le due (dichiarato: lo spostamento
  dei pixel; quello che rida' le mappe: la differenza di luminosita') -> una serie per ogni pixel della linea -> DFT della serie -> "profondita'"

Che cosa e' davvero la "profondita'": facendo scorrere un filtro lungo la banda Doppler e trasformando la serie si torna
all'immagine di partenza, h(z) = w(z) s(x0 - z), con w risposta del filtro. L'asse z e' quindi la DISTANZA IN AZIMUT,
in pixel della SLC, fra il pixel della linea e gli oggetti in superficie sulla stessa riga: non una quota.

Convenzioni: SLC[riga, colonna], riga = distanza, colonna = azimut; spettro ordinato dalla frequenza piu' bassa alla piu' alta.
Provenienza dei parametri: [D] dichiarato, [M] misurato sulle figure, [T] trovato qui perche' riproduce le mappe, [?] non detto dagli autori.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter

DICHIARATI = dict(larghezza=0.5, distanza=0.077)          # p. 10 [D] e Fig. 7 [M]: con questi le mappe pubblicate NON si riproducono
LARGHEZZA, AZZERA_M = 0.10, 612.0                         # [M] filtro / banda; [T] metri di azimut a cui il peso |sin(pi B_shift z / N)| ha il primo minimo


def parametri(N, passo, banda=1.0):
    """I parametri che riproducono le mappe pubblicate, per una SLC larga N colonne con passo in azimut di `passo` metri e lo spettro tutto
    occupato: filtro largo un decimo dello spettro (misurato figura per figura: articolo.FILTRO), master e slave distanti 2 bin nelle scene degli
    autori (Cheope, 1,2 km di azimut; Vesuvio, vesuvio.py). Su una scena piu' lunga i bin crescono in proporzione, cosi' il peso resta lo stesso
    a parita' di metri."""
    return dict(larghezza=LARGHEZZA, distanza=max(1, round(N * passo / AZZERA_M)) / (banda * N))


def differenze_di_luce(M, L):
    """[T] Quanto cambia la luminosita' media del riquadro fra master e slave, per ogni posizione (ultimo asse). M, L: intensita'.

    luce: sulla radice dell'ampiezza; e' la grandezza che somiglia di piu' alle mappe pubblicate (grandezza.py). luce piena: sull'ampiezza.
    luce log: sul logaritmo. Le tre pesano in modo diverso la luminosita' del pixel della linea (la dividono per A^0,5, per 1, per A)."""
    prima, dopo = (v.mean((0, 1)) for v in (M, L))
    return {"luce": dopo ** 0.25 - prima ** 0.25, "luce piena": dopo ** 0.5 - prima ** 0.5, "luce log": 0.5 * np.log((dopo + 1e-300) / (prima + 1e-300))}


class Filtri:
    """Posizioni della coppia master-slave, in bin della DFT azimutale lunga N."""

    def __init__(self, N, banda, larghezza, distanza, posizioni=None, passo=None, circolare=False, bordo=0.0):
        """banda: parte occupata dello spettro. larghezza: filtro / banda. distanza: B_shift / banda (vedi DICHIARATI e parametri()).
        posizioni: N_D al massimo [M: 5140 campioni nelle Fig. 4-6]. passo: bin fra una posizione e la successiva; se manca vale 1 [T], oppure,
        con posizioni, il passo uguale che le distribuisce su tutta la corsa. Vesuvio: passo 1 e posizioni = 2 x righe della mappa [T].
        circolare: percorre tutti gli N bin [T]. bordo: 0 = filtri netti [T]; 0,46 = Hamming; 0,5 = coseno. Arrotondando i bordi le mappe
        pubblicate sbiadiscono o svaniscono, perche' a disegnarle sono proprio i lobi laterali dei filtri (riproduci.py pezzi)."""
        if not (0 < banda <= 1 and 0 < larghezza < 1 and 0 <= distanza < 1 - larghezza and 0 <= bordo <= 0.5):
            raise ValueError("banda, larghezza, distanza o bordo fuori dai limiti")
        if posizioni is not None and posizioni < 2 or passo is not None and passo < 1:
            raise ValueError("servono almeno due posizioni e un passo di almeno un bin")
        self.N, self.circolare, self.bordo = N, circolare, bordo
        B = banda * N
        self.W, self.Bs = max(1, round(larghezza * B)), round(distanza * B)
        a = 0 if circolare else round((N - B) / 2)
        n = N if circolare else round((N + B) / 2) - self.W - self.Bs - a + 1
        passo = passo or (1 if posizioni is None else -(-n // posizioni))
        self.f0 = a + np.arange(0, n, passo)[:posizioni]
        self.K = len(self.f0)
        self.scala = N / (self.K * passo)       # pixel di azimut per bin della trasformata finale

    def coppia(self, G):
        """Master e slave a ogni posizione: somme pesate dei bin di G (ultimo asse), con peso (1 - bordo) - bordo cos(2 pi (k + 1/2) / W)."""
        if self.circolare:
            G = np.concatenate([G, G[..., :self.W + self.Bs + 1]], -1)
        zero, giro, k = np.zeros(G.shape[:-1] + (1,), complex), 2j * np.pi / self.W, np.arange(G.shape[-1])
        pesi = {0: 1 - self.bordo, 1: -self.bordo / 2, -1: -self.bordo / 2} if self.bordo else {0: 1.0}
        C = {m: np.concatenate([zero, np.cumsum(G * np.exp(giro * m * k), -1)], -1) for m in pesi}
        return [sum(p * np.exp(-giro * m * (a - 0.5)) * (C[m][..., a + self.W] - C[m][..., a]) for m, p in pesi.items()) for a in (self.f0, self.f0 + self.Bs)]


def spettro(s):
    """DFT in azimut (Eq. 3), ordinata per frequenza crescente. In distanza i filtri tengono tutta la banda [M]: non serve."""
    return np.fft.fftshift(np.fft.fft(s, axis=-1), axes=-1).astype(np.complex128)


def insegui(M, L):
    """Spostamento sub-pixel (distanza, azimut) di L rispetto a M e correlazione, per ogni posizione (ultimo asse).

    M, L: intensita' (righe, colonne, K) con un pixel di margine per lato. Correlazione normalizzata sugli scarti -1, 0, 1 e vertice
    della parabola, al posto del sovracampionamento 1200 dichiarato nel lavoro gemello su Mosul (legge 0,28 pixel per 0,30 veri)."""
    a = M[1:-1, 1:-1]
    a = a - a.mean((0, 1))
    na = (a ** 2).sum((0, 1))
    nr, nc = M.shape[:2]

    def corr(i, j):
        b = L[1 + i:nr - 1 + i, 1 + j:nc - 1 + j]
        b = b - b.mean((0, 1))
        return (a * b).sum((0, 1)) / np.sqrt(na * (b ** 2).sum((0, 1)) + 1e-300)
    c0 = corr(0, 0)

    def vertice(p, q):
        d = p - 2 * c0 + q
        return np.clip(np.where(d < -1e-12, 0.5 * (p - q) / np.where(d < -1e-12, d, -1), 0), -1, 1)
    return vertice(corr(-1, 0), corr(1, 0)), vertice(corr(0, -1), corr(0, 1)), c0


def serie(S, riga, colonna, f, finestra=(10, 10), soglia=0.0, spostamento=True):
    """Le serie di un pixel lungo le K posizioni della coppia.

    S: spettri delle righe (righe, N). finestra: righe x colonne del riquadro confrontato, centrata sul pixel (10 diventa 11) [? 10 x 10 nel
    lavoro su Mosul; da 4 a 20 cambia poco]; (1, 1) = il solo pixel, senza inseguimento. soglia: sotto questa correlazione lo spostamento vale
    zero [? 0,8 a Mosul; qui non usata]. spostamento: False salta l'inseguimento, che e' la parte lenta. Restituisce pixel (complesso, master),
    ampiezza, le tre differenze di luminosita' [T: "luce" e' quella che riproduce meglio le mappe], distanza e azimut (lo spostamento, la
    grandezza dichiarata [D]), correlazione."""
    wr, wc = finestra[0] // 2 + 1, finestra[1] // 2 + 1
    if finestra == (1, 1):
        wr = wc = 0
    if riga - wr < 0 or riga + wr >= len(S):
        raise ValueError(f"riga {riga} troppo vicina al bordo per la finestra {finestra}")
    x = colonna + np.arange(-wc, wc + 1)
    k = np.arange(f.N) - f.N // 2
    M, L = f.coppia(S[riga - wr:riga + wr + 1, None] * np.exp(2j * np.pi * (x[:, None] * k % f.N) / f.N) / f.N)
    r = dict(pixel=M[wr, wc], ampiezza=np.abs(M[wr, wc]))
    M, L = np.abs(M) ** 2, np.abs(L) ** 2
    r |= differenze_di_luce(M[1:-1, 1:-1], L[1:-1, 1:-1]) if wr else differenze_di_luce(M, L)
    if wr and spostamento:
        r["distanza"], r["azimut"], r["correlazione"] = insegui(M, L)
        if soglia:
            basso = r["correlazione"] < soglia
            r["distanza"], r["azimut"] = np.where(basso, 0, r["distanza"]), np.where(basso, 0, r["azimut"])
    return r


class Tomogramma(NamedTuple):
    h: np.ndarray       # (pixel della linea, profondita')
    z: np.ndarray       # profondita' = distanza in azimut, in pixel della SLC


def tomogramma(Y, f, zmax, verso=1):
    """|DFT| di ogni serie (Eq. 24 con A = matrice di Fourier). Y reale: i due lati dell'azimut si ripiegano uno sull'altro.
    Y complessa: verso +1 = colonne crescenti, -1 = decrescenti. I due lati si separano solo con il pixel complesso: lo spostamento
    "complesso" (distanza + i azimut) e' fatto di due serie reali e li mescola lo stesso."""
    H = np.abs(np.fft.fft(Y, axis=-1))
    n = min(int(zmax / f.scala) + 1, H.shape[-1] // 2)
    if np.iscomplexobj(Y) and verso > 0:
        H = np.roll(H[:, ::-1], 1, axis=-1)
    return Tomogramma(H[:, :n] / H.shape[-1], np.arange(n) * f.scala)


def linea(*punti, n=None):
    """Pixel contigui della "linea tomografica" per due o piu' punti (riga, colonna): uno per pixel lungo il lato maggiore, oppure n in tutto.
    Con tre punti e' la linea a V delle Fig. 23, 24 e 37 di Cheope."""
    P = np.asarray(punti, float)
    t = np.r_[0, np.cumsum(np.abs(np.diff(P, axis=0)).max(1))]
    s = np.linspace(0, t[-1], n or int(t[-1]) + 1)
    return np.rint(np.stack([np.interp(s, t, v) for v in P.T], -1)).astype(int)


def esegui(slc, punti, banda, quali=("luce",), zmax=2000, finestra=(10, 10), soglia=0.0, processi=8, **kw):
    """Tomogrammi lungo una linea. slc: ritaglio complesso (righe, colonne); punti: (n, 2) riga, colonna nel ritaglio.
    quali: fra pixel, ampiezza, luce, luce piena, luce log, distanza, azimut, modulo (dello spostamento), complesso (distanza + i azimut).
    kw: larghezza, distanza (DICHIARATI oppure parametri(N, passo)), posizioni, passo, circolare, bordo."""
    f = Filtri(slc.shape[1], banda=banda, **kw)
    sposta = bool({"distanza", "azimut", "modulo", "complesso"} & set(quali))
    m = finestra[0] // 2 + 1
    r0, r1 = max(0, punti[:, 0].min() - m), min(len(slc), punti[:, 0].max() + m + 1)
    S = spettro(slc[r0:r1])

    def uno(p):
        d = serie(S, p[0] - r0, p[1], f, finestra, soglia, sposta)
        out = {}
        for q in quali:
            y = {"modulo": lambda: np.hypot(d["distanza"], d["azimut"]), "complesso": lambda: d["distanza"] + 1j * d["azimut"]}.get(q, lambda: d[q])()
            for v in (1, -1) if np.iscomplexobj(y) else (1,):
                out[q + ("" if not np.iscomplexobj(y) else "+" if v > 0 else "-")] = tomogramma(y[None], f, zmax, v).h[0].astype(np.float32)
        out["correlazione"] = np.float32(np.mean(d.get("correlazione", np.nan)))
        return out
    with ThreadPoolExecutor(processi) as e:
        righe = list(e.map(uno, punti))
    z = tomogramma(np.zeros((1, f.K)), f, zmax).z
    return {q: np.stack([r[q] for r in righe]) for q in righe[0]}, z, f


def superficie(slc, punti, z, lato=1):
    """La mappa che si otterrebbe leggendo soltanto l'immagine di superficie: |SLC| alla distanza z dal pixel, sulla stessa riga."""
    c = punti[:, 1, None] + lato * np.rint(z).astype(int)
    ok = (c >= 0) & (c < slc.shape[1])
    return np.where(ok, np.abs(slc[punti[:, 0, None], np.clip(c, 0, slc.shape[1] - 1)]), np.nan)


def liscia(T, lato=(15, 25)):
    """Media mobile (pixel della linea, profondita') e divisione per il massimo. A Cheope gli autori usano 25 punti x 14 righe dell'asse stampato
    [M: il loro spettro si annulla a 1/25 e a 1/14]; il lato giusto per ogni griglia lo da' articolo.media."""
    T = uniform_filter(np.nan_to_num(T), lato, mode="nearest")
    return T / T.max()
