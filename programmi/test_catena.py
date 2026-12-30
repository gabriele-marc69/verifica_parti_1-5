"""Prove della catena su scene sintetiche, senza dati veri.  Uso: python test_catena.py"""
import numpy as np

import catena as c

RNG = np.random.default_rng(7)


def riga(N, oggetti, fondo=0.0, rho=0.8):
    """Riga di SLC a banda limitata: oggetti = {posizione (anche non intera): ampiezza complessa}."""
    k = np.arange(N) - N // 2
    S = sum(a * np.exp(-2j * np.pi * k * x / N) for x, a in oggetti.items()) if oggetti else np.zeros(N, complex)
    S = S + np.sqrt(N) * fondo * (RNG.standard_normal(N) + 1j * RNG.standard_normal(N)) / np.sqrt(2)
    return np.fft.ifft(np.fft.ifftshift(S * (np.abs(k) < rho * N / 2)))


def test_identita():
    """Scansione completa: la trasformata sulle sotto-aperture restituisce la riga di superficie per la risposta del filtro."""
    N = 1024
    s = riga(N, {}, fondo=1.0, rho=1.0)
    f = c.Filtri(N, banda=1.0, circolare=True, **c.DICHIARATI)
    m = c.serie(c.spettro(s[None]), 0, 300, f, finestra=(1, 1))["pixel"]
    h = np.fft.fft(m)
    z = np.arange(N)
    w = np.fft.ifft((z < f.W).astype(float)) * N          # risposta del filtro nella distanza
    atteso = w * s[(300 - z) % N]
    assert np.abs(np.abs(h) / N - np.abs(atteso) / N).max() < 1e-9 * np.abs(s).max()


def test_oggetto_fermo_fa_una_rampa():
    """Un oggetto fermo in superficie, visto da pixel vicini, disegna una 'rampa' di un pixel per pixel."""
    N, x1 = 2048, 1500
    s = riga(N, {x1: 60.0}, fondo=0.02)
    f = c.Filtri(N, banda=0.8, circolare=True, **c.DICHIARATI)
    S = c.spettro(np.repeat(s[None], 5, 0))
    col = np.arange(1100, 1300, 20)
    T = c.tomogramma(np.array([c.serie(S, 2, x, f, finestra=(3, 3))["ampiezza"] for x in col]), f, zmax=700)
    z = T.z[T.h[:, 20:].argmax(1) + 20]
    assert np.abs(z - (x1 - col)).max() <= 1.5, z


def test_spostamento_noto():
    """L'inseguimento misura lo spostamento imposto fra due immagini."""
    y, x = np.mgrid[:12, :12]
    a = np.exp(-((y - 5.4) ** 2 + (x - 5.7) ** 2) / 6)
    b = np.exp(-((y - 5.4 - 0.2) ** 2 + (x - 5.7 + 0.3) ** 2) / 6)
    dr, da, cc = c.insegui(a[..., None], b[..., None])
    assert abs(dr[0] - 0.2) < 0.05 and abs(da[0] + 0.3) < 0.05 and cc[0] > 0.9, (dr, da, cc)


def test_filtri_come_in_figura_7():
    f = c.Filtri(10000, banda=0.8, **c.DICHIARATI)
    assert f.W == 4000 and f.Bs == round(0.077 * 8000)
    assert f.f0[0] == 1000 and f.f0[-1] + f.W + f.Bs <= 9000      # la coppia resta nella banda
    assert abs(f.scala - 10000 / len(f.f0)) < 0.01


def test_parametri_trovati():
    f = c.Filtri(4900, banda=1.0, circolare=True, **c.parametri(4900, 0.25))
    assert (f.W, f.Bs, f.K, f.scala) == (490, 2, 4900, 1.0)
    try:
        c.Filtri(4900, banda=0.8, larghezza=0.6, distanza=0.5)
    except ValueError:
        return
    raise AssertionError("una coppia che esce dalla banda va rifiutata")


def test_poche_posizioni_a_passi_uguali():
    """Con meno posizioni i passi restano uguali (niente copie false) e l'asse si accorcia in proporzione."""
    f = c.Filtri(5000, banda=1.0, larghezza=0.05, distanza=2 / 5000, posizioni=3000, circolare=True)
    assert len(set(np.diff(f.f0))) == 1 and f.K <= 3000 and abs(f.scala * f.K * (f.f0[1] - f.f0[0]) - 5000) < 1e-9
    s = np.repeat(riga(1024, {300: 5.0}, fondo=0.1)[None], 14, 0)
    T, z, f = c.esegui(s, np.array([[7, 188], [7, 213]]), 0.8, ("pixel",), zmax=400, finestra=(1, 1), circolare=True, larghezza=0.05, distanza=1 / 819)
    assert f.W == 41                                              # lobi del filtro a 112 e 87 pixel, zeri a 100 e 75
    assert list(z[T["pixel+"][:, 20:].argmax(1) + 20]) == [112, 87] and np.isnan(T["correlazione"]).all()


def test_legge_della_luminosita():
    """Se il pixel della linea raddoppia di luminosita', un oggetto lontano disegna una riga a meta' con lo spostamento e con il logaritmo, a 1 / radice
    di 2 con la differenza di |.|^0,5, uguale con la differenza di |.|: e' cosi' che si riconosce la grandezza trasformata."""
    N, x0, d = 4096, 1800, 430
    rng, attese = np.random.default_rng(11), {"azimut": 0.5, "luce log": 0.5, "luce": 0.5 ** 0.5, "luce piena": 1.0}
    H = {forza: dict.fromkeys(attese, 0) for forza in (1.0, 2.0)}
    for _ in range(12):
        grana, fase = np.exp(2j * np.pi * rng.random((14, 81))), np.exp(2j * np.pi * rng.random(14))
        for forza in H:
            s = np.zeros((14, N), complex)
            s[:, x0 - 40:x0 + 41], s[:, x0 + d] = forza * grana, 0.3 * fase                          # la grana attorno al pixel, e l'oggetto
            T, z, _ = c.esegui(s, np.array([[7, x0]]), 1.0, tuple(attese), zmax=600, circolare=True, larghezza=0.1, distanza=2 / N)
            for q in attese:
                H[forza][q] = H[forza][q] + T[q][0][d - 3:d + 4].max()
    for q, atteso in attese.items():
        assert abs(H[2.0][q] / H[1.0][q] - atteso) < 0.08, (q, H[2.0][q] / H[1.0][q], atteso)


def test_peso_locale():
    """Il peso della luminosita' locale si ritrova in una mappa costruita apposta."""
    import cv2
    from scipy.ndimage import uniform_filter
    from grandezza import peso_locale
    A = np.clip(cv2.GaussianBlur(np.random.default_rng(3).random((300, 900), np.float32), (0, 0), 6) - 0.45, 0.01, None) * 1000
    pts, z, lato = c.linea((100, 300), (200, 500), n=150), np.arange(250.0), (5, 7)
    I = uniform_filter(A ** 2, (11, 15))
    lontana = sum(I[pts[:, 0, None], pts[:, 1, None] + v * z.astype(int)] for v in (1, -1))
    for c_su_b in (0.0, 0.5, 1.2):
        T = np.exp(-z / 200) * uniform_filter(lontana, lato, mode="nearest") ** 0.5 / uniform_filter(I[pts[:, 0], pts[:, 1]], lato[0], mode="nearest")[:, None] ** (c_su_b / 2)
        assert abs(peso_locale(T, A, pts, z, lato, np.ones(T.shape, bool)) - c_su_b) < 0.02


def test_scena_dal_pannello():
    """La SLC finta ha il modulo della fotografia stampata, i soli punti tagliati riportati piu' in alto, e lo spettro tutto occupato."""
    import cv2
    import articolo as a
    for k in ("31", "38"):
        (s, m), A = a.scena(k, seme=1, margine=50), a.pannello(k).astype(float)
        B = cv2.resize(np.abs(s[:, m:-m]), A.shape[::-1], interpolation=cv2.INTER_AREA) * np.median(A)
        sotto = cv2.dilate((A >= 0.96 * A.max()).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0    # lontano dai punti tagliati; il resto della differenza e' l'interpolazione
        assert s.shape[0] == round(A.shape[0] * a.zoom(k)) and np.corrcoef(A[sotto], B[sotto])[0, 1] > 0.9 and abs(np.median(B / np.maximum(A, 1)) - 1) < 0.05, k
    S = (np.abs(np.fft.fft(s[::5], axis=1)) ** 2).mean(0)
    assert S.reshape(-1)[:S.size // 10 * 10].reshape(10, -1).mean(1).min() > 0.8 * S.mean()
    assert np.allclose(a.apri_toni(np.array([0, 100, 240, 250, 255.0])), [1, 100, 240, 625, 637.5])
    assert a.media("31")[1] < 14.1 and abs(a.media("38")[1] - 7 / 411 * a.profondita("38")) < 1e-9


def test_la_scena_copre_tutta_la_mappa():
    """L'asse va fino a meta' della scena: deve bastare per tutta la profondita' di ogni mappa, con la linea dentro la fotografia."""
    import articolo as a
    from riproduci import dal_pannello
    for k in a.FIGURE:
        s, pts, m = dal_pannello(k, 40)
        assert s.shape[1] // 2 > a.profondita(k) and pts[:, 0].min() > 7 and pts[:, 0].max() < len(s) - 7 and pts[:, 1].min() >= m and pts[:, 1].max() < s.shape[1] - m, k


def test_scala_del_vesuvio():
    """Un bin per passo: con pochi passi le celle si allargano, ma la scala copre sempre meta' dell'immagine e l'oggetto resta al suo posto."""
    N, x0, d = 2048, 700, 333
    s = np.repeat(riga(N, {x0 + d: 5.0}, fondo=0.1)[None], 14, 0)
    for celle in (128, 449):
        T, z, f = c.esegui(s, np.array([[7, x0]]), 0.8, ("pixel",), zmax=N, finestra=(1, 1), larghezza=0.05, distanza=2 / (0.8 * N), posizioni=2 * celle, passo=1)
        assert f.K == 2 * celle and len(z) == celle and abs(z[-1] + f.scala - N / 2) < 1e-6
        lontano = z > 100
        assert abs(z[lontano][T["pixel+"][0][lontano].argmax()] - d) <= f.scala, (celle, z[lontano][T["pixel+"][0][lontano].argmax()])


def test_il_bordo_opposto_rientra():
    """La trasformata e' circolare: un oggetto oltre il bordo destro ricompare alla sua distanza se sta, dall'altra parte, vicino al bordo sinistro."""
    N, x0, d = 2048, 1800, 333
    s = np.repeat(riga(N, {(x0 + d) % N: 5.0}, fondo=0.1)[None], 14, 0)
    T, z, f = c.esegui(s, np.array([[7, x0]]), 0.8, ("pixel",), zmax=N, finestra=(1, 1), larghezza=0.05, distanza=2 / (0.8 * N), posizioni=898, passo=1)
    lontano = z > 100
    assert abs(z[lontano][T["pixel+"][0][lontano].argmax()] - d) <= f.scala


def test_lettura_della_superficie():
    """Un punto a 30 pixel in azimut dalla linea si trova a z = 30 leggendo a 0 gradi; leggendo in distanza non si trova."""
    from lettura import leggi
    A, linea, z = np.zeros((100, 200), np.float32), [[10, 80], [89, 80]], np.arange(60.0)
    A[50, 110] = 1
    T = leggi(A, linea, z, 80, 0)
    assert np.unravel_index(np.nanargmax(T), T.shape) == (40, 30) and np.nanmax(leggi(A, linea, z, 80, 90)) < 1e-6


def test_formula_della_superficie():
    """Una mappa costruita con la formula si riconosce: stessi esponenti, stesso zero, quasi tutta la varianza spiegata; con la linea altrove no."""
    import cv2
    from lettura import formula, leggi
    A = np.clip(cv2.GaussianBlur(np.random.default_rng(3).random((300, 900), np.float32), (0, 0), 6) - 0.45, 0.01, None) * 1000
    P, z = [[100, 300], [200, 500]], np.arange(0, 380, 4.0)
    S, pixel = leggi(cv2.GaussianBlur(A, (0, 0), 2.5), P, z, 240), leggi(cv2.GaussianBlur(A, (0, 0), 3), P, np.zeros(1), 240)
    T = np.cos(np.pi / 2 * z / 400) * S / np.sqrt(pixel)                                              # b = 1, c = 0,5, zero a 400
    f = formula(dict(A=A, P=P, T=T / T.max(), z=z, zero=np.array([300.0, 400.0, 500.0]), giro=False), altrove=10)[0]
    assert f["zero_px"] == 400 and abs(f["b"] - 1) < 0.15 and abs(f["c"] - 0.5) < 0.1 and f["formula"] > 0.95 and f["guadagno_altrove_massimo"] < 0.3 * f["guadagno"], f


def test_colori_sulla_mediana():
    """La mediana della nostra mappa prende lo stesso colore che ha nella pubblicata; la pubblicata usa l'1 e il 99,7%."""
    from riproduci import colori
    P, M = np.linspace(0, 1, 2001) ** 3, 0.5 + 0.5 * np.linspace(0, 1, 2001)
    (a0, a1), (b0, b1) = colori(P, P), colori(M, P)
    assert np.allclose([a0, a1], np.percentile(P, [1, 99.7])) and abs((np.median(M) - b0) / (b1 - b0) - (np.median(P) - a0) / (a1 - a0)) < 1e-9


def test_pannello_senza_scritte():
    """La riga e il numero stampati dagli autori spariscono dal pannello, il resto non cambia."""
    import articolo as a
    A, B, (p, q) = a.D["A31"], a.pannello("31"), a.D["disegnata31"]
    r, x = np.rint(p + (q - p) * np.linspace(0, 1, 50)[:, None]).astype(int).T
    assert np.median(A[r, x]) > 150 and np.median(B[r, x]) < 60 and (B > 250).sum() == 0 and (A != B).mean() < 0.01


def test_discesa_del_coseno():
    """Il peso con master e slave a 2 bin, cos(pi z / N), si dimezza a due terzi della scala e in fondo e' quasi zero."""
    import vesuvio as v
    e = v.discesa(np.cos(np.pi / 2 * (np.arange(v.NZ) + 0.5) / v.NZ)[v.ZTRATTO])
    assert e["meta"] in (0.67, 0.68) and e["fondo"] < 0.15, e


def test_confronto_su_una_mappa_bassa():
    """Se la mappa e' piu' bassa del doppio del riallineamento concesso, il livello del caso si prende solo spostandosi lungo la linea."""
    import articolo as a
    from scipy.ndimage import gaussian_filter
    A = gaussian_filter(np.random.default_rng(5).random((200, 40)), 3)
    r = a.prova_spostamenti(A, A, 0.2, 4, 5.0)                                                        # 40 celle, riallineamento di 25 per parte
    assert r["r"] > 0.99 and r["caso95"] < 0.7 and r["p"] < 0.05 and r["prove"] > 20, r


def test_linea_a_v():
    P = c.linea((0, 0), (10, 40), (30, 80))
    assert len(P) == 81 and P[0].tolist() == [0, 0] and P[40].tolist() == [10, 40] and P[-1].tolist() == [30, 80]
    assert len(c.linea((0, 0), (10, 40), n=7)) == 7


def test_nessun_moto_ma_tomogramma_pieno(forza=300.0, scene=8):
    """Superficie a grana, ferma, e niente in profondita': spostamento e differenza di luminosita' 'vedono' un oggetto piu' luminoso alla sua distanza
    in azimut."""
    N, x0, d = 4096, 1800, 430
    for f in (c.Filtri(N, banda=0.8, **c.DICHIARATI), c.Filtri(N, banda=0.8, circolare=True, **c.parametri(N, 0.25))):
        H = {}
        for con in (forza, 0.0):                                  # con l'oggetto e, per controllo, senza
            for _ in range(scene):
                s = np.stack([riga(N, {x0 + d: con * np.exp(1j * q)}, fondo=1.0) for q in RNG.uniform(0, 6.28, 14)])
                y = c.serie(c.spettro(s), 7, x0, f)
                for q in ("azimut", "luce"):
                    T = c.tomogramma(y[q][None], f, zmax=1200)
                    H[con, q] = H.get((con, q), 0) + T.h[0]
        for q in ("azimut", "luce"):
            rapporto = H[forza, q][T.z >= 60] / H[0.0, q][T.z >= 60].mean()
            z = T.z[T.z >= 60][rapporto.argmax()]
            assert abs(z - d) < 30 and rapporto.max() > 2, (q, f.W, f.Bs, z, rapporto.max())


def test_peso_della_distanza_fra_master_e_slave():
    """Su una superficie a grana uniforme il tomogramma ha un minimo alla distanza N / Bs, dove |sin(pi Bs z / N)| si annulla."""
    N = 4096
    f = c.Filtri(N, banda=0.8, larghezza=0.05, distanza=4 / (0.8 * N), circolare=True)
    assert f.Bs == 4
    H = 0
    for _ in range(3):
        S = c.spettro(np.stack([riga(N, {}, fondo=1.0) for _ in range(14)]))
        H = H + sum(c.tomogramma(c.serie(S, 7, x, f)["azimut"][None], f, zmax=N // 2 - 1).h[0] for x in (900, 1500, 2100, 2700))
    prima, minimo, dopo = (H[z - 40:z + 40].mean() for z in (512, 1024, 1536))
    assert minimo < 0.5 * prima and minimo < 0.85 * dopo, (prima, minimo, dopo)


def test_bordi_dei_filtri():
    """Il peso dei bordi e' quello dichiarato, e con i bordi arrotondati il vicino lontano sparisce: le mappe nascono dai lobi laterali."""
    N, x0, d = 2048, 700, 333
    s = np.repeat(riga(N, {x0 + d: 5.0})[None], 14, 0)
    vicino = {}
    for bordo in (0.0, 0.46, 0.5):
        f = c.Filtri(N, banda=0.8, circolare=True, bordo=bordo, **c.parametri(N, 0.25))
        G = c.spettro(s[:1]) * np.exp(2j * np.pi * x0 * (np.arange(N) - N // 2) / N)
        w = (1 - bordo) - bordo * np.cos(2 * np.pi * (np.arange(f.W) + 0.5) / f.W)
        for im, inizio in zip(f.coppia(G), (f.f0, f.f0 + f.Bs)):
            atteso = np.array([(w * G[0, (i + np.arange(f.W)) % N]).sum() for i in inizio[::97]])
            assert np.abs(im[0, ::97] - atteso).max() < 1e-9 * np.abs(atteso).max()
        vicino[bordo] = c.tomogramma(c.serie(c.spettro(s), 7, x0, f, finestra=(1, 1))["pixel"][None], f, zmax=N).h[0][d - 3:d + 4].max()
    assert vicino[0.46] < 0.2 * vicino[0.0] and vicino[0.5] < 0.05 * vicino[0.0], vicino


if __name__ == "__main__":
    for n, t in list(globals().items()):
        if n.startswith("test_"):
            t()
            print("superato:", n)
