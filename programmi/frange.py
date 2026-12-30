"""Le facce esterne (Fig. 12-19 dell'articolo, RITIRATO): dalle frange stampate a quanto rientra ogni faccia, in metri.

  python frange.py     -> esiti/frange.json, esiti/frange.png     (dati/frange_articolo.npz: fasi e assi dei pannelli, lette dai colori delle figure)

1 doppioni   ogni ingrandimento contro ogni altro: 14b-d (Cheope) e 18b-d (Chefren) sono la stessa immagine?
2 geometria  passo delle frange sulle facce -> incidenza e quota per frangia. Un solo modello deve spiegare tre facce insieme.
3 lati       chi e' la faccia nord? Un radar che guarda a destra, a 30 gradi di latitudine, guarda sempre un po' verso nord: la faccia sud gli sta piu' di
             fronte e ha le frange piu' fitte. In piu' i ritagli 17a e 18a si cercano nella Fig. 12, dove le tre piramidi dicono dov'e' il nord.
4 metri      posizione della frangia riga per riga, piega a V fra gli estremi segnati dagli autori, metri di rientro orizzontale della faccia.
Nelle figure: sinistra e destra sono i lati con il terreno a sinistra e a destra; davanti e' la faccia rivolta al radar.
"""
import json
import os

import cv2
import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

import geo as g

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

QUI = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(QUI, "dati", "frange_articolo.npz"))
TIPI = {"13": ("Cheope", "davanti", "est"), "14": ("Cheope", "sinistra", "nord"), "15": ("Cheope", "destra", "sud"), "16": ("Chefren", "davanti", "ovest"),
        "17": ("Chefren", "sinistra", "nord"), "18": ("Chefren", "destra", "sud")}
MICERINO = {"19b": ("destra", "est"), "19c": ("sinistra", "ovest"), "19d": ("davanti", "nord")}       # 19d: cercata nella 19a cade sulla faccia rivolta al radar, con gli assi scambiati (0,83)
# estremi della V disegnata dagli autori, letti sulla figura (coordinata lungo la faccia)
TRATTI = {"13b": (75, 795), "13c": (110, 800), "13d": (140, 815), "14b": (805, 1235), "14c": (770, 1175), "14d": (712, 1152), "15b": (680, 1252), "15c": (643, 1220),
          "15d": (638, 1143), "16b": (370, 1150), "16c": (352, 1115), "16d": (388, 1085), "17b": (228, 922), "17c": (226, 855), "17d": (214, 760),
          "19b": (268, 456), "19c": (295, 456), "19d": (246, 514)}
# zone sicuramente dentro una faccia, (azimut, range), per misurarne il passo delle frange
ZONE = {"13a": [(430, 640), (1150, 570), (870, 350), (720, 290), (600, 290), (500, 460)], "14a": [(354, 720), (356, 1240), (380, 1180), (420, 1040), (455, 880), (478, 760), (478, 720)],
        "15a": [(1240, 680), (1240, 1240), (1170, 1120), (1100, 960), (1030, 850), (980, 760), (960, 690)], "16a": [(300, 870), (980, 870), (840, 980), (640, 1140), (520, 1140), (380, 1010)],
        "17a": [(195, 350), (200, 880), (250, 780), (330, 640), (370, 540), (350, 380), (300, 330)], "18a": [(1005, 300), (1010, 860), (950, 780), (880, 640), (830, 520), (860, 400), (940, 300)],
        "19a": [(230, 170), (520, 210), (420, 110), (330, 60), (290, 60)]}


def pannello(k):
    """Numero complesso di modulo 1 (0 dove il colore non e' leggibile), coordinate orizzontali e verticali in pixel radar."""
    q, (x0, x1, y0, y1) = D[k], D[k + "_assi"]
    z = np.where(q > 0, np.exp(1j * ((q.astype(float) - 0.5) / 255 * 2 * np.pi - np.pi)), 0)
    return z, np.linspace(x0, x1, q.shape[1]), np.linspace(y0, y1, q.shape[0])


def griglia(z, forma):
    f = lambda v: cv2.resize(v.astype(np.float32), forma[::-1], interpolation=cv2.INTER_AREA)  # noqa: E731
    return f(z.real) + 1j * f(z.imag)


def doppioni():
    """Somiglianza dei dettagli (via l'andamento liscio) fra tutti gli ingrandimenti, dritti, specchiati e girati."""
    nomi, dett = sorted(TRATTI) + ["18b", "18c", "18d"], {}
    for k in nomi:
        z = griglia(pannello(k)[0], (300, 240))
        liscio = cv2.GaussianBlur(z.real, (0, 0), 12) + 1j * cv2.GaussianBlur(z.imag, (0, 0), 12)
        d = np.angle(z * np.conj(liscio))
        dett[k] = (d - d.mean()) / d.std()
    prove = [(float((dett[a] * s * v).mean()), a, b) for i, a in enumerate(nomi) for b in nomi[i + 1:]
             for v in (dett[b], dett[b][::-1], dett[b][:, ::-1], dett[b][::-1, ::-1]) for s in (1, -1)]
    prove.sort(reverse=True)
    out = {}
    for a, b in (("14b", "18b"), ("14c", "18c"), ("14d", "18d")):
        za, zb = griglia(pannello(a)[0], (300, 240)), griglia(pannello(b)[0], (300, 240))
        out[f"{a}={b}"] = dict(dettagli=round(next(r for r, x, y in prove if (x, y) == (a, b)), 2), scarto_di_fase=round(float(np.median(np.abs(np.angle(za * np.conj(zb))))), 3),
                               assi=[D[a + "_assi"].round().tolist(), D[b + "_assi"].round().tolist()])
    return dict(coppie=out, massimo_delle_altre=round(prove[3][0], 2), altre=len(prove) - 3)


def frequenza(k):
    """Cicli per pixel in azimut e in range dentro la zona (massimo della trasformata, rifinito)."""
    z, x, y = pannello(k)
    if k == "16a":                                                                 # qui l'azimut e' in verticale
        z, x, y = z.T, y, x
    m = np.zeros(z.shape, np.uint8)
    p = np.stack([np.interp([q[0] for q in ZONE[k]], x, np.arange(len(x))), np.interp([q[1] for q in ZONE[k]], y, np.arange(len(y)))], 1).astype(np.int32)
    cv2.fillPoly(m, [cv2.convexHull(p)], 1)
    X, Y = np.meshgrid(x, y)
    ok = (m > 0) & (abs(z) > 0)
    v, a, r = z[ok], X[ok] - X[ok].mean(), Y[ok] - Y[ok].mean()
    if len(v) > 12000:
        i = np.random.default_rng(0).choice(len(v), 12000, replace=False)
        v, a, r = v[i], a[i], r[i]
    fa, fr = np.arange(-0.08, 0.08, 0.4 / np.ptp(a)), np.arange(-0.06, 0.06, 0.4 / np.ptp(r))
    C = abs((np.exp(-2j * np.pi * fa[:, None] * a) * v) @ np.exp(-2j * np.pi * fr[:, None] * r).T) / len(v)
    i, j = np.unravel_index(C.argmax(), C.shape)
    u, w, t, pa, pr = fa[i], fr[j], 0.0, fa[1] - fa[0], fr[1] - fr[0]
    for _ in range(10):
        q = np.linspace(-1, 1, 7)
        t, s, e = max((abs((v * np.exp(-2j * np.pi * ((u + s * pa) * a + (w + e * pr) * r))).mean()), s, e) for s in q for e in q)
        u, w, pa, pr = u + s * pa, w + e * pr, pa / 2, pr / 2
    return float(u), float(w), float(t)


def bordo(k, verso, righe, terreno, f):
    """Azimut dello spigolo di base di una faccia laterale: dove la rampa di frange incontra la fase del terreno accanto. verso +1: faccia a destra dello spigolo."""
    z, x, y = pannello(k)
    R = (y > righe[0]) & (y < righe[1])
    suolo = np.angle(z[np.ix_(R, (x > terreno[0]) & (x < terreno[1]))].sum())
    a0 = terreno[1] if verso > 0 else terreno[0]
    T = (x > a0) & (x < a0 + 60) if verso > 0 else (x > a0 - 90) & (x < a0)
    fi = np.angle((z[np.ix_(R, T)] * np.exp(-2j * np.pi * f * x[T])[None]).sum())    # fase = 2 pi f x + fi
    n = (suolo - fi) / (2 * np.pi)
    c = (n + np.arange(-80, 81)) / f
    return float(c[np.abs(c - a0).argmin()])


def verso_nord(incidenza, incl=97.86, quota=619e3, lat=29.98):
    """Gradi verso nord della direzione di vista a Giza per un radar che guarda a destra: terra sferica, orbita di COSMO-SkyMed, antenna a Doppler zero.
    Passaggio in salita (antenna a ovest); in discesa e' lo stesso conto allo specchio."""
    R, w, (i, la, inc) = 6371e3, np.array([0, 0, 7.2921e-5]), np.radians([incl, lat, incidenza])
    su, est, nord = np.array([np.cos(la), 0, np.sin(la)]), np.array([0, 1.0, 0]), np.array([-np.sin(la), 0, np.cos(la)])
    ro = -R * np.cos(inc) + np.sqrt((R * np.cos(inc)) ** 2 + (R + quota) ** 2 - R ** 2)

    def doppler(az):                                                                 # az: azimut dal bersaglio al satellite
        u = np.sin(inc) * (np.sin(az) * est + np.cos(az) * nord) + np.cos(inc) * su
        S = R * su + ro * u
        s, c = S / (R + quota), np.hypot(S[0], S[1]) / (R + quota)
        e = np.array([-s[1], s[0], 0]) / c
        ve = np.cos(i) / c
        return (np.sqrt(3.986e14 / (R + quota)) * (ve * e + np.sqrt(1 - ve ** 2) * np.cross(s, e)) - np.cross(w, S)) @ u
    a, b = np.radians([230.0, 290.0])
    for _ in range(50):
        m = (a + b) / 2
        a, b = (m, b) if doppler(a) * doppler(m) > 0 else (a, m)
    return float(270 - np.degrees(a))


def geometria(F):
    """Coppia ripida (13-16 e 19) e coppia radente (12, 17, 18a): incidenza dal rapporto fra le frange dei due lati, quota per frangia dalla base.

    Faccia con normale (na, ne) in azimut e in distanza a terra, rientrata di D:  h (cot p + ne cot i) = d - D - na a - ne r / sin i. Quindi un rientro D sposta la
    frangia di D / cos psi in azimut sulle facce di lato e di D sin i / cos psi in distanza su quella davanti; psi: quanto il radar guarda verso nord."""
    out, lati, psi = {}, dict(ripida=("14a", "15a", "Cheope"), radente=("17a", "18a", "Chefren")), 0.0
    base = dict(ripida=(bordo("14a", 1, (760, 1150), (338, 344), F["14a"][0]), bordo("15a", -1, (720, 1150), (1262, 1272), F["15a"][0])),
                radente=(bordo("17a", 1, (450, 850), (165, 176), F["17a"][0]), bordo("18a", -1, (450, 850), (1040, 1056), F["18a"][0])))
    for n, (s, d, pir) in lati.items():
        L, cotp = g.PIRAMIDI[pir][2], 1 / np.tan(np.radians(g.PIRAMIDI[pir][5]))
        fs, fd = np.hypot(*F[s][:2]), np.hypot(*F[d][:2])
        q, inc = (fs - fd) / (fs + fd), 45.0
        for _ in range(30):
            psi = np.radians(verso_nord(inc))
            inc = np.degrees(np.arctan(np.sin(psi) / (q * cotp)))
        largo = base[n][1] - base[n][0]
        mpx = L / largo
        hamb = mpx / ((1 + q) * cotp * fd)                                           # 1 + q: cot p + sin psi cot i sulla faccia che guarda lontano dal radar
        out[n] = dict(incidenza=round(float(inc), 1), verso_nord=round(float(np.degrees(psi)), 1), frange_sinistra_px=round(1 / fs, 1), frange_destra_px=round(1 / fd, 1),
                      base_px=round(largo, 0), metri_per_pixel_di_lato=round(mpx, 3), quota_per_frangia=round(float(hamb), 2), bordi=[round(b, 1) for b in base[n]])
    r = out["ripida"]
    psi, inc, h = np.radians(r["verso_nord"]), np.radians(r["incidenza"]), r["quota_per_frangia"]
    da, dr = r["metri_per_pixel_di_lato"] / np.cos(psi), {}
    for k, pir in (("13a", "Cheope"), ("16a", "Chefren"), ("19a", "Micerino")):      # le frange davanti danno, ognuna per conto suo, il passo in distanza
        m = abs(F[k][1]) * h * (np.cos(psi) / np.tan(inc) - 1 / np.tan(np.radians(g.PIRAMIDI[pir][5])))
        r["metri_per_pixel_davanti_" + pir], dr[k] = round(float(m), 3), m * np.sin(inc) / np.cos(psi)
    medio = np.mean(list(dr.values()))
    # la 19a non e' stata girata dagli autori: l'inclinazione delle sue frange e' una prova che il conto non usa
    r.update(passo_azimut=round(float(da), 3), passo_distanza={k: round(float(v), 3) for k, v in dr.items()},
             inclinazione_19a=dict(attesa=round(float(np.tan(psi) * np.sin(inc) * da / medio), 3), misurata=round(abs(F["19a"][0] / F["19a"][1]), 3)))
    return out


def fascio(n, noti=((14, 35.5), (41, 56.3)), quota=627e3, R=6371e3):
    """Incidenza del fascio n di COSMO-SkyMed: fasce uguali a terra, fissate sui fasci 014 e 041 di due prodotti campione (S2C-014 e S2B-041)."""
    arco = lambda i: np.radians(i) - np.arcsin(R / (R + quota) * np.sin(np.radians(i)))  # noqa: E731
    (n0, i0), (n1, i1), i = *noti, np.linspace(15, 65, 5001)
    return round(float(np.interp(arco(i0) + (n - n0) / (n1 - n0) * (arco(i1) - arco(i0)), arco(i), i)), 1)


def quota_simulata(n, passo, pir, r, verso):
    """Quota di ogni pixel di una piramide dalle facce piane, centro della base in mezzo al riquadro. verso +1: l'azimut cresce verso nord. Dove la faccia davanti
    si sovrappone alle altre vince lei, che e' la piu' brillante."""
    A, B = np.meshgrid((np.arange(n[1]) - n[1] / 2) * passo * r["passo_azimut"], (np.arange(n[0]) - n[0] / 2) * passo * np.mean(list(r["passo_distanza"].values())))
    i, s, d, cotp = np.radians(r["incidenza"]), np.radians(r["verso_nord"]) * verso, g.PIRAMIDI[pir][2] / 2, 1 / np.tan(np.radians(g.PIRAMIDI[pir][5]))
    N, q = [(-np.sin(s), np.cos(s)), (np.cos(s), np.sin(s)), (-np.cos(s), -np.sin(s)), (np.sin(s), -np.cos(s))], np.zeros(A.shape)      # dietro, destra, sinistra, davanti
    for na, ne in N:
        h = (d - na * A - ne * B / np.sin(i)) / (cotp + ne / np.tan(i))
        e = B / np.sin(i) + h / np.tan(i)
        ok = (h > 0) & (h < d / cotp)
        for ma, me in N:
            ok &= (ma * A + me * e <= d - h * cotp + 1e-6)
        q[ok] = h[ok]
    return q


def prova_19a(r, passo=2.0):
    """L'unico ritaglio intero e non girato (Micerino) contro la piramide simulata coi numeri ricavati dalle ALTRE figure: liberi solo posizione, segno e fase."""
    z, x, y = pannello("19a")
    Z, out, tavole = griglia(z, (int(np.ptp(y) / passo), int(np.ptp(x) / passo))), {}, [np.angle(z)]
    for nome, verso in (("azimut verso nord", 1), ("azimut verso sud", -1)):
        F = np.exp(2j * np.pi * quota_simulata((3 * Z.shape[0], 3 * Z.shape[1]), passo, "Micerino", r, verso) / r["quota_per_frangia"])
        C = max(((s, correlate(G, Z, "valid", "fft") / abs(Z).sum()) for s, G in ((1, F), (-1, np.conj(F)))), key=lambda q: abs(q[1]).max())
        i, j = np.unravel_index(abs(C[1]).argmax(), C[1].shape)
        out[nome] = round(float(abs(C[1][i, j])), 2)
        W = (F if C[0] > 0 else np.conj(F))[i:i + Z.shape[0], j:j + Z.shape[1]]
        tavole.append(np.angle(W * np.exp(-1j * np.angle(C[1][i, j]))))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), dpi=130)
    for q, t, n in zip(ax, tavole, ["Fig. 19a stampata", *(f"simulata, {n}: accordo {v}" for n, v in out.items())]):
        q.imshow(t, cmap="twilight", extent=(x[0], x[-1], y[-1], y[0]), aspect="auto", interpolation="nearest")
        q.set_title(n, fontsize=10, loc="left"), q.tick_params(labelsize=7)
        q.set_xlabel("azimut (pixel)", fontsize=8), q.set_ylabel("distanza dal radar (pixel)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(QUI, "esiti", "frange_19a.png"))
    plt.close(fig)
    return out


def frangia(k):
    """Posizione della frangia riga per riga (dove la fase vale pi greco), passo della frangia e forza 0-1 di ogni riga."""
    z, x, y = pannello(k)
    n, m = int(round(y[-1] - y[0])), int(round((x[-1] - x[0]) * 4))
    z = griglia(z, (n, m))
    z, x, y = z / np.maximum(abs(z), 1e-6), np.linspace(x[0], x[-1], m), np.linspace(y[0], y[-1], n)
    _, s, L = max((abs((z * np.exp(-2j * np.pi * s * x / L)).mean(1)).mean(), s, L) for s in (1, -1) for L in np.arange(10, 60, 0.25))
    c = (z * np.exp(-2j * np.pi * s * x / L)).mean(1)
    c = gaussian_filter1d(c.real, 3) + 1j * gaussian_filter1d(c.imag, 3)
    centro = np.angle((c * abs(c)).sum())
    p = (np.pi - centro - np.angle(c * np.exp(-1j * centro))) * L * s / (2 * np.pi)
    return y, p + np.round((x.mean() - np.median(p)) / L) * L, abs(c), L


def piega(y, p, w, a, b):
    """V fra a e b, vertice fra 35% e 65%: rientro in pixel rispetto alla corda, vertice, e scarto (righe ripescate a blocchi di 40)."""
    d = (y >= a) & (y <= b)
    Y, P, W = y[d], p[d], w[d]

    def v(i):
        m = []
        for t in np.linspace(a + 0.35 * (b - a), b - 0.35 * (b - a), 25):
            A = np.stack([np.ones(len(i)), Y[i] - a, np.where(Y[i] < t, (Y[i] - a) / (t - a), (b - Y[i]) / (b - t))], 1)
            co = np.linalg.lstsq(A * W[i, None], P[i] * W[i], rcond=None)[0]
            m.append((float((W[i] ** 2 * (P[i] - A @ co) ** 2).sum()), t, co))
        return min(m, key=lambda q: q[0])
    _, t, co = v(np.arange(len(Y)))
    rng, bl = np.random.default_rng(0), np.array_split(np.arange(len(Y)), max(4, len(Y) // 40))
    e = np.std([v(np.concatenate([bl[j] for j in rng.integers(0, len(bl), len(bl))]))[2][2] for _ in range(40)])
    return float(co[2]), float(t), float(e), (co[0], co[1])


def dove(k, dentro="12c"):
    """Il ritaglio k, girato come hanno fatto gli autori, cercato in Fig. 12c: somiglianza (0-1) e posto."""
    P = 3.0

    def rete(n):
        z, x, y = pannello(n)
        return griglia(z, (int((y[-1] - y[0]) / P), int((x[-1] - x[0]) / P))), y[0], x[0]
    (G, _, a0), (T, _, _) = rete(dentro), rete(k)
    G, best = np.pad(G, 80), []
    E = lambda n: np.fft.fft2(np.ones(n), G.shape)  # noqa: E731
    for nome, U in (("dritto", T), ("specchiato in azimut", T[:, ::-1]), ("specchiato in distanza", T[::-1]), ("specchiato due volte", T[::-1, ::-1])):
        for gradi in np.arange(-14, 15, 2.0):
            h, w = U.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), gradi, 1.0)
            f = lambda v: cv2.warpAffine(v.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR)  # noqa: E731
            R = f(U.real) + 1j * f(U.imag)
            C = abs(np.fft.ifft2(np.fft.fft2(G) * np.conj(np.fft.fft2(R, G.shape))))
            N = np.fft.ifft2(np.fft.fft2(abs(G) ** 2) * np.conj(E(R.shape))).real
            C = (C / np.sqrt(np.maximum(N, 1e-2 * N.max()) * (abs(R) ** 2).sum()))[:G.shape[0] - h + 1, :G.shape[1] - w + 1]
            i, j = np.unravel_index(C.argmax(), C.shape)
            best.append((float(C[i, j]), nome, float(gradi), a0 + (j - 80 + w / 2) * P))
    best.sort(reverse=True)
    altro = max(b[0] for b in best if b[1] != best[0][1] or abs(b[3] - best[0][3]) > 150)
    return dict(somiglianza=round(best[0][0], 2), verso=best[0][1], girato=best[0][2], azimut_del_centro=round(best[0][3]), migliore_altrove=round(altro, 2))


def misura():
    F = {k: frequenza(k) for k in ZONE}
    geo, righe = geometria(F), {}
    for k, (a, b) in TRATTI.items():
        pir, lato, detta = TIPI.get(k[:2]) or ("Micerino", *MICERINO[k])
        y, p, w, L = frangia(k)
        d, t, e, _ = piega(y, p, w, a, b)
        cop = "radente" if k[:2] == "17" else "ripida"
        m = geo["ripida"]["metri_per_pixel_davanti_" + pir] if lato == "davanti" else geo[cop]["metri_per_pixel_di_lato"]
        segno = {"13": 1, "16": -1}.get(k[:2], -1 if lato == "destra" else 1)       # verso in cui la frangia si sposta se la faccia rientra
        vera = {"sinistra": "sud", "destra": "nord", "davanti": "est"}[lato]          # davanti: est, perche' il fascio 08 e' in discesa (Tabella 2)
        psi, dg = np.radians(geo[cop]["verso_nord"]), np.mean(list(geo["ripida"]["passo_distanza"].values())) / np.sin(np.radians(geo[cop]["incidenza"]))
        c, q = (np.cos(psi), np.sin(psi)) if lato == "davanti" else (np.sin(psi), np.cos(psi))
        corda = (b - a) / np.hypot(c / geo["ripida"]["passo_azimut"], q / dg)         # metri di base fra gli estremi: una V misurata su un pezzo e' meno profonda
        intero = g.PIRAMIDI[pir][2] / corda
        righe[k] = dict(piramide=pir, faccia_detta=detta, faccia_vera=vera, rientro_m=round(segno * d * m, 2), errore_m=round(e * m, 2), rientro_px=round(segno * d, 1), corda_m=round(corda),
                        rientro_lato_intero_m=round(segno * d * m * intero, 2), errore_lato_intero_m=round(e * m * intero, 2),
                        passo_px=round(L, 1), vertice=round((t - a) / (b - a), 2))
    return dict(doppioni=doppioni(), geometria=geo, fasci_della_tabella_2={n: fascio(n) for n in (6, 8, 39)}, prova_19a=prova_19a(geo["ripida"]),
                lati={k: dove(k) for k in ("17a", "18a")}, facce=righe)


def disegna(e, file):
    nomi = [k for k in TRATTI]
    fig, ax = plt.subplots(3, 6, figsize=(15, 8.4), dpi=130)
    for k, q in zip(nomi, ax.flat):
        z, x, y = pannello(k)
        r = e["facce"][k]
        q.imshow(np.angle(z), cmap="twilight", extent=(x[0], x[-1], y[-1], y[0]), aspect="auto", interpolation="nearest")
        Y, P, W, _ = frangia(k)
        a, b = TRATTI[k]
        d = (Y >= a) & (Y <= b)
        _, t, _, (c0, c1) = piega(Y, P, W, a, b)
        dd = piega(Y, P, W, a, b)[0]
        q.plot(P[d], Y[d], ".", ms=1.6, color="#ffffff")
        q.plot([c0, c0 + c1 * (t - a) + dd, c0 + c1 * (b - a)], [a, t, b], color="#eb6834", lw=2)
        q.set_title(f"{k}  {r['piramide']}, detta {r['faccia_detta']}\nrientro {r['rientro_m']:+.1f} ± {r['errore_m']:.1f} m", fontsize=9, loc="left")
        q.tick_params(labelsize=6)
    fig.suptitle("Frange stampate nelle Fig. 13-19: posizione della frangia (bianco) e piega a V che la segue meglio (arancio)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(file)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(os.path.join(QUI, "esiti"), exist_ok=True)
    e = misura()
    json.dump(e, open(os.path.join(QUI, "esiti", "frange.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    disegna(e, os.path.join(QUI, "esiti", "frange.png"))
    print(json.dumps({k: e[k] for k in ("doppioni", "geometria", "lati")}, ensure_ascii=False, indent=1))
    for k, r in e["facce"].items():
        print(k, r)
