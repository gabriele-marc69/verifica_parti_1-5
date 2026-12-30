"""Rifa' i tomogrammi dell'articolo (RITIRATO) con la catena completa e li confronta con le mappe pubblicate.

  python riproduci.py articolo [figure]     dal solo pannello (a): superficie, fasi casuali, nessun moto, niente in profondita' (24, 29-38)
  python riproduci.py pezzi [figure]        la ricetta con un pezzo tolto alla volta: quanto pesa ciascuno
  python riproduci.py iceye [figure]        dai dati radar veri: iceye, umbra0308, cap0916, cap1004
  python riproduci.py direzioni            la stessa sezione della piramide in sette riprese, prima e dopo aver tolto la superficie
  python riproduci.py sensibilita           quanto debole dev'essere una struttura interna comune per sfuggire alla prova precedente

Parametri: quelli che riproducono le mappe (parte 2 della guida): filtro largo circa un decimo dello spettro, distanza fra master e slave di 2
bin ogni 1,2 km di azimut, un bin per passo, differenza di luminosita' fra i due riquadri 10 x 10, media mobile 25 x 14 come gli autori.
Opzione --dichiarati: quelli scritti nell'articolo, cioe' spostamento dei pixel, filtri B/2, distanza 0,077 B (Fig. 7).
Dal pannello stampato le fasi non si conoscono: si fanno CORSE scene con fasi diverse e si tiene la media (nostro) e la prima da sola (una).
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

import articolo as a
import catena as c

LINEE = json.load(open(os.path.join(a.QUI, "dati", "linee.json")))
ESITI = os.path.join(a.QUI, "esiti")
SEDE = {"29": "O", "30": "O", "32": "O", "36": "O", "31": "E", "33": "E", "34": "E", "35": "E"}       # da dove guardava il radar dell'articolo
RIDUCI = {"iceye": 4, "umbra0308": 1.28, "cap0916": 5, "cap1004": 6}      # tiene la parte dello spettro che il segnale occupa tutta; passo in azimut 0,21-0,33 m
CORSE = 4
SPOSTA_LINEA, SPOSTA_M = 0.04, 15.0        # riallineamento concesso nel confronto con le mappe pubblicate
PEZZI = {"ricetta intera": {}, "spostamento dei pixel (dichiarato)": dict(quale="azimut"), "filtri B/2 (testo)": dict(larghezza=0.5, circolare=False),
         "master e slave a 0,077 B (Fig. 7)": dict(distanza=0.077), "tutto come dichiarato": dict(quale="azimut", circolare=False, posizioni=None, **c.DICHIARATI),
         "295 posizioni lontane": dict(posizioni=295, passo=None), "295 posizioni vicine": dict(posizioni=295, passo=1, circolare=False), "bordi a coseno": dict(bordo=0.5),
         "bordi di Hamming": dict(bordo=0.46), "punti saturi come stampati": dict(saturi=1.0), "linee senza ritocchi": dict(rifinita=False)}
IN_TAVOLA = list(PEZZI)[:8]                # gli ultimi tre solo nei numeri


def riduci(x, q):
    """Tiene la parte centrale dello spettro in azimut, 1/q del totale; le colonne diminuiscono di altrettanto."""
    N = x.shape[1]
    n = int(N / q) // 2 * 2
    X = np.fft.fftshift(np.fft.fft(x, axis=1), axes=1)[:, N // 2 - n // 2:N // 2 - n // 2 + n]
    return (np.fft.ifft(np.fft.ifftshift(X, axes=1), axis=1) * (n / N)).astype(np.complex64)


def linea_vera(k):
    """Estremi (est, nord) della linea da cui viene davvero la mappa pubblicata k, nel verso della mappa."""
    return np.array(LINEE[k]["rifinita"])


def ritaglio(chiave, EN, n, mezza_m=850.0):
    """Le righe toccate dalla linea, larghe mezza_m per lato: SLC ridotta, punti (riga, colonna), passo in azimut, funzione (E, N) -> pixel."""
    import immagini as m
    im, q = m.apri(chiave), RIDUCI[chiave]
    r, col = m.fine(im, EN[:, 0], EN[:, 1], np.zeros(len(EN)))
    mezza, cen = int(mezza_m / im.dc), int(col.mean())
    c0, c1 = max(0, cen - mezza), min(im.forma[1], cen + mezza)
    c1 = c0 + (c1 - c0) // 256 * 256
    r0, r1 = int(r.min()) - 8, int(r.max()) + 9
    x = np.concatenate([riduci(im.leggi(i, min(i + 256, r1), c0, c1), q) for i in range(r0, r1, 256)])
    q = (c1 - c0) / x.shape[1]

    def pixel(E, N):
        a_, b_ = m.fine(im, np.asarray(E, float), np.asarray(N, float), np.zeros(len(E)))
        return np.stack([a_ - r0, (b_ - c0) / q], -1)
    return x, c.linea(*pixel(EN[:, 0], EN[:, 1]), n=n), im.dc * q, pixel


def sosia(s, seme, lato=(3, 5)):
    """La stessa superficie con fasi a caso: stesso |SLC| (media locale), nessun moto, niente in profondita'."""
    return a.fasi_a_caso(np.sqrt(uniform_filter(np.abs(s) ** 2, lato)), seme)


def dal_pannello(k, n, seme=0, saturi=a.SATURI, rifinita=True):
    """SLC finta per la mappa k, n punti (riga, colonna) sulla sua linea, colonne di margine per lato."""
    imm, P = a.linea_usata(k, rifinita)
    margine = max(400, int(np.ceil(a.profondita(k))) + 2 - int(a.zoom(imm) * a.D[f"A{imm}"].shape[1]) // 2)               # l'asse, N / 2, deve coprire tutta la mappa
    return a.scena(imm, seme, margine, saturi)[0], c.linea(*(P * a.zoom(imm) + [0, margine]), n=n), margine


def ricetta(k, N, passo, dichiarati=False, finta=False):
    """Parametri di catena.esegui per la mappa k su una SLC larga N colonne. finta: la scena fatta dal pannello, larga quanto quelle degli autori."""
    if dichiarati:
        return dict(banda=1.0, circolare=False, **c.DICHIARATI)
    e = dict(banda=1.0, circolare=True, **c.parametri(N, passo)) | dict(larghezza=a.FILTRO[k])
    if finta:
        e |= dict(distanza=2 / N) | (dict(posizioni=round(a.PASSI[k] * N), passo=1) if k in a.PASSI else {})
    return e


def esempio(k, chiave, n=None, dichiarati=False, EN=None, prof=None, semi=0, corse=1, quale=None, saturi=a.SATURI, rifinita=True, **altro):
    """Tomogramma della linea k: nostro (media di `corse` scene con fasi diverse), una e altra (la prima e l'ultima da sole), superficie letta di lato,
    pubblicato; tutti su (linea, metri di azimut). semi > 0: anche la media di altrettanti tomogrammi della sola superficie (sosia con fasi a caso).
    quale: la grandezza da trasformare; altro: parametri di catena.Filtri da cambiare rispetto alla ricetta (distanza da 1 in su = campioni)."""
    dp, quale = LINEE[f"passo_{k}"], quale or ("azimut" if dichiarati else "luce")
    prof = prof or a.profondita(k) * dp                                                               # metri di azimut coperti dalla mappa
    n = n or int(a.D[f"assi{k}"][0] / 2)
    finta, pixel, altra_scena = chiave == "articolo", None, lambda j: dal_pannello(k, n, j, saturi, rifinita)[0]
    if finta:
        s, pts, m = dal_pannello(k, n, 0, saturi, rifinita)
        passo, bordi = dp, (m, s.shape[1] - m)
    else:
        s, pts, passo, pixel = ritaglio(chiave, linea_vera(k) if EN is None else EN, n)
        bordi = (0, s.shape[1])
    if altro.get("distanza", 0) >= 1:
        altro = altro | dict(distanza=altro["distanza"] / s.shape[1])
    opz = dict(quali=(quale,), zmax=prof / passo) | ricetta(k, s.shape[1], passo, dichiarati, finta) | altro
    corri_ = lambda x: c.esegui(x, pts, **opz)  # noqa: E731
    mappa = lambda T: T[quale] if quale in T else np.hypot(T[quale + "+"], T[quale + "-"])  # noqa: E731  serie complesse: i due lati insieme
    T, z, f = corri_(s)
    una = mappa(T)
    tutte = [una] + [mappa(corri_(altra_scena(j))[0]) for j in range(1, corse if finta else 1)]
    dentro = (pts[:, 1, None] + z < bordi[1]) | (pts[:, 1, None] - z >= bordi[0])
    pub = np.where(dentro, a.pubblicata(k, n, z * passo / dp), np.nan)
    sup = [np.nan_to_num(c.superficie(s, pts, z, v)) for v in (1, -1)]
    parte, righe = a.media(k)
    lato = (max(1, round(parte * n)), max(1, round(righe * dp / passo / f.scala)))                    # gli stessi metri per ogni ricetta: una cella vale f.scala pixel
    d = dict(nostro=c.liscia(np.mean(tutte, 0), lato), una=c.liscia(una, lato), altra=c.liscia(tutte[-1], lato), superficie=c.liscia(np.hypot(*sup), lato),
             lati=[c.liscia(v, lato) for v in sup], pubblicata=pub, metri=z * passo, passo=passo)
    if semi:
        finte = (altra_scena(j + 1) if finta else sosia(s, j + 1) for j in range(semi))
        d["sosia"] = c.liscia(np.mean([mappa(corri_(x)[0]) for x in finte], 0), lato)
    return d, f, sull_edificio(pts, z, s.shape, pixel)


def sull_edificio(pts, z, forma, pixel):
    """Punti (linea, z) che cadono sul posto del Museo della Barca, dall'una o dall'altra parte."""
    nome = os.path.join(a.QUI, "dati", "museo.json")
    if pixel is None or not os.path.exists(nome):
        return None
    E = np.array(json.load(open(nome))["poligono_EN"])
    M = np.zeros(forma, np.uint8)
    cv2.fillPoly(M, [np.rint(pixel(E[:, 0], E[:, 1])[:, ::-1]).astype(np.int32)], 1)
    out = np.zeros((len(pts), len(z)), bool)
    for lato in (1, -1):
        x = pts[:, 1, None] + lato * np.rint(z).astype(int)
        ok = (x >= 0) & (x < forma[1])
        out |= np.where(ok, M[pts[:, 0, None], np.clip(x, 0, forma[1] - 1)], 0) > 0
    return out


def contrasto(T, sopra):
    """Luminosita' della mappa sull'edificio rispetto alla stessa fascia di profondita', in deviazioni standard."""
    T = a.senza_andamento(T)
    fascia = np.zeros_like(sopra)
    u, v = np.where(sopra.any(1))[0], np.where(sopra.any(0))[0]
    du, dv = max(1, len(T) // 20), max(1, T.shape[1] // 25)
    fascia[max(0, u.min() - du):u.max() + du + 1, max(0, v.min() - dv):v.max() + dv + 1] = True
    return round(float((np.nanmean(T[sopra]) - np.nanmean(T[fascia & ~sopra])) / np.nanstd(T)), 2)


NOMI = {"articolo": "pannello (a), fasi casuali", "iceye": "ICEYE 02/06/2025", "umbra0308": "Umbra 08/03/2023",
        "cap0916": "Capella 16/09/2024", "cap1004": "Capella 04/10/2024"}


def virgola(q):
    return f"{q:.2f}".replace(".", ",").replace("-", "\u2212")


def colori(M, P):
    """Limiti della scala dei colori di M, dall'1 al 99,7%, con il fondo tagliato in modo che la mediana abbia lo stesso colore che ha nella pubblicata P.
    Lo fanno anche gli autori: a Cheope le barre dei colori partono da 0,10-0,25, non da zero, e cambiano da una figura all'altra. r non cambia."""
    (p1, p50, p99), (m1, m50, m99) = (np.nanpercentile(x, [1, 50, 99.7]) for x in (P, M))
    q = (p50 - p1) / (p99 - p1)
    return max(m1, (m50 - q * m99) / (1 - q)), m99


def pannelli(mappe, titolo, file, righe=1, da=0):
    """Mappe affiancate, ognuna con la sua scala di colore (vedi `colori`), presa da `da` metri in giu'. mappe: (nome, confronto di `esempio`, quale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = len(mappe) // righe
    fig, ax = plt.subplots(righe, col, figsize=(14, 4.9 if righe == 1 else 3.9 * righe), constrained_layout=True, sharey=True, sharex=True, squeeze=False)
    for x, (nome, d, q) in zip(ax.flat, mappe):
        M = np.where(np.isfinite(d["pubblicata"]), d[q], np.nan)
        giu = max(6, np.searchsorted(d["metri"], da)) if da < d["metri"][-1] / 2 else 0
        lo, hi = colori(M[:, giu:], d["pubblicata"][:, giu:])
        x.imshow(M.T, cmap="jet", vmin=lo, vmax=hi, aspect="auto", extent=(0, 100, d["metri"][-1], 0), interpolation="antialiased")
        x.set_title(nome, fontsize=11, loc="left")
        x.set_ylim(max(e["metri"][-1] for _, e, _ in mappe), 0)
    for x in ax[-1]:
        x.set_xlabel("posizione lungo la linea (%)")
    for x in ax[:, 0]:
        x.set_ylabel("distanza in azimut (m),\nnell'articolo «profondità»")
    fig.suptitle(titolo, fontsize=12, x=0.01, ha="left")
    fig.savefig(file, dpi=100)
    plt.close(fig)


def tavola(d, figura, sorgente, r, file):
    """Tre mappe affiancate: pubblicata, nostra catena, superficie letta di lato."""
    pannelli([(f"{figura} pubblicata", d, "pubblicata"), (f"Catena su {sorgente}", d, "nostro"), ("Sola superficie, letta di lato", d, "superficie")],
             f"{figura}: somiglianza r = {virgola(r['r'])} (caso: 95% sotto {virgola(r['caso95'])}, p = {str(r['p']).replace('.', ',')})", file)


def confronta(d, q="nostro", da=4, fino=np.inf):
    """Somiglianza con la mappa pubblicata, esclusi i primi metri (da): sono il picco del pixel stesso. fino: fondo della fascia confrontata."""
    v = d["metri"] <= fino
    return a.prova_spostamenti(d[q][:, v] * np.where(d["metri"][v] >= da, 1.0, np.nan), d["pubblicata"][:, v], float(d["metri"][1]), max(2, round(SPOSTA_LINEA * len(d[q]))), SPOSTA_M)


def cima(d, q="nostro"):
    """Luminosita' della mappa fra 3 e 10 m divisa per quella fra 20 e 100 m: quanto il pixel stesso copre il resto."""
    p, m = np.nanmedian(d[q], 0), d["metri"]
    return round(float(np.nanmedian(p[(m >= 3) & (m < 10)]) / np.nanmedian(p[(m >= 20) & (m < 100)])), 2)


def pezzi(figure):
    """La ricetta con una cosa cambiata alla volta, dal solo pannello (a). Due somiglianze: da 4 m in giu' e da 20 m, perche' in certi casi (master e
    slave lontani) i primi metri, cioe' il pixel stesso, coprono il resto. Se la mappa e' corta, anche la ricetta intera sulla stessa fascia. Tavola:
    la prima figura."""
    ris, mappe, intera = {}, [], None
    for k in figure:
        ris[k] = {}
        for nome, altro in PEZZI.items():
            d, f = esempio(k, "articolo", n=int(a.D[f"assi{k}"][0] / 4), **altro)[:2]
            intera = d if nome == "ricetta intera" else intera
            r, sotto, fondo = confronta(d), confronta(d, da=20), float(d["metri"][-1])
            e = {**{q: r[q] for q in ("r_fermo", "r", "spostamento", "caso95", "caso_massimo")}, "r_da_20m": sotto["r"], "caso95_da_20m": sotto["caso95"], "cima": cima(d),
                 "cima_pubblicata": cima(d, "pubblicata")}
            if fondo < 0.9 * intera["metri"][-1]:
                e["ricetta_intera_stessa_fascia"] = confronta(intera, fino=fondo)["r"]
            ris[k][nome] = e | {"metri": round(fondo), "cella_m": round(fondo / (len(d["metri"]) - 1), 2), "W": f.W, "B_shift": f.Bs, "posizioni": f.K}
            if k == figure[0] and nome in IN_TAVOLA:
                mappe += [(f"Fig. {k}b pubblicata", d, "pubblicata")] * (not mappe) + [(f"{nome}: r = {virgola(sotto['r'])}", d, "nostro")]
        print(f"Fig {k}: " + "; ".join(f"{nome} {e['r']:.2f}, da 20 m {e['r_da_20m']:.2f}" for nome, e in ris[k].items()), flush=True)
    for nome in PEZZI:
        q = {v: [e[nome][v] for e in ris.values() if v in e[nome]] for v in ("r", "r_da_20m", "ricetta_intera_stessa_fascia", "cima", "cima_pubblicata")}
        print(f"{nome}: " + "; ".join(f"{v} mediana {np.median(x):.2f} (da {min(x):.2f} a {max(x):.2f})" for v, x in q.items() if x))
    pannelli(mappe, "La ricetta intera, poi con una cosa cambiata alla volta (r e colori da 20 m in giù)", os.path.join(ESITI, "pezzi.png"), righe=3, da=20)
    json.dump(ris, open(os.path.join(ESITI, "pezzi.json"), "w"), indent=1)


def corri(chiave, figure, dich=False):
    nome = os.path.join(ESITI, f"{chiave}{'_dichiarati' if dich else ''}")
    ris = json.load(open(nome + ".json")) if os.path.exists(nome + ".json") else {}
    for k in figure:
        t0 = time.time()
        d, f, edif = esempio(k, chiave, dichiarati=dich, corse=CORSE)
        r = confronta(d)
        if chiave == "articolo":                                                                      # una scena sola, e due nostre fra loro: quanto contano le fasi, che non si conoscono
            r["una"] = confronta(d, "una")["r"]
            r["fra_due_nostre"] = round(a.somiglianza(np.where(np.isfinite(d["pubblicata"]), d["una"], np.nan), d["altra"], d["metri"], 4), 3)
        r["superficie"] = confronta(d, "superficie")
        r["colonne"] = a.prova_colonne(d["nostro"] * np.where(d["metri"] >= 4, 1.0, np.nan), d["pubblicata"])
        r["catena_superficie"] = round(a.somiglianza(d["nostro"], np.where(np.isfinite(d["pubblicata"]), d["superficie"], np.nan), d["metri"] / d["passo"]), 3)
        r.update(N=f.N, W_bin=f.W, B_shift_bin=f.Bs, posizioni=f.K, passo_azimut_m=round(d["passo"], 4), parte_visibile=round(float(np.isfinite(d["pubblicata"]).mean()), 2))
        if edif is not None and edif.any():
            r["museo"] = dict(pubblicata=contrasto(d["pubblicata"], edif), nostro=contrasto(np.where(np.isfinite(d["pubblicata"]), d["nostro"], np.nan), edif))
        ris[k] = r
        print(f"Fig {k} [{chiave}]: r {r['r_fermo']:.2f}, riallineata {r['r']:.2f}, una corsa {r.get('una')}, fra due nostre {r.get('fra_due_nostre')} (caso 95% {r['caso95']:.2f}, "
              f"massimo {r['caso_massimo']:.2f}, p {r['p']}); superficie "
              f"{r['superficie']['r']:.2f}; catena-superficie {r['catena_superficie']:.2f}; colonne {r['colonne']['r']:.2f} (caso 95% {r['colonne']['caso95']:.2f}, "
              f"p {r['colonne']['p']}); museo {r.get('museo')} | N {f.N} W {f.W} B_shift {f.Bs} posizioni {f.K} "
              f"[{time.time() - t0:.0f} s]", flush=True)
        tavola(d, f"Fig. {k}b", NOMI[chiave], r, f"{nome}_fig{k}.png")
        np.savez_compressed(f"{nome}_fig{k}.npz", **{q: cv2.resize(v, (500, 300), interpolation=cv2.INTER_AREA).astype(np.float16)      # nan fuori dal pannello
                                                     for q, v in d.items() if q in ("nostro", "superficie", "pubblicata")}, profondita_m=d["metri"][-1])
        json.dump(ris, open(nome + ".json", "w"), indent=1)


def scambi(dz=0.5):
    """Ogni nostra mappa contro TUTTE le pubblicate, con lo stesso riallineamento: la pubblicata somiglia di piu' alla sua? E' un livello del caso
    diverso da quello di prova_spostamenti: altre mappe vere al posto della stessa mappa spostata. Usa i file scritti da `articolo`."""
    M = [np.load(os.path.join(ESITI, f"articolo_fig{k}.npz")) for k in a.FIGURE]
    prof, R = [float(m["profondita_m"]) for m in M], np.zeros((len(M), len(M)))
    for i, j in np.ndindex(R.shape):
        z = np.arange(0, min(prof[i], prof[j]), dz)
        A, B = (np.stack([np.interp(z, (np.arange(500) + 0.5) / 500 * p, t) for t in m.astype(float)]) for p, m in ((prof[i], M[i]["nostro"]), (prof[j], M[j]["pubblicata"])))
        R[i, j] = a.prova_spostamenti(np.where(z >= 4, A, np.nan), B, dz, round(SPOSTA_LINEA * len(A)), SPOSTA_M)["r"]
    stesse = {("29", "36"), ("24", "37")}                                                             # la stessa linea dalla stessa vista; la stessa mappa specchiata
    altre = [R[i, j] for i, j in np.ndindex(R.shape) if i != j and tuple(sorted((a.FIGURE[i], a.FIGURE[j]), key=a.FIGURE.index)) not in stesse]
    ris = dict(figure=a.FIGURE, r=R.tolist(), indovinate=int((R.argmax(0) == np.arange(len(R))).sum()), altre_mediana=round(float(np.median(altre)), 2),
               altre_95=round(float(np.percentile(altre, 95)), 2), altre_massimo=round(max(altre), 2))
    print("nostra (riga) contro pubblicata (colonna)\n" + "\n".join(f"{k}: " + " ".join(f"{v:+.2f}" for v in q) for k, q in zip(a.FIGURE, R)))
    print(f"la mappa pubblicata somiglia di piu' alla sua in {ris['indovinate']} casi su {len(R)}; le altre: mediana {ris['altre_mediana']}, 95% {ris['altre_95']}, massimo {ris['altre_massimo']}")
    json.dump(ris, open(os.path.join(ESITI, "articolo_scambi.json"), "w"), indent=1)


def residuo(T, modelli):
    """Quel che resta di un tomogramma tolti i modelli della sola superficie (regressione lineare)."""
    T, X = a.senza_andamento(T), np.stack([a.senza_andamento(v) for v in modelli], -1)
    ok = np.isfinite(T) & np.isfinite(X).all(-1)
    return np.where(ok, T - X @ np.linalg.lstsq(X[ok], T[ok], rcond=None)[0], np.nan)


def direzioni():
    """La sezione est-ovest per il centro della piramide in sette riprese: Fig. 29, 36, 35 pubblicate (29 e 36 la stessa linea, la 35 a meno
    di 32 m) e quattro dati veri. L'interno sarebbe lo stesso in tutte; la superficie letta di lato e' la stessa solo se il radar guarda dalla
    stessa parte. Tolti da ogni mappa la superficie della sua immagine e il sosia con fasi a caso, quel che resta dovrebbe contenere l'interno,
    se c'e'. I primi 10 m sono esclusi: sono il picco del pixel stesso."""
    EN, n, nz = np.array(LINEE["29"]["disegnata"]), 300, 420
    assi = {"metri": 420.0 / nz, "pixel": 1600.0 / nz}                                   # passo di z: metri di azimut, o pixel = "metri" dichiarati
    vista = {"29": 261.0, "36": 261.0, "35": 102.0, "umbra0308": 280.8, "iceye": 100.3, "cap0916": 315.6, "cap1004": 231.6}     # da dove guarda il radar
    M, R, spiegata = {}, {}, {}
    for k in vista:
        d = esempio("29", k, n=n, EN=EN, prof=425.0, semi=4)[0] if k in RIDUCI else esempio(k, "articolo", n=n, semi=4)[0]
        for asse, dz in assi.items():
            unita = 1.0 if asse == "metri" else d["passo"]
            z = np.where(np.arange(nz) * dz * unita >= 10, np.arange(nz) * dz * unita, np.nan)
            su = [np.stack([np.interp(z, d["metri"], t, right=np.nan) for t in m[::-1 if k == "35" else 1]])
                  for m in (d["nostro" if k in RIDUCI else "pubblicata"], d["sosia"], *d["lati"])]
            M[k, asse], R[k, asse] = su[0], residuo(su[0], su[1:])
        spiegata[k] = round(float(1 - np.nanvar(R[k, "metri"]) / np.nanvar(a.senza_andamento(M[k, "metri"]))), 2)
        print(f"{k}: vista da {vista[k]:.0f} gradi; la superficie spiega {spiegata[k]:.2f} della varianza", flush=True)
    righe = {}
    for i, p in enumerate(vista):
        for q in list(vista)[i + 1:]:
            e = dict(angolo_fra_le_viste=round(abs((vista[p] - vista[q] + 180) % 360 - 180), 1))
            for asse, dz in assi.items():
                for nome, X in (("mappa", M), ("residuo", R)):
                    e[f"{nome}_{asse}"] = a.prova_spostamenti(X[p, asse], X[q, asse], dz, round(SPOSTA_LINEA * n), SPOSTA_M * dz / assi["metri"])
            righe[f"{p}/{q}"] = e
    for nome, e in sorted(righe.items(), key=lambda t: t[1]["angolo_fra_le_viste"]):
        print(f"{nome:18s} viste a {e['angolo_fra_le_viste']:5.1f} gradi: " + "; ".join(
            f"{v} {e[v]['r']:+.2f} (95% {e[v]['caso95']:.2f}, p {e[v]['p']:.3f})" for v in ("mappa_metri", "residuo_metri", "mappa_pixel", "residuo_pixel")))
    json.dump(dict(vista=vista, varianza_spiegata_dalla_superficie=spiegata, coppie=righe), open(os.path.join(ESITI, "direzioni.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(ESITI, "direzioni.npz"), **{f"{t}_{k}": X[k, "metri"].astype(np.float16) for t, X in (("mappa", M), ("residuo", R)) for k in vista})


def sensibilita():
    """Quanto dovrebbe pesare una struttura interna comune per essere vista? Ai residui delle quattro riprese vere (esiti/direzioni.npz) si
    aggiunge lo stesso disegno, come lo descrive l'articolo: due rampe oblique, un corridoio, due stanze. Peso = quota della varianza della mappa."""
    d = np.load(os.path.join(ESITI, "direzioni.npz"))
    M, R = ({k: d[f"{t}_{k}"].astype(float) for k in RIDUCI} for t in ("mappa", "residuo"))
    u, z = np.meshgrid(*(np.arange(v) for v in M["iceye"].shape), indexing="ij")
    P = (np.abs(z - 60 - 0.9 * (u - 60)) < 5) | (np.abs(z - 60 - 0.9 * (u - 200)) < 5) | ((np.abs(z - 230) < 5) & (np.abs(u - 150) < 90))
    P |= ((np.abs(z - 150) < 10) & (np.abs(u - 100) < 10)) | ((np.abs(z - 310) < 10) & (np.abs(u - 170) < 12))
    P = a.senza_andamento(np.where(z >= 10, uniform_filter(P.astype(float), (9, 7)), np.nan))
    ris = {}
    for q in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05):
        X = {k: R[k] + np.sqrt(q) * np.nanstd(a.senza_andamento(M[k])) * P / np.nanstd(P) for k in RIDUCI}
        ris[q] = {f"{p}/{s}": a.prova_spostamenti(X[p], X[s], 1.0, 12, SPOSTA_M) for i, p in enumerate(X) for s in list(X)[i + 1:]}
        print(f"struttura comune = {100 * q:.1f}% della varianza: r {min(e['r'] for e in ris[q].values()):+.2f} ... {max(e['r'] for e in ris[q].values()):+.2f}, "
              f"p massimo fra le sei coppie {max(e['p'] for e in ris[q].values()):.3f}")
    json.dump(ris, open(os.path.join(ESITI, "sensibilita.json"), "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    arg = [v for v in sys.argv[1:] if not v.startswith("--")]
    che = arg[0] if arg else "articolo"
    if che in ("direzioni", "sensibilita"):
        {"direzioni": direzioni, "sensibilita": sensibilita}[che]()
    elif che in ("articolo", "pezzi") or che in RIDUCI:
        possibili = a.FIGURE if che in ("articolo", "pezzi") else list(SEDE)         # le due a V non hanno un'immagine vera con la stessa vista
        if set(arg[1:]) - set(possibili):
            sys.exit(f"figure possibili: {' '.join(possibili)}")
        if che == "pezzi":
            sys.exit(pezzi(arg[1:] or list(possibili)))
        corri(che, arg[1:] or [k for k in possibili if che not in ("iceye", "umbra0308") or SEDE[k] == ("E" if che == "iceye" else "O")], "--dichiarati" in sys.argv)
        if che == "articolo" and not arg[1:] and "--dichiarati" not in sys.argv:
            scambi()
    else:
        sys.exit(__doc__)
