"""Le mappe del Vesuvio (arXiv 2206.09200) rifatte con la stessa catena trovata su Cheope.

  python vesuvio.py [7 13 9 10 11 6]     -> esiti/vesuvio.json, esiti/vesuvio_fig<k>.png, esiti/vesuvio_andamento.png

Ingresso: la sola immagine radar di superficie (Fig. 10a allargata con la 13a), fasi casuali, nessun moto, niente in profondita'.
Come a Cheope: master e slave a 2 bin, un bin per passo, differenza di luminosita'. Diverso: i filtri, larghi 160 bin (misurati sulla riga periodica di
7b, 13b e 10b), e il riquadro confrontato, che qui e' il solo pixel: l'immagine stampata e' gia' molto rimpicciolita.
Linee: in 7b e 13b quelle disegnate dagli autori; in 9b, 10b e 11 quelle trovate cercando sull'immagine (le disegnate non spiegano la mappa);
in 6b circa meta' di quella disegnata in 6a, percorsa dal basso in alto, trovata alla cieca. Nessuna e' ritoccata sulla mappa.
Scala: un bin per passo e un numero di passi doppio delle righe della mappa, quindi il fondo scala e' sempre meta' dell'immagine in azimut.
La "camera magmatica" e' quel fondo: con master e slave distanti 2 bin il peso cos(pi z / N) li' tocca il minimo, qualunque cosa ci sia sotto.
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import median_filter

import articolo as a
import catena as c
from riproduci import CORSE, ESITI, SPOSTA_LINEA, tavola, virgola

_v = np.load(os.path.join(a.QUI, "dati", "figure_vesuvio.npz"))
D = {k: _v[k] for k in _v.files}
D["linea6"] = np.array([[309.0, 785.0], [167.0, 765.0]])          # riga, colonna; la linea disegnata in 6a va dalla riga 142 alla 401
D |= {f"T{k}": median_filter(D[f"T{k}"].astype(np.float32), 5) for k in ("7", "13", "10")}               # via le righe sottili disegnate dagli autori sulla mappa
NOME = {"7": "Fig. 7b", "13": "Fig. 13b", "9": "Fig. 9b", "10": "Fig. 10b", "11": "Fig. 11", "6": "Fig. 6b"}
ZOOM, NZ = 2, 200                   # colonne della scena per pixel di figura; righe della griglia di confronto
FILTRO = 160                        # larghezza dei filtri in bin: la riga periodica vale 0,176 cicli per riga in 7b e 13b (898 passi), 0,125 in 10b (1310 passi)
RIGHE = {"7": 10, "13": 10, "11": 5, "6": 5, "9": 1, "10": 1}                        # media mobile degli autori in profondita', in righe della mappa, dagli zeri dello spettro
ZTRATTO = slice(6, NZ - 10)         # righe confrontate: senza il primo 3% (il pixel stesso) e l'ultimo 5% (i riquadri disegnati)
PASSO_M = 1.7                       # metri di azimut per pixel di figura, circa: cosi' il cratere (312 pixel) misura 530 m, vicino al vero. Serve solo per gli assi


def scena(seme=0):
    """SLC finta dal solo pannello, larga quanto l'immagine degli autori e senza margini: la DFT riavvolge un bordo sull'altro, e nelle loro mappe si
    vede (oltre_il_bordo)."""
    A = np.maximum(cv2.resize(D["A"].astype(np.float32), None, fx=ZOOM, fy=1, interpolation=cv2.INTER_LINEAR), 1)
    return a.fasi_a_caso(A / np.median(A), seme)


def in_griglia(M, nu):
    """Mappa (linea, profondita') sulla griglia di confronto (nu, NZ)."""
    return cv2.resize(M.astype(np.float32), (NZ, nu), interpolation=cv2.INTER_AREA if M.shape[1] > NZ else cv2.INTER_LINEAR)


def rifai(k, scene, bin_ms=2, **altro):
    """Mappa k (linea, profondita'): nostra (media delle scene), una e altra (le prime due scene da sole), superficie letta di lato, pubblicata.
    bin_ms: distanza fra master e slave in bin; altro: parametri di catena.esegui da cambiare."""
    M = D[f"T{k}"].astype(np.float32).T
    N, nu = scene[0].shape[1], min(len(M), 240)
    pts = c.linea(*(D[f"linea{k}"] * [1, ZOOM]), n=nu)
    pts[:, 0] = np.clip(pts[:, 0], 7, len(scene[0]) - 8)
    opz = dict(banda=1.0, quali=("luce",), finestra=(1, 1), zmax=N, larghezza=FILTRO / N, distanza=bin_ms / N, posizioni=2 * M.shape[1], passo=1, circolare=True) | altro
    tutte = [c.esegui(s, pts, **opz)[0][opz["quali"][0]] for s in scene]
    z, lato = (np.arange(NZ) + 0.5) / NZ * N / 2, (max(1, round(nu / 45)), RIGHE[k])
    sup = np.hypot(*(np.abs(scene[0][pts[:, 0, None], (pts[:, 1, None] + g * np.rint(z).astype(int)) % N]) for g in (1, -1)))
    return dict(nostro=in_griglia(c.liscia(np.mean(tutte, 0), lato), nu), una=in_griglia(c.liscia(tutte[0], lato), nu), altra=in_griglia(c.liscia(tutte[-1], lato), nu),
                superficie=c.liscia(sup, (lato[0], 5)), metri=z / ZOOM * PASSO_M, pubblicata=in_griglia(M, nu))


def oltre_il_bordo(k, nu=240):
    """Dove la distanza esce dall'immagine, la mappa pubblicata mostra il bordo OPPOSTO, sulla stessa riga? Una DFT lo fa, perche' e' circolare; un corpo
    sotterraneo no. r parziale fra mappa e bordo opposto, tolto il lato ancora dentro l'immagine: sulla riga giusta e su tutte le altre."""
    A = cv2.GaussianBlur(D["A"].astype(np.float32), (0, 0), 2.5)
    H, N = A.shape
    P, z = c.linea(*D[f"linea{k}"], n=nu), np.rint((np.arange(NZ) + 0.5) / NZ * N / 2).astype(int)
    P[:, 0] = np.clip(P[:, 0], 0, H - 1)
    T = np.log(cv2.resize(D[f"T{k}"].astype(np.float32), (nu, NZ), interpolation=cv2.INTER_AREA).T + 0.03)
    destra, sinistra = P[:, 1, None] + z, P[:, 1, None] - z
    ok = ((destra >= N) | (sinistra < 0)) & (np.arange(NZ) >= 6) & (np.arange(NZ) < 0.92 * NZ)
    dentro, capo = np.where(destra >= N, sinistra, destra) % N, np.where(destra >= N, destra - N, sinistra) % N

    def pulita(X, tolto=None):
        X = a.senza_andamento(np.where(ok, X, np.nan))[ok]
        X = X - X.mean()
        return X if tolto is None else X - tolto * (X @ tolto) / (tolto @ tolto)
    lato = pulita(A[P[:, 0, None], dentro])
    t = pulita(T, lato)

    def r(d):
        return max(float(np.corrcoef(t, pulita(A[(P[:, 0, None] + d + e) % H, capo], lato))[0, 1]) for e in (-4, 0, 4))
    altre = [r(d) for d in range(25, H - 25, 12)]
    return dict(r=round(r(0), 2), altre_righe_massimo=round(max(altre), 2), altre_righe=len(altre), parte_della_mappa=round(float(ok.mean()), 2))


def andamento(M):
    """Luminosita' mediana a ogni profondita' (cosi' le scritte sulle mappe non contano), divisa per il massimo. Esclusi il primo 3% (il pixel
    stesso) e l'ultimo 5% (i riquadri disegnati)."""
    m = np.convolve(np.nanmedian(M, 0), np.ones(5) / 5, "same")[ZTRATTO]
    return m / m.max()


def discesa(m):
    """Dove la luminosita' si dimezza, in frazione della scala, e quanto ne resta in fondo. Per cos(pi z / N): 0,67 e quasi zero."""
    t, i = ((np.arange(NZ) + 0.5) / NZ)[ZTRATTO], int(m.argmax())
    sotto = np.where(m[i:] < 0.5)[0]
    return dict(meta=round(float(t[i + sotto[0]]), 2) if len(sotto) else None, fondo=round(float(m[-5:].mean()), 2))


def disegna(curve, ris, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = (np.arange(NZ) + 0.5)[ZTRATTO] / NZ * 100
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, sharex=True, sharey=True)
    stile = {1: ("#9c9c9c", 1.4, "--", "a 1 campione"), 3: ("#9c9c9c", 1.4, ":", "a 3 campioni"), "superficie": ("#f47230", 2.0, "-", "superficie alla stessa distanza"),
             2: ("#257de0", 2.2, "-", "catena, master e slave a 2 campioni"), "pubblicata": ("#191919", 2.2, "-", "mappa pubblicata")}
    for p, k in zip(ax.flat, curve):
        for q, (col, lw, ls, nome) in stile.items():
            p.plot(x, curve[k][q], color=col, lw=lw, ls=ls, label=nome)
        e = ris[k]["discesa"]
        p.set_title(f"{NOME[k]}: si dimezza al {100 * e['pubblicata']['meta']:.0f}%, la nostra al {100 * e['catena']['meta']:.0f}%", fontsize=10.5, loc="left")
        p.grid(color="#e4e4e4", lw=0.7)
        p.set_ylim(0, 1.05), p.set_xlim(0, 100)
        p.spines[["top", "right"]].set_visible(False)
    for p in ax[1]:
        p.set_xlabel("«profondità» (% della scala)")
    for p in ax[:, 0]:
        p.set_ylabel("luminosità mediana (massimo = 1)")
    fig.legend(*(v[::-1] for v in ax[0, 0].get_legend_handles_labels()), loc="outside lower center", ncols=5, frameon=False, fontsize=10.5)
    fig.suptitle("Vesuvio: il buio in fondo, letto come camera magmatica, nasce dal calcolo. Alla stessa distanza la superficie non è buia", fontsize=13, x=0.01, ha="left")
    fig.savefig(file, dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    figure = sys.argv[1:] or ["7", "13", "9", "10", "11", "6"]
    if set(figure) - set(NOME):
        sys.exit(f"figure possibili: {' '.join(NOME)}")
    scene, ris, curve, lontano = [scena(j) for j in range(CORSE)], {}, {}, np.full(NZ, np.nan)
    lontano[ZTRATTO] = 1
    for k in figure:
        mappe = {q: rifai(k, scene, q) for q in (1, 2, 3, 4)}
        d = mappe[2]
        curve[k] = {"pubblicata": andamento(d["pubblicata"]), "superficie": andamento(d["superficie"]), **{q: andamento(m["nostro"]) for q, m in mappe.items()}}
        dichiarata = rifai(k, scene, quali=("azimut",), finestra=(10, 10))["nostro"]
        prova = {q: a.prova_spostamenti(m * lontano, d["pubblicata"], 1.0, max(2, round(SPOSTA_LINEA * len(m))), 6)
                 for q, m in {**{q: v["nostro"] for q, v in mappe.items()}, "una": d["una"], "spostamento": dichiarata, "superficie": d["superficie"]}.items()}
        ris[k] = e = dict(righe=len(D[f"T{k}"]), mappa=prova[2], una=prova["una"]["r"], fra_due_nostre=round(a.somiglianza(d["una"] * lontano, d["altra"], np.arange(NZ), 0), 3),
                          spostamento_dichiarato=prova["spostamento"]["r"], superficie=prova["superficie"], altre_distanze={q: prova[q]["r"] for q in (1, 3, 4)},
                          colonne=a.prova_colonne(d["nostro"] * lontano, d["pubblicata"]), bordo_opposto=oltre_il_bordo(k),
                          andamento={q: round(float(np.corrcoef(curve[k][q], curve[k]["pubblicata"])[0, 1]), 2) for q in mappe},
                          discesa=dict(pubblicata=discesa(curve[k]["pubblicata"]), catena=discesa(curve[k][2]), superficie=discesa(curve[k]["superficie"])))
        m, b, col = e["mappa"], e["bordo_opposto"], e["colonne"]
        print(f"{NOME[k]} ({e['righe']} righe): r {m['r_fermo']:.2f}, riallineata {m['r']:.2f} (caso 95% {m['caso95']:.2f}, massimo {m['caso_massimo']:.2f}, p {m['p']}); una corsa {e['una']:.2f}, "
              f"fra due nostre {e['fra_due_nostre']:.2f}; con lo spostamento {e['spostamento_dichiarato']:.2f}; superficie "
              f"{e['superficie']['r']:.2f} (caso 95% {e['superficie']['caso95']:.2f}); a 1, 3, 4 bin {list(e['altre_distanze'].values())}; colonne {col['r']:.2f} (caso 95% {col['caso95']:.2f}); "
              f"bordo opposto {b['r']:.2f}, altre {b['altre_righe']} righe al massimo {b['altre_righe_massimo']:.2f} ({b['parte_della_mappa']:.2f} della mappa); andamento a 1, 2, 3, 4 bin "
              f"{list(e['andamento'].values())}; meta' e fondo: pubblicata {list(e['discesa']['pubblicata'].values())}, nostra {list(e['discesa']['catena'].values())}, "
              f"superficie {list(e['discesa']['superficie'].values())}", flush=True)
        tavola(d, f"Vesuvio, {NOME[k]}", "Fig. 10a, fasi casuali", m, os.path.join(ESITI, f"vesuvio_fig{k}.png"))
        np.savez_compressed(os.path.join(ESITI, f"vesuvio_fig{k}.npz"), **{q: d[q].astype(np.float16) for q in ("nostro", "superficie", "pubblicata")}, profondita_m=d["metri"][-1])
    if len(figure) == 6:
        disegna(curve, ris, os.path.join(ESITI, "vesuvio_andamento.png"))
        json.dump(ris, open(os.path.join(ESITI, "vesuvio.json"), "w"), indent=1)
