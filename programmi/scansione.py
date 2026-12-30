"""Come si trovano i due numeri che gli articoli non danno o danno diversi: la distanza fra master e slave e la larghezza dei filtri.

  python scansione.py [figure]     -> esiti/scansione.json, esiti/scansione.png

Dal solo pannello (a), come `riproduci.py articolo`: si cambia un parametro alla volta, il resto e' la ricetta. Due misure: la somiglianza con la mappa
pubblicata (da 4 m e da 20 m in giu') e quanto e' luminosa la cima della mappa. La seconda non dipende dalla somiglianza: con master e slave lontani
il pixel stesso domina i primi metri, e nelle mappe pubblicate non succede.
La distanza si trova cosi'. La larghezza no: con le differenze di luminosita' cambia poco o niente. La dice la riga periodica che il filtro lascia
nelle mappe pubblicate (articolo.FILTRO).
"""
import json
import os
import sys

import numpy as np

import articolo as a
from riproduci import ESITI, cima, confronta, esempio, virgola

CAMPIONI = (1, 2, 3, 4, 6, 10, 20, 50, 100, 300)        # distanza fra master e slave; 300 circa e' quella disegnata in Fig. 7
PARTI = (40, 20, 14, 10, 7, 5, 2)                       # larghezza dei filtri = B / questo numero; 2 e' quella del testo


def corri(figure):
    ris = {}
    for k in figure:
        ris[k] = dict(distanza={}, larghezza={})
        for nome, valori in (("distanza", CAMPIONI), ("larghezza", PARTI)):
            for v in valori:
                d, f = esempio(k, "articolo", n=int(a.D[f"assi{k}"][0] / 4), **{nome: v if nome == "distanza" else 1 / v})[:2]
                ris[k][nome][v] = dict(r=confronta(d)["r"], r_da_20m=confronta(d, da=20)["r"], cima=cima(d), W=f.W, B_shift=f.Bs)
        ris[k]["cima_pubblicata"] = cima(d, "pubblicata")
        print(f"Fig {k}: " + "; ".join(f"{n} " + " ".join(f"{v}: {e['r']:.2f}/{e['r_da_20m']:.2f}" for v, e in ris[k][n].items()) for n in ("distanza", "larghezza"))
              + f"; cima {' '.join(str(e['cima']) for e in ris[k]['distanza'].values())}, pubblicata {ris[k]['cima_pubblicata']}", flush=True)
    return ris


def disegna(ris, file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blu, grigio, nero = "#257de0", "#c9c9c9", "#191919"
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    casi = ((ax[0], "distanza", "r", CAMPIONI), (ax[1], "distanza", "cima", CAMPIONI), (ax[2], "larghezza", "r", PARTI))
    for p, nome, che, valori in casi:
        x = np.array(valori, float) if nome == "distanza" else 1 / np.array(valori, float)
        Y = np.array([[e[nome][v][che] for v in valori] for e in ris.values()])
        p.plot(x, Y.T, color=grigio, lw=1)
        p.plot(x, np.median(Y, 0), color=blu, lw=2.4, marker="o", ms=7, mec="white", mew=1.5, label="mediana delle mappe, da 4 m in giù" if che == "r" else "mediana, mappe rifatte")
        if che == "r":
            p.plot(x, np.median([[e[nome][v]["r_da_20m"] for v in valori] for e in ris.values()], 0), color=blu, lw=1.8, ls="--", label="mediana, da 20 m in giù")
            p.set_ylim(0, 1)
        p.set_xscale("log")
        p.grid(color="#e8e8e8", lw=0.7)
        p.spines[["top", "right"]].set_visible(False)
        p.set_xticks(x, [str(v) for v in valori] if nome == "distanza" else [f"B/{v}" for v in valori])
        p.minorticks_off()
        p.set_xlabel("campioni della trasformata (300 ≈ disegnata in Fig. 7)" if nome == "distanza" else "frazione della banda B (B/2 = scritta nel testo)")
    P = np.array([e["cima_pubblicata"] for e in ris.values()])
    ax[1].axhspan(P.min(), P.max(), color="#ececec", zorder=0)
    ax[1].axhline(np.median(P), color=nero, lw=1.8, label="mediana, mappe pubblicate (fascia: tutte)")
    ax[1].set_ylim(0, None)
    ax[0].set_title("Distanza fra master e slave: decide", loc="left", fontsize=12)
    ax[1].set_title("Distanza fra master e slave: la cima della mappa", loc="left", fontsize=12)
    ax[2].set_title("Larghezza dei filtri: conta poco", loc="left", fontsize=12)
    ax[0].set_ylabel("somiglianza r con la mappa pubblicata")
    ax[1].set_ylabel("luminosità fra 3 e 10 m rispetto a 20-100 m")
    for p in ax:
        p.legend(frameon=False, fontsize=9.5, loc="upper right" if p is ax[0] else "upper left" if p is ax[1] else "lower center")
    m, w = ({v: np.median([e[nome][v]["r"] for e in ris.values()]) for v in valori} for nome, valori in (("distanza", CAMPIONI), ("larghezza", PARTI)))
    fig.suptitle(f"Il numero che mancava è la distanza: r {virgola(m[2])} a 2 campioni, {virgola(m[300])} a 300. Con la larghezza r cambia poco: {virgola(w[10])} a B/10, "
                 f"{virgola(w[2])} a B/2. In grigio le singole mappe", fontsize=12, x=0.01, ha="left")
    fig.savefig(file, dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ESITI, exist_ok=True)
    figure = sys.argv[1:] or a.FIGURE
    if set(figure) - set(a.FIGURE):
        sys.exit(f"figure possibili: {' '.join(a.FIGURE)}")
    r = corri(figure)
    for nome in ("distanza", "larghezza"):
        for che in ("r", "r_da_20m", "cima"):
            print(f"{nome}, {che}, mediana: " + "; ".join(f"{v}: {np.median([e[nome][v][che] for e in r.values()]):.2f}" for v in r[figure[0]][nome]))
    if len(figure) == len(a.FIGURE):
        json.dump(r, open(os.path.join(ESITI, "scansione.json"), "w"), indent=1)
        disegna(r, os.path.join(ESITI, "scansione.png"))
