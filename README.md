# Come rifare la verifica, passo per passo

Guida alle parti 1-5 del resoconto «Il metodo di Biondi e Malanga, rifatto». Ogni passo ha il comando da lanciare, il tempo che ci vuole e i numeri che devono uscire. [English version](https://gabriele-marc69.github.io/verifica_parti_1-5/HOW_TO_REDO_THE_CHECK.html).

**La stessa guida con le figure:** [pagina web in italiano](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html), [in inglese](https://gabriele-marc69.github.io/verifica_parti_1-5/HOW_TO_REDO_THE_CHECK.html).

> **L'articolo su Cheope è ritirato.** La rivista *Remote Sensing* lo ha ritirato il 10 agosto 2026 per «serious methodological flaws and statistical errors» ([avviso di ritiro](https://doi.org/10.3390/rs18162679)). Gli autori non sono d'accordo.

## Che cosa si verifica

Gli articoli mostrano mappe, chiamate tomogrammi, che per gli autori scendono dentro la piramide e sotto il Vesuvio. Qui si controlla una cosa sola: **quelle mappe si possono rifare partendo dalla sola fotografia radar della superficie?** Se sì, la «profondità» è in realtà una distanza a terra.

- **Per quasi tutto basta il PDF dell'articolo.** I programmi partono dalle fotografie radar stampate lì dentro.
- **I file radar servono per 5 comandi su 21.** Sono i quattro file `.tif`, `.nitf` e `.ntf` della tabella più avanti, 22,7 GB in tutto.
- **I file `.cphd` per questi cinque passi non servono.** Il resoconto li usa dopo, per il Pozzo di Osiride e la Sfinge. I link ci sono lo stesso.
- **I numeri tornano uguali**, perché la parte a caso del calcolo parte sempre dallo stesso seme.

| Quanto vuoi fare | Che cosa scarichi | Che cosa controlli |
|---|---|---|
| Prova breve | Il PDF | I passi 0 e 1, poi `a_terra.py`, `museo.py` e `strutture.py`: 2 minuti di calcolo |
| Verifica senza radar | Il PDF | Tutto, tranne i 5 comandi segnati «radar»: 1 ora e 15 minuti |
| Verifica completa | Il PDF e 22,7 GB di file radar | Tutti i 21 comandi: 1 ora e 35 minuti |

Tempi misurati su un portatile Windows 11 con processore Intel Core Ultra 7 155H, due programmi alla volta. La memoria usata arriva a 1,4 GB nei quattro programmi in cui l'ho misurata. Non serve una scheda grafica.

## Passo 0. Preparare il computer

### a. Python e le librerie

Serve [Python](https://www.python.org/downloads/) 3.12 (la prova è fatta con la 3.12.7). Metti la cartella che contiene questa pagina in un percorso corto, per esempio `C:\verifica`. Su Windows apri il **Prompt dei comandi**, vai in quella cartella e scrivi una riga alla volta:

```
py -3.12 -m venv ambiente
ambiente\Scripts\activate
python -m pip install -r programmi\requirements.txt
cd programmi
```

<details><summary>Su macOS o Linux</summary>
<pre>python3.12 -m venv ambiente
source ambiente/bin/activate
python -m pip install -r programmi/requirements.txt
cd programmi</pre>
<p>I programmi non hanno niente di particolare di Windows, ma lì non li ho provati.</p></details>

Tutti i comandi che seguono si lanciano da dentro `programmi`. Ogni programma scrive numeri (`.json`) e figure (`.png`) nella cartella `programmi/esiti`. Le righe `RuntimeWarning` che a volte compaiono sono normali.

### b. Il PDF dell'articolo

Scarica l'articolo da [MDPI (75 MB)](https://www.mdpi.com/2072-4292/14/20/5231/pdf) e salvalo come `articolo.pdf` accanto a questa pagina. Oggi il sito dà la versione con la scritta RETRACTED: le figure sono le stesse. Poi controlla che i dati di partenza vengano davvero da lì:

```
python controlla_figure.py ..\articolo.pdf
```

*Tempo: 1 minuto*

> **Deve uscire:** «21 su 21 coincidono». Il programma riprende dal PDF le fotografie e le mappe di Cheope (Fig. 23, 24 e 29-38), le riporta in numeri e le confronta con quelle usate dai programmi.

Le figure del Vesuvio, la 48b, la 53b e le frange non hanno un controllo automatico come questo. I loro numeri sono in `programmi/dati` e si possono confrontare a occhio con i PDF.

### c. I file radar (solo per i 5 comandi segnati «radar»)

Crea una cartella `radar` accanto a `programmi` e mettici i file, senza cambiare i nomi. Sono pubblici e si scaricano senza iscriversi. Per leggerli servono altre due librerie:

```
python -m pip install -r requirements_radar.txt
```

| Satellite e data | File | Dimensione | Serve a |
|---|---|---:|---|
| ICEYE, 2 giugno 2025 | [ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.tif](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/dwell-precise/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.tif) | 10,0 GB | `grandezza.py`, `riproduci.py iceye`, `direzioni` |
| Stessa ripresa, geometria | [ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.json](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/dwell-precise/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.json) | 19 kB | `grandezza.py`, `riproduci.py iceye`, `direzioni` |
| Umbra, 8 marzo 2023 | [2023-03-08-07-57-53_UMBRA-04_SICD.nitf](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/ad%20hoc/Pyramids%20of%20Giza/5aa49658-ecf9-4504-afee-281f43fb076e/2023-03-08-07-57-53_UMBRA-04/2023-03-08-07-57-53_UMBRA-04_SICD.nitf) | 1,7 GB | `grandezza.py`, `riproduci.py umbra0308`, `direzioni` |
| Capella, 16 settembre 2024 | [CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743.ntf](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/9/16/CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743/CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743.ntf) | 5,0 GB | `riproduci.py direzioni` |
| Capella, 4 ottobre 2024 | [CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012.ntf](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/10/4/CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012/CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012.ntf) | 5,9 GB | `riproduci.py direzioni` |

<details><summary>Scaricarli dal terminale, con la ripresa se la linea cade</summary>
<p>Dalla cartella <code>radar</code>. Se si interrompe, rilancia la stessa riga: continua da dove era arrivata.</p>
<pre>curl.exe -L -C - -O "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/dwell-precise/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.tif"
curl.exe -L -C - -O "https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/data/dwell-precise/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP/ICEYE_STQ4S3_20250602T202139Z_4806740_X50_SLEDP_SLC.json"
curl.exe -L -C - -O "https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/ad%20hoc/Pyramids%20of%20Giza/5aa49658-ecf9-4504-afee-281f43fb076e/2023-03-08-07-57-53_UMBRA-04/2023-03-08-07-57-53_UMBRA-04_SICD.nitf"
curl.exe -L -C - -O "https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/9/16/CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743/CAPELLA_C13_SP_SICD_HH_20240916215711_20240916215743.ntf"
curl.exe -L -C - -O "https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/10/4/CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012/CAPELLA_C13_SP_SICD_HH_20241004001939_20241004002012.ntf"</pre>
<p>Su macOS e Linux scrivi <code>curl</code> al posto di <code>curl.exe</code>.</p></details>

<details><summary>I file .cphd delle stesse zone (non servono per i passi 1-5)</summary>
<p>Un <code>.cphd</code> contiene i dati radar prima che diventino un'immagine. Il resoconto usa questi per le scansioni del Pozzo di Osiride e della Sfinge.</p>
<table>
<tr><th>Satellite e data</th><th>File</th><th>Dimensione</th></tr>
<tr><td>Umbra, 7 febbraio 2023</td><td><a href="https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/ad%20hoc/Pyramids%20of%20Giza/7e7cd796-3842-4923-8b48-4c0950ece945/2023-02-07-07-58-27_UMBRA-05/2023-02-07-07-58-27_UMBRA-05_CPHD.cphd">2023-02-07-07-58-27_UMBRA-05_CPHD.cphd</a></td><td>0,4 GB</td></tr>
<tr><td>Umbra, 8 febbraio 2023</td><td><a href="https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/tasks/ad%20hoc/Pyramids%20of%20Giza/44da7805-2129-4105-add8-2403bf671f40/2023-02-08-07-54-55_UMBRA-04/2023-02-08-07-54-55_UMBRA-04_CPHD.cphd">2023-02-08-07-54-55_UMBRA-04_CPHD.cphd</a></td><td>0,5 GB</td></tr>
<tr><td>Capella, 16 settembre 2024</td><td><a href="https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/9/16/CAPELLA_C13_SP_CPHD_HH_20240916215711_20240916215743/CAPELLA_C13_SP_CPHD_HH_20240916215711_20240916215743.cphd">CAPELLA_C13_SP_CPHD_HH_20240916215711_20240916215743.cphd</a></td><td>33,7 GB</td></tr>
<tr><td>Capella, 4 ottobre 2024</td><td><a href="https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/10/4/CAPELLA_C13_SP_CPHD_HH_20241004001939_20241004002012/CAPELLA_C13_SP_CPHD_HH_20241004001939_20241004002012.cphd">CAPELLA_C13_SP_CPHD_HH_20241004001939_20241004002012.cphd</a></td><td>39,2 GB</td></tr>
</table>
<p>Per la ripresa ICEYE e per quella Umbra dell'8 marzo nei cataloghi non c'è un <code>.cphd</code>.</p></details>

### d. Come si legge un risultato

**r** è la somiglianza fra due mappe: 1 vuol dire identiche, 0 niente in comune. Da solo però non basta, perché due mappe qualunque possono somigliarsi un po'. Accanto a r c'è quindi sempre il **caso**: la stessa misura con la mappa messa in centinaia di posti sbagliati. Un risultato vale solo se r supera il caso.

## Passo 1. Il metodo

Il calcolo degli autori ha sei passaggi. Il programma [`catena.py`](programmi/catena.py) li fa tutti:

1. Si prende una sola immagine radar della superficie.
2. La si scompone nelle sue frequenze lungo la direzione di volo del satellite (`spettro`).
3. Due filtri quasi uguali, master e slave, scorrono insieme lungo quelle frequenze (`Filtri`).
4. Per ogni pixel di una linea, a ogni posizione, si misura quanto le due versioni sono diverse (`serie`).
5. I valori in fila formano una serie. Gli autori la leggono come una vibrazione.
6. Una trasformata di Fourier la cambia in una colonna di valori, chiamata «profondità» (`tomogramma`).

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Schema: la distanza di un oggetto in superficie diventa profondità nella mappa.

Il punto da controllare è il quinto. Quando i filtri scorrono, un oggetto brillante e **fermo**, sulla stessa riga dell'immagine, fa oscillare la serie. Più è lontano, più l'oscillazione è rapida.

La trasformata lo mette quindi a una «profondità» uguale alla sua distanza. Da punti via via più lontani l'oggetto scende, e disegna una rampa a 45°.

Lo si vede su scene costruite a tavolino, dove si sa già che niente si muove e niente sta sotto terra:

```
python test_catena.py
```

*Tempo: 15 secondi*

> **Deve uscire:** 22 righe che cominciano con «superato». Le più importanti:
>
> - `test_oggetto_fermo_fa_una_rampa`: un punto fermo disegna una rampa di un pixel per pixel.
> - `test_nessun_moto_ma_tomogramma_pieno`: senza nessun movimento la mappa si riempie lo stesso.
> - `test_il_bordo_opposto_rientra`: un oggetto oltre il bordo dell'immagine ricompare dall'altra parte.

**Che cosa mi smentirebbe:** una scena con la sola superficie, ferma, che dà una mappa vuota.

## Passo 2. I pezzi che mancavano

Con i soli parametri scritti nell'articolo le mappe non escono. I pezzi mancanti sono questi:

| Pezzo | Nell'articolo | Che cosa rifà le mappe |
|---|---|---|
| Distanza fra i due filtri | Nessun numero; nella Fig. 7 circa 300 campioni | **2 campioni**. È il pezzo decisivo |
| Numero di posizioni | Mai scritto | Migliaia, una per campione |
| Bordi dei filtri | Netti | Netti: se si sfumano a coseno la mappa sparisce |
| Grandezza misurata | Lo spostamento dei pixel | Il cambio di luminosità, di poco ma sempre migliore |
| Larghezza dei filtri | Metà della banda | Circa un decimo; sulla somiglianza pesa poco |
| Linea di pixel | Disegnata sulle figure | Nella 30 è sul lato opposto; nella 33 e nella 34 le linee sono scambiate |

### Si toglie un pezzo alla volta

```
python riproduci.py pezzi
```

*Tempo: 16 minuti*

> **Deve uscire** (mediana delle 11 mappe di Cheope, scritta nelle ultime righe; i valori per figura sono in `esiti/pezzi.json`):
>
> | Ricetta | r mediano |
> |---|---:|
> | Intera | 0,80 |
> | Con filtri larghi metà banda | 0,78 |
> | Con lo spostamento dei pixel | 0,78 |
> | Con le linee come le ho trovate, senza ritocchi | 0,78 |
> | Con i filtri lontani, come nella Fig. 7 | 0,46 |
> | Tutto come dichiarato | 0,38 |
> | Con i bordi dei filtri sfumati a coseno | 0,08 |
>
> Questo comando usa una sola scena a caso per figura. Il passo 3 ne usa quattro e fa la media, perciò lì i numeri sono un po' più alti.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Fig. 29b: la mappa pubblicata, poi la ricetta intera e le prove con una cosa cambiata alla volta (`esiti/pezzi.png`).

### Le altre tre prove

```
python riproduci.py articolo --dichiarati
python scansione.py
python grandezza.py
```

Tempi:

- `riproduci.py articolo --dichiarati`: 8 minuti
- `scansione.py`: 24 minuti
- `grandezza.py`: 10 minuti, radar: ICEYE e Umbra

> **Deve uscire:**
>
> - `--dichiarati`, cioè tutto come è scritto nell'articolo: r fra **0,07** (Fig. 24b) e **0,60** (Fig. 32b).
> - `scansione.py`: con i due filtri a 1, 2, 3, 4 campioni di distanza, la somiglianza più alta sta a 2 in otto figure su undici. Nelle altre tre (24b, 37b, 38b) sta a 1, di poco. Da 4 in su è sempre più bassa.
> - `grandezza.py`: somiglianza media 0,81 con la luminosità e 0,78 con lo spostamento. Rifacendo da una stampa mappe che sono sicuramente giuste si arriva a 0,81: è il massimo che una stampa permette.

**Che cosa mi smentirebbe:** mappe che tornano meglio con i parametri scritti nell'articolo che con questi.

## Passo 3. Le mappe rifatte

Ogni mappa si calcola dalla sola fotografia radar stampata accanto, con le fasi messe a caso. Dentro non c'è nessun movimento e niente in profondità.

### Cheope e Vesuvio

```
python riproduci.py articolo
python vesuvio.py
python lettura.py
python insieme.py
```

Tempi:

- `riproduci.py articolo`: 11 minuti
- `vesuvio.py`: 2 minuti
- `lettura.py`: 2 minuti
- `insieme.py`: 4 secondi, per ultimo: usa i risultati degli altri tre

> **Deve uscire:**
>
> | Figura | r | Caso, 95% | Caso, massimo |
> |---|---:|---:|---:|
> | Cheope 38b | **0,93** | 0,41 | 0,68 |
> | Cheope 36b | **0,89** | 0,24 | 0,45 |
> | Cheope 32b | **0,89** | 0,49 | 0,74 |
> | Cheope 30b | **0,89** | 0,24 | 0,64 |
> | Cheope 29b | **0,88** | 0,40 | 0,69 |
> | Cheope 37b | **0,83** | 0,30 | 0,47 |
> | Cheope 24b | **0,79** | 0,29 | 0,41 |
> | Cheope 31b | **0,79** | 0,39 | 0,62 |
> | Cheope 34b | **0,79** | 0,29 | 0,44 |
> | Cheope 35b | **0,79** | 0,22 | 0,40 |
> | Cheope 33b | **0,77** | 0,14 | 0,27 |
> | Vesuvio 7b | **0,79** | 0,26 | 0,62 |
> | Vesuvio 13b | **0,76** | 0,25 | 0,44 |
> | Vesuvio 9b | **0,76** | 0,21 | 0,47 |
> | Vesuvio 11 | **0,75** | 0,18 | 0,47 |
> | Vesuvio 10b | **0,67** | 0,16 | 0,35 |
> | Vesuvio 6b | **0,65** | 0,19 | 0,32 |
>
> E la prova dello scambio (`articolo_scambi.json`): ogni mappa rifatta di Cheope somiglia di più alla sua che a tutte le altre, **11 volte su 11**.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Sopra le mappe pubblicate, sotto le stesse rifatte (`esiti/insieme.png`). Il bianco cade oltre il bordo della fotografia stampata.

### Le figure particolari

```
python vista48.py
python mappa53.py
python frange.py
```

Tempi:

- `vista48.py`: 3 minuti
- `mappa53.py`: 7 minuti
- `frange.py`: 1 minuto

> **Deve uscire:**
>
> - **Fig. 48b**, la «vista dall'alto»: r 0,70 con lo stesso calcolo delle altre. Torna la forma principale, non i dettagli (0,22).
> - **Fig. 53b**, che non ha né fotografia né linea: r 0,55 con i filtri a 2 campioni e 0,65 a 1. Per caso al più 0,29.
> - **Le facce esterne** (Fig. 13-19): rientranza di circa 1,9 metri a Cheope nelle due frange più alte, da 0,6 a 3,8 a Chefren. Le Fig. 14b-d e 18b-d, date per due piramidi diverse, sono la stessa immagine: 0,78, 0,85 e 0,78, contro un massimo di 0,15 fra tutte le altre coppie.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Fig. 48b (`esiti/vista48.png`).

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Fig. 53b (`esiti/mappa53.png`).

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Le frange stampate (`esiti/frange.png`). In bianco la posizione della frangia, in arancio la piega che la segue meglio, in nero quella degli autori.

**Che cosa mi smentirebbe:** valori di r che non superano il caso, o mappe rifatte che somigliano a quella sbagliata.

## Passo 4. Come si sa che è la superficie

Una mappa che somiglia non basta. Queste prove chiedono qualcosa che un interno vero non farebbe.

### La mappa stesa a terra

```
python a_terra.py
```

*Tempo: 5 secondi*

> **Deve uscire:** somiglianza con il terreno di 0,51 (29b), 0,42 (36b) e 0,49 (35b). Nella figura le zone chiare ricadono sul bordo della piramide, sul museo, sulle mastabe e sulla strada.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Le mappe degli autori, non le nostre, stese a terra a sud della linea (`esiti/a_terra.png`).

### Il museo demolito

Il Museo della Barca Solare è stato tolto fra una ripresa e l'altra. È un esperimento già fatto: se la mappa è la superficie, la sua macchia deve sparire.

```
python museo.py
python differenza_date.py
```

Tempi:

- `museo.py`: 20 secondi
- `differenza_date.py`: 2 minuti

> **Deve uscire:**
>
> | Mappa | Il museo nella fotografia | Luce alla distanza del museo | Probabilità per caso |
> |---|---|---:|---:|
> | 36b | C'è | +1,7 | 0,003 |
> | 32b | C'è | +2,55 | 0,001 |
> | 29b | Demolito | −0,6 | 0,94 |
>
> La luce è in deviazioni standard rispetto al resto della mappa. Poi `differenza_date.py` guarda tutta la zona: dove la fotografia cambia fra le due date cambia anche la mappa. La somiglianza è debole, 0,23, ma in 300 altri posti il massimo è 0,20. Senza il museo è 0,19 contro 0,145.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Il contorno segna il museo: a sinistra nella fotografia, a destra alla distanza corrispondente nella mappa (`esiti/museo.png`).

### La direzione e il Vesuvio

Qui non c'è niente da lanciare: i numeri li hanno già scritti `lettura.py` e `vesuvio.py`.

> **Deve uscire:**
>
> - `esiti/lettura.png`: letta in tutte le direzioni, la fotografia somiglia di più alle mappe lungo il volo del satellite (0°). Con le linee disegnate dagli autori succede sette volte su nove entro un grado. Se l'asse fosse una profondità non dovrebbe vincere nessuna direzione.
> - `esiti/vesuvio_andamento.png`: il buio in fondo alle mappe, letto come camera magmatica, compare anche nel nostro calcolo. Alla stessa distanza la superficie resta chiara.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* La direzione (`esiti/lettura.png`).

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* Il buio in fondo alle mappe del Vesuvio (`esiti/vesuvio_andamento.png`).

### Le riprese vere, da satelliti diversi (radar)

```
python riproduci.py iceye
python riproduci.py umbra0308
python riproduci.py direzioni
python riproduci.py sensibilita
```

Tempi:

- `riproduci.py iceye`: 2 minuti, radar: ICEYE
- `riproduci.py umbra0308`: 1 minuto, radar: Umbra
- `riproduci.py direzioni`: 6 minuti, radar: tutti e quattro i file
- `riproduci.py sensibilita`: 3 secondi, dopo direzioni

> **Deve uscire:**
>
> - `iceye`: la Fig. 31b torna in parte, r 0,48 (per caso al più 0,37). Ci sono le rampe e manca la banda del museo, che nel 2025 non c'è più. La 35b e la 33b tornano meno (0,37 e 0,27), la 34b no (0,19).
> - `umbra0308`: qui le mappe pubblicate **non tornano**, r da 0,06 a 0,12, dentro il caso. Questa ripresa guarda la piramide da una direzione diversa di circa 20 gradi: la superficie cambia aspetto, un interno no.
> - `direzioni`: due riprese che guardano quasi dalla stessa direzione, entro 2 gradi, si somigliano (0,52 e 0,29). Dal lato opposto per niente (da −0,01 a 0,06). L'interno sarebbe lo stesso da ogni lato.
> - `sensibilita`: ai dati veri si aggiunge una struttura interna finta, uguale in tutte le riprese. La prova la trova in tutte le coppie se vale almeno lo 0,5% della variazione della mappa; allo 0,2% non più.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* A sinistra la Fig. 31b, al centro la stessa sezione dai dati ICEYE del 2025, a destra la sola fotografia letta di lato (`esiti/iceye_fig31.png`).

**Che cosa mi smentirebbe:** la macchia del museo ancora presente nella 29b, un'altra direzione che vince, o la stessa mappa vista da lati opposti.

## Passo 5. Che cosa sono, allora, le strutture

```
python strutture.py
```

*Tempo: 4 secondi*

> **Deve uscire** (`esiti/strutture.json`), insieme a quello che hai già:
>
> | Nell'articolo | In superficie, a quella distanza | Dove guardare | Quanto è sicuro |
> |---|---|---|---|
> | Rampa ascendente ovest (tag 2) | Museo della Barca Solare | `museo.json`, figura 32: macchia +2,55; sparisce nella 29b | Solido |
> | Complesso sotterraneo a nord (tag 9) | Fila di mastabe a sud della piramide | `mastabe`: r 0,89; alle altre 56 distanze al più 0,37. Passo dei «denti» 45,0 pixel, delle mastabe 44,4 | Solido |
> | Rampa ascendente est (tag 1) | Faccia sud illuminata dal radar | `rampe`: pendenza 1,06, cioè 47°. Un oggetto a terra dà 45°, l'articolo scrive 42° | Buono |
> | Zed, Camera della Regina, Grotta (Fig. 24-27) | Metà alta di un'altra mappa, la 37b, specchiata | `copia_24b_37b`: r 0,87 con il 53% della 37b; senza specchiarla 0,01 | Solido per la mappa intera |
> | Camera magmatica del Vesuvio | Fondo della scala, dove il calcolo si azzera | `vesuvio_andamento.png` | Solido |
> | Condotti del Vesuvio | La linea passa su un punto molto luminoso, e la sua colonna si scurisce | `vesuvio_fig7.png` e seguenti | Solido per le colonne scure |
> | Tag 4, 5, 6, 7, 10, 20 | Bordi e strisce chiare, o zone né chiare né scure | A occhio, sulle mappe del passo 3 | Debole |
> | Tag 8 e 19 («Big void») | Niente: la freccia indica una zona scura | A occhio | Nessun segnale da spiegare |
> | Tag 3 e da 11 a 18 | Poggiano su mappe non spiegate, o la freccia non si legge | Nessun programma | Non verificabile |
>
> La voce `linee` dello stesso file mostra le tre linee sbagliate dell'articolo. Con quella disegnata la somiglianza è 0,12 (30b), 0,05 (33b) e −0,04 (34b). Con quella giusta sale a 0,82, 0,71 e 0,66.

*Figura, da vedere nella [pagina web](https://gabriele-marc69.github.io/verifica_parti_1-5/COME_RIFARE_LA_VERIFICA.html):* I «denti» del tag 9 e la fila di mastabe in superficie, alla stessa distanza (`esiti/strutture.png`).

**Che cosa mi smentirebbe:** i denti del tag 9 che somigliano altrettanto a un'altra striscia di terreno.

## Il confronto finale

Un solo comando mette i tuoi numeri accanto ai nostri, che sono in `programmi/esiti_attesi`:

```
python confronta_esiti.py
```

Per ogni file deve scrivere **TORNA**: vuol dire che nessun numero si scosta di più di 0,02 (o del 2%, per i numeri maggiori di 1). Confronta solo quello che hai lanciato, e se qualcosa non torna elenca le voci.

### La prova fatta prima di dare la guida

Il 30 dicembre 2026 ho copiato questa cartella altrove, ho installato le librerie da zero e ho lanciato tutti i comandi. Poi ho rifatto una parte in condizioni diverse:

| Condizione | Che cosa ho lanciato | Numeri identici | Scarto più grande |
|---|---|---:|---:|
| Cartella e librerie nuove | Tutti i 21 comandi | 9017 su 9017 | 0 |
| Processore più vecchio, simulato (senza istruzioni AVX) | 8 programmi senza radar | 4064 su 4065 | 0,013 |
| Librerie più recenti (numpy 2.6, scipy 1.18, OpenCV 5.1) | Gli stessi 8 | 3963 su 4065 | 0,02 |

Tutte e tre le prove sono state fatte sullo stesso portatile con Windows 11. Su un altro computer, su macOS e su Linux non l'ho provato: chi lo fa aggiunge una verifica che qui manca.

| Se qualcosa non va | Che cosa controllare |
|---|---|
| `ModuleNotFoundError` | L'ambiente non è attivo: ripeti la riga `activate`. Se manca `rasterio` o `sarpy`, installa `requirements_radar.txt` |
| `FileNotFoundError` su `radar` | I nomi dei file e la posizione della cartella, accanto a `programmi`. Se stanno altrove: `set RADAR=D:\cartella` |
| `Could not install packages`, con un percorso lunghissimo | La cartella è troppo in profondità: Windows si ferma se il suo percorso supera circa 80 caratteri. Spostala, per esempio in `C:\verifica`, cancella `ambiente` e ricomincia dal passo 0 |
| Un file radar non si apre | La dimensione: un download interrotto è più piccolo del dovuto |
| Numeri diversi di pochi millesimi | Niente: dipendono dal processore e dalle versioni delle librerie |
| Numeri molto diversi | Le versioni in `requirements.txt` e `requirements_radar.txt`. Se sono quelle giuste, la differenza è un risultato: va capita, non corretta |

## Che cosa questa guida non fa rifare

Alcune frasi delle parti 1-5 vengono da misure che qui non hanno un programma. Vanno prese come affermazioni del resoconto, non come cose verificate da te:

- la rientranza delle facce vista da ICEYE (circa 2 metri sulla faccia est di Cheope, 0,6 a Chefren);
- l'oscillazione di qualche millimetro delle facce, che viene da una serie di riprese Sentinel-1;
- la lettura a occhio delle frecce dei tag deboli (4, 5, 6, 7, 8, 10, 19, 20);
- come sono state trovate le linee delle Fig. 30, 9b, 10b, 11 e 6b: qui si usano, in `dati/linee.json` e in `vesuvio.py`, e si controlla che funzionano meglio delle altre;
- l'estrazione dal PDF delle figure del Vesuvio, della 48b, della 53b e delle frange.

E un limite che resta anche se tutto torna: questa verifica dice che le mappe pubblicate si spiegano con la superficie. **Non dice che dentro la piramide non c'è niente**, e non prova che gli autori abbiano usato proprio queste impostazioni.

## I programmi

| File | Passo | Che cosa fa |
|---|---|---|
| [controlla_figure.py](programmi/controlla_figure.py) | 0 | Rilegge le figure dal PDF e le confronta con i dati usati |
| [catena.py](programmi/catena.py) | 1 | Il metodo intero, usato da tutti gli altri |
| [test_catena.py](programmi/test_catena.py) | 1 | 22 prove su scene costruite |
| [articolo.py](programmi/articolo.py) | tutti | Figure e linee dell'articolo, somiglianza, livello del caso |
| [riproduci.py](programmi/riproduci.py) | 2, 3, 4 | Rifà le mappe di Cheope, dalla stampa o dai file radar |
| [scansione.py](programmi/scansione.py), [grandezza.py](programmi/grandezza.py) | 2 | Come si trovano la distanza fra i filtri e la grandezza misurata |
| [vesuvio.py](programmi/vesuvio.py), [lettura.py](programmi/lettura.py), [insieme.py](programmi/insieme.py) | 3, 4 | Le mappe del Vesuvio; la sola fotografia letta di lato; la tavola con tutte le mappe |
| [vista48.py](programmi/vista48.py), [mappa53.py](programmi/mappa53.py), [frange.py](programmi/frange.py) | 3 | Fig. 48b, Fig. 53b, facce esterne |
| [a_terra.py](programmi/a_terra.py), [museo.py](programmi/museo.py), [differenza_date.py](programmi/differenza_date.py) | 4 | La mappa stesa a terra; il museo demolito; le due date |
| [strutture.py](programmi/strutture.py) | 5 | Rampe, linee scambiate, mastabe, mappa specchiata |
| [geo.py](programmi/geo.py), [immagini.py](programmi/immagini.py) | 2, 4 | Coordinate e lettura dei file radar |
| [confronta_esiti.py](programmi/confronta_esiti.py) | fine | I tuoi numeri contro i nostri |

## Le fonti

- **Cheope (ritirato):** F. Biondi, C. Malanga, *Remote Sensing* 2022, 14, 5231. [Pagina](https://www.mdpi.com/2072-4292/14/20/5231), [PDF](https://www.mdpi.com/2072-4292/14/20/5231/pdf), [prima versione su arXiv](https://arxiv.org/pdf/2208.00811v1), [avviso di ritiro](https://doi.org/10.3390/rs18162679).
- **Vesuvio:** [arXiv 2206.09200 (PDF)](https://arxiv.org/pdf/2206.09200v2).
- **Diga di Mosul:** [arXiv 2007.05326 (PDF)](https://arxiv.org/pdf/2007.05326v1).
- **Brevetto:** [WO 2024/008365](https://patents.google.com/patent/WO2024008365A1/en).
- **Vibrazioni dei ponti,** da cui viene il metodo: [DOI 10.3390/rs12233852](https://doi.org/10.3390/rs12233852).
- **Dati radar:** cataloghi aperti di ICEYE, Umbra e Capella Space. Prima di ripubblicarli leggi le loro licenze.

Le figure e i dati di Cheope vengono dall'articolo di Biondi e Malanga, pubblicato con licenza CC BY 4.0, qui trasformati in numeri. Le figure del Vesuvio vengono dal loro lavoro su arXiv.
