"""
neve_nord_italia.py - limite neve per Veneto e Trentino-Alto Adige (versione 2)

Cosa fa a ogni esecuzione:
  1. scarica i modelli (ICON-D2-RUC con il profilo verticale e ICON-D2 dal DWD; ICON-CH1, ICON-2I, AROME 2,5 km e
     C-LAEF dai file di Open-Meteo) e per ognuno la quota neve;
  2. scarica le stazioni di Meteotrentino, Alto Adige, ARPAV e Meteo4: temperatura, umidita', pioggia, altezza neve;
  3. controlla le previsioni fatte nelle esecuzioni precedenti contro quello che e' successo, e impara (nni_impara);
  4. mescola i modelli con pesi e distorsioni imparate, per anticipo;
  5. prevede quanto le valli sono piu' fredde dell'aria libera (omotermia da fusione, cuscino) con i coefficienti
     imparati, e corregge il profilo del bulbo umido con tutte le stazioni insieme (nni_analisi);
  6. dal profilo corretto ricava limite, fascia mista, margine di errore, lame calde e gelicidio;
  7. aggiunge gli effetti del vento sulla neve fresca, se hanno dimostrato di aiutare;
  8. archivia la previsione, che sara' verificata dalle esecuzioni successive, e scrive la mappa in uscite/.
"""
import base64
import csv
import json
import os
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np

import nni_analisi as AN
import nni_dati as D
import nni_impara as IM
import nni_profili as PR
import nni_vento as V

warnings.filterwarnings("ignore", "All-NaN|Mean of empty", RuntimeWarning)       # ore o celle senza dati: previste

# ------------------------------------------------------------------ impostazioni
ORE_INDIETRO = 6          # ore passate mostrate sulla mappa e usate per correggere il profilo
ORE_AVANTI = 36           # ore di previsione
ORE_OSSERVAZIONI = 24     # ore di osservazioni scaricate

TW_NEVE = 1.3             # bulbo umido (°C) che separa neve e pioggia nei modelli (definizione del DWD)
FASCIA_MIN, FASCIA_MAX = 40.0, 800.0      # m: spessore di ciascuna meta' della fascia
GAMMA_TW = 0.0055         # gradiente del bulbo umido in aria satura (°C/m)
RAGGIO_PESI_KM = 30.0     # raggio della verifica locale della temperatura
MODELLO_RUC = "icon_d2_ruc"
ORE_USCITA = 6            # ore in cui un modello che finisce prima della finestra esce gradualmente dalla miscela
AFFIDABILITA = (120.0, 250.0)     # ± m: fino a 120 alta, fino a 250 media, oltre bassa
MARGINE_SUOLO = 40.0      # m: limite entro 40 m dal terreno del modello = "la neve arriva al suolo del modello"
TAU_FUSIONE = 6.0         # ore: rinnovo dell'aria della valle nel calcolo della fusione
FUSIONE_MAX = 4.0         # °C
ORE_LETTURE = [0, 1, 2, 4, 6]     # ore passate da cui si prendono le letture per correggere il profilo
CARTELLA_USCITE = "uscite"
# neve fresca: fascia di transizione attorno al limite (m), rapporto neve/acqua in cm per mm (da neve
# bagnata 7:1 al limite fino a 13:1 mille metri sopra), perdita per fusione al suolo vicino al limite
NEVE = {"banda": 100, "slr0": 0.7, "slr1": 1.3, "d_slr": 1000, "eff0": 0.3, "d_eff": 300}

LOCALITA = [   # nome, lat, lon, quota
    ("Verona", 45.438, 10.993, 59), ("Vicenza", 45.548, 11.546, 39), ("Schio", 45.713, 11.358, 200),
    ("Bassano del Grappa", 45.766, 11.734, 129), ("Asiago", 45.876, 11.510, 1001), ("Feltre", 46.019, 11.909, 325),
    ("Belluno", 46.141, 12.217, 390), ("Agordo", 46.282, 12.034, 611), ("Cortina d'Ampezzo", 46.538, 12.137, 1224),
    ("Rovereto", 45.890, 11.040, 204), ("Trento", 46.067, 11.121, 194), ("Borgo Valsugana", 46.052, 11.456, 386),
    ("Cles", 46.364, 11.034, 658), ("Cavalese", 46.291, 11.459, 1000), ("Tione di Trento", 46.035, 10.727, 565),
    ("Canazei", 46.477, 11.771, 1465), ("Rumo", 46.443, 11.018, 1100), ("Fondo", 46.439, 11.137, 990),
    ("Bolzano", 46.498, 11.354, 262), ("Merano", 46.669, 11.159, 325), ("Bressanone", 46.715, 11.657, 559),
    ("Brunico", 46.796, 11.938, 835), ("Vipiteno", 46.894, 11.430, 948), ("Silandro", 46.628, 10.770, 720),
]

VENTI = ["u10m", "v10m", "u850hPa", "v850hPa", "u700hPa", "v700hPa"]
LIVELLI_PROFILO = [1000, 950, 925, 900, 850, 800, 750, 700]
CAMPI_PROFILO = [f"{k}_{p}" for p in LIVELLI_PROFILO for k in ("pt", "pz", "pw")] + ["t2", "tw2"]
LAT_C, LON_C = 45.95, 11.75
KM_X, KM_Y = 111.32 * np.cos(np.radians(LAT_C)), 111.32


def km(lat, lon):
    return np.column_stack([(np.asarray(lon, float) - LON_C) * KM_X, (np.asarray(lat, float) - LAT_C) * KM_Y])


def griglia_comune():
    g = D.GRIGLIA
    lon = g["lon0"] + g["dlon"] * np.arange(g["nx"])
    lat = g["lat_n"] - g["dlat"] * np.arange(g["ny"])
    LON, LAT = np.meshgrid(lon, lat)
    return LAT, LON


# ------------------------------------------------------------------ fisica
def bulbo_umido_p(t_c, td_c, p_hpa):
    es = lambda x: 6.112 * np.exp(17.67 * x / (x + 243.5))
    e, gamma = es(td_c), 6.46e-4 * p_hpa
    lo, hi = np.minimum(t_c, td_c), np.maximum(t_c, td_c)
    for _ in range(25):
        mid = (lo + hi) / 2
        sopra = es(mid) - gamma * (t_c - mid) - e > 0
        hi, lo = np.where(sopra, mid, hi), np.where(sopra, lo, mid)
    return (lo + hi) / 2


def pressione(z):
    return 1013.25 * (1 - 2.25577e-5 * np.asarray(z, float)) ** 5.25588


def limite_da_superficie(tw2m, z):
    """Stima semplice: dal bulbo umido a 2 m, con il gradiente dell'aria satura."""
    return z + (tw2m - TW_NEVE) / GAMMA_TW


def limite_da_profilo(tw_sup, z_sup, livelli):
    """Limite neve dal profilo verticale: dall'alto in basso, prima quota in cui il bulbo umido
    supera +1,3 °C. livelli = lista di (quota, bulbo umido) per ogni livello di pressione."""
    n = tw_sup.size
    zz = np.stack([np.full(n, np.nan)] + [q for q, _ in livelli])       # [livello, punto]
    tt = np.stack([np.full(n, np.nan)] + [w for _, w in livelli])
    zz[0], tt[0] = z_sup, tw_sup
    sotto = zz[1:] <= z_sup[None, :] + 20                                 # livelli sotto il terreno
    zz[1:][sotto], tt[1:][sotto] = np.nan, np.nan
    ordine = np.argsort(np.where(np.isnan(zz), -1e9, zz), axis=0)[::-1]   # dall'alto in basso
    zz, tt = np.take_along_axis(zz, ordine, 0), np.take_along_axis(tt, ordine, 0)
    lim = np.full(n, np.nan)
    # sopra il livello piu' alto disponibile
    k_alto = np.argmax(~np.isnan(zz), axis=0)
    z_alto, t_alto = zz[k_alto, np.arange(n)], tt[k_alto, np.arange(n)]
    caldo = t_alto > TW_NEVE
    lim[caldo] = z_alto[caldo] + (t_alto[caldo] - TW_NEVE) / GAMMA_TW
    for k in range(zz.shape[0] - 1):
        za, ta, zb, tb = zz[k], tt[k], zz[k + 1], tt[k + 1]
        ok = np.isnan(lim) & ~np.isnan(za) & ~np.isnan(zb) & (ta <= TW_NEVE) & (tb > TW_NEVE)
        f = (TW_NEVE - ta[ok]) / (tb[ok] - ta[ok])
        lim[ok] = za[ok] + f * (zb[ok] - za[ok])
    freddo = np.isnan(lim)                                                 # tutto sotto +1,3 °C
    lim[freddo] = limite_da_superficie(tw_sup[freddo], z_sup[freddo])
    return lim


def derivati(mod, t):
    """T2m, bulbo umido a 2 m, precipitazione (mm/h) e limite neve di un modello a un'ora (punti nativi)."""
    f = mod["ore"][t]
    z = mod["hsurf"]
    T = f["temperature_2m"].astype(float)
    if "dew_point_2m" in f:
        Td = np.minimum(f["dew_point_2m"].astype(float), T)
    else:
        Td = D.rugiada(T, f.get("relative_humidity_2m", np.full(T.shape, 80.0)).astype(float))
    zz = np.where(np.isnan(z), 0, z)
    tw = bulbo_umido_p(T, Td, pressione(zz))
    lim = f["snowfall_height"].astype(float).copy() if "snowfall_height" in f else np.full(T.shape, np.nan)
    nativo = lim.copy()
    if mod["modello"]["id"] == "arome" and "temperature_850hPa" in f:
        livelli = []
        for p in D.LIVELLI_AROME:
            kt, kr, kz = f"temperature_{p}hPa", f"relative_humidity_{p}hPa", f"geopotential_height_{p}hPa"
            if kt in f and kr in f and kz in f:
                tp = f[kt].astype(float)
                livelli.append((f[kz].astype(float), bulbo_umido_p(tp, D.rugiada(tp, f[kr].astype(float)), p)))
        lim = limite_da_profilo(tw, zz, livelli)
    manca = np.isnan(lim)
    lim[manca] = limite_da_superficie(tw[manca], zz[manca])
    # senza quota neve ne' profilo: dove precipita, la parte di neve al suolo dice da che parte
    # del terreno sta il limite (neve: limite sotto la cella; pioggia: sopra)
    P_, S_ = f.get("precipitation"), f.get("snowfall_water_equivalent")
    if manca.any() and P_ is not None and S_ is not None:
        P_, S_ = P_.astype(float), S_.astype(float)
        bagnato = manca & (P_ >= 0.2)
        fr = np.where(bagnato, S_ / np.maximum(P_, 1e-6), np.nan)
        neve, pioggia = bagnato & (fr >= 0.7), bagnato & (fr <= 0.3)
        lim[neve] = np.minimum(lim[neve], zz[neve])
        lim[pioggia] = np.maximum(lim[pioggia], zz[pioggia])
    p = f.get("precipitation")
    # limite "appoggiato" al terreno del modello: il modello dice solo che la neve arriva fino al suo suolo
    # (il RUC in quel caso da' la quota del suo terreno; altrove si ricade sulla stima da 2 m). Valori
    # nativi ben sotto il terreno (ICON-D2, C-LAEF li estrapolano) restano validi.
    sotto_affidabile = np.isfinite(nativo) & (nativo < zz - MARGINE_SUOLO)
    appoggiato = (lim < zz + MARGINE_SUOLO) & ~sotto_affidabile
    out = {"t": T, "tw": tw, "lim": lim, "appoggiato": appoggiato.astype(np.float32),
           "prec": np.clip(p.astype(float), 0, None) if p is not None else np.zeros(T.shape)}
    for p in LIVELLI_PROFILO:
        kt, kr, kz = f"temperature_{p}hPa", f"relative_humidity_{p}hPa", f"geopotential_height_{p}hPa"
        if kt in f and kr in f and kz in f:
            tp = f[kt].astype(float)
            out[f"pt_{p}"], out[f"pz_{p}"] = tp, f[kz].astype(float)
            out[f"pw_{p}"] = bulbo_umido_p(tp, D.rugiada(tp, f[kr].astype(float)), p)
    for liv in ("10m", "850hPa", "700hPa"):
        if f"wind_u_component_{liv}" in f and f"wind_v_component_{liv}" in f:
            out[f"u{liv}"], out[f"v{liv}"] = f[f"wind_u_component_{liv}"].astype(float), f[f"wind_v_component_{liv}"].astype(float)
        elif f"wind_speed_{liv}" in f and f"wind_direction_{liv}" in f:
            vel = f[f"wind_speed_{liv}"].astype(float)                 # nei file di Open-Meteo: m/s
            dirr = np.radians(f[f"wind_direction_{liv}"].astype(float))
            out[f"u{liv}"], out[f"v{liv}"] = -vel * np.sin(dirr), -vel * np.cos(dirr)
    return out


def neve_ora(d, P, N=NEVE):
    """cm di neve fresca in un'ora: d = terreno - limite (m), P = precipitazione (mm). Uguale a neve_layer.js."""
    d, P = np.asarray(d, float), np.nan_to_num(np.asarray(P, float))
    fs = np.clip((d + N["banda"]) / (2 * N["banda"]), 0, 1)
    dd = np.maximum(d, 0)
    slr = N["slr0"] + (N["slr1"] - N["slr0"]) * np.minimum(1, dd / N["d_slr"])
    e = N["eff0"] + (1 - N["eff0"]) * np.minimum(1, dd / N["d_eff"])
    v = P * fs * slr * e
    return np.where((P >= 0.05) & (d > -N["banda"]) & np.isfinite(d), v, 0.0)


def neve_per_ora(limite, prec, quota, fattore=None):
    """cm di neve fresca caduti in ogni ora. fattore: effetto del vento ora per ora (1 se assente)."""
    return neve_ora(quota - limite, prec) * (1.0 if fattore is None else np.asarray(fattore))


def cm_cumulati(per_ora, adesso):
    """Neve fresca accumulata da adesso fino a ogni ora (0 per le ore passate), come nella mappa."""
    return np.array([per_ora[adesso + 1:s_ + 1].sum() if s_ > adesso else 0.0 for s_ in range(len(per_ora))])


# ------------------------------------------------------------------ interpolazioni
class Interpolatore:
    """Dai punti nativi di un modello alla griglia comune (media pesata dei 4 punti piu' vicini)
    e alle stazioni (punti vicini e di quota simile, con correzione per la quota)."""

    def __init__(self, lat, lon, z):
        from scipy.spatial import cKDTree
        ok = ~(np.isnan(lat) | np.isnan(lon))
        self.sel = np.where(ok)[0]
        self.z = np.asarray(z, float)[self.sel]
        self.albero = cKDTree(km(lat[self.sel], lon[self.sel]))

    def verso(self, lat, lon, k=4, max_km=5.0):
        d, i = self.albero.query(km(lat, lon), k=k)
        w = 1.0 / (d + 0.3) ** 2
        w[d > max_km] = 0
        return i, w

    def applica(self, campo, i, w):
        v = np.asarray(campo, float)[self.sel][i]
        ww = np.where(np.isnan(v), 0, w)
        s = ww.sum(axis=1)
        return np.where(s > 0, (np.nan_to_num(v) * ww).sum(axis=1) / np.where(s > 0, s, 1), np.nan)

    def stazioni(self, lat, lon, quota, k=16, max_km=6.0):
        d, i = self.albero.query(km(lat, lon), k=k)
        dz = self.z[i] - np.asarray(quota, float)[:, None]
        w = np.exp(-(d / 2.0) ** 2) * (np.exp(-(dz / 150.0) ** 2) + 1e-3)
        w[(d > max_km) | np.isnan(dz)] = 0
        return i, w, dz

    def in_stazione(self, campo, i, w, dz, gradiente=0.0065):
        """Valore alla quota della stazione: ogni punto corretto col gradiente per la differenza di quota."""
        v = np.asarray(campo, float)[self.sel][i] + gradiente * dz
        ww = np.where(np.isnan(v), 0, w)
        s = ww.sum(axis=1)
        return np.where(s > 1e-4, (np.nan_to_num(v) * ww).sum(axis=1) / np.where(s > 0, s, 1), np.nan)


# ------------------------------------------------------------------ terreno: TPI e curva ipsometrica
QUOTE_IPSO = np.arange(-20, 4021, 40.0)


def analisi_terreno(dem):
    """Dal DEM fine: quota media di ogni cella comune, TPI per le stazioni e, per l'omotermia, la
    frazione di area sotto ogni quota in un intorno di circa 7 km (curva ipsometrica)."""
    if dem is None:
        return None
    lon_f, lat_f, q = dem
    g = D.GRIGLIA
    fy, fx = q.shape[0] // g["ny"], q.shape[1] // g["nx"]
    blocchi = q[:g["ny"] * fy, :g["nx"] * fx].reshape(g["ny"], fy, g["nx"], fx)
    media = blocchi.mean(axis=(1, 3))
    # conteggi dei punti sotto ogni quota, per cella, poi sommati sulle 3x3 celle vicine
    conta = np.empty((QUOTE_IPSO.size, g["ny"], g["nx"]), np.float32)
    for k, h in enumerate(QUOTE_IPSO):
        conta[k] = (blocchi < h).sum(axis=(1, 3))
    pad = np.pad(conta, ((0, 0), (1, 1), (1, 1)), mode="edge")
    vicini = sum(pad[:, 1 + a:1 + a + g["ny"], 1 + b:1 + b + g["nx"]] for a in (-1, 0, 1) for b in (-1, 0, 1))
    A = vicini / (9.0 * fy * fx)                                   # frazione di area sotto la quota h
    # integrale cumulato di A in quota (m): serve per il volume d'aria sotto il limite
    C = np.concatenate([np.zeros((1,) + A.shape[1:], np.float32),
                        np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(QUOTE_IPSO)[:, None, None], axis=0)])
    # fondovalle: quota sotto cui sta il 3% dell'area
    k3 = np.argmax(A >= 0.03, axis=0)
    fondo = QUOTE_IPSO[np.maximum(k3, 0)].astype(np.float32)
    return {"lon_f": lon_f, "lat_f": lat_f, "q": q, "media": media, "A": A, "C": C, "fondo": fondo}


def tpi_stazioni(ter, stazioni, raggio_km=1.5):
    if ter is None:
        return np.zeros(len(stazioni))
    lon_f, lat_f, q = ter["lon_f"], ter["lat_f"], ter["q"]
    dl, df = lon_f[1] - lon_f[0], lat_f[0] - lat_f[1]
    rx, ry = int(raggio_km / (abs(dl) * KM_X)), int(raggio_km / (abs(df) * KM_Y))
    out = np.zeros(len(stazioni))
    for j, s in enumerate(stazioni):
        c, r = int(round((s["lon"] - lon_f[0]) / dl)), int(round((lat_f[0] - s["lat"]) / df))
        if 0 <= r < q.shape[0] and 0 <= c < q.shape[1]:
            out[j] = s["quota"] - float(q[max(0, r - ry):r + ry + 1, max(0, c - rx):c + rx + 1].mean())
    return out


def integrale(ter, livello):
    """Integrale della curva ipsometrica fino alla quota 'livello' (array [ny, nx])."""
    x = np.clip((livello - QUOTE_IPSO[0]) / 40.0, 0, QUOTE_IPSO.size - 1.001)
    k = np.floor(x).astype(int)
    f = x - k
    Cv = ter["C"]
    ii, jj = np.indices(livello.shape)
    return Cv[k, ii, jj] * (1 - f) + Cv[k + 1, ii, jj] * f


def fattore_valle(ter, limite):
    """Rapporto tra la colonna d'aria su pianura e il volume d'aria realmente presente sotto il
    limite neve (fondovalle -> limite): 1 in pianura, 2-4 nelle valli strette."""
    zf = ter["fondo"]
    H = limite - zf
    volume = integrale(ter, np.maximum(limite, zf)) - integrale(ter, zf)
    F = np.where((H > 100) & (volume > 1), H / np.maximum(volume, 1), 1.0)
    return np.clip(F, 1.0, 4.0), H


# ------------------------------------------------------------------ campi, stazioni, modelli
def campiona(campo, lat, lon):
    """Valori di un campo [ora, y, x] della griglia comune nei punti (lat, lon): [ora, punto]."""
    g = D.GRIGLIA
    x = np.clip((np.asarray(lon) - g["lon0"]) / g["dlon"], 0, g["nx"] - 1.001)
    y = np.clip((g["lat_n"] - np.asarray(lat)) / g["dlat"], 0, g["ny"] - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    c = campo
    return (c[:, y0, x0] * (1 - fx) * (1 - fy) + c[:, y0, x0 + 1] * fx * (1 - fy) +
            c[:, y0 + 1, x0] * (1 - fx) * fy + c[:, y0 + 1, x0 + 1] * fx * fy)


def controllo_qualita(stazioni, A, scarto_max=5.0):
    """Toglie le temperature piu' lontane di 5 °C dalla mediana delle vicine (entro 25 km e 300 m di
    dislivello, riportate alla stessa quota): sensori guasti, schermi al sole, orari sbagliati."""
    n = len(stazioni)
    if n < 4:
        return A, 0
    from scipy.spatial import cKDTree
    xy = km([s_["lat"] for s_ in stazioni], [s_["lon"] for s_ in stazioni])
    z = np.array([s_["quota"] for s_ in stazioni], float)
    vicine = cKDTree(xy).query_ball_point(xy, 25.0)
    T = A["T"].copy()
    tolti = 0
    for j in range(n):
        vv = [i for i in vicine[j] if i != j and abs(z[i] - z[j]) <= 300]
        if len(vv) < 3:
            continue
        rif = T[:, vv] + 0.0065 * (z[vv] - z[j])[None, :]
        with np.errstate(all="ignore"):
            med = np.nanmedian(rif, axis=1)
            cnt = np.isfinite(rif).sum(axis=1)
        cattivo = (cnt >= 3) & np.isfinite(A["T"][:, j]) & (np.abs(A["T"][:, j] - med) > scarto_max)
        tolti += int(cattivo.sum())
        for k in ("T", "TW", "UR"):
            if k in A:
                A[k][cattivo, j] = np.nan
    return A, tolti


def stazioni_libere(stazioni, T, tpi, file_memoria):
    """Residuo di ogni stazione rispetto alle vicine (entro 25 km, dislivello entro 250 m, riportate
    alla stessa quota): le piu' calde sono quelle meno toccate da inversioni e laghi d'aria fredda.
    Il residuo medio si accumula di volta in volta in una media mobile (stazioni/rappresentativita.csv)."""
    n = len(stazioni)
    if n == 0:
        return np.zeros(0, bool), np.full(0, np.nan)
    from scipy.spatial import cKDTree
    xy = km([s["lat"] for s in stazioni], [s["lon"] for s in stazioni])
    z = np.array([s["quota"] for s in stazioni], float)
    vicine = cKDTree(xy).query_ball_point(xy, 25.0)
    residuo = np.full(n, np.nan)
    for j in range(n):
        vv = [i for i in vicine[j] if i != j and abs(z[i] - z[j]) <= 250]
        if len(vv) < 2:
            continue
        rif = T[:, vv] + 0.0065 * (z[vv] - z[j])[None, :]
        med = np.nanmedian(rif, axis=1) if np.isfinite(rif).any() else np.full(T.shape[0], np.nan)
        r = T[:, j] - med
        if np.isfinite(r).sum() >= 1:        # anche una sola ora (stazioni con poche letture, es. Meteo4)
            residuo[j] = np.nanmean(r)
    # media mobile tra un'esecuzione e l'altra
    memoria = {}
    if os.path.exists(file_memoria):
        with open(file_memoria, newline="", encoding="utf-8") as f:
            for riga in csv.DictReader(f, delimiter=";"):
                memoria[(riga["rete"], riga["codice"])] = (float(riga["residuo"]), int(riga["volte"]))
    media = np.full(n, np.nan)
    for j, s in enumerate(stazioni):
        vecchio = memoria.get((s["rete"], s["codice"]))
        if np.isfinite(residuo[j]):
            media[j] = residuo[j] if vecchio is None else 0.8 * vecchio[0] + 0.2 * residuo[j]
            memoria[(s["rete"], s["codice"])] = (media[j], (vecchio[1] if vecchio else 0) + 1)
        elif vecchio is not None:
            media[j] = vecchio[0]
    os.makedirs(os.path.dirname(file_memoria), exist_ok=True)
    with open(file_memoria + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["rete", "codice", "residuo", "volte"])
        for (rete, codice), (r, v) in sorted(memoria.items()):
            w.writerow([rete, codice, f"{r:.3f}", v])
    os.replace(file_memoria + ".part", file_memoria)
    libera = (np.nan_to_num(media, nan=-9) >= 0) & (tpi >= -20)
    libera |= np.isnan(media) & (tpi >= 0)                # isolate: decide la posizione (dorsale o pendio)
    if libera.sum() < 30:                                  # poche: si allarga alla meta' piu' calda
        ok = np.isfinite(media) & (tpi >= -40)
        if ok.any():
            libera |= ok & (media >= np.nanmedian(media[ok]))
    return libera, media


def _nucleo(xy_t, xy_s, sigma):
    """Pesi gaussiani [punto, stazione], nulli oltre 3 sigma."""
    d2 = ((xy_t[:, None, :].astype(np.float32) - xy_s[None, :, :].astype(np.float32)) ** 2).sum(-1)
    return np.where(d2 < (3 * sigma) ** 2, np.exp(-d2 / (2 * sigma ** 2)), 0.0).astype(np.float32)


def campo_errori(xy_staz, errori, xy_celle, raggio=RAGGIO_PESI_KM):
    """Errore medio e quadratico medio di un modello attorno a ogni cella, con un nucleo gaussiano
    e un ritorno ai valori di tutta la regione dove le stazioni sono poche."""
    ok = np.isfinite(errori).any(axis=0)
    if ok.sum() == 0:
        return None, None, np.nan, np.nan
    e = errori[:, ok]
    xs = xy_staz[ok]
    eb = np.nanmean(e, axis=0)                              # errore medio per stazione
    e2 = np.nanmean(e ** 2, axis=0)
    glob_b, glob_m = float(np.mean(eb)), float(np.mean(e2))
    d2 = ((xy_celle[:, None, :] - xs[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / raggio ** 2)
    peso_prior = 2.0                                        # come 2 stazioni vicine con l'errore di tutta la regione
    s = K.sum(1)
    bias = (K @ eb + peso_prior * glob_b) / (s + peso_prior)
    mse = (K @ e2 + peso_prior * glob_m) / (s + peso_prior)
    return bias, mse, glob_b, glob_m


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def codifica(a, passo, massimo=254):
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    out = np.full(a.shape, 255, np.uint8)
    out[ok] = np.clip(np.round(a[ok] / passo), 0, massimo).astype(np.uint8)
    return out


def dem_per_mappa(ter):
    """DEM di circa 450 m incluso nei dati, per quando i tasselli di quota non sono raggiungibili."""
    if ter is None:
        return None
    lon_f, lat_f, q = ter["lon_f"], ter["lat_f"], ter["q"]
    s = 3
    ny, nx = q.shape[0] // s, q.shape[1] // s
    m = q[:ny * s, :nx * s].reshape(ny, s, nx, s).mean(axis=(1, 3))
    return {"lon0": float(lon_f[:nx * s].reshape(nx, s).mean(1)[0]), "lat_n": float(lat_f[:ny * s].reshape(ny, s).mean(1)[0]),
            "dlon": float(abs(lon_f[1] - lon_f[0]) * s), "dlat": float(abs(lat_f[0] - lat_f[1]) * s), "nx": int(nx), "ny": int(ny),
            "quota": b64(np.round(m).astype("<i2"))}


def ora_testo(t):
    return t.astimezone(D.TZ).strftime("%a %d/%m %H:%M").replace("Mon", "lun").replace("Tue", "mar").replace(
        "Wed", "mer").replace("Thu", "gio").replace("Fri", "ven").replace("Sat", "sab").replace("Sun", "dom")


def carica_modello(m, ore, LAT, LON, modelli, per_modello, da_riprovare):
    try:
        _carica_modello(m, ore, LAT, LON, modelli, per_modello, da_riprovare)
    except Exception as err:                         # un modello difettoso non deve fermare tutto
        print(f"  {m['nome']:13s} scartato per un errore ({type(err).__name__}: {str(err)[:80]})")
        if m in modelli:
            modelli.remove(m)
        per_modello.pop(m["id"], None)


def _carica_modello(m, ore, LAT, LON, modelli, per_modello, da_riprovare):
    t1 = time.time()
    try:
        mod = D.scarica_dwd(m, ore) if m["fonte"] == "dwd" else D.scarica_om(m, ore)
    except Exception as err:
        if da_riprovare is not None:
            print(f"  {m['nome']:13s} non risponde ({type(err).__name__}), riprovo alla fine")
            da_riprovare.append(m)
        else:
            print(f"  {m['nome']:13s} non disponibile ({type(err).__name__}: {str(err)[:80]})")
        return
    if not mod["ore"]:
        print(f"  {m['nome']:13s} nessuna ora utile nella finestra")
        return
    if m["id"] == "icon_d2_ruc":
        try:
            D.storia_ruc(mod, ore, ore[ORE_INDIETRO])
        except Exception as err:
            print(f"  {m['nome']:13s} corse precedenti non disponibili ({type(err).__name__})")
        try:
            n_prof = D.profilo_ruc(mod, ore)
            print(f"  {m['nome']:13s} profilo verticale: " + (f"{n_prof} ore" if n_prof else "non disponibile"))
        except Exception as err:
            print(f"  {m['nome']:13s} profilo verticale non disponibile ({type(err).__name__})")

    interp = Interpolatore(mod["lat"], mod["lon"], mod["hsurf"])
    ig, wg = interp.verso(LAT.ravel(), LON.ravel())
    campi = {"lim": np.full((len(ore),) + LAT.shape, np.nan, np.float32),
             "appoggiato": np.zeros((len(ore),) + LAT.shape, np.float32),
             "prec": np.full((len(ore),) + LAT.shape, np.nan, np.float32)}
    nativi = {}
    for h, t in enumerate(ore):
        if t not in mod["ore"]:
            continue
        d = derivati(mod, t)
        nativi[t] = d
        d["t2"], d["tw2"] = d["t"], d["tw"]
        campi["lim"][h] = interp.applica(d["lim"], ig, wg).reshape(LAT.shape)
        campi["appoggiato"][h] = interp.applica(d["appoggiato"], ig, wg).reshape(LAT.shape)
        campi["prec"][h] = interp.applica(d["prec"], ig, wg).reshape(LAT.shape)
        for k in VENTI + (CAMPI_PROFILO if any(x.startswith("pt_") for x in d) else []):
            if k in d:
                campi.setdefault(k, np.full((len(ore),) + LAT.shape, np.nan, np.float32))[h] = interp.applica(d[k], ig, wg).reshape(LAT.shape)
    # limite delle corse usate per la verifica (RUC: previsioni fatte 3 ore prima)
    for t, f in (mod.get("verifica_campi") or {}).items():
        d = derivati({"modello": mod["modello"], "hsurf": mod["hsurf"], "ore": {t: f}}, t)
        campi.setdefault("lim_ver", {})[t] = (interp.applica(d["lim"], ig, wg).reshape(LAT.shape),
                                              interp.applica(d["appoggiato"], ig, wg).reshape(LAT.shape))
    mb = f", {mod['mb']:.1f} MB" if mod.get("mb") else ""
    extra = ""
    if mod.get("storia"):
        st_ = mod["storia"]
        parti = [f"+{st_['passato']} ore passate dalle corse precedenti", f"verifica su {st_['verifica']} ore a 3 h di anticipo"]
        if st_.get("precedenti"):
            parti.append(f"{st_['precedenti']} ore future mediate con le 2 corse precedenti")
        extra = " (" + ", ".join(parti) + ")"
    print(f"  {m['nome']:13s} corsa {ora_testo(mod['corsa'])}, {len(nativi)} ore{mb}, {time.time() - t1:.0f} s{extra}")
    modelli.append(m)
    if any(k.startswith("pt_") for k in campi):
        campi["hs"] = interp.applica(np.nan_to_num(mod["hsurf"]), ig, wg).reshape(LAT.shape)
    per_modello[m["id"]] = {"mod": mod, "interp": interp, "campi": campi, "nativi": nativi}


def _riempi_appoggiato(L, A):
    """Un campo [y, x]: dove il limite e' appoggiato al terreno del modello lo stima dalle zone vicine in cui
    e' sopra il terreno (circa 10 km, poi 30, poi 80), senza mai superare il valore del modello."""
    ok = np.isfinite(L)
    app = ok & (A > 0.5)
    if not app.any():
        return L, np.zeros(0)
    validi = np.where(ok & ~app, L, np.nan)
    stima = np.full(L.shape, np.nan)
    if np.isfinite(validi).sum() >= 10:
        for sigma in (5, 13, 35):
            stima = np.where(np.isfinite(stima), stima, _liscia(validi, sigma))
            if np.isfinite(stima[app]).all():
                break
    nuovo = np.where(app & np.isfinite(stima), np.minimum(L, stima), L)
    d = (L - nuovo)[app]
    return nuovo.astype(np.float32), d[d > 1]


def stima_sotto_suolo(modelli, per_modello):
    """Dove il limite di un modello e' appoggiato al suo terreno (la neve arriva al suolo del modello, che
    nelle valli e' piu' alto del fondovalle vero e sulle cime piu' basso) il limite vero sta piu' in basso.
    Senza questa stima il limite segue le montagne: alto sui passi, basso nelle valli."""
    righe = []
    for m in modelli:
        c = per_modello[m["id"]]["campi"]
        if "appoggiato" not in c:
            continue
        L, A = c["lim"], c["appoggiato"]
        cambi = []
        for h in range(L.shape[0]):
            L[h], d = _riempi_appoggiato(L[h], A[h])
            cambi.extend(d.tolist())
        for t, (Lv, Av) in list(c.get("lim_ver", {}).items()):
            c["lim_ver"][t] = (_riempi_appoggiato(Lv, Av)[0], Av)
        if cambi:
            righe.append(f"{m['nome']} {np.mean(A > 0.5):.0%} delle celle-ora, in media -{np.mean(cambi):.0f} m")
    if righe:
        print("  limite appoggiato al terreno del modello, stimato dalle zone vicine: " + "; ".join(righe))


def _liscia(a, celle):
    """Media gaussiana di un campo con buchi (NaN), per non far dipendere i pesi da una sola cella."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(a)
    num = gaussian_filter(np.where(ok, a, 0.0), celle, mode="nearest")
    den = gaussian_filter(ok.astype(float), celle, mode="nearest")
    return np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)


# ------------------------------------------------------------------ miscela, precipitazione, fusione
def miscela(stato, ids, per_modello, ore, t0):
    """Limite della miscela con pesi e distorsioni imparate per anticipo. Restituisce limite, precipitazione, disaccordo
    [ora, cella], pesi [modello, ora] e limite di ogni modello gia' senza distorsione."""
    nmod, nore = len(ids), len(ore)
    lim = np.stack([per_modello[k]["campi"]["lim"].reshape(nore, -1) for k in ids])
    prec = np.stack([per_modello[k]["campi"]["prec"].reshape(nore, -1) for k in ids])
    copre = np.isfinite(lim).mean(axis=2) > 0.5
    fine = [int(np.where(c)[0].max()) if c.any() else -1 for c in copre]
    # pesi al centro di ogni fascia di anticipo, poi interpolati: niente salti da un'ora all'altra
    centri = np.array([(a + b) / 2 for a, b in IM.FASCE])
    W_, B_ = zip(*[IM.pesi_modelli(stato, ids, int(c), breve=(MODELLO_RUC,))[:2] for c in centri])
    W_, B_ = np.array(W_), np.array(B_)
    N_ = lim.shape[2]
    misto, prec_m, spread = (np.full((nore, N_), np.nan, np.float32) for _ in range(3))
    pesi = np.zeros((nmod, nore), np.float32)
    pesi_c = np.zeros((nmod, nore, N_), np.float32)
    Lc = np.full(lim.shape, np.nan, np.float32)
    for h, t in enumerate(ore):
        ant = max(0.0, (t - t0).total_seconds() / 3600)
        w = np.array([np.interp(ant, centri, W_[:, i]) for i in range(nmod)])
        b = np.array([np.interp(ant, centri, B_[:, i]) for i in range(nmod)])
        w = w * np.array([1.0 if fine[i] >= nore - 1 else np.clip((fine[i] - h + 1) / ORE_USCITA, 0, 1) for i in range(nmod)])
        Lc[:, h] = lim[:, h] - (b / GAMMA_TW)[:, None]
        ok = np.isfinite(lim[:, h])
        ww = np.where(ok, w[:, None], 0.0)
        vuoti = (ww.sum(0) <= 0) & ok.any(0)
        ww = np.where(vuoti[None], ok.astype(float), ww)
        s = ww.sum(0)
        ww = ww / np.maximum(s, 1e-9)
        misto[h] = np.where(ok.any(0), (ww * np.nan_to_num(Lc[:, h])).sum(0), np.nan)
        okp = np.isfinite(prec[:, h])
        wp = np.where(okp, np.maximum(w, 1e-4)[:, None], 0.0)
        prec_m[h] = np.where(okp.any(0), (wp * np.nan_to_num(prec[:, h])).sum(0) / np.maximum(wp.sum(0), 1e-9), np.nan)
        dev = np.where(ok, Lc[:, h] - np.nan_to_num(misto[h])[None], 0)
        spread[h] = np.where(ok.sum(0) > 1, np.sqrt((ww * dev ** 2).sum(0)), np.nan)
        pesi_c[:, h] = ww
        pesi[:, h] = ww.mean(1)
    return misto, prec_m, spread, pesi_c, Lc


def precipitazione_osservata(prec_m, ore, t0, stazioni, A, ore_oss, xy_c, xy_s, raggio=12.0):
    """Nelle ore passate la precipitazione dei modelli si corregge con i pluviometri: conta per sapere quanta neve
    ha gia' fuso nell'aria delle valli e dove sta davvero precipitando."""
    P = np.nan_to_num(prec_m).copy()
    if not len(stazioni):
        return P, 0
    con = np.isfinite(A["P"]).any(0)
    if con.sum() < 5:
        return P, 0
    lat = np.array([s["lat"] for s in stazioni])[con]; lon = np.array([s["lon"] for s in stazioni])[con]
    W = _nucleo(xy_c, xy_s[con], raggio)
    ny, nx = D.GRIGLIA["ny"], D.GRIGLIA["nx"]
    for h, t in enumerate(ore):
        if t > t0 or t not in ore_oss:
            continue
        o = np.clip(A["P"][ore_oss.index(t)][con], 0, 40)
        ok = np.isfinite(o)
        if ok.sum() < 5:
            continue
        mod = campiona(P[h].reshape(1, ny, nx), lat, lon)[0]
        num = W[:, ok] @ (o - mod)[ok].astype(np.float32)
        den = W[:, ok].sum(1)
        P[h] = np.maximum(0, P[h] + num / (den + 0.7))
    return P, int(con.sum())


def togli_doppioni(stazioni, A, ultima, km_max=0.5, dz_max=40.0):
    """La lista Meteo4 ripubblica molte stazioni di Alto Adige e Meteotrentino. Nelle ore in cui tutte e due hanno il
    bulbo umido si tiene solo quella ufficiale; la copia resta quando l'ufficiale non ha il dato (rete ferma, niente
    umidita'). Restituisce il numero di stazioni con almeno una lettura doppia."""
    m4 = np.array([s["rete"] == "Meteo4" for s in stazioni])
    if not m4.any() or m4.all():
        return 0
    xy = km([s["lat"] for s in stazioni], [s["lon"] for s in stazioni])
    z = np.array([s["quota"] for s in stazioni], float)
    uff, doppie = np.where(~m4)[0], 0
    for j in np.where(m4)[0]:
        d = np.hypot(*(xy[uff] - xy[j]).T)
        i = uff[d.argmin()]
        if d.min() > km_max or abs(z[i] - z[j]) > dz_max:
            continue
        via_A = np.isfinite(A["TW"][:, i]) & np.isfinite(A["TW"][:, j])
        via_u = np.isfinite(ultima["TW"][:, j]) & (np.isfinite(ultima["TW"][:, i]) | np.isfinite(A["TW"][-1, i]))
        for var in ("T", "UR", "TW"):
            A[var][via_A, j] = np.nan
            ultima[var][via_u, j] = np.nan
        doppie += bool(via_A.any() or via_u.any())
    return doppie


def fusione_calcolata(ter, limite, prec):
    """Raffreddamento (°C) dell'aria di valle dovuto alla fusione, per la parte che i modelli non vedono: nelle valli
    la neve di tutta l'area fonde in un volume d'aria minore (fattore F). L'aria si rinnova in circa 6 ore."""
    k = 334000.0 / (1.2 * 1005.0)            # K*m per mm di precipitazione fusa
    nore = limite.shape[0]
    ny, nx = ter["fondo"].shape
    out = np.zeros_like(limite, dtype=np.float32)
    c = np.zeros(ny * nx)
    for h in range(nore):
        F, H = fattore_valle(ter, np.nan_to_num(limite[h], nan=-999).reshape(ny, nx))
        F, H, P = F.ravel(), H.ravel(), np.nan_to_num(prec[h])
        c = c * np.exp(-1.0 / TAU_FUSIONE) + np.where((H > 50) & (P > 0.1), (F - 1) * k * P / np.maximum(H, 300.0), 0.0)
        out[h] = np.minimum(c, FUSIONE_MAX)
    return out


def somma_mobile(P, ore_=6):
    c = np.concatenate([np.zeros((1,) + P.shape[1:]), np.cumsum(P, axis=0)])
    n = P.shape[0]
    return np.stack([c[h + 1] - c[max(0, h + 1 - ore_)] for h in range(n)]).astype(np.float32)


# ------------------------------------------------------------------ profilo dei modelli
def profili_modelli(ter, ore, ids, per_modello, pesi, misto):
    """Temperatura e bulbo umido [ora, quota, cella] dai modelli che danno il profilo verticale, spostati in quota in
    modo che il bulbo umido passi per +1,3 °C proprio al limite della miscela (che usa tutti i modelli)."""
    con = [i for i in ids if "hs" in per_modello[i]["campi"]]
    nore, N_ = misto.shape
    nq = AN.QUOTE.size
    T, TW = np.full((nore, nq, N_), np.nan, np.float32), np.full((nore, nq, N_), np.nan, np.float32)
    usati = set()
    for h in range(nore):
        pt, pw, w = [], [], []
        for i in con:
            c = per_modello[i]["campi"]
            liv = [p for p in LIVELLI_PROFILO if f"pt_{p}" in c and np.isfinite(c[f"pt_{p}"][h]).mean() > 0.5]
            if len(liv) < 3 or not np.isfinite(c["t2"][h]).any():
                continue
            zs = np.nan_to_num(c["hs"].ravel())
            zz = [c[f"pz_{p}"][h].ravel() for p in liv]
            pt.append(PR.profilo_su_quote([c[f"pt_{p}"][h].ravel() for p in liv], zz, c["t2"][h].ravel(), zs, 0.0060))
            pw.append(PR.profilo_su_quote([c[f"pw_{p}"][h].ravel() for p in liv], zz, c["tw2"][h].ravel(), zs, GAMMA_TW))
            w.append(max(float(pesi[ids.index(i), h]), 0.02))
            usati.add(i)
        L = misto[h]
        if pt:
            ww = np.array(w)[:, None, None]
            ok = np.stack([np.isfinite(x) for x in pw])
            s = (ww * ok).sum(0)
            t_ = np.where(s > 0, (ww * np.nan_to_num(np.stack(pt)) * ok).sum(0) / np.maximum(s, 1e-9), np.nan)
            w_ = np.where(s > 0, (ww * np.nan_to_num(np.stack(pw)) * ok).sum(0) / np.maximum(s, 1e-9), np.nan)
            t_, w_ = AN.completa_profilo(t_), AN.completa_profilo(w_)
            dz = np.clip(np.nan_to_num(L - AN.quota_soglia(w_, TW_NEVE)), -900, 900)
            dz = np.nan_to_num(_liscia(dz.reshape(ter["fondo"].shape), 1.0).ravel())
            T[h], TW[h] = AN.sposta_profilo(t_, dz), AN.sposta_profilo(w_, dz)
        else:                                                      # nessun profilo: gradiente umido attorno al limite
            TW[h] = TW_NEVE + GAMMA_TW * (np.nan_to_num(L, nan=1500.0)[None, :] - AN.QUOTE[:, None])
            T[h] = TW[h] + 0.2
    return T, TW, [i for i in con if i in usati]


# ------------------------------------------------------------------ letture delle stazioni e segnalazioni
def letture(t0, stazioni, A, ultima, ore_oss, P_cella, ore, cella_s):
    """Elenco delle letture usate per correggere il profilo: stazione, ora (rispetto a t0), bulbo umido, errore
    aggiuntivo. Ogni lettura conta all'ora in cui e' stata fatta davvero e una volta sola."""
    j_, o_, y_, e_ = [], [], [], []
    viste = set()

    def aggiungi(M, k, base, h_cella):
        tw, dt = M["TW"][k], M["DT"][k]
        for j in np.where(np.isfinite(tw))[0]:
            quando = round(base + float(dt[j]), 2)
            if (j, quando) in viste:
                continue
            viste.add((j, quando))
            p, ur = M["P"][k, j], M["UR"][k, j]
            pc = P_cella[h_cella, cella_s[j]]
            if np.nan_to_num(p) >= 0.2 or (pc >= 0.2 and (not np.isfinite(p) or p > 0)):
                extra = 0.0
            elif np.isfinite(ur) and ur >= 92:
                extra = 0.20
            else:                                                  # aria secca: il bulbo umido dice meno su dopo
                extra = 0.50
            if M["TW_stimato"][k, j]:
                extra = np.hypot(extra, 0.35)
            j_.append(j); o_.append(quando); y_.append(float(tw[j])); e_.append(extra)
    ora_vera = (D.adesso_utc() - t0).total_seconds() / 3600
    if ora_vera > 0.15:
        aggiungi(ultima, 0, ora_vera, ore.index(t0))
    for d in ORE_LETTURE:
        t = t0 - timedelta(hours=d)
        if t in ore_oss and t in ore:
            aggiungi(A, ore_oss.index(t), -float(d), ore.index(t))
    return np.array(j_, int), np.array(o_, float), np.array(y_, float), np.array(e_, float)


FENOMENI = {"neve": 1, "nevica": 1, "neve bagnata": 0.5, "mista": 0.5, "misto": 0.5, "nevischio": 0.5, "pioggia": 0, "piove": 0}


def leggi_segnalazioni(t0, stazioni, nome=None):
    """stazioni/segnalazioni.csv: cosa cade davvero in un posto, scritto a mano. Colonne: data_ora (ora italiana,
    2026-12-22 08:30); luogo; quota; fenomeno (neve, mista, pioggia); lat; lon; note. Senza lat e lon il luogo si cerca
    tra le localita' della mappa e i nomi delle stazioni."""
    nome = nome or os.path.join(D.CARTELLA_STAZIONI, "segnalazioni.csv")
    out = []
    if not os.path.exists(nome):
        return out
    with open(nome, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items() if isinstance(v, str) or v is None}
            if not r.get("data_ora") or r["data_ora"].startswith("#"):
                continue
            t = None
            for forma in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%d/%m/%y %H:%M", "%Y-%m-%dT%H:%M"):
                try:
                    t = datetime.strptime(r["data_ora"], forma).replace(tzinfo=D.TZ).astimezone(timezone.utc)
                    break
                except ValueError:
                    pass
            fen = FENOMENI.get(r.get("fenomeno", "").lower())
            if t is None or fen is None:
                print(f"  segnalazione non capita: {r}")
                continue
            lat, lon, q = D._numero(r.get("lat")), D._numero(r.get("lon")), D._numero(r.get("quota"))
            if lat is None or lon is None:
                luogo = r.get("luogo", "").lower()
                trovati = [(a, b, c) for n, a, b, c in LOCALITA if luogo and n.lower() == luogo] or \
                          [(s["lat"], s["lon"], s["quota"]) for s in stazioni if luogo and s["nome"].lower().startswith(luogo)]
                if not trovati:
                    print(f"  segnalazione senza posizione: «{r.get('luogo')}» non trovato, aggiungi lat e lon")
                    continue
                lat, lon = trovati[0][0], trovati[0][1]
                q = q if q is not None else trovati[0][2]
            if q is None or not (D.BBOX[0] <= lon <= D.BBOX[1] and D.BBOX[2] <= lat <= D.BBOX[3]):
                print(f"  segnalazione senza quota o fuori dalla mappa: {r.get('luogo')}")
                continue
            out.append({"t": t, "luogo": r.get("luogo", ""), "lat": lat, "lon": lon, "quota": float(q), "fase": fen,
                        "ore": (t - t0).total_seconds() / 3600, "peso": 1.0, "chiave": f"{r['data_ora']}|{r.get('luogo')}|{r.get('fenomeno')}"})
    return out


def neve_dai_sensori(t0, stazioni, A, ore_oss):
    """Fase osservata dai sensori di altezza neve: cresce di almeno 3 cm in 3 ore mentre precipita = neve; almeno 5 mm
    in 3 ore senza crescita, con bulbo umido poco sopra zero = non neve."""
    out = []
    for h in range(3, len(ore_oss)):
        t = ore_oss[h]
        d = (t - t0).total_seconds() / 3600
        if d < -6:
            continue
        dhs = A["HS"][h] - A["HS"][h - 3]
        p3 = np.nansum(A["P"][h - 2:h + 1], axis=0)
        for j in np.where(np.isfinite(dhs) & np.isfinite(A["TW"][h]))[0]:
            tw = float(A["TW"][h, j])
            neve = dhs[j] >= 3 and (p3[j] >= 1 or np.nan_to_num(A["UR"][h, j]) >= 92) and tw < 3
            no = p3[j] >= 5 and dhs[j] <= 0 and 0.3 <= tw <= 2.6
            if neve or no:
                s = stazioni[j]
                out.append({"t": t, "luogo": s["nome"], "lat": s["lat"], "lon": s["lon"], "quota": float(s["quota"]), "fase": 1 if neve else 0,
                            "ore": d - 1.5, "peso": 0.4, "tw": tw, "chiave": f"HS|{s['rete']}|{s['codice']}|{t:%Y%m%dT%H}"})
    return out


# ------------------------------------------------------------------ limite, fascia e margine dal profilo
def quote_dal_profilo(TW, P, soglia):
    """Limite neve e spessore della fascia mista sopra e sotto il limite [ora, cella]."""
    L, su, giu, _ = zip(*[AN.limite_neve(TW[h], P[h], soglia) for h in range(TW.shape[0])])
    lim = lambda x: np.clip(np.stack(x), FASCIA_MIN, FASCIA_MAX).astype(np.float32)
    return np.stack(L).astype(np.float32), lim(su), lim(giu)


def margine(an, stato, ore, t0, ter, xy_c, L, TW, spread, passo=3):
    """Margine di errore del limite (± m) e del bulbo umido (± °C): incertezza dell'analisi, che cresce lontano dalle
    stazioni, nelle valli e andando avanti nel tempo, piu' il disaccordo dei modelli; tarato con gli errori passati."""
    ny, nx = ter["fondo"].shape
    gi, gj = np.meshgrid(np.arange(0, ny, passo), np.arange(0, nx, passo), indexing="ij")
    c = (gi * nx + gj).ravel()
    fondo = ter["fondo"].ravel()[c].astype(float)
    nodi = [h for h, t in enumerate(ore) if (t - t0).total_seconds() / 3600 in (-6, -3, -1, 0, 1, 2, 4, 7, 11, 16, 24, 36)]
    S = np.zeros((len(nodi),) + gi.shape)
    for k, h in enumerate(nodi):
        z = np.clip(L[h][c], AN.QUOTE[0], AN.QUOTE[-1])
        z = np.maximum(z, fondo)                                   # sotto il fondovalle il limite non si misura
        v = AN.valle(ter, gi.ravel(), gj.ravel(), z, QUOTE_IPSO)
        _, var = an.punti(xy_c[c], z, fondo, v, np.full(c.size, (ore[h] - t0).total_seconds() / 3600), varianza=True)
        S[k] = np.sqrt(var).reshape(gi.shape)
    from scipy.ndimage import map_coordinates
    yy, xx = np.meshgrid(np.arange(ny) / passo, np.arange(nx) / passo, indexing="ij")
    Sf = np.stack([map_coordinates(s, [yy, xx], order=1, mode="nearest").ravel() for s in S])
    sig_t = np.zeros(L.shape, np.float32)
    for h in range(len(ore)):
        k = np.clip(np.searchsorted(nodi, h, side="right") - 1, 0, len(nodi) - 2)
        f = np.clip((h - nodi[k]) / max(nodi[k + 1] - nodi[k], 1), 0, 1)
        ant = max(1, int((ore[h] - t0).total_seconds() / 3600))
        dis = 0.5 * GAMMA_TW * np.nan_to_num(spread[h]) * min(1.0, max(0.25, ant / 12.0))
        sig_t[h] = np.sqrt((Sf[k] * (1 - f) + Sf[k + 1] * f) ** 2 + dis ** 2) * IM.fattore_margine(stato, ant)
    g = np.stack([AN.gradiente_al_limite(TW[h], L[h]) for h in range(len(ore))])
    g = np.maximum(g, 0.0027)
    return np.minimum(sig_t / g, 900).astype(np.float32), sig_t


# ------------------------------------------------------------------ esecuzione
def esegui(cartella=".", apri=True, adesso=None, ripasso=False):
    """adesso: ora (UTC) da simulare, per ripassare i giorni passati; ripasso=True: impara e archivia, senza mappa."""
    os.chdir(cartella)
    if adesso is not None:
        D.imposta_ora(adesso)
    t_inizio = time.time()
    t0 = D.adesso_utc().replace(minute=0, second=0, microsecond=0)
    ore = [t0 + timedelta(hours=h) for h in range(-ORE_INDIETRO, ORE_AVANTI + 1)]
    print(f"Ora di riferimento: {ora_testo(t0)} (ora italiana)\n")

    # 1. terreno
    print("1) Terreno")
    ter = analisi_terreno(D.carica_dem())
    if ter is None:
        raise RuntimeError("terreno non disponibile: il DEM serve per riconoscere le valli")
    LAT, LON = griglia_comune()
    nore, ny, nx = len(ore), LAT.shape[0], LAT.shape[1]
    N_ = ny * nx
    xy_c, fondo_c = km(LAT.ravel(), LON.ravel()), ter["fondo"].ravel().astype(float)

    # 2. modelli
    print("\n2) Modelli")
    modelli, per_modello, da_riprovare = [], {}, []
    for giro in (1, 2):
        lista = D.MODELLI if giro == 1 else da_riprovare
        if giro == 2 and lista:
            print("  nuovo tentativo per: " + ", ".join(m["nome"] for m in lista))
        for m in lista:
            if ripasso and m["fonte"] == "dwd":
                continue                                           # il DWD conserva solo le ultime 24 ore
            carica_modello(m, ore, LAT, LON, modelli, per_modello, da_riprovare if giro == 1 else None)
    modelli.sort(key=lambda m: D.MODELLI.index(m))
    if not modelli:
        raise RuntimeError("nessun modello disponibile")
    stima_sotto_suolo(modelli, per_modello)
    ids = [m["id"] for m in modelli]
    nmod = len(ids)

    # 3. stazioni
    print("\n3) Stazioni")
    ore_oss = [t0 - timedelta(hours=h) for h in range(ORE_OSSERVAZIONI - 1, -1, -1)]
    stazioni, A, ultima, _ = D.tutte_le_stazioni(ore_oss)
    dentro = [j for j, s in enumerate(stazioni) if LON[0, 0] <= s["lon"] <= LON[0, -1] and LAT[-1, 0] <= s["lat"] <= LAT[0, 0]]
    if len(dentro) < len(stazioni):
        stazioni = [stazioni[j] for j in dentro]
        A, ultima = ({k: v[:, dentro] for k, v in M.items()} for M in (A, ultima))
    A, scartati = controllo_qualita(stazioni, A)
    ultima, sc2 = controllo_qualita(stazioni, ultima)
    if scartati + sc2:
        print(f"  controllo di qualità: scartati {scartati + sc2} valori di temperatura troppo diversi dalle stazioni vicine")
    tpi = tpi_stazioni(ter, stazioni)
    libera, residuo = stazioni_libere(stazioni, A["T"], tpi, os.path.join(D.CARTELLA_STAZIONI, "rappresentativita.csv"))
    ns = len(stazioni)
    lat_s = np.array([s["lat"] for s in stazioni], float); lon_s = np.array([s["lon"] for s in stazioni], float)
    z_s = np.array([s["quota"] for s in stazioni], float)
    xy_s = km(lat_s, lon_s) if ns else np.zeros((0, 2))
    g = D.GRIGLIA
    iy_s = np.clip(np.round((g["lat_n"] - lat_s) / g["dlat"]), 0, ny - 1).astype(int)
    ix_s = np.clip(np.round((lon_s - g["lon0"]) / g["dlon"]), 0, nx - 1).astype(int)
    cella_s = iy_s * nx + ix_s
    v_s = AN.valle(ter, iy_s, ix_s, z_s, QUOTE_IPSO) if ns else np.zeros(0)
    con_dati = int((np.isfinite(ultima["T"][0]) | np.isfinite(A["T"][-1])).sum()) if ns else 0
    print(f"  {ns} stazioni, {con_dati} con un dato dell'ultima ora, {int(np.isfinite(A['P']).any(0).sum())} pluviometri, "
          f"{int((v_s > 0.6).sum())} in valle")

    if ns:
        n_dop = togli_doppioni(stazioni, A, ultima)
        if n_dop:
            print(f"  {n_dop} stazioni della rete Meteo4 sono copie di stazioni ufficiali: contano una volta sola")

    # 4. verifica delle previsioni passate e apprendimento
    print("\n4) Verifica delle previsioni passate")
    stato = IM.carica(D.CARTELLA_STAZIONI)
    verificate = IM.verifica(stato, t0, stazioni, v_s, A, ore_oss, cartella_stazioni=D.CARTELLA_STAZIONI)
    print(f"  {verificate} ore con precipitazione confrontate con le previsioni archiviate")
    ore_ver = [t for t in ore if t <= t0 and t in ore_oss]
    k_oss = {t: ore_oss.index(t) for t in ore_ver}
    mod_in_staz, tabella = {}, []
    oss_t = np.stack([A["T"][k_oss[t]] for t in ore_ver]) if ns else np.zeros((len(ore_ver), 0))
    for m in modelli:
        pm = per_modello[m["id"]]
        serie = np.full((len(ore_ver), ns), np.nan)
        if ns:
            i, w, dz = pm["interp"].stazioni(lat_s, lon_s, z_s)
            ver_t = pm["mod"].get("verifica_t")                    # RUC: previsioni fatte 3 ore prima
            for h, t in enumerate(ore_ver):
                if ver_t is not None:
                    if t in ver_t:
                        serie[h] = pm["interp"].in_stazione(ver_t[t], i, w, dz)
                elif t in pm["nativi"]:
                    serie[h] = pm["interp"].in_stazione(pm["nativi"][t]["t"], i, w, dz)
        mod_in_staz[m["id"]] = serie
        err = np.where(libera[None, :] if ns else True, serie - oss_t, np.nan)
        _, mse, gb, gm = campo_errori(xy_s, err, xy_c) if err.size else (None, None, np.nan, np.nan)
        pm["mse"] = mse
        tabella.append({"id": m["id"], "nome": m["nome"], "corsa": ora_testo(pm["mod"]["corsa"]),
                        "bias": None if not np.isfinite(gb) else round(gb, 2),
                        "rmse": None if not np.isfinite(gm) else round(float(np.sqrt(gm)), 2), "confronti": int(np.isfinite(err).sum())})

    # 5. miscela dei modelli
    print("\n5) Miscela dei modelli")
    misto, prec_m, spread, pesi_c, Lc = miscela(stato, ids, per_modello, ore, t0)
    pesi = pesi_c.mean(2)
    for r in tabella:
        k = ids.index(r["id"])
        r["peso"] = round(100 * float(pesi[k][[h for h, t in enumerate(ore) if t >= t0]].mean()))
        r["rmse_lim"], r["bias_lim"], r["prove"] = errore_imparato(stato, r["id"])
        print(f"  {r['nome']:13s} {r['corsa']:16s} peso {r['peso']:>3d}%   limite: errore tipico "
              + (f"± {r['rmse_lim']} m, medio {r['bias_lim']:+d} m" if r["rmse_lim"] else "non ancora misurato")
              + (f"   temperatura ultime ore: {r['bias']:+.1f} °C, tipico {r['rmse']:.1f}" if r["bias"] is not None else ""))
    prec_o, n_pluv = precipitazione_osservata(prec_m, ore, t0, stazioni, A, ore_oss, xy_c, xy_s)
    if n_pluv:
        k_ = [h for h, t in enumerate(ore) if t <= t0]
        print(f"  precipitazione delle ore passate corretta con {n_pluv} pluviometri: media "
              f"{np.nan_to_num(prec_m)[k_].mean():.2f} -> {prec_o[k_].mean():.2f} mm/h")
    prec_f = np.where(np.isfinite(prec_m), prec_o, np.nan).astype(np.float32)

    # 6. profilo dei modelli, aria di valle, correzione con le stazioni
    print("\n6) Profilo del bulbo umido: modelli + valli + stazioni")
    T_b, TW_b, con_profilo = profili_modelli(ter, ore, ids, per_modello, pesi, misto)
    print("  profilo verticale da: " + (", ".join(m["nome"] for m in modelli if m["id"] in con_profilo) or "nessun modello (gradiente standard)"))
    P6 = somma_mobile(prec_o, 6)
    C = fusione_calcolata(ter, misto, prec_o)
    V_c = AN.valle_celle(ter, QUOTE_IPSO)                          # [quota, cella]
    rel = np.array([(t - t0).total_seconds() / 3600 for t in ore])
    P_h = np.maximum(0.3, somma_mobile(prec_o, 3) / 3).astype(np.float32)
    P_h = np.stack([_liscia(p.reshape(ny, nx), 1.5).ravel() for p in P_h])

    def base_in(cella, z, quando):
        """Bulbo umido dei modelli nella cella, alla quota e all'ora indicate (interpolato tra le ore)."""
        x = np.clip(np.interp(quando, rel, np.arange(nore)), 0, nore - 1.001)
        h0 = x.astype(int); f = x - h0
        kq = np.clip((z - AN.QUOTE[0]) / 100.0, 0, AN.QUOTE.size - 1.001); q0 = kq.astype(int); fq = kq - q0
        a = TW_b[h0, q0, cella] * (1 - fq) + TW_b[h0, q0 + 1, cella] * fq
        b = TW_b[h0 + 1, q0, cella] * (1 - fq) + TW_b[h0 + 1, q0 + 1, cella] * fq
        return a * (1 - f) + b * f

    def cause_in(cella, v, quando):
        h_ = np.clip(np.round(np.interp(quando, rel, np.arange(nore))), 0, nore - 1).astype(int)
        return IM.cause(v, P6[h_, cella], C[h_, cella])

    jj, oo, tw_o, ee = letture(t0, stazioni, A, ultima, ore_oss, prec_o, ore, cella_s)
    y_grezzo = tw_o - base_in(cella_s[jj], z_s[jj], oo) if jj.size else np.zeros(0)
    fuori = np.abs(y_grezzo) > 9
    jj, oo, tw_o, ee, y_grezzo = (x[~fuori] for x in (jj, oo, tw_o, ee, y_grezzo))
    X = cause_in(cella_s[jj], v_s[jj], oo) if jj.size else np.zeros((0, 4))
    # 6a. impara quanto si raffreddano le valli, dalle letture nuove fatte mentre precipita
    limite_letto = IM._t(stato["ultima_lettura"]) if stato["ultima_lettura"] else t0 - timedelta(hours=7)
    nuove = (oo > (limite_letto - t0).total_seconds() / 3600 + 0.05) & (ee < 0.15)
    if nuove.sum() >= 40 and IM.impara_valle(stato, X[nuove], y_grezzo[nuove], IM.zona(lat_s[jj[nuove]], lon_s[jj[nuove]]), oo[nuove]):
        stato["ultima_lettura"] = t0.strftime("%Y-%m-%dT%H:%MZ")
        IM.segna_evento(stato, t0, 0)
    coef, sd = IM.coefficienti_valle(stato)
    # 6b. correzione con tutte le stazioni, nello spazio e nel tempo
    s_fondo = ter["fondo"][iy_s, ix_s].astype(float)
    an = AN.Analisi(xy_s, z_s, s_fondo, v_s, jj, oo, y_grezzo - X @ coef, ee)
    # 6c. segnalazioni e sensori di neve: se il profilo dice un'altra cosa, si corregge anche con quelle
    fasi = [f for f in leggi_segnalazioni(t0, stazioni) + (neve_dai_sensori(t0, stazioni, A, ore_oss) if ns else []) if -6.5 <= f["ore"] <= 1.0]
    soglia = IM.soglia_fase(stato)
    controllo = stato["fase"].setdefault("controllo", {"giuste": 0, "tutte": 0})
    viste = set(stato["fase"].get("viste", []))
    usate_fasi = []
    if fasi:
        fla, flo, fq = (np.array([f[k] for f in fasi], float) for k in ("lat", "lon", "quota"))
        fo = np.array([f["ore"] for f in fasi], float)
        fy = np.clip(np.round((g["lat_n"] - fla) / g["dlat"]), 0, ny - 1).astype(int)
        fx = np.clip(np.round((flo - g["lon0"]) / g["dlon"]), 0, nx - 1).astype(int)
        fc, fv, ff = fy * nx + fx, AN.valle(ter, fy, fx, fq, QUOTE_IPSO), ter["fondo"][fy, fx].astype(float)
        base_f = base_in(fc, fq, fo) + cause_in(fc, fv, fo) @ coef
        tw_a = base_f + an.punti(km(fla, flo), fq, ff, fv, fo)
        y_f, e_f, sel = [], [], []
        for k, f in enumerate(fasi):
            nuova = f["chiave"] not in viste
            if nuova:
                IM.aggiungi_fase(stato, f.get("tw", tw_a[k]), f["fase"], 0.3)      # una segnalazione da sola sposta pochissimo la soglia
                viste.add(f["chiave"])
                if f["fase"] != 0.5 and f["peso"] == 1.0:
                    controllo["tutte"] += 1
                    controllo["giuste"] += int((tw_a[k] < soglia) == (f["fase"] == 1))
            voluto = {1: min(tw_a[k], soglia - 0.3), 0: max(tw_a[k], soglia + 0.3), 0.5: soglia}[f["fase"]]
            if abs(voluto - tw_a[k]) > 0.05:
                y_f.append(voluto - base_f[k]); e_f.append(0.25 if f["peso"] == 1.0 else 0.45); sel.append(k)
        if sel:
            n0 = ns
            an = AN.Analisi(np.vstack([xy_s, km(fla[sel], flo[sel])]), np.concatenate([z_s, fq[sel]]), np.concatenate([s_fondo, ff[sel]]),
                            np.concatenate([v_s, fv[sel]]), np.concatenate([jj, n0 + np.arange(len(sel))]), np.concatenate([oo, fo[sel]]),
                            np.concatenate([y_grezzo - X @ coef, y_f]), np.concatenate([ee, e_f]))
        usate_fasi = [fasi[k] for k in sel]
        print(f"  {len(fasi)} osservazioni di fase (segnalazioni e altezza neve), {len(sel)} hanno corretto il profilo")
    stato["fase"]["viste"] = sorted(viste)[-600:]
    soglia = IM.soglia_fase(stato)
    if not an.vuota:
        print(f"  {an.y.size} letture di {an.st.size} stazioni; {len(an.scartate)} scartate perché incompatibili con le altre; "
              f"scarto tipico dai modelli {np.sqrt(np.mean(y_grezzo ** 2)):.1f} °C, dopo la correzione (stazione nascosta) {np.sqrt(np.mean(an.loo_res ** 2)):.1f} °C")
    print(IM.racconto(stato))

    # 6d. campi finali
    z_lim = np.nan_to_num(misto, nan=1500.0)
    sotto = np.clip((z_lim[:, None, :] + 150.0 - AN.QUOTE[None, :, None]) / 300.0, 0, 1).astype(np.float32)   # la fusione agisce sotto il limite
    e1, e5 = (1 - np.exp(-P6)).astype(np.float32), (1 - np.exp(-P6 / 5.0)).astype(np.float32)
    M_v = (V_c[None] * (float(coef[1]) * e1 + float(coef[2]) * e5)[:, None, :]
           + float(coef[3]) * V_c[None] * C[:, None, :] * sotto).astype(np.float32)
    k0 = ore.index(t0)
    inc = an.campo(xy_c, fondo_c, V_c, rel)
    inc_v = an.campo(xy_c, fondo_c, V_c, rel[:k0 + 1], solo_valle=True)
    libera_c = TW_b + np.float32(coef[0]) + inc                    # aria libera: modelli + correzione comune e di zona
    libera_c[:k0 + 1] -= inc_v
    if nore > k0 + 1:
        libera_c[k0 + 1:] -= an.campo(xy_c, fondo_c, V_c, rel[k0 + 1:], solo_valle=True)
    # fino ad adesso: valle prevista + stazioni; ore future: bilancio della valle, che parte dallo stato misurato adesso
    M = M_v + np.float32(coef[0])
    futuro_v = IM.bilancio_valle(M_v[k0] + inc_v[k0], libera_c[k0:], M_v[k0:], V_c)
    inc[k0 + 1:] = libera_c[k0 + 1:] + futuro_v - TW_b[k0 + 1:] - M[k0 + 1:]
    fid = np.array([1.0 if r <= 0 else float(np.interp(r, [(a + b) / 2 for a, b in IM.FASCE], [IM.fiducia(stato, (a + b) // 2) for a, b in IM.FASCE])) for r in rel])
    fid_ = fid[:, None, None].astype(np.float32)
    TW_f = TW_b + fid_ * (M + inc)
    T_f = np.maximum(T_b + fid_ * (M + inc), TW_f)
    L_b, _, _ = quote_dal_profilo(TW_b, P_h, soglia)
    L_v, _, _ = quote_dal_profilo(TW_b + fid_ * M, P_h, soglia)
    L_f, f_su, f_giu = quote_dal_profilo(TW_f, P_h, soglia)
    manca = ~np.isfinite(misto)
    for x in (L_b, L_v, L_f):
        x[manca] = np.nan
    incertezza, sig_t = margine(an, stato, ore, t0, ter, xy_c, np.nan_to_num(L_f, nan=1500.0), TW_f, spread)
    incertezza[manca] = np.nan
    bag = np.nan_to_num(prec_f) >= 0.3
    omo, ritocco = np.maximum(L_b - L_v, 0), L_f - np.where(L_b > L_v, L_v, L_b)
    if bag.any():
        print(f"  dove precipita: valli più fredde, limite abbassato in mediana di {np.nanmedian(omo[bag]):.0f} m (95%: {np.nanpercentile(omo[bag], 95):.0f} m); "
              f"stazioni {np.nanmedian(ritocco[bag]):+.0f} m in mediana")
        print(f"  fascia mista: da {np.median(f_giu[bag]):.0f} m sotto a {np.median(f_su[bag]):.0f} m sopra il limite")
    cl = lambda x: "alta" if x <= AFFIDABILITA[0] else ("media" if x <= AFFIDABILITA[1] else "bassa")
    for etich, hh in (("adesso", k0), ("+12 h", k0 + 12), (f"+{nore - 1 - k0} h", nore - 1)):
        v = incertezza[hh][np.isfinite(incertezza[hh])]
        if v.size:
            print(f"  affidabilità {etich:7s}: ± {np.median(v):.0f} m in mediana ({cl(np.median(v))})")

    # 7. archivio della previsione, da verificare nelle prossime ore
    if ns:
        in_staz = lambda F: np.stack([AN.leggi_profilo(F[h][:, cella_s], z_s) for h in range(nore)])
        s_b, s_mi, s_f = in_staz(TW_b), in_staz(M + inc), None
        s_f = s_b + fid[:, None] * s_mi
        IM.archivia(t0, stazioni, ids, ore, {
            "tw_mod": s_b[:, None, :] + GAMMA_TW * (np.stack([per_modello[i]["campi"]["lim"].reshape(nore, -1)[:, cella_s] for i in ids], 1) - misto[:, None, cella_s]),
            "tw_base": np.where(manca[:, cella_s], np.nan, s_b), "tw_piena": s_b + s_mi, "tw_fin": s_f, "l_fin": L_f[:, cella_s],
            "sig": sig_t[:, cella_s], "prec": prec_f[:, cella_s]})
    if not ripasso and stato["nato"] is None:
        stato["nato"] = t0.strftime("%Y-%m-%dT%H:%MZ")            # da qui in poi si impara dal vivo
    IM.salva(D.CARTELLA_STAZIONI, stato)
    uscita = {"ore": ore, "t0": t0, "misto": L_f.reshape(nore, ny, nx), "senza_correzioni": L_b.reshape(nore, ny, nx), "omo": omo.reshape(nore, ny, nx),
              "ritocco": ritocco.reshape(nore, ny, nx), "prec": prec_f.reshape(nore, ny, nx), "incertezza": incertezza.reshape(nore, ny, nx),
              "tabella": tabella, "stazioni": stazioni, "libera": libera, "stato": stato, "analisi": an, "TW": TW_f, "TW_b": TW_b}
    if ripasso:
        print(f"\nRipasso di {ora_testo(t0)} finito in {time.time() - t_inizio:.0f} s")
        return uscita

    # 8. vento: stau, sottovento, riparo
    print("\n7) Vento: stau, sottovento e riparo")
    L3, P3, O3, S3_, U3, R3 = (x.reshape(nore, ny, nx).astype(np.float32) for x in (L_f, prec_f, omo, spread, incertezza, ritocco))
    vento = effetti_vento(ter, ore, t0, LAT, LON, modelli, per_modello, prec_m.reshape(nore, ny, nx), stazioni, A, ore_oss, ore_ver)
    if vento is not None:
        vv = vento["verifica"]
        if vv["n"]:
            salva_verifica_pluviometri(vv, t0)
            print(f"  pluviometri, {vv['n']} confronti: osservati {vv['oss']:.0f} mm, modelli {vv['base']:.0f} mm; errore "
                  f"{vv['mae_base'] / vv['n']:.2f} mm/h senza vento, {vv['mae_corr'] / vv['n']:.2f} con il vento")
        fv, prove = IM.forza_vento(D.CARTELLA_STAZIONI)
        vento["fp"] = [1 + fv * (f - 1) for f in vento["fp"]]
        print(f"  correzione della precipitazione applicata al {100 * fv:.0f}%"
              + (" (finora non ha migliorato il confronto con i pluviometri)" if fv < 0.05 else ""))

    # 9. lame calde e gelicidio dallo stesso profilo
    fen = fenomeni(ore, t0, ter, T_f, TW_f, P3, con_profilo) if con_profilo else None
    if fen is not None:
        futuro = [h for h, t in enumerate(ore) if t >= t0]
        for k_, nome in ((3, "gelicidio"), (4, "gelicidio e granuli"), (5, "granuli di ghiaccio"), (2, "neve parzialmente fusa"), (1, "colonna vicina a 0 °C")):
            n_ = int((fen["cat"][futuro] == k_).any(axis=0).sum())
            if n_:
                print(f"  {nome}: possibile in {n_} celle (circa {n_ * 5} km²) nelle prossime ore")

    # 10. localita' ed esportazione
    print("\n8) Mappa")
    fascia = {"su": f_su.reshape(nore, ny, nx), "giu": f_giu.reshape(nore, ny, nx)}
    righe = tabella_localita(ore, t0, L3, O3, P3, ter, vento, fen, U3, fascia)
    mse = np.stack([per_modello[k]["mse"] if per_modello[k]["mse"] is not None else np.full(N_, np.nan) for k in ids])
    ok = np.isfinite(np.stack([per_modello[k]["campi"]["lim"] for k in ids]).reshape(nmod, nore, N_))
    pun = np.where(ok, np.nan_to_num(1 / np.maximum(mse, 0.05), nan=0.0)[:, None, :] + 1e-6, -1)
    migliore = np.where(ok.any(0), pun.argmax(0), 255).astype(np.uint8).reshape(nore, ny, nx)
    base = {"modo": "miscela", "id": None, "nome": None, "fine": None, "dopo": None, "sul_limite": True,
            "pesi_ora": [{modelli[i]["nome"]: round(100 * float(pesi[i, h])) for i in np.argsort(-pesi[:, h]) if pesi[i, h] >= 0.005} for h in range(nore)]}
    imparato = {"eventi": stato["eventi"], "ore_umide": stato["ore_umide"], "soglia": round(soglia, 2), "controllo": controllo,
                "valle_6mm": round(float(IM.cause(0.9, 6.0, 1.5) @ coef), 1), "fiducia": [round(100 * IM.fiducia(stato, (a + b) // 2)) for a, b in IM.FASCE],
                "fasce": IM.NOMI_FASCE, "registro": IM.riassunto_registro(D.CARTELLA_STAZIONI, t0),
                "letture": int(an.y.size) if not an.vuota else 0, "stazioni": int(an.st.size) if not an.vuota else 0,
                "segnalazioni": [{"luogo": f["luogo"], "lat": f["lat"], "lon": f["lon"], "fase": f["fase"], "ora": ora_testo(f["t"])} for f in usate_fasi if f["peso"] == 1.0]}
    dati = esporta(ore, t0, modelli, per_modello, L3, O3, P3, S3_, migliore, pesi_c.reshape(nmod, nore, ny, nx), stazioni, libera,
                   residuo, A, ore_oss, ore_ver, mod_in_staz, tabella, ter, righe, (), vento, fen, base, U3, fascia, R3, imparato, v_s)
    html = scrivi_html(dati)
    print(f"  {html}  ({os.path.getsize(html) / 1e6:.1f} MB)   tempo totale {time.time() - t_inizio:.0f} s")
    # quando sono previste le prossime precipitazioni: decide se aggiornare ogni ora
    with open(os.path.join(D.CARTELLA_STAZIONI, "stato.json"), "w", encoding="utf-8") as f:
        json.dump({"completo": t0.strftime("%Y-%m-%dT%H:%MZ"),
                   "precipita": [t.strftime("%Y-%m-%dT%H:%MZ") for h, t in enumerate(ore) if (np.nan_to_num(prec_f[h]) >= 0.3).mean() >= 0.03]}, f)
    D.pulisci_cache()
    if apri:
        try:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(html))
        except Exception:
            pass
    uscita.update({"localita": righe, "html": html, "base": base, "fascia": fascia})
    return uscita


def errore_imparato(stato, mid):
    """Errore tipico e medio (m) di un modello sul limite a breve anticipo, e quante prove indipendenti ci sono."""
    m = stato["modelli"]
    if mid not in m["ids"]:
        return None, None, 0
    i = m["ids"].index(mid)
    n = sum(m["n"][k][i][i] for k in (0, 1))
    if n < 2:
        return None, None, round(n, 1)
    s, q = sum(m["s"][k][i] for k in (0, 1)) / n, sum(m["q"][k][i][i] for k in (0, 1)) / n
    return round(float(np.sqrt(max(q, 0))) / GAMMA_TW), round(s / GAMMA_TW), round(n, 1)


def osserva(cartella="."):
    """Giro leggero, senza modelli: scarica le stazioni, verifica le previsioni archiviate e impara."""
    os.chdir(cartella)
    t0 = D.adesso_utc().replace(minute=0, second=0, microsecond=0)
    print(f"Solo osservazioni, {ora_testo(t0)}")
    ter = analisi_terreno(D.carica_dem())
    ore_oss = [t0 - timedelta(hours=h) for h in range(ORE_OSSERVAZIONI - 1, -1, -1)]
    stazioni, A, _, _ = D.tutte_le_stazioni(ore_oss)
    A, _ = controllo_qualita(stazioni, A)
    if ter is None or not stazioni:
        return 0
    g = D.GRIGLIA
    iy = np.clip(np.round((g["lat_n"] - np.array([s["lat"] for s in stazioni])) / g["dlat"]), 0, g["ny"] - 1).astype(int)
    ix = np.clip(np.round((np.array([s["lon"] for s in stazioni]) - g["lon0"]) / g["dlon"]), 0, g["nx"] - 1).astype(int)
    v_s = AN.valle(ter, iy, ix, np.array([s["quota"] for s in stazioni], float), QUOTE_IPSO)
    stato = IM.carica(D.CARTELLA_STAZIONI)
    n = IM.verifica(stato, t0, stazioni, v_s, A, ore_oss, cartella_stazioni=D.CARTELLA_STAZIONI)
    IM.salva(D.CARTELLA_STAZIONI, stato)
    print(f"  {n} ore con precipitazione verificate\n" + IM.racconto(stato))
    return n


def fenomeni(ore, t0, ter, T, TW, prec, con_profilo):
    """Lame calde, colonna vicina a 0 °C, gelicidio e granuli dal profilo finale: categoria per cella e ora."""
    nore, ny, nx = prec.shape
    fondo = ter["fondo"].ravel().astype(float)
    cat = np.zeros((nore, ny, nx), np.uint8)
    naso_t, naso_z, t_fondo = (np.full((nore, ny, nx), np.nan, np.float32) for _ in range(3))
    for h in range(nore):
        c_, nt, nz, tf, _ = PR.classifica(T[h], TW[h], fondo, prec[h].ravel())
        cat[h], naso_t[h], naso_z[h], t_fondo[h] = (x.reshape(ny, nx) for x in (c_, nt, nz, tf))
    return {"cat": cat, "naso_t": naso_t, "naso_z": naso_z, "t_fondo": t_fondo, "modelli": con_profilo, "info": {}}



# ------------------------------------------------------------------ vento ed esportazione
def effetti_vento(ter, ore, t0, LAT, LON, modelli, per_modello, prec_m, stazioni, A, ore_oss, ore_ver):
    """Venti miscelati alle varie quote, fattori di stau/sottovento e di riparo per blocchi di 6 ore,
    verifica con i pluviometri. Restituisce None senza terreno."""
    if ter is None:
        return None
    nore = len(ore)
    # venti miscelati sulla griglia comune (media dei modelli che li hanno)
    venti = {}
    for k in VENTI:
        pile = [per_modello[m["id"]]["campi"][k] for m in modelli if k in per_modello[m["id"]]["campi"]]
        if pile:
            with np.errstate(all="ignore"):
                venti[k] = np.nanmean(np.stack(pile), axis=0)
    if "u10m" not in venti:
        print("  nessun modello con il vento: effetti del vento non calcolati")
        return None
    g = V.griglia(ter)
    sx = V.indice_riparo(ter, D.CARTELLA_DEM)
    LON6, LAT6 = np.meshgrid(g["lon"], g["lat"])
    # vento a 10 m sulla griglia di 650 m: dal modello a 1 km (ICON-CH1) se c'e'
    fine = None
    if "icon_ch1" in per_modello and per_modello["icon_ch1"]["nativi"]:
        pm = per_modello["icon_ch1"]
        i6, w6 = pm["interp"].verso(LAT6.ravel(), LON6.ravel(), k=4, max_km=3.0)
        fine = (pm, i6, w6)
    blocchi, idx_blocco = [], np.zeros(nore, int)
    for b0 in range(0, nore, V.ORE_BLOCCO):
        hh = list(range(b0, min(nore, b0 + V.ORE_BLOCCO)))
        idx_blocco[hh] = len(blocchi)
        with np.errstate(all="ignore"):
            P = np.nanmean(prec_m[hh], axis=0)
        P6 = campiona(np.nan_to_num(P)[None], LAT6.ravel(), LON6.ravel())[0].reshape(LAT6.shape)
        uu, vv = [], []
        for h in hh:
            t = ore[h]
            if fine and t in fine[0]["nativi"] and "u10m" in fine[0]["nativi"][t]:
                d = fine[0]["nativi"][t]
                uu.append(fine[0]["interp"].applica(d["u10m"], fine[1], fine[2]))
                vv.append(fine[0]["interp"].applica(d["v10m"], fine[1], fine[2]))
            else:
                uu.append(campiona(np.nan_to_num(venti["u10m"][h])[None], LAT6.ravel(), LON6.ravel())[0])
                vv.append(campiona(np.nan_to_num(venti["v10m"][h])[None], LAT6.ravel(), LON6.ravel())[0])
        with np.errstate(all="ignore"):
            u10 = np.nan_to_num(np.nanmean(uu, axis=0)).reshape(LAT6.shape)
            v10 = np.nan_to_num(np.nanmean(vv, axis=0)).reshape(LAT6.shape)
        # vento in quota uniforme per il blocco: media 850-700 hPa pesata dove precipita
        Uq = Vq = 0.0
        if "u850hPa" in venti or "u700hPa" in venti:
            lv = [x for x in ("850hPa", "700hPa") if f"u{x}" in venti]
            with np.errstate(all="ignore"):
                uq = np.nanmean([np.nanmean(venti[f"u{x}"][hh], axis=0) for x in lv], axis=0)
                vq = np.nanmean([np.nanmean(venti[f"v{x}"][hh], axis=0) for x in lv], axis=0)
            pw = np.where(np.isfinite(P) & np.isfinite(uq), np.clip(np.nan_to_num(P), 0.05, None), 0)
            if pw.sum() > 0:
                Uq, Vq = float((np.nan_to_num(uq) * pw).sum() / pw.sum()), float((np.nan_to_num(vq) * pw).sum() / pw.sum())
        blocchi.append({"P": P6, "u10": u10, "v10": v10, "U": Uq, "V": Vq, "Uq": Uq, "Vq": Vq, "ore": hh})
    fp, fa = V.fattori(g, sx, blocchi)
    # verifica con i pluviometri (ore passate)
    ver = {"n": 0, "oss": 0.0, "base": 0.0, "corr": 0.0, "mae_base": 0.0, "mae_corr": 0.0, "sxy": 0.0, "sxx": 0.0}
    if len(stazioni):
        lat_s = np.array([s_["lat"] for s_ in stazioni]); lon_s = np.array([s_["lon"] for s_ in stazioni])
        Pb = campiona(np.nan_to_num(prec_m), lat_s, lon_s)
        for h, t in enumerate(ore):
            if t not in ore_ver:
                continue
            oss = A["P"][ore_oss.index(t)]
            f = V.campiona_650(g, fp[idx_blocco[h]], lat_s, lon_s)
            ok = np.isfinite(oss) & ((oss > 0) | (Pb[h] > 0.1))
            base, corr = Pb[h][ok], (Pb[h] * f)[ok]
            o = oss[ok]
            ver["n"] += int(ok.sum()); ver["oss"] += float(o.sum()); ver["base"] += float(base.sum()); ver["corr"] += float(corr.sum())
            ver["mae_base"] += float(np.abs(o - base).sum()); ver["mae_corr"] += float(np.abs(o - corr).sum())
            ver["sxy"] += float(((o - base) * (corr - base)).sum()); ver["sxx"] += float(((corr - base) ** 2).sum())
    return {"g": g, "fp": fp, "fa": fa, "idx_blocco": idx_blocco, "venti": venti, "blocchi": blocchi, "verifica": ver}


def fattore_vento_punto(vento, lat, lon, nore):
    """Effetto del vento sulla neve fresca in un punto, ora per ora (precipitazione x accumulo)."""
    if vento is None:
        return None
    f = [float(V.campiona_650(vento["g"], vento["fp"][b] * vento["fa"][b], lat, lon)) for b in range(len(vento["fp"]))]
    return np.array([f[vento["idx_blocco"][h]] for h in range(nore)])


def salva_verifica_pluviometri(ver, t0):
    """Una riga per esecuzione in stazioni/verifica_pluviometri.csv: servira' a tarare A_BASSI."""
    nome = os.path.join(D.CARTELLA_STAZIONI, "verifica_pluviometri.csv")
    nuovo = not os.path.exists(nome)
    os.makedirs(D.CARTELLA_STAZIONI, exist_ok=True)
    with open(nome, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        if nuovo:
            w.writerow(["ora_utc", "confronti", "oss_mm", "modelli_mm", "corretta_mm", "err_modelli", "err_corretta", "sxy", "sxx"])
        w.writerow([t0.strftime("%Y-%m-%dT%H:%MZ"), ver["n"], f"{ver['oss']:.1f}", f"{ver['base']:.1f}", f"{ver['corr']:.1f}",
                    f"{ver['mae_base']:.1f}", f"{ver['mae_corr']:.1f}", f"{ver['sxy']:.2f}", f"{ver['sxx']:.2f}"])


def tabella_localita(ore, t0, misto, omo, prec, ter, vento=None, fen=None, incertezza=None, fascia=None):
    g = D.GRIGLIA
    righe = []
    for nome, la, lo, q in LOCALITA:
        x, y = (lo - g["lon0"]) / g["dlon"], (g["lat_n"] - la) / g["dlat"]
        if not (0 <= x <= g["nx"] - 1 and 0 <= y <= g["ny"] - 1):
            continue
        x0, y0 = min(int(x), g["nx"] - 2), min(int(y), g["ny"] - 2)
        fx, fy = x - x0, y - y0

        def val(a):
            v = np.array([a[:, y0, x0], a[:, y0, x0 + 1], a[:, y0 + 1, x0], a[:, y0 + 1, x0 + 1]])
            w = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])[:, None]
            ok = np.isfinite(v)
            return np.where(ok.any(0), (np.nan_to_num(v) * w * ok).sum(0) / np.maximum((w * ok).sum(0), 1e-9), np.nan)
        Lq, Pq = val(misto), val(prec)
        righe.append({"nome": nome, "lat": la, "lon": lo, "quota": q, "limite": Lq, "omo": val(omo), "prec": Pq,
                      "cm_ora": neve_per_ora(Lq, Pq, q, fattore_vento_punto(vento, la, lo, len(ore)))})
        righe[-1]["cm"] = cm_cumulati(righe[-1]["cm_ora"], ore.index(t0))
        righe[-1]["fen"] = fen["cat"][:, int(round(y)), int(round(x))].astype(int) if fen is not None else np.zeros(len(ore), int)
        righe[-1]["incertezza"] = val(incertezza) if incertezza is not None else np.full(len(ore), np.nan)
        righe[-1]["fascia_su"] = val(fascia["su"]) if fascia is not None else np.full(len(ore), np.nan)
        righe[-1]["fascia_giu"] = val(fascia["giu"]) if fascia is not None else np.full(len(ore), np.nan)
    return righe


def esporta(ore, t0, modelli, per_modello, misto, omo, prec, spread, migliore, pesi_ora, stazioni, libera, residuo, A,
            ore_oss, ore_ver, mod_in_staz, tabella, ter, righe, omo_staz=(), vento=None, fen=None, base=None, incertezza=None, fascia=None, ritocco=None, imparato=None, v_s=None):
    g = D.GRIGLIA
    campi_lim = {"misto": b64(codifica(misto, 20))}
    for m in modelli:
        campi_lim[m["id"]] = b64(codifica(per_modello[m["id"]]["campi"]["lim"], 20))
    # pesi su una griglia piu' rada (ogni 3 celle)
    s = 3
    pesi = {m["id"]: b64(np.clip(np.round(100 * pesi_ora[i][:, ::s, ::s]), 0, 100).astype(np.uint8)) for i, m in enumerate(modelli)}
    gp = {"lon0": g["lon0"], "lat_n": g["lat_n"], "dlon": g["dlon"] * s, "dlat": g["dlat"] * s,
          "nx": len(range(0, g["nx"], s)), "ny": len(range(0, g["ny"], s))}
    # osservazioni alle ore della mappa
    idx_ore = [h for h, t in enumerate(ore) if t in ore_oss]

    def lista(a):
        return [None if not np.isfinite(v) else round(float(v), 1) for v in a]
    oss = {"ore": idx_ore, "t": [], "tw": [], "mod": {m["id"]: [] for m in modelli}}
    for h in idx_ore:
        k = ore_oss.index(ore[h])
        oss["t"].append(lista(A["T"][k]))
        oss["tw"].append(lista(A["TW"][k]))
        oss.setdefault("tw_stimato", []).append([int(b) for b in A.get("TW_stimato", np.zeros_like(A["TW"], bool))[k]])
        for m in modelli:
            serie = mod_in_staz[m["id"]]
            kk = ore_ver.index(ore[h]) if ore[h] in ore_ver else None
            oss["mod"][m["id"]].append(lista(serie[kk]) if kk is not None else [None] * len(stazioni))
    dati = {
        "versione": 2, "creato": D.adesso_utc().strftime("%Y-%m-%dT%H:%MZ"),
        "riferimento": t0.strftime("%Y-%m-%dT%H:%MZ"), "riferimento_testo": ora_testo(t0),
        "griglia": {k: g[k] for k in ("lon0", "lat_n", "dlon", "dlat", "nx", "ny")},
        "ore": [{"utc": t.strftime("%Y-%m-%dT%H:%MZ"), "testo": ora_testo(t),
                 "nota": "passato (confrontato con le stazioni)" if t < t0 else ("adesso" if t == t0 else f"+{int((t - t0).total_seconds() // 3600)} h")}
                for t in ore],
        "indice_adesso": ore.index(t0),
        "modelli": [{"id": m["id"], "nome": m["nome"], "colore": m["colore"], "risoluzione": m["risoluzione"],
                     "corsa_testo": ora_testo(per_modello[m["id"]]["mod"]["corsa"]), "sfidante": bool(m.get("sfidante"))}
                    for m in modelli],
        "base": base or {"modo": "miscela", "id": None, "nome": None},
        "campi": {"lim": campi_lim, "omo": b64(codifica(omo, 10)),
                  "ritocco": b64(codifica(ritocco + 1270, 10)) if ritocco is not None else None, "prec": b64(codifica(prec, 0.1)),
                  "spread": b64(codifica(spread, 20)), "migliore": b64(migliore), "pesi": pesi,
                  "incertezza": b64(codifica(incertezza, 10)) if incertezza is not None else None,
                  "fascia_su": b64(codifica(fascia["su"], 10)) if fascia is not None else None,
                  "fascia_giu": b64(codifica(fascia["giu"], 10)) if fascia is not None else None},
        "affidabilita": {"alta": AFFIDABILITA[0], "media": AFFIDABILITA[1]},
        "griglia_pesi": gp,
        "dem": dem_per_mappa(ter),
        "stazioni": [{"rete": s_["rete"], "codice": s_["codice"], "nome": s_["nome"], "lat": round(s_["lat"], 5),
                      "lon": round(s_["lon"], 5), "quota": int(round(s_["quota"])), "libera": bool(libera[j]),
                      "fondovalle": bool(v_s is not None and v_s[j] > 0.6),
                      "residuo": None if not np.isfinite(residuo[j]) else round(float(residuo[j]), 2)}
                     for j, s_ in enumerate(stazioni)],
        "oss": oss,
        "verifica": {"modelli": {r["id"]: r for r in tabella}, "ore": len(ore_ver),
                     "nota": (f"Temperatura: ultime {len(ore_ver)} ore contro {int(libera.sum())} stazioni di libera atmosfera. Limite: "
                              f"errore tipico (e medio) misurato nelle previsioni passate, sotto precipitazione. Il peso nasce "
                              f"da questi errori e da quanto i modelli sbagliano insieme."),
                     "sul_limite": bool(base.get("sul_limite")) if base else False},
        "imparato": imparato,
        "sottotitolo": f"Veneto e Trentino-Alto Adige · elaborato {ora_testo(D.adesso_utc())}",
        "crediti": "Modelli: DWD (ICON-D2, ICON-D2-RUC), MeteoSvizzera (ICON-CH1), ItaliaMeteo-ARPAE (ICON-2I), "
                   "Météo-France (AROME), GeoSphere Austria (C-LAEF), via Open-Meteo dove indicato. Stazioni: Meteotrentino, "
                   "Provincia di Bolzano (CC0), ARPAV (CC BY 4.0), rete Meteo4 (meteo4.com). Terreno: Copernicus DEM, tasselli Terrarium (AWS). "
                   "Elaborazione sperimentale, non un servizio ufficiale.",
        "localita": [{"nome": r["nome"], "lat": r["lat"], "lon": r["lon"], "quota": r["quota"],
                      "limite": lista(r["limite"]), "omo": lista(r["omo"]), "prec": lista(r["prec"]), "cm": lista(r["cm"]),
                      "cm_ora": [round(float(v), 2) for v in r["cm_ora"]], "fen": [int(v) for v in r["fen"]],
                      "incertezza": lista(r["incertezza"]), "fascia_su": lista(r["fascia_su"]),
                      "fascia_giu": lista(r["fascia_giu"])} for r in righe],
        "fen": esporta_fenomeni(fen),
        "oro": esporta_oro(vento),
        "vento": esporta_venti(vento, len(ore)),
        "parametri": {"neve": NEVE, "tw_neve": TW_NEVE},
    }
    os.makedirs(CARTELLA_USCITE, exist_ok=True)
    with open(os.path.join(CARTELLA_USCITE, "neve_dati.json"), "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, separators=(",", ":"))
    os.makedirs(os.path.join(CARTELLA_USCITE, "archivio"), exist_ok=True)
    arch = os.path.join(CARTELLA_USCITE, "archivio", f"neve_dati_{t0:%Y%m%dT%H}.json")
    with open(arch, "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, separators=(",", ":"))
    return dati


def esporta_fenomeni(fen):
    if fen is None:
        return None

    def i8(a, scala):
        o = np.full(a.shape, -128, np.int8)
        ok = np.isfinite(a)
        o[ok] = np.clip(np.round(a[ok] * scala), -127, 127).astype(np.int8)
        return b64(o)
    return {"cat": b64(fen["cat"]), "naso_t": i8(fen["naso_t"], 10), "naso_z": b64(codifica(fen["naso_z"], 20)),
            "t_fondo": i8(fen["t_fondo"], 10), "nomi": {str(k): v for k, v in PR.NOMI.items() if k},
            "modelli": fen["modelli"]}


def esporta_oro(vento):
    if vento is None:
        return None
    g = vento["g"]
    def u8(f):
        return b64(np.clip(np.round(f * 100), 0, 254).astype(np.uint8))
    return {"griglia": {"lon0": float(g["lon"][0]), "lat_n": float(g["lat"][0]), "dlon": float(g["lon"][1] - g["lon"][0]),
                        "dlat": float(g["lat"][0] - g["lat"][1]), "nx": int(g["nx"]), "ny": int(g["ny"])},
            "ore_blocco": V.ORE_BLOCCO, "fp": [u8(f) for f in vento["fp"]], "fa": [u8(f) for f in vento["fa"]]}


def esporta_venti(vento, nore, passo=4):
    """Venti miscelati per le frecce: griglia comune ogni 4 celle (circa 9 km), m/s interi."""
    if vento is None:
        return None
    g = D.GRIGLIA
    out = {"griglia": {"lon0": g["lon0"], "lat_n": g["lat_n"], "dlon": g["dlon"] * passo, "dlat": g["dlat"] * passo,
                       "nx": len(range(0, g["nx"], passo)), "ny": len(range(0, g["ny"], passo))}, "livelli": []}
    nomi = {"10m": "10 m dal suolo", "850hPa": "850 hPa (circa 1500 m)", "700hPa": "700 hPa (circa 3000 m)"}
    for liv in ("10m", "850hPa", "700hPa"):
        if f"u{liv}" not in vento["venti"]:
            continue
        def i8(a):
            a = a[:, ::passo, ::passo]
            o = np.full(a.shape, -128, np.int8)
            ok = np.isfinite(a)
            o[ok] = np.clip(np.round(a[ok]), -127, 127).astype(np.int8)
            return b64(o)
        out["livelli"].append({"id": liv, "nome": nomi[liv], "u": i8(vento["venti"][f"u{liv}"]), "v": i8(vento["venti"][f"v{liv}"])})
    return out


def scrivi_html(dati, nome=None):
    qui = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(qui, "neve_layer.js"), encoding="utf-8") as f:
        libreria = f.read()
    with open(os.path.join(qui, "mappa_template.html"), encoding="utf-8") as f:
        pagina = f.read()
    js = json.dumps(dati, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    pagina = pagina.replace("/*__LIBRERIA__*/", libreria).replace("/*__DATI__*/null", js)
    nome = nome or os.path.join(CARTELLA_USCITE, "neve_nord_italia.html")
    os.makedirs(os.path.dirname(nome), exist_ok=True)
    with open(nome, "w", encoding="utf-8") as f:
        f.write(pagina)
    # copia della libreria per un'eventuale integrazione in un'altra mappa
    with open(os.path.join(CARTELLA_USCITE, "neve_layer.js"), "w", encoding="utf-8") as f:
        f.write(libreria)
    return nome


if __name__ == "__main__":
    esegui(os.path.dirname(os.path.abspath(__file__)))
