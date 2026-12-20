"""
neve_nord_italia.py - limite neve per Veneto e Trentino-Alto Adige da sei modelli ad alta risoluzione,
pesati e corretti con le stazioni di "libera atmosfera", con il limite misurato dalle stazioni mentre
precipita, la stima dell'omotermia nelle valli e la fascia mista tra pioggia e neve.

Cosa fa, in ordine:
  1. scarica i modelli (ICON-D2-RUC e ICON-D2 dal DWD; ICON-CH1, ICON-2I, AROME 2,5 km e C-LAEF dai
     file a griglia di Open-Meteo) e calcola per ognuno il limite della neve (quota dove il
     bulbo umido vale +1,3 °C);
  2. scarica le osservazioni di Meteotrentino, Alto Adige, ARPAV e della rete Meteo4 e sceglie le
     stazioni di libera atmosfera (le piu' calde delle vicine a parita' di quota, fuori dalle conche);
  3. confronta ogni modello con queste stazioni nelle ultime ore (previsioni fatte con lo stesso anticipo);
  4. misura il limite neve con le stazioni mentre precipita (retta bulbo umido - quota delle stazioni
     vicine) e verifica i modelli anche sul limite; mescola i modelli dando piu' peso, zona per zona, a
     chi sbaglia meno nelle ultime ore e negli ultimi giorni (il RUC ha un vantaggio nelle prime ore);
     sposta la miscela verso il limite misurato e stima l'affidabilita' (± metri) e la fascia mista;
  5. stima quanto l'omotermia da fusione abbassa ancora il limite nelle valli strette quando
     precipita forte (effetto che i modelli sottostimano);
  6. aggiunge gli effetti del vento sulla neve e i segnali di lame calde e gelicidio;
  7. scrive la mappa interattiva in uscite/ e i dati per un'eventuale integrazione in Meteo4.

Si usa dal notebook neve_nord_italia.ipynb.
"""
import base64
import csv
import json
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np

import nni_dati as D
import nni_profili as PR
import nni_vento as V

# ------------------------------------------------------------------ impostazioni
ORE_INDIETRO = 6          # ore passate confrontate con le stazioni (e mostrate sulla mappa)
ORE_AVANTI = 36           # ore di previsione
ORE_OSSERVAZIONI = 24     # ore di osservazioni usate per riconoscere le stazioni di libera atmosfera
TAU_PESI = 12.0           # ore: dopo circa 12 ore i pesi dei modelli tornano quasi uguali
PESO_MAX = 0.5            # nessun modello puo' pesare piu' della meta'

TW_NEVE = 1.3             # bulbo umido (°C) che separa neve e pioggia
TW_SOLO_NEVE = 0.5        # sotto: solo neve (bordo alto della fascia mista)
TW_PIOGGIA = 2.0          # sopra: solo pioggia (bordo basso della fascia mista)
FASCIA_MIN, FASCIA_MAX = 40.0, 800.0      # m: spessore di ciascuna meta' della fascia
GAMMA_TW = 0.0055         # gradiente del bulbo umido in aria satura (°C/m)
RAGGIO_PESI_KM = 30.0     # raggio entro cui una stazione influenza i pesi
MODELLO_RUC = "icon_d2_ruc"
VANTAGGIO_RUC = 0.5       # nelle prime ore il RUC (che riparte ogni ora dalle osservazioni) pesa fino al 50% in piu'
ORE_USCITA = 6            # ore in cui un modello che finisce prima della finestra esce gradualmente dalla miscela
MIN_CONFRONTI_LIMITE = 3000  # confronti sul limite (celle-ora pesate, ultimi giorni; almeno 2 esecuzioni) per usarlo nei pesi
FORZA_CORREZIONE = 0.5    # quanta parte dell'errore a 2 m (stazioni di libera atmosfera) passa al limite
CORREZIONE_MAX = 150.0    # correzione massima del limite con le stazioni (m)
TAU_CORREZIONE = 6.0      # ore: la correzione con le stazioni si spegne in circa 6 ore
AFFIDABILITA = (120.0, 250.0)     # ± m: fino a 120 alta, fino a 250 media, oltre bassa
OMO_MOLTIPLICATORE = (0.5, 1.5)   # quanto le stazioni di fondovalle possono cambiare l'omotermia calcolata
SIGMA_OSS_KM = 15.0       # raggio delle zone in cui le stazioni misurano il limite
Q_OSS_MAX = 0.8           # quanto, al massimo, il limite misurato sposta la mappa nelle ore passate
TAU_MEMORIA = 36.0        # ore: memoria della verifica dei modelli (le esecuzioni di 2-3 giorni fa contano ancora)
RITOCCO_SIGMA_KM = 6.0    # raggio del ritocco finale attorno a ogni stazione
RITOCCO_MAX = 400.0       # m: spostamento massimo del ritocco finale
RITOCCO_DIST_MAX = 500.0  # m: estrapolazione massima del limite dalla quota della stazione
RITOCCO_VICINANZA = 600.0 # m: si usano le stazioni la cui quota e' entro 600 m dal limite della mappa
RITOCCO_SCALA = 250.0     # m: peso exp(-|quota stazione - limite| / 250 m)
GAMMA_MIN = 0.003         # °C/m: gradiente minimo del bulbo umido (colonna quasi isoterma)
OMO_MAX = 700.0           # m: abbassamento massimo per omotermia (oltre, meglio fidarsi delle stazioni)
MARGINE_SUOLO = 40.0      # m: limite entro 40 m dal terreno del modello = "la neve arriva al suolo del modello"
COEFF_OMOTERMIA = 0.6     # quota dell'effetto volume non gia' compresa nei modelli (da tarare sugli eventi)
TAU_OMOTERMIA = 3.0       # ore: rinnovo dell'aria della valle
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


def omotermia(ter, limiti, prec, coeff=None, dt_ore=1.0):
    """Abbassamento ulteriore del limite (m) per l'effetto volume nelle valli, ora per ora.
    Raffreddamento da fusione: L_f * P / (rho * cp * H); nelle valli e' F volte piu' forte, perche'
    la neve di tutta l'area fonde in un volume d'aria minore. Si aggiunge la parte (F - 1) che i
    modelli non vedono, con un rinnovo dell'aria di qualche ora. coeff: numero oppure campo
    [ora, y, x] (taratura con le stazioni di fondovalle)."""
    if ter is None:
        return np.zeros_like(limiti)
    if coeff is None:
        coeff = COEFF_OMOTERMIA
    k = 334000.0 / (1.2 * 1005.0)            # K*m per mm di precipitazione fusa
    out = np.zeros_like(limiti)
    deficit = np.zeros(limiti.shape[1:])
    for h in range(limiti.shape[0]):
        L = np.nan_to_num(limiti[h], nan=-999)
        F, H = fattore_valle(ter, L)
        P = np.nan_to_num(prec[h])
        c = coeff[h] if np.ndim(coeff) == 3 else coeff
        attivo = (H > 50) & (P > 0.1)
        raffr = np.where(attivo, c * (F - 1) * k * P / np.maximum(H, 200.0), 0.0)
        deficit = deficit * np.exp(-dt_ore / TAU_OMOTERMIA) + raffr * dt_ore
        out[h] = np.where(np.isnan(limiti[h]), np.nan, np.minimum(np.minimum(np.maximum(H, 0), deficit / GAMMA_TW), OMO_MAX))
    return out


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


def taratura_omotermia(ter, ore, t0, misto, prec, stazioni, libera, tpi, A, ore_oss, xy_c, tipico=None):
    """Le stazioni di fondovalle, mentre precipita, misurano l'omotermia. Per ognuna si confronta il bulbo
    umido con quello dell'aria libera alla stessa quota, ricavato nella stessa ora dalle stazioni di libera
    atmosfera vicine, e si toglie quanto quella stazione e' di solito piu' fredda delle vicine (conche,
    laghi d'aria fredda che c'erano gia' prima). Il raffreddamento che resta si confronta con quello
    calcolato e se ne ricava zona per zona un moltiplicatore del coefficiente (1 = come previsto)."""
    nore = len(ore)
    shape = (nore,) + misto.shape[1:]
    base = np.full(shape, COEFF_OMOTERMIA, np.float32)
    info = {"confronti": 0, "stazioni": [], "moltiplicatore": None}
    if ter is None or not len(stazioni):
        return base, info
    omo0 = omotermia(ter, misto, prec)
    lat = np.array([s["lat"] for s in stazioni]); lon = np.array([s["lon"] for s in stazioni])
    z = np.array([s["quota"] for s in stazioni], float)
    fondo = (~libera) & (tpi < 0)
    Ls, Ps, Os = campiona(misto, lat, lon), campiona(prec, lat, lon), campiona(omo0, lat, lon)
    sxy, sxx = np.zeros(len(stazioni)), np.zeros(len(stazioni))
    xy_all = km(lat, lon)
    lib = libera & np.isfinite(z)
    W_lib = _nucleo(xy_all, xy_all[lib], SIGMA_OSS_KM) if lib.sum() >= 6 else None
    tip = np.clip(np.nan_to_num(tipico if tipico is not None else np.zeros(len(stazioni))), -3, 3)
    for h, t in enumerate(ore):
        if t > t0 or t not in ore_oss or W_lib is None:
            continue
        k = ore_oss.index(t)
        tw = np.where(np.isfinite(A["TW"][k]), A["TW"][k], A["T"][k] - 0.3)   # in precipitazione l'aria e' quasi satura
        a_, b_, zm_, sdz_, sdr_, neff_ = retta_locale(W_lib, z[lib].astype(np.float32), tw[lib])
        with np.errstate(all="ignore"):
            libera_qui = a_ + b_ * z                                   # bulbo umido dell'aria libera alla quota della stazione
        retta_ok = (neff_ >= 4) & (sdz_ >= 100) & (b_ <= -0.001) & (b_ >= -0.010) & (sdr_ <= 1.6)
        ok = (fondo & retta_ok & np.isfinite(tw) & np.isfinite(libera_qui) & np.isfinite(Ls[h]) & (Ps[h] >= 1.0)
              & (z < Ls[h]) & (np.abs(z - zm_) <= 2 * sdz_ + 300))
        e_oss = tw - libera_qui - tip                              # negativo: piu' fredda dell'aria libera del solito
        e_prev = -GAMMA_TW * np.minimum(np.nan_to_num(Os[h]), np.maximum(Ls[h] - z, 0))
        sxy += np.where(ok, e_oss * e_prev, 0)
        sxx += np.where(ok, e_prev ** 2, 0)
        info["confronti"] += int(ok.sum())
    usate = sxx > 0.01
    info["stazioni"] = [j for j in np.where(usate | (fondo & (sxx > 0)))[0]]
    if not usate.any():
        return base, info
    xy_s = km(lat[usate], lon[usate])
    d2 = ((xy_c[:, None, :] - xy_s[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / RAGGIO_PESI_KM ** 2)
    prior = 2.0                                                     # come 2 ore con 1 °C di effetto previsto e confermato
    m = (K @ sxy[usate] + prior) / (K @ sxx[usate] + prior)
    m = np.clip(m, *OMO_MOLTIPLICATORE).reshape(misto.shape[1:])
    info["moltiplicatore"] = float(np.clip(sxy[usate].sum() / sxx[usate].sum(), *OMO_MOLTIPLICATORE))
    for h, t in enumerate(ore):
        a = 1.0 if t <= t0 else np.exp(-(t - t0).total_seconds() / 3600 / TAU_PESI)
        base[h] = COEFF_OMOTERMIA * (1 + (m - 1) * a)
    return base, info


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


# ------------------------------------------------------------------ stazioni di libera atmosfera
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


# ------------------------------------------------------------------ limite misurato dalle stazioni
def _nucleo(xy_t, xy_s, sigma):
    """Pesi gaussiani [punto, stazione], nulli oltre 3 sigma."""
    d2 = ((xy_t[:, None, :].astype(np.float32) - xy_s[None, :, :].astype(np.float32)) ** 2).sum(-1)
    return np.where(d2 < (3 * sigma) ** 2, np.exp(-d2 / (2 * sigma ** 2)), 0.0).astype(np.float32)


def retta_locale(W, z, valori):
    """Retta valori = a + b*z attorno a ogni punto, con i pesi W [punto, stazione]. Restituisce a, b, quota
    media, dispersione delle quote, residuo tipico e numero equivalente di stazioni."""
    m = np.isfinite(valori).astype(np.float32)
    v = np.nan_to_num(valori).astype(np.float32)
    S0, S1, S2 = W @ m, W @ (m * z), W @ (m * z * z)
    T0, T1, U = W @ v, W @ (v * z), W @ (v * v)
    Q = (W * W) @ m
    with np.errstate(all="ignore"):
        zm = S1 / S0
        det = S0 * S2 - S1 * S1
        b = (S0 * T1 - S1 * T0) / det
        a = (T0 - b * S1) / S0
        res = (U - 2 * a * T0 - 2 * b * T1 + a * a * S0 + 2 * a * b * S1 + b * b * S2) / S0
        sdz = np.sqrt(np.maximum(S2 / S0 - zm * zm, 0))
        neff = S0 * S0 / Q
    return a, b, zm, sdz, np.sqrt(np.maximum(res, 0)), np.nan_to_num(neff)


def limite_dalle_stazioni(xy_c, xy_s, z_s, TW, usa, bagnato):
    """Limite neve misurato dalle stazioni di libera atmosfera mentre precipita: in ogni zona (nucleo di
    ~15 km) la retta bulbo umido - quota delle stazioni vicine, come un radiosondaggio fatto con le
    stazioni, e la quota in cui vale +1,3 °C. Valido solo con abbastanza stazioni a quote diverse, una
    diminuzione con la quota plausibile e il limite non troppo fuori dalle quote delle stazioni.
    Restituisce limite [ora, cella], qualita' 0-0,8 e gradiente del bulbo umido (°C/m)."""
    nh, nc = TW.shape[0], xy_c.shape[0]
    L = np.full((nh, nc), np.nan, np.float32)
    q = np.zeros((nh, nc), np.float32)
    gam = np.full((nh, nc), np.nan, np.float32)
    if usa.sum() < 6:
        return L, q, gam
    W = _nucleo(xy_c, xy_s[usa], SIGMA_OSS_KM)
    z = z_s[usa].astype(np.float32)
    for k in range(nh):
        if not bagnato[k].any():
            continue
        a, b, zm, sdz, sdr, neff = retta_locale(W, z, TW[k, usa])
        with np.errstate(all="ignore"):
            Lk = (TW_NEVE - a) / b
            fuori = np.maximum(0, np.abs(Lk - zm) - 2 * sdz)
            qk = (np.clip((neff - 4) / 8, 0, 1) * np.clip((1.6 - sdr) / 1.0, 0, 1) * np.clip(1 - fuori / 600, 0, 1))
            ok = (bagnato[k] & (neff >= 5) & (sdz >= 150) & (b <= -0.0015) & (b >= -0.010) & np.isfinite(Lk)
                  & (Lk > -200) & (Lk < 4000) & (qk > 0.05))
        q[k] = np.where(ok, np.minimum(qk, Q_OSS_MAX), 0)
        L[k] = np.where(ok, Lk, np.nan)
        gam[k] = np.where(ok, -b, np.nan)
    return L, q, gam


def ritocco_stazioni(misto, prec, ore, t0, stazioni, A, ore_oss, xy_c, shape, gam=None):
    """Ultimo ritocco del limite finale (gia' con l'omotermia) con TUTTE le stazioni, anche di fondovalle,
    mentre precipita: con l'aria rimescolata e quasi satura ogni stazione dice cosa cade alla sua quota,
    quindi da' un limite puntuale z + (bulbo umido - 1,3)/gradiente, con il gradiente locale (piccolo con
    la colonna vicina a 0 °C: li' le stazioni lontane dal limite non servono). Contano molto di piu' le
    stazioni la cui quota e' vicina al limite della mappa in quel punto. La differenza con la mappa si allarga a ~6 km attorno a ogni stazione,
    con prudenza dove le stazioni sono poche; l'ultima ora prosegue e si spegne in circa 6 ore.
    Restituisce lo spostamento [ora, y, x] (m) e il numero di stazioni usate adesso."""
    nore = len(ore)
    rit = np.zeros((nore, xy_c.shape[0]), np.float32)
    fid = np.zeros((nore, xy_c.shape[0]), np.float32)
    if not len(stazioni):
        return rit.reshape((nore,) + shape), fid.reshape((nore,) + shape), 0
    lat = np.array([s_["lat"] for s_ in stazioni]); lon = np.array([s_["lon"] for s_ in stazioni])
    z = np.array([s_["quota"] for s_ in stazioni], float)
    K = _nucleo(xy_c, km(lat, lon), RITOCCO_SIGMA_KM)
    Ls, Ps = campiona(misto, lat, lon), campiona(np.nan_to_num(prec), lat, lon)
    Gs = campiona(gam, lat, lon) if gam is not None else np.full(Ls.shape, GAMMA_TW)
    ultimo, usate = None, 0
    for h, t in enumerate(ore):
        if t > t0 or t not in ore_oss:
            continue
        k = ore_oss.index(t)
        p_st = A["P"][k]
        tw = np.where(np.isfinite(A["TW"][k]), A["TW"][k], np.where(np.nan_to_num(p_st) >= 0.2, A["T"][k] - 0.5, np.nan))
        bagnato = (Ps[h] >= 0.3) | (np.nan_to_num(p_st) >= 0.2)
        g_ = np.clip(np.where(np.isfinite(Gs[h]), Gs[h], GAMMA_TW), GAMMA_MIN, GAMMA_TW)
        # limite puntuale dalla stazione (estrapolazione al massimo di 500 m dalla sua quota)
        Lp = z + np.clip((tw - TW_NEVE) / g_, -RITOCCO_DIST_MAX, RITOCCO_DIST_MAX)
        # contano le stazioni la cui quota e' vicina al limite della mappa li': sono quelle che dicono se
        # la mappa sbaglia (una stazione 700 m sopra o sotto il limite dice poco su dove sta)
        vic = np.abs(z - Ls[h])
        ok = bagnato & np.isfinite(Lp) & np.isfinite(Ls[h]) & np.isfinite(z) & (vic <= RITOCCO_VICINANZA)
        if ok.sum() < 3:
            continue
        w = np.where(ok, np.exp(-vic / RITOCCO_SCALA), 0.0).astype(np.float32)
        r = np.where(ok, np.clip(Lp - Ls[h], -500, 500), 0.0).astype(np.float32)
        num, den = K @ (w * r), K @ w
        rit[h] = np.clip(num / (den + 0.3), -RITOCCO_MAX, RITOCCO_MAX)
        fid[h] = den / (den + 0.3)
        ultimo = h
        if t == t0 or h == max(i for i, tt in enumerate(ore) if tt <= t0):
            usate = int(ok.sum())
    if ultimo is not None and (t0 - ore[ultimo]).total_seconds() <= 3 * 3600:
        for h, t in enumerate(ore):
            if h > ultimo:
                dec = np.exp(-(t - ore[ultimo]).total_seconds() / 3600 / TAU_CORREZIONE)
                rit[h], fid[h] = rit[ultimo] * dec, fid[ultimo] * dec
    return rit.reshape((nore,) + shape), fid.reshape((nore,) + shape), usate


def memoria_verifica(t0, tabella):
    """Archivio della verifica dei modelli (stazioni/verifica_modelli.csv): una riga per modello e
    esecuzione. Restituisce per modello gli errori medi degli ultimi giorni, pesati per numero di confronti
    e con le esecuzioni piu' recenti che contano di piu' (circa un giorno e mezzo)."""
    nome = os.path.join(D.CARTELLA_STAZIONI, "verifica_modelli.csv")
    righe = []
    if os.path.exists(nome):
        with open(nome, newline="", encoding="utf-8") as f:
            righe = [r for r in csv.DictReader(f, delimiter=";")]
    ora = t0.strftime("%Y-%m-%dT%H:%MZ")
    righe = [r for r in righe if r["ora_utc"] != ora]
    for r in tabella:
        righe.append({"ora_utc": ora, "modello": r["id"],
                      "bias_t": "" if r["bias"] is None else f"{r['bias']:.3f}",
                      "mse_t": "" if r["rmse"] is None else f"{r['rmse'] ** 2:.4f}", "n_t": r["confronti"],
                      "bias_lim": "" if r.get("bias_lim") is None else f"{r['bias_lim']:.1f}",
                      "mse_lim": "" if r.get("rmse_lim") is None else f"{r['rmse_lim'] ** 2:.0f}", "n_lim": r.get("confronti_lim", 0)})
    limite = t0 - timedelta(days=10)
    righe = [r for r in righe if datetime.strptime(r["ora_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc) > limite]
    os.makedirs(D.CARTELLA_STAZIONI, exist_ok=True)
    campi = ["ora_utc", "modello", "bias_t", "mse_t", "n_t", "bias_lim", "mse_lim", "n_lim"]
    with open(nome + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campi, delimiter=";")
        w.writeheader()
        for r in righe:
            w.writerow({k: r.get(k, "") for k in campi})
    os.replace(nome + ".part", nome)
    out = {}
    for r in righe:
        eta = (t0 - datetime.strptime(r["ora_utc"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)).total_seconds() / 3600
        dec = np.exp(-eta / TAU_MEMORIA)
        o = out.setdefault(r["modello"], {"st": 0.0, "nt": 0.0, "sl": 0.0, "nl": 0.0, "esecuzioni": 0})
        o["esecuzioni"] += 1
        if r["mse_t"] and int(r["n_t"] or 0) > 0:
            n = min(int(r["n_t"]), 2000) * dec
            o["st"] += n * float(r["mse_t"]); o["nt"] += n
        if r["mse_lim"] and int(r["n_lim"] or 0) > 0:
            n = min(int(r["n_lim"]), 2000) * dec
            o["sl"] += n * float(r["mse_lim"]); o["nl"] += n
    for o in out.values():
        o["mse_t"] = o["st"] / o["nt"] if o["nt"] > 0 else np.nan
        o["mse_lim"] = o["sl"] / o["nl"] if o["nl"] > 0 else np.nan
    return out


# ------------------------------------------------------------------ pesi dei modelli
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


# ------------------------------------------------------------------ esportazione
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


# ------------------------------------------------------------------ esecuzione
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


def _con_tetto(w, ok, tetto):
    """Pesi normalizzati sui modelli disponibili, nessuno oltre il tetto (quando i modelli sono abbastanza)."""
    w = np.where(ok, w, 0.0)
    w = w / np.maximum(w.sum(0, keepdims=True), 1e-12)
    n = ok.sum(0, keepdims=True)
    for _ in range(5):
        w = np.where(ok & (n * tetto >= 1), np.minimum(w, tetto), w)
        w = w / np.maximum(w.sum(0, keepdims=True), 1e-12)
    return w


def _media_nan(a):
    """Media sul primo asse ignorando i NaN, senza avvisi dove sono tutti NaN."""
    ok = np.isfinite(a)
    n = ok.sum(0)
    return np.where(n > 0, np.where(ok, a, 0).sum(0) / np.maximum(n, 1), np.nan)


def _liscia(a, celle):
    """Media gaussiana di un campo con buchi (NaN), per non far dipendere i pesi da una sola cella."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(a)
    num = gaussian_filter(np.where(ok, a, 0.0), celle, mode="nearest")
    den = gaussian_filter(ok.astype(float), celle, mode="nearest")
    return np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)


def esegui(cartella=".", apri=True):
    os.chdir(cartella)
    t_inizio = time.time()
    adesso = datetime.now(timezone.utc)
    t0 = adesso.replace(minute=0, second=0, microsecond=0)
    ore = [t0 + timedelta(hours=h) for h in range(-ORE_INDIETRO, ORE_AVANTI + 1)]
    print(f"Ora di riferimento: {ora_testo(t0)} (ora italiana)\n")

    # 1. terreno
    print("1) Terreno")
    dem = D.carica_dem()
    ter = analisi_terreno(dem)
    if ter is None:
        print("  DEM non disponibile: niente omotermia e niente controllo della posizione delle stazioni")

    # 2. modelli
    print("\n2) Modelli")
    LAT, LON = griglia_comune()
    modelli, per_modello = [], {}
    da_riprovare = []
    for giro in (1, 2):
        lista = D.MODELLI if giro == 1 else da_riprovare
        if giro == 2 and lista:
            print("  nuovo tentativo per: " + ", ".join(m["nome"] for m in lista))
        for m in lista:
            carica_modello(m, ore, LAT, LON, modelli, per_modello, da_riprovare if giro == 1 else None)
    modelli.sort(key=lambda m: D.MODELLI.index(m))
    if not modelli:
        raise RuntimeError("nessun modello disponibile")

    stima_sotto_suolo(modelli, per_modello)

    # 3. stazioni
    print("\n3) Stazioni")
    ore_oss = [t0 - timedelta(hours=h) for h in range(ORE_OSSERVAZIONI - 1, -1, -1)]
    stazioni, A = D.tutte_le_stazioni(ore_oss)
    A, scartati = controllo_qualita(stazioni, A)
    if scartati:
        print(f"  controllo di qualità: scartati {scartati} valori di temperatura troppo diversi dalle stazioni vicine")
    tpi = tpi_stazioni(ter, stazioni)
    libera, residuo = stazioni_libere(stazioni, A["T"], tpi, os.path.join(D.CARTELLA_STAZIONI, "rappresentativita.csv"))
    print(f"  {len(stazioni)} stazioni, {int(libera.sum())} di libera atmosfera")

    # 4. confronto modelli - stazioni nelle ore passate
    print("\n4) Confronto con le stazioni (ultime ore, solo stazioni di libera atmosfera)")
    ore_ver = [t for t in ore if t <= t0 and t in ore_oss]
    k_oss = {t: ore_oss.index(t) for t in ore_ver}
    lat_s = np.array([s["lat"] for s in stazioni]); lon_s = np.array([s["lon"] for s in stazioni])
    z_s = np.array([s["quota"] for s in stazioni], float)
    xy_s = km(lat_s, lon_s)
    xy_c = km(LAT.ravel(), LON.ravel())
    mod_in_staz = {}
    tabella = []
    for m in modelli:
        pm = per_modello[m["id"]]
        i, w, dz = pm["interp"].stazioni(lat_s, lon_s, z_s) if len(stazioni) else (None, None, None)
        serie = np.full((len(ore_ver), len(stazioni)), np.nan)
        ver_t = pm["mod"].get("verifica_t")              # RUC: previsioni fatte 3 ore prima
        for h, t in enumerate(ore_ver):
            if not len(stazioni):
                continue
            if ver_t is not None:
                if t in ver_t:
                    serie[h] = pm["interp"].in_stazione(ver_t[t], i, w, dz)
            elif t in pm["nativi"]:
                serie[h] = pm["interp"].in_stazione(pm["nativi"][t]["t"], i, w, dz)
        mod_in_staz[m["id"]] = serie
        oss = np.stack([A["T"][k_oss[t]] for t in ore_ver]) if ore_ver and len(stazioni) else np.zeros((0, len(stazioni)))
        err = serie - oss
        err[:, ~libera] = np.nan
        bias, mse, gb, gm = campo_errori(xy_s, err, xy_c) if err.size else (None, None, np.nan, np.nan)
        pm["bias"], pm["mse"] = bias, mse
        n = int(np.isfinite(err).sum())
        tabella.append({"id": m["id"], "nome": m["nome"], "corsa": ora_testo(pm["mod"]["corsa"]),
                        "bias": None if not np.isfinite(gb) else round(gb, 2),
                        "rmse": None if not np.isfinite(gm) else round(float(np.sqrt(gm)), 2), "confronti": n})
    # limite misurato dalle stazioni di libera atmosfera mentre precipita, e verifica dei modelli sul limite
    nore, ny, nx = len(ore), LAT.shape[0], LAT.shape[1]
    N_ = ny * nx
    ids = [m["id"] for m in modelli]
    nmod = len(ids)
    oss = {"ore": ore_ver, "L": np.full((len(ore_ver), N_), np.nan, np.float32),
           "q": np.zeros((len(ore_ver), N_), np.float32), "gam": np.full((len(ore_ver), N_), np.nan, np.float32)}
    if ore_ver and len(stazioni):
        tw_o = np.stack([np.where(np.isfinite(A["TW"][k_oss[t]]), A["TW"][k_oss[t]], A["T"][k_oss[t]] - 0.5) for t in ore_ver])
        p_mod = np.stack([np.nanmean(np.stack([per_modello[i]["campi"]["prec"][ore.index(t)].ravel() for i in ids]), axis=0)
                          for t in ore_ver])
        con_p = np.isfinite(A["P"][[k_oss[t] for t in ore_ver]]).any(axis=0)
        p_sta = np.zeros_like(p_mod)
        if con_p.sum() >= 5:
            Wp = _nucleo(xy_c, xy_s[con_p], 10.0)
            for k, t in enumerate(ore_ver):
                pv = A["P"][k_oss[t]][con_p]
                mm_ = np.isfinite(pv).astype(np.float32)
                with np.errstate(all="ignore"):
                    p_sta[k] = np.nan_to_num((Wp @ np.nan_to_num(pv)) / (Wp @ mm_))
        bagnato = (np.nan_to_num(p_mod) >= 0.2) | (p_sta >= 0.2)
        usa = libera & np.isfinite(z_s)
        oss["L"], oss["q"], oss["gam"] = limite_dalle_stazioni(xy_c, xy_s, z_s, tw_o, usa, bagnato)
        n_oss = int((oss["q"] >= 0.3).sum())
        if n_oss:
            print(f"  limite misurato dalle stazioni mentre precipita: {sum(int((x >= 0.3).any()) for x in oss['q'])} ore, "
                  f"{n_oss} celle-ora; mediana {np.nanmedian(oss['L'][oss['q'] >= 0.3]):.0f} m")
        else:
            print("  limite misurato dalle stazioni: nessuna ora con precipitazione e stazioni sufficienti")
    for r, m in zip(tabella, modelli):
        c = per_modello[m["id"]]["campi"]
        ver_l = per_modello[m["id"]]["mod"].get("verifica_campi") is not None      # RUC: limite a 3 ore di anticipo
        se, sq, sw, n = 0.0, 0.0, 0.0, 0
        for k, t in enumerate(ore_ver):
            qk = oss["q"][k]
            if not (qk >= 0.3).any():
                continue
            if ver_l:
                if t not in c.get("lim_ver", {}):
                    continue
                Lm = c["lim_ver"][t][0].ravel()
            else:
                Lm = c["lim"][ore.index(t)].ravel()
            e = Lm - oss["L"][k]
            ok = (qk >= 0.3) & np.isfinite(e)
            se += float((qk[ok] * e[ok]).sum()); sq += float((qk[ok] * e[ok] ** 2).sum()); sw += float(qk[ok].sum()); n += int(ok.sum())
        r["bias_lim"] = round(se / sw) if sw > 0 else None
        r["rmse_lim"] = round(float(np.sqrt(sq / sw))) if sw > 0 else None
        r["confronti_lim"] = n
    memoria = memoria_verifica(t0, tabella)
    for r in tabella:
        mm_ = memoria.get(r["id"], {})
        r["rmse_mem"] = None if not np.isfinite(mm_.get("mse_t", np.nan)) else round(float(np.sqrt(mm_["mse_t"])), 2)
        r["rmse_lim_mem"] = None if not np.isfinite(mm_.get("mse_lim", np.nan)) else round(float(np.sqrt(mm_["mse_lim"])))
        r["esecuzioni"] = mm_.get("esecuzioni", 0)

    # 5. miscela dei modelli pesata con le stazioni
    print("\n5) Miscela dei modelli pesata con le stazioni")
    # errore locale delle ultime ore (temperatura, stazioni entro ~30 km)
    mse_tutti = np.stack([per_modello[k]["mse"] if per_modello[k]["mse"] is not None else np.full(N_, np.nan) for k in ids])
    if np.isfinite(mse_tutti).any():
        mse_tutti = np.where(np.isfinite(mse_tutti), mse_tutti, np.nanmax(mse_tutti, axis=0, keepdims=True))
    else:
        mse_tutti = np.full((nmod, N_), 1.0)
    w_loc = 1.0 / np.maximum(mse_tutti, 0.09)
    w_loc /= w_loc.sum(0, keepdims=True)
    # abilita' degli ultimi giorni (in metri di limite): temperatura convertita e, quando ci sono abbastanza
    # confronti per tutti i modelli, anche l'errore sul limite misurato dalle stazioni
    m_t = np.array([memoria.get(i, {}).get("mse_t", np.nan) for i in ids])
    m_l = np.array([memoria.get(i, {}).get("mse_lim", np.nan) for i in ids])
    n_l = np.array([memoria.get(i, {}).get("nl", 0.0) for i in ids])
    sk = (FORZA_CORREZIONE / GAMMA_TW) ** 2 * m_t
    if np.isfinite(sk).any():
        sk = np.where(np.isfinite(sk), sk, np.nanmax(sk))
    else:
        sk = np.ones(nmod)
    sul_limite = bool(np.all(np.isfinite(m_l) & (n_l >= MIN_CONFRONTI_LIMITE)))
    if sul_limite:
        sk = 0.5 * sk + 0.5 * m_l
    w_mem = 1.0 / np.maximum(sk, 40.0 ** 2)
    w_mem /= w_mem.sum()
    bias_tutti = np.stack([np.nan_to_num(per_modello[k]["bias"]) if per_modello[k]["bias"] is not None else np.zeros(N_) for k in ids])
    lim = np.stack([per_modello[k]["campi"]["lim"] for k in ids]).reshape(nmod, nore, N_)
    prec = np.nan_to_num(np.stack([per_modello[k]["campi"]["prec"] for k in ids]).reshape(nmod, nore, N_))
    irc = ids.index(MODELLO_RUC) if MODELLO_RUC in ids else None
    # ultima ora coperta da ogni modello: chi finisce prima della finestra esce gradualmente (niente salti)
    copre = np.isfinite(lim).mean(axis=2) > 0.5
    fine_m = [int(np.where(copre[i])[0].max()) if copre[i].any() else -1 for i in range(nmod)]
    misto = np.full((nore, N_), np.nan, np.float32)
    prec_m = np.full((nore, N_), np.nan, np.float32)
    spread = np.full((nore, N_), np.nan, np.float32)
    migliore = np.full((nore, N_), 255, np.uint8)
    pesi_ora = np.zeros((nmod, nore, N_), np.float32)
    Lc = np.full((nmod, nore, N_), np.nan, np.float32)
    for h, t in enumerate(ore):
        tau = max(0.0, (t - t0).total_seconds() / 3600)
        a = np.exp(-tau / TAU_PESI)
        w = a * (0.5 * w_loc + 0.5 * w_mem[:, None]) + (1 - a) * w_mem[:, None]
        if irc is not None:                               # il RUC riparte ogni ora dalle osservazioni
            w[irc] = w[irc] * (1 + VANTAGGIO_RUC * np.exp(-tau / 3.0))
        uscita = np.array([1.0 if fine_m[i] >= nore - 1 else np.clip((fine_m[i] - h + 1) / ORE_USCITA, 0, 1) for i in range(nmod)])
        w = w * uscita[:, None]
        ok = np.isfinite(lim[:, h])
        w = np.where(ok, w, 0.0)
        vuoti = (w.sum(0) <= 0) & ok.any(0)
        w = np.where(vuoti[None, :], ok.astype(float), w)
        w = _con_tetto(w, ok, PESO_MAX) if nmod > 2 else w / np.maximum(w.sum(0, keepdims=True), 1e-12)
        # correzione con l'errore di temperatura delle stazioni: meta' dell'errore, al massimo 150 m, si spegne in ~6 ore
        corr = np.clip(-FORZA_CORREZIONE * np.exp(-tau / TAU_CORREZIONE) * bias_tutti / GAMMA_TW, -CORREZIONE_MAX, CORREZIONE_MAX)
        Lc[:, h] = lim[:, h] + corr
        misto[h] = np.where(ok.any(0), (w * np.nan_to_num(Lc[:, h])).sum(0), np.nan)
        prec_m[h] = np.where(ok.any(0), (w * prec[:, h]).sum(0), np.nan)
        dev = np.where(ok, Lc[:, h] - np.nan_to_num(misto[h])[None, :], 0)
        spread[h] = np.where(ok.sum(0) > 1, np.sqrt((w * dev ** 2).sum(0)), np.nan)
        migliore[h] = np.where(ok.any(0), np.argmax(np.where(ok, w_loc, -1), axis=0), 255)
        pesi_ora[:, h] = w
    # il limite misurato dalle stazioni sposta la miscela nelle ore passate; lo spostamento dell'ultima ora
    # misurata prosegue nelle ore successive e si spegne in circa 6 ore
    spost = np.zeros((nore, N_), np.float32)
    ultimo = None
    for k, t in enumerate(oss["ore"]):
        qk = oss["q"][k]
        if not (qk > 0).any():
            continue
        h = ore.index(t)
        liscio = _liscia(misto[h].reshape(ny, nx), 6).ravel()
        off = np.where(qk > 0, np.clip(oss["L"][k] - liscio, -400, 400), 0.0)
        spost[h] = qk * off
        ultimo = (t, spost[h].copy())
    if ultimo is not None and (t0 - ultimo[0]).total_seconds() <= 3 * 3600:
        for h, t in enumerate(ore):
            if t > ultimo[0]:
                spost[h] = ultimo[1] * np.exp(-(t - ultimo[0]).total_seconds() / 3600 / TAU_CORREZIONE)
    misto = np.where(np.isfinite(misto), misto + spost, misto)
    if np.abs(spost).max() > 0:
        k0_ = ore.index(t0)
        print(f"  limite spostato verso quello misurato dalle stazioni: adesso in media {np.mean(spost[k0_][spost[k0_] != 0]) if (spost[k0_] != 0).any() else 0:+.0f} m"
              f" dove precipita (al massimo {np.abs(spost).max():.0f} m)")
    # affidabilita': errore recente sulle stazioni (meta' dell'errore a 2 m, in metri) + disaccordo dei modelli;
    # dove il limite e' appena stato misurato dalle stazioni l'errore pesa meno
    k0 = ore.index(t0)
    sigma_staz = FORZA_CORREZIONE * np.sqrt((pesi_ora[:, k0] * mse_tutti).sum(0)) / GAMMA_TW
    q_recente = np.zeros(N_)
    if ultimo is not None:
        q_recente = oss["q"][oss["ore"].index(ultimo[0])]
    incertezza = np.full((nore, N_), np.nan, np.float32)
    for h, t in enumerate(ore):
        tau = max(0.0, (t - t0).total_seconds() / 3600)
        sst = sigma_staz * (1 - 0.5 * q_recente * np.exp(-tau / TAU_CORREZIONE))
        incertezza[h] = np.where(np.isfinite(misto[h]), np.sqrt(sst ** 2 + np.nan_to_num(spread[h]) ** 2), np.nan)
    misto, prec_m, spread, incertezza = (x.reshape(nore, ny, nx) for x in (misto, prec_m, spread, incertezza))
    migliore = migliore.reshape(nore, ny, nx)
    pesi_ora = pesi_ora.reshape(nmod, nore, ny, nx)
    w_skill = w_loc
    futuro = [h for h, t in enumerate(ore) if t >= t0]
    for r in tabella:
        r["peso"] = round(100 * float(pesi_ora[ids.index(r["id"])][futuro].mean()))
    medi_ora = pesi_ora.reshape(nmod, nore, -1).mean(axis=2)
    base = {"modo": "miscela", "id": None, "nome": None, "fine": None, "dopo": None, "sul_limite": sul_limite,
            "pesi_ora": [{modelli[i]["nome"]: round(100 * float(medi_ora[i, h])) for i in np.argsort(-medi_ora[:, h])
                          if medi_ora[i, h] >= 0.005} for h in range(nore)]}
    print("  pesi da: errore delle ultime ore zona per zona + errore degli ultimi giorni"
          + (" (temperatura e limite misurato)" if sul_limite else " (temperatura; il limite misurato entrera' con piu' confronti)"))
    print(f"  {'modello':13s} {'corsa':16s} {'T: medio':>9s} {'tipico':>7s} {'giorni':>7s} {'limite: medio':>14s} {'tipico':>7s} {'peso':>5s}")
    for r in tabella:
        b_ = "-" if r["bias"] is None else f"{r['bias']:+.1f}"
        e_ = "-" if r["rmse"] is None else f"{r['rmse']:.1f}"
        g_ = "-" if r["rmse_mem"] is None else f"{r['rmse_mem']:.1f}"
        bl = "-" if r["bias_lim"] is None else f"{r['bias_lim']:+d} m"
        el = "-" if r["rmse_lim"] is None else f"{r['rmse_lim']} m"
        print(f"  {r['nome']:13s} {r['corsa']:16s} {b_:>9s} {e_:>7s} {g_:>7s} {bl:>14s} {el:>7s} {r['peso']:>4d}%")
    cl = lambda x: "alta" if x <= AFFIDABILITA[0] else ("media" if x <= AFFIDABILITA[1] else "bassa")
    for etich, hh in (("adesso", k0), ("+12 h", min(k0 + 12, nore - 1)), (f"+{nore - 1 - k0} h", nore - 1)):
        v = float(np.nanmedian(incertezza[hh]))
        print(f"  affidabilità {etich:7s}: ± {v:.0f} m in media ({cl(v)})")

    # 6. omotermia, tarata con le stazioni di fondovalle, e limite finale
    print("\n6) Omotermia nelle valli")
    coeff, info_omo = taratura_omotermia(ter, ore, t0, misto, prec_m, stazioni, libera, tpi, A, ore_oss, xy_c, residuo)
    omo = omotermia(ter, misto, prec_m, coeff)
    misto_senza_omo = misto
    misto = np.where(np.isfinite(misto), misto - np.nan_to_num(omo), np.nan).astype(np.float32)
    if ter is not None:
        if info_omo["moltiplicatore"] is None:
            print(f"  nessuna stazione di fondovalle sotto precipitazione nelle ultime ore: coefficiente {COEFF_OMOTERMIA}")
        else:
            print(f"  {info_omo['confronti']} confronti con {len(info_omo['stazioni'])} stazioni di fondovalle sotto precipitazione:"
                  f" effetto osservato = {info_omo['moltiplicatore']:.1f} volte quello calcolato")
        bag = np.nan_to_num(prec_m) >= 0.5
        if bag.any() and np.nanmax(omo) > 0:
            print(f"  abbassamento dove precipita: mediana {np.nanmedian(omo[bag]):.0f} m, 95% dei punti entro "
                  f"{np.nanpercentile(omo[bag], 95):.0f} m, massimo {np.nanmax(omo):.0f} m (tetto {OMO_MAX:.0f} m)")
    omo_staz = set(int(j) for j in info_omo["stazioni"])
    # 7. vento: stau, sottovento, riparo
    print("\n7) Vento: stau, sottovento e riparo")
    vento = effetti_vento(ter, ore, t0, LAT, LON, modelli, per_modello, prec_m, stazioni, A, ore_oss, ore_ver)
    if vento is not None:
        fp_all = np.concatenate([f.ravel() for f in vento["fp"]])
        print(f"  precipitazione corretta dal vento: dal {100 * (np.percentile(fp_all, 5) - 1):+.0f}% al {100 * (np.percentile(fp_all, 95) - 1):+.0f}% (5-95% dei punti)")
        vv = vento["verifica"]
        if vv["n"]:
            print(f"  pluviometri, {vv['n']} confronti orari: osservati {vv['oss']:.0f} mm, modelli {vv['base']:.0f} mm, "
                  f"con il vento {vv['corr']:.0f} mm; errore medio {vv['mae_base'] / vv['n']:.2f} -> {vv['mae_corr'] / vv['n']:.2f} mm/h")
            salva_verifica_pluviometri(vv, t0)
        else:
            print("  pluviometri: nessuna ora con precipitazione da confrontare")

    # 8. profilo verticale: lame calde, colonna a 0 °C, gelicidio
    print("\n8) Profilo verticale: lame calde e gelicidio")
    fen = fenomeni_profilo(ter, ore, t0, LAT, LON, modelli, per_modello, ids, w_skill, prec_m, stazioni, A, ore_oss, tpi)
    if fen is None:
        print("  nessun modello con il profilo verticale disponibile")
    else:
        fi = fen["info"]
        if fi["stazioni"]:
            print(f"  profilo corretto con {fi['stazioni']} stazioni: celle con lama calda sopra uno strato freddo adesso "
                  f"{fi['lame_modelli']} secondo i modelli, {fi['lame_corrette']} dopo la correzione")
        futuro = [h for h, t in enumerate(ore) if t >= t0]
        for k_, nome in ((3, "gelicidio"), (4, "gelicidio e granuli"), (5, "granuli di ghiaccio"), (2, "neve parzialmente fusa"),
                         (1, "colonna vicina a 0 °C")):
            n_ = int((fen["cat"][futuro] == k_).any(axis=0).sum())
            if n_:
                print(f"  {nome}: possibile in {n_} celle (circa {n_ * 5} km²) nelle prossime ore")
        if not (fen["cat"][futuro] > 0).any():
            print("  nessun segnale nelle prossime ore")

    # fascia mista attorno al limite: dallo spessore del profilo corretto; l'omotermia la allunga verso il basso
    # (sotto il limite abbassato l'aria resta vicina a 0 °C fino al fondovalle)
    su_def, giu_def = (TW_NEVE - TW_SOLO_NEVE) / GAMMA_TW, (TW_PIOGGIA - TW_NEVE) / GAMMA_TW
    f_su = np.full(misto.shape, su_def, np.float32)
    f_giu = np.full(misto.shape, giu_def, np.float32)
    if fen is not None:
        f_su = np.where(np.isfinite(fen["fascia_su"]), fen["fascia_su"], f_su)
        f_giu = np.where(np.isfinite(fen["fascia_giu"]), fen["fascia_giu"], f_giu)
    f_giu = f_giu + 0.5 * np.nan_to_num(omo)
    fascia = {"su": np.clip(f_su, FASCIA_MIN, FASCIA_MAX).astype(np.float32),
              "giu": np.clip(f_giu, FASCIA_MIN, FASCIA_MAX).astype(np.float32)}
    bag = np.nan_to_num(prec_m) >= 0.3
    if bag.any():
        print(f"  fascia mista dove precipita: tipicamente da {np.median(fascia['giu'][bag]):.0f} m sotto a "
              f"{np.median(fascia['su'][bag]):.0f} m sopra il limite (più larga con la colonna vicina a 0 °C)")

    # gradiente locale del bulbo umido attorno al limite, dallo spessore della fascia mista: piccolo con la
    # colonna vicina a 0 °C (li' il bulbo umido cambia poco con la quota)
    gam_locale = np.clip((TW_PIOGGIA - TW_SOLO_NEVE) / (fascia["su"] + fascia["giu"]), GAMMA_MIN, GAMMA_TW)
    # ritocco finale con tutte le stazioni (anche di fondovalle) mentre precipita
    ritocco, fid_rit, n_rit = ritocco_stazioni(misto, prec_m, ore, t0, stazioni, A, ore_oss, xy_c, LAT.shape, gam_locale)
    misto = np.where(np.isfinite(misto), misto + ritocco, np.nan).astype(np.float32)
    incertezza = np.where(np.isfinite(incertezza), incertezza * np.sqrt(1 - 0.5 * fid_rit), np.nan).astype(np.float32)
    if np.abs(ritocco).max() >= 1:
        k0_ = ore.index(t0)
        mosse = np.abs(ritocco[k0_]) >= 20
        print(f"  ritocco con tutte le stazioni dove precipita: {n_rit} stazioni adesso; "
              + (f"limite spostato in {int(mosse.sum())} celle, in media {ritocco[k0_][mosse].mean():+.0f} m" if mosse.any() else "spostamenti sotto i 20 m"))


    # 9. tabella delle localita'
    righe = tabella_localita(ore, t0, misto, omo, prec_m, ter, vento, fen, incertezza, fascia)

    # 10. esportazione
    print("\n9) Mappa")
    dati = esporta(ore, t0, modelli, per_modello, misto, omo, prec_m, spread, migliore, pesi_ora, stazioni, libera,
                   residuo, A, ore_oss, ore_ver, mod_in_staz, tabella, ter, righe, omo_staz, vento, fen, base, incertezza, fascia, ritocco)
    html = scrivi_html(dati)
    print(f"  {html}  ({os.path.getsize(html) / 1e6:.1f} MB)   tempo totale {time.time() - t_inizio:.0f} s")
    D.pulisci_cache()
    if apri:
        try:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(html))
        except Exception:
            pass
    return {"ore": ore, "t0": t0, "misto": misto, "misto_senza_omo": misto_senza_omo, "omo": omo, "info_omo": info_omo, "prec": prec_m, "spread": spread, "incertezza": incertezza, "fascia": fascia, "ritocco": ritocco, "base": base, "tabella": tabella,
            "stazioni": stazioni, "libera": libera, "localita": righe, "html": html}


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


def fenomeni_profilo(ter, ore, t0, LAT, LON, modelli, per_modello, ids, w_skill, prec_m, stazioni, A, ore_oss, tpi):
    """Lame calde, colonna vicina a 0 °C, gelicidio e granuli: categoria per cella e ora (vedi nni_profili)."""
    con_profilo = [m["id"] for m in modelli if "hs" in per_modello[m["id"]]["campi"]]
    if ter is None or not con_profilo:
        return None
    nore, (ny, nx) = len(ore), LAT.shape
    fondo = ter["fondo"].ravel().astype(float)
    xy_c = km(LAT.ravel(), LON.ravel())
    lat_s = np.array([s_["lat"] for s_ in stazioni]); lon_s = np.array([s_["lon"] for s_ in stazioni])
    xy_s = km(lat_s, lon_s) if len(stazioni) else np.zeros((0, 2))
    g = D.GRIGLIA
    cella_s = (np.clip(np.round((g["lat_n"] - lat_s) / g["dlat"]), 0, ny - 1).astype(int) * nx +
               np.clip(np.round((lon_s - g["lon0"]) / g["dlon"]), 0, nx - 1).astype(int)) if len(stazioni) else np.zeros(0, int)

    z_staz = np.array([s_["quota"] for s_ in stazioni], float)

    def alla_quota(prof, z):
        col = prof[:, cella_s]
        return np.array([np.interp(z[j], PR.QUOTE, np.nan_to_num(col[:, j], nan=0)) if np.isfinite(col[:, j]).any() else np.nan
                         for j in range(len(z))])

    cat = np.zeros((nore, ny, nx), np.uint8)
    naso_t = np.full((nore, ny, nx), np.nan, np.float32)
    naso_z = np.full((nore, ny, nx), np.nan, np.float32)
    t_fondo = np.full((nore, ny, nx), np.nan, np.float32)
    fascia_su = np.full((nore, ny, nx), np.nan, np.float32)
    fascia_giu = np.full((nore, ny, nx), np.nan, np.float32)
    corr0 = corr0_w = None
    info = {"stazioni": 0, "lame_modelli": 0, "lame_corrette": 0}
    k_t0 = ore.index(t0)
    pos = [ids.index(i) for i in con_profilo]
    for h, t in enumerate(ore):
        profili, profili_w, pesi = [], [], []
        for i, mid in zip(pos, con_profilo):
            c = per_modello[mid]["campi"]
            liv = [p for p in LIVELLI_PROFILO if f"pt_{p}" in c and np.isfinite(c[f"pt_{p}"][h]).any()]
            if not liv or not np.isfinite(c["t2"][h]).any():
                continue
            zs = np.nan_to_num(c["hs"].ravel())
            profili.append(PR.profilo_su_quote([c[f"pt_{p}"][h].ravel() for p in liv], [c[f"pz_{p}"][h].ravel() for p in liv],
                                               c["t2"][h].ravel(), zs))
            profili_w.append(PR.profilo_su_quote([c[f"pw_{p}"][h].ravel() for p in liv], [c[f"pz_{p}"][h].ravel() for p in liv],
                                                 c["tw2"][h].ravel(), zs))
            pesi.append(w_skill[i])
        if not profili:
            continue
        W = np.array(pesi)[:, None, :] * np.stack([np.isfinite(x) for x in profili])
        sw = W.sum(0)
        T = np.where(sw > 0, (W * np.nan_to_num(np.stack(profili))).sum(0) / np.maximum(sw, 1e-9), np.nan)
        TW = np.where(sw > 0, (W * np.nan_to_num(np.stack(profili_w))).sum(0) / np.maximum(sw, 1e-9), np.nan)
        # correzione con le stazioni (tutte le quote): misurata nelle ore passate, poi si attenua
        if h == k_t0:
            _, nt0, _, _, _ = PR.classifica(T, TW, fondo, np.full(fondo.size, 9.0))
            info["lame_modelli"] = int(np.isfinite(nt0).sum())
        if t <= t0 and t in ore_oss and len(stazioni):
            k_ = ore_oss.index(t)
            ct, n_ = PR.correzione_stazioni(T, A["T"][k_], z_staz, alla_quota, xy_c, xy_s)
            tw_oss = np.where(np.isfinite(A["TW"][k_]), A["TW"][k_], np.nan)
            cw, _ = PR.correzione_stazioni(TW, tw_oss, z_staz, alla_quota, xy_c, xy_s)
            cw = np.where(np.abs(cw) > 0, cw, ct)
            if h == k_t0:
                corr0, corr0_w, info["stazioni"] = ct, cw, n_
        elif corr0 is not None:
            dec = np.exp(-max(0.0, (t - t0).total_seconds() / 3600) / PR.TAU_CORR)
            ct, cw = corr0 * dec, corr0_w * dec
        else:
            ct = cw = 0.0
        T = T + ct
        TW = TW + cw
        if h == k_t0:
            _, nt1, _, _, _ = PR.classifica(T, TW, fondo, np.full(fondo.size, 9.0))
            info["lame_corrette"] = int(np.isfinite(nt1).sum())
        # fascia mista: tra bulbo umido +2 °C (solo pioggia) e +0,5 °C (solo neve) attorno a +1,3 °C
        z20, z13, z05 = (PR.quota_soglia(TW, sg) for sg in (TW_PIOGGIA, TW_NEVE, TW_SOLO_NEVE))
        fascia_su[h] = (z05 - z13).reshape(ny, nx)
        fascia_giu[h] = (z13 - z20).reshape(ny, nx)
        c_, nt, nz, tf, _ = PR.classifica(T, TW, fondo, prec_m[h].ravel())
        cat[h], naso_t[h], naso_z[h], t_fondo[h] = c_.reshape(ny, nx), nt.reshape(ny, nx), nz.reshape(ny, nx), tf.reshape(ny, nx)
    return {"cat": cat, "naso_t": naso_t, "naso_z": naso_z, "t_fondo": t_fondo, "modelli": con_profilo, "info": info,
            "fascia_su": fascia_su, "fascia_giu": fascia_giu}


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
            ore_oss, ore_ver, mod_in_staz, tabella, ter, righe, omo_staz=(), vento=None, fen=None, base=None, incertezza=None, fascia=None, ritocco=None):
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
        "versione": 1, "creato": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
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
                      "fondovalle": j in omo_staz,
                      "residuo": None if not np.isfinite(residuo[j]) else round(float(residuo[j]), 2)}
                     for j, s_ in enumerate(stazioni)],
        "oss": oss,
        "verifica": {"modelli": {r["id"]: r for r in tabella}, "ore": len(ore_ver),
                     "nota": (f"Temperatura a 2 m contro {int(libera.sum())} stazioni di libera atmosfera nelle ultime "
                              f"{len(ore_ver)} ore (il RUC con previsioni fatte 3 ore prima); «giorni» = errore tipico degli "
                              f"ultimi giorni. Limite = confronto con il limite misurato dalle stazioni mentre precipitava. "
                              f"Peso = quanto conta nella mappa, in media nelle prossime ore: pesa di più chi sbaglia meno, "
                              f"zona per zona; il RUC ha un vantaggio nelle prime ore."),
                     "sul_limite": bool(base.get("sul_limite")) if base else False},
        "sottotitolo": f"Veneto e Trentino-Alto Adige · elaborato {ora_testo(datetime.now(timezone.utc))}",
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
        "parametri": {"neve": NEVE, "tw_neve": TW_NEVE, "tau_pesi": TAU_PESI, "coeff_omotermia": COEFF_OMOTERMIA, "raggio_pesi_km": RAGGIO_PESI_KM,
                      "vantaggio_ruc": VANTAGGIO_RUC, "forza_correzione": FORZA_CORREZIONE, "correzione_max": CORREZIONE_MAX, "tau_correzione": TAU_CORREZIONE},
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
