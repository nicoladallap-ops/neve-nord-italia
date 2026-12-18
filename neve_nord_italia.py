"""
neve_nord_italia.py - limite neve per Veneto e Trentino-Alto Adige da 6 modelli ad alta risoluzione,
pesati con le stazioni di "libera atmosfera", con la stima dell'omotermia nelle valli.

Cosa fa, in ordine:
  1. scarica i modelli (ICON-D2-RUC e ICON-D2 dal DWD; ICON-CH1, ICON-2I, AROME 2,5 km e C-LAEF dai
     file a griglia di Open-Meteo) e calcola per ognuno il limite della neve (quota dove il bulbo
     umido vale +1,3 °C);
  2. scarica le osservazioni di Meteotrentino, Alto Adige e ARPAV e sceglie le stazioni di libera
     atmosfera (le piu' calde delle vicine a parita' di quota, fuori dalle conche);
  3. confronta ogni modello con queste stazioni nelle ultime ore e ricava, zona per zona, quanto
     pesare ogni modello (piu' sbaglia, meno pesa) e quanto correggerlo;
  4. mescola i modelli con questi pesi (che tornano uguali allontanandosi nel tempo);
  5. stima quanto l'omotermia da fusione abbassa ancora il limite nelle valli strette quando
     precipita forte (effetto che i modelli sottostimano);
  6. scrive la mappa interattiva in uscite/ e i dati per un'eventuale integrazione in Meteo4.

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

# ------------------------------------------------------------------ impostazioni
ORE_INDIETRO = 6          # ore passate confrontate con le stazioni (e mostrate sulla mappa)
ORE_AVANTI = 24           # ore di previsione
ORE_OSSERVAZIONI = 24     # ore di osservazioni usate per riconoscere le stazioni di libera atmosfera
TAU_PESI = 12.0           # ore: dopo circa 12 ore i pesi dei modelli tornano quasi uguali
TW_NEVE = 1.3             # bulbo umido (°C) che separa neve e pioggia
GAMMA_TW = 0.0055         # gradiente del bulbo umido in aria satura (°C/m)
RAGGIO_PESI_KM = 30.0     # raggio entro cui una stazione influenza i pesi
CORREZIONE_MAX = 300.0    # correzione massima del limite di un modello con le stazioni (m)
COEFF_OMOTERMIA = 0.6     # quota dell'effetto volume non gia' compresa nei modelli (da tarare sugli eventi)
TAU_OMOTERMIA = 3.0       # ore: rinnovo dell'aria della valle
CARTELLA_USCITE = "uscite"

LOCALITA = [   # nome, lat, lon, quota
    ("Verona", 45.438, 10.993, 59), ("Vicenza", 45.548, 11.546, 39), ("Schio", 45.713, 11.358, 200),
    ("Bassano del Grappa", 45.766, 11.734, 129), ("Asiago", 45.876, 11.510, 1001), ("Feltre", 46.019, 11.909, 325),
    ("Belluno", 46.141, 12.217, 390), ("Agordo", 46.282, 12.034, 611), ("Cortina d'Ampezzo", 46.538, 12.137, 1224),
    ("Rovereto", 45.890, 11.040, 204), ("Trento", 46.067, 11.121, 194), ("Borgo Valsugana", 46.052, 11.456, 386),
    ("Cles", 46.364, 11.034, 658), ("Cavalese", 46.291, 11.459, 1000), ("Tione di Trento", 46.035, 10.727, 565),
    ("Bolzano", 46.498, 11.354, 262), ("Merano", 46.669, 11.159, 325), ("Bressanone", 46.715, 11.657, 559),
    ("Brunico", 46.796, 11.938, 835), ("Vipiteno", 46.894, 11.430, 948), ("Silandro", 46.628, 10.770, 720),
]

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
    p = f.get("precipitation")
    return {"t": T, "tw": tw, "lim": lim, "prec": np.clip(p.astype(float), 0, None) if p is not None else np.zeros(T.shape)}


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


def omotermia(ter, limiti, prec, dt_ore=1.0):
    """Abbassamento ulteriore del limite (m) per l'effetto volume nelle valli, ora per ora.
    Raffreddamento da fusione: L_f * P / (rho * cp * H); nelle valli e' F volte piu' forte, perche'
    la neve di tutta l'area fonde in un volume d'aria minore. Si aggiunge la parte (F - 1) che i
    modelli non vedono, con un rinnovo dell'aria di qualche ora."""
    if ter is None:
        return np.zeros_like(limiti)
    k = 334000.0 / (1.2 * 1005.0)            # K*m per mm di precipitazione fusa
    out = np.zeros_like(limiti)
    deficit = np.zeros(limiti.shape[1:])
    for h in range(limiti.shape[0]):
        L = np.nan_to_num(limiti[h], nan=-999)
        F, H = fattore_valle(ter, L)
        P = np.nan_to_num(prec[h])
        attivo = (H > 50) & (P > 0.1)
        raffr = np.where(attivo, COEFF_OMOTERMIA * (F - 1) * k * P / np.maximum(H, 200.0), 0.0)
        deficit = deficit * np.exp(-dt_ore / TAU_OMOTERMIA) + raffr * dt_ore
        out[h] = np.where(np.isnan(limiti[h]), np.nan, np.minimum(np.maximum(H, 0), deficit / GAMMA_TW))
    return out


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
        if np.isfinite(r).sum() >= 3:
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

    interp = Interpolatore(mod["lat"], mod["lon"], mod["hsurf"])
    ig, wg = interp.verso(LAT.ravel(), LON.ravel())
    campi = {"lim": np.full((len(ore),) + LAT.shape, np.nan, np.float32),
             "prec": np.full((len(ore),) + LAT.shape, np.nan, np.float32)}
    nativi = {}
    for h, t in enumerate(ore):
        if t not in mod["ore"]:
            continue
        d = derivati(mod, t)
        nativi[t] = d
        campi["lim"][h] = interp.applica(d["lim"], ig, wg).reshape(LAT.shape)
        campi["prec"][h] = interp.applica(d["prec"], ig, wg).reshape(LAT.shape)
    mb = f", {mod['mb']:.1f} MB" if mod.get("mb") else ""
    print(f"  {m['nome']:13s} corsa {ora_testo(mod['corsa'])}, {len(nativi)} ore{mb}, {time.time() - t1:.0f} s")
    modelli.append(m)
    per_modello[m["id"]] = {"mod": mod, "interp": interp, "campi": campi, "nativi": nativi}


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

    # 3. stazioni
    print("\n3) Stazioni")
    ore_oss = [t0 - timedelta(hours=h) for h in range(ORE_OSSERVAZIONI - 1, -1, -1)]
    stazioni, A = D.tutte_le_stazioni(ore_oss)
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
        for h, t in enumerate(ore_ver):
            if t in pm["nativi"] and len(stazioni):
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
    # 5. pesi, correzione e miscela
    print("\n5) Pesi dei modelli e miscela")
    nore, ny, nx = len(ore), LAT.shape[0], LAT.shape[1]
    ids = [m["id"] for m in modelli]
    mse_tutti = np.stack([per_modello[k]["mse"] if per_modello[k]["mse"] is not None else np.full(ny * nx, np.nan) for k in ids])
    if np.isfinite(mse_tutti).any():
        mse_tutti = np.where(np.isfinite(mse_tutti), mse_tutti, np.nanmax(mse_tutti, axis=0, keepdims=True))
        w_skill = 1.0 / np.maximum(mse_tutti, 0.09)              # pesi inversi all'errore (minimo 0,3 °C)
    else:
        w_skill = np.ones((len(ids), ny * nx))
    w_skill /= w_skill.sum(0, keepdims=True)
    bias_tutti = np.stack([np.nan_to_num(per_modello[k]["bias"]) if per_modello[k]["bias"] is not None else np.zeros(ny * nx) for k in ids])
    lim = np.stack([per_modello[k]["campi"]["lim"] for k in ids])            # [modello, ora, y, x]
    prec = np.stack([per_modello[k]["campi"]["prec"] for k in ids])
    misto = np.full((nore, ny, nx), np.nan, np.float32)
    prec_m = np.full((nore, ny, nx), np.nan, np.float32)
    spread = np.full((nore, ny, nx), np.nan, np.float32)
    migliore = np.full((nore, ny, nx), 255, np.uint8)
    pesi_ora = np.zeros((len(ids), nore, ny, nx), np.float32)
    for h, t in enumerate(ore):
        tau = max(0.0, (t - t0).total_seconds() / 3600)
        a = np.exp(-tau / TAU_PESI)
        L = lim[:, h].reshape(len(ids), -1)
        ok = np.isfinite(L)
        n_ok = ok.sum(0)
        w = np.where(ok, a * w_skill + (1 - a) / np.maximum(n_ok, 1), 0)
        s = w.sum(0)
        w = np.where(s > 0, w / np.where(s > 0, s, 1), 0)
        corr = np.clip(-a * bias_tutti / GAMMA_TW, -CORREZIONE_MAX, CORREZIONE_MAX)
        Lc = np.where(ok, L + corr, 0)
        mix = np.where(n_ok > 0, (w * Lc).sum(0), np.nan)
        misto[h] = mix.reshape(ny, nx)
        Pm = prec[:, h].reshape(len(ids), -1)
        prec_m[h] = np.where(n_ok > 0, (w * np.nan_to_num(Pm)).sum(0), np.nan).reshape(ny, nx)
        spread[h] = np.where(n_ok > 1, np.sqrt((w * (Lc - mix) ** 2).sum(0)), np.nan).reshape(ny, nx)
        ws = np.where(ok, w_skill, -1)
        migliore[h] = np.where(n_ok > 0, np.argmax(ws, axis=0), 255).reshape(ny, nx)
        pesi_ora[:, h] = w.reshape(len(ids), ny, nx)
    medi = {k: float(np.nanmean(w_skill[i])) for i, k in enumerate(ids)}
    for r in tabella:
        r["peso"] = round(100 * medi[r["id"]])
    print(f"  {'modello':13s} {'corsa':16s} {'errore medio':>13s} {'errore tipico':>14s} {'peso':>5s}")
    for r in tabella:
        b = "-" if r["bias"] is None else f"{r['bias']:+.1f} °C"
        e = "-" if r["rmse"] is None else f"{r['rmse']:.1f} °C"
        print(f"  {r['nome']:13s} {r['corsa']:16s} {b:>13s} {e:>14s} {r['peso']:>4d}%")

    # 6. omotermia
    print("\n6) Omotermia nelle valli")
    omo = omotermia(ter, misto, prec_m)
    if ter is not None:
        print(f"  abbassamento massimo nella finestra: {np.nanmax(omo):.0f} m")

    # 7. tabella delle localita'
    righe = tabella_localita(ore, t0, misto, omo, prec_m, ter)

    # 8. esportazione
    print("\n7) Mappa")
    dati = esporta(ore, t0, modelli, per_modello, misto, omo, prec_m, spread, migliore, pesi_ora, stazioni, libera,
                   residuo, A, ore_oss, ore_ver, mod_in_staz, tabella, ter, righe)
    html = scrivi_html(dati)
    print(f"  {html}  ({os.path.getsize(html) / 1e6:.1f} MB)   tempo totale {time.time() - t_inizio:.0f} s")
    D.pulisci_cache()
    if apri:
        try:
            import webbrowser
            webbrowser.open("file://" + os.path.abspath(html))
        except Exception:
            pass
    return {"ore": ore, "t0": t0, "misto": misto, "omo": omo, "prec": prec_m, "spread": spread, "tabella": tabella,
            "stazioni": stazioni, "libera": libera, "localita": righe, "html": html}


def tabella_localita(ore, t0, misto, omo, prec, ter):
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
        righe.append({"nome": nome, "lat": la, "lon": lo, "quota": q, "limite": val(misto), "omo": val(omo), "prec": val(prec)})
    return righe


def esporta(ore, t0, modelli, per_modello, misto, omo, prec, spread, migliore, pesi_ora, stazioni, libera, residuo, A,
            ore_oss, ore_ver, mod_in_staz, tabella, ter, righe):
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
                     "corsa_testo": ora_testo(per_modello[m["id"]]["mod"]["corsa"])} for m in modelli],
        "campi": {"lim": campi_lim, "omo": b64(codifica(omo, 10)), "prec": b64(codifica(prec, 0.1)),
                  "spread": b64(codifica(spread, 20)), "migliore": b64(migliore), "pesi": pesi},
        "griglia_pesi": gp,
        "dem": dem_per_mappa(ter),
        "stazioni": [{"rete": s_["rete"], "codice": s_["codice"], "nome": s_["nome"], "lat": round(s_["lat"], 5),
                      "lon": round(s_["lon"], 5), "quota": int(round(s_["quota"])), "libera": bool(libera[j]),
                      "residuo": None if not np.isfinite(residuo[j]) else round(float(residuo[j]), 2)}
                     for j, s_ in enumerate(stazioni)],
        "oss": oss,
        "verifica": {"modelli": {r["id"]: r for r in tabella}, "ore": len(ore_ver),
                     "nota": f"Temperatura dei modelli contro {int(libera.sum())} stazioni di libera atmosfera nelle ultime "
                             f"{len(ore_ver)} ore. Peso = media sull'area adesso; nelle ore successive i pesi tornano "
                             f"gradualmente uguali."},
        "sottotitolo": f"Veneto e Trentino-Alto Adige · elaborato {ora_testo(datetime.now(timezone.utc))}",
        "crediti": "Modelli: DWD (ICON-D2, ICON-D2-RUC), MeteoSvizzera (ICON-CH1), ItaliaMeteo-ARPAE (ICON-2I), "
                   "Météo-France (AROME), GeoSphere Austria (C-LAEF), via Open-Meteo dove indicato. Stazioni: Meteotrentino, "
                   "Provincia di Bolzano (CC0), ARPAV (CC BY 4.0). Terreno: Copernicus DEM, tasselli Terrarium (AWS). "
                   "Elaborazione sperimentale, non un servizio ufficiale.",
        "localita": [{"nome": r["nome"], "lat": r["lat"], "lon": r["lon"], "quota": r["quota"],
                      "limite": lista(r["limite"]), "omo": lista(r["omo"]), "prec": lista(r["prec"])} for r in righe],
        "parametri": {"tw_neve": TW_NEVE, "tau_pesi": TAU_PESI, "coeff_omotermia": COEFF_OMOTERMIA, "raggio_pesi_km": RAGGIO_PESI_KM},
    }
    os.makedirs(CARTELLA_USCITE, exist_ok=True)
    with open(os.path.join(CARTELLA_USCITE, "neve_dati.json"), "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, separators=(",", ":"))
    os.makedirs(os.path.join(CARTELLA_USCITE, "archivio"), exist_ok=True)
    arch = os.path.join(CARTELLA_USCITE, "archivio", f"neve_dati_{t0:%Y%m%dT%H}.json")
    with open(arch, "w", encoding="utf-8") as f:
        json.dump(dati, f, ensure_ascii=False, separators=(",", ":"))
    return dati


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
