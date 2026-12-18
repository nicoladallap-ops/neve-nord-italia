"""
nni_profili.py - lame calde in quota, inversioni, colonna vicina a 0 °C e gelicidio

Dai modelli che danno il profilo verticale (AROME, ICON-2I, C-LAEF) si ricostruisce la temperatura
dal fondovalle fino a 3500 m, cella per cella. Vicino al suolo il profilo viene corretto con i laghi
d'aria fredda misurati dalle stazioni (i modelli, con valli piu' larghe e meno profonde, li perdono
quasi sempre). Poi, dove precipita, si classifica il tipo di precipitazione con il metodo di
Bourgouin (2000): si confronta l'energia disponibile per fondere la neve nello strato caldo in quota
(PA) con quella per ricongelare le gocce nello strato freddo vicino al suolo (NA).

Categorie (0 = niente di particolare):
  1  colonna vicina a 0 °C per molte centinaia di metri: il limite neve e' molto incerto e con
     precipitazione intensa puo' scendere fino al fondovalle
  2  lama calda debole: neve parzialmente fusa, neve bagnata mista a pioggia
  3  pioggia che gela al suolo (gelicidio)
  4  gelicidio misto a granuli di ghiaccio
  5  granuli di ghiaccio (le gocce ricongelano prima di arrivare al suolo)
"""
import numpy as np

QUOTE = np.arange(0.0, 3501.0, 100.0)       # quote del profilo ricostruito (m)
G = 9.81
SPESSORE_LAGO = 300.0                       # spessore dello strato corretto con le stazioni (m)
TAU_LAGO = 12.0                             # ore: il lago d'aria fredda osservato si attenua nella previsione
PREC_MIN = 0.2                              # mm/h: sotto, nessuna categoria
NOMI = {0: "", 1: "colonna vicina a 0 °C", 2: "neve parzialmente fusa (lama calda debole)",
        3: "pioggia che gela (gelicidio)", 4: "gelicidio misto a granuli di ghiaccio", 5: "granuli di ghiaccio"}


def profilo_su_quote(t_liv, z_liv, t_sup, z_sup):
    """Temperatura su QUOTE per ogni cella, da livelli di pressione [k, cella] e superficie [cella].
    Sotto la superficie del modello (valli piu' profonde del terreno del modello) si prolunga con
    il gradiente standard."""
    n = t_sup.size
    Zp = np.vstack([z_sup[None, :]] + [z[None, :] for z in z_liv])
    Tp = np.vstack([t_sup[None, :]] + [t[None, :] for t in t_liv])
    sotto = Zp[1:] <= z_sup[None, :] + 20
    Zp[1:][sotto] = np.nan
    Tp[1:][sotto] = np.nan
    ordine = np.argsort(np.where(np.isnan(Zp), np.inf, Zp), axis=0)
    Zp, Tp = np.take_along_axis(Zp, ordine, 0), np.take_along_axis(Tp, ordine, 0)
    validi = np.isfinite(Zp).sum(0)
    out = np.full((QUOTE.size, n), np.nan, np.float32)
    for k, H in enumerate(QUOTE):
        j = np.clip((Zp <= H).sum(0) - 1, 0, None)               # ultimo punto sotto H
        j1 = np.minimum(j + 1, np.maximum(validi - 1, 0))
        z0 = np.take_along_axis(Zp, j[None], 0)[0]; z1 = np.take_along_axis(Zp, j1[None], 0)[0]
        t0 = np.take_along_axis(Tp, j[None], 0)[0]; t1 = np.take_along_axis(Tp, j1[None], 0)[0]
        f = np.where(z1 > z0, (H - z0) / np.where(z1 > z0, z1 - z0, 1), 0.0)
        v = t0 + np.clip(f, 0, 1) * (t1 - t0)
        v = np.where(H < z_sup, t_sup + 0.0065 * (z_sup - H), v)  # sotto il terreno del modello
        ztop = np.take_along_axis(Zp, np.maximum(validi - 1, 0)[None], 0)[0]
        v = np.where(H > ztop + 300, np.nan, v)                    # sopra l'ultimo livello: niente
        out[k] = np.where(validi > 0, v, np.nan)
    return out


def lago_freddo(stazioni, T_oss, prof, campiona_quota, fondo, xy_c, xy_s, tpi, raggio=15.0):
    """Quanto le stazioni di fondovalle sono piu' fredde del profilo dei modelli alla loro quota:
    campo (<= 0) sulle celle vicine, solo dove la stazione e' vicina alla quota del fondovalle."""
    if not len(stazioni):
        return np.zeros(fondo.size, np.float32)
    z = np.array([s["quota"] for s in stazioni], float)
    tm = campiona_quota(prof, z)                                    # profilo del modello alla quota della stazione
    a = np.minimum(T_oss - tm, 0.0)
    ok = np.isfinite(a) & (tpi < 30)
    if not ok.any():
        return np.zeros(fondo.size, np.float32)
    d2 = ((xy_c[:, None, :] - xy_s[None, ok, :]) ** 2).sum(-1)
    vicino = np.abs(z[ok][None, :] - fondo[:, None]) < 250
    K = np.exp(-d2 / raggio ** 2) * vicino
    s = K.sum(1)
    return np.where(s > 0.05, (K @ a[ok]) / np.maximum(s, 1e-6) * np.minimum(1, s / 0.5), 0.0).astype(np.float32)


def classifica(T, TW, fondo, P):
    """Categoria e informazioni sulla lama calda per ogni cella. T, TW: [quota, cella] gia' corretti."""
    n = fondo.size
    TK = T + 273.15
    sopra = QUOTE[:, None] >= fondo[None, :] - 1
    # temperatura al fondovalle (interpolazione lineare sulle quote)
    k = np.clip((fondo / 100.0).astype(int), 0, QUOTE.size - 2)
    fr = np.clip(fondo / 100.0 - k, 0, 1)
    idx = np.arange(n)
    Tf = T[k, idx] * (1 - fr) + T[k + 1, idx] * fr
    cat = np.zeros(n, np.uint8)
    naso_t = np.full(n, np.nan, np.float32)
    naso_z = np.full(n, np.nan, np.float32)
    Tv = np.where(sopra, T, np.nan)
    # lama calda sopra uno strato freddo al suolo
    jmax = np.nanargmax(np.where(np.isfinite(Tv), Tv, -99), axis=0)
    Tmax = Tv[jmax, idx]
    lama = (Tf < 0) & (Tmax > 0) & np.isfinite(Tf)
    dz = 100.0
    caldo = np.where(sopra & (T > 0), G * T / TK * dz, 0.0)
    PA = np.nansum(caldo, axis=0)
    # strato freddo dal fondovalle fino alla base della lama calda
    sotto_lama = sopra & (QUOTE[:, None] < QUOTE[jmax][None, :])
    freddo = np.where(sotto_lama & (T < 0), G * (-T) / TK * dz, 0.0)
    NA = np.nansum(freddo, axis=0)
    piove = np.nan_to_num(P) >= PREC_MIN
    c2 = lama & piove & (PA >= 2) & (PA < 13.2)
    c3 = lama & piove & (PA >= 13.2) & (NA < 46 + 0.66 * PA)
    c5 = lama & piove & (PA >= 13.2) & (NA > 66 + 0.66 * PA)
    c4 = lama & piove & (PA >= 13.2) & ~c3 & ~c5
    cat[c2], cat[c3], cat[c4], cat[c5] = 2, 3, 4, 5
    naso_t[lama] = Tmax[lama]
    naso_z[lama] = QUOTE[jmax][lama]
    # colonna vicina a 0 °C: spessore dello strato con bulbo umido tra -0,5 e +1,5 °C sopra il fondovalle
    vicino0 = sopra & (TW >= -0.5) & (TW <= 1.5)
    spessore = vicino0.sum(0) * dz
    c1 = (cat == 0) & piove & (spessore >= 500) & (np.nan_to_num(P) >= 0.5)
    cat[c1] = 1
    return cat, naso_t, naso_z, Tf, spessore
