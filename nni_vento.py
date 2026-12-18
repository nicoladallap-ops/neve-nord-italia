"""
nni_vento.py - effetti del vento sulla neve per neve_nord_italia

Tre effetti, calcolati su una griglia di circa 650 m e per blocchi di 6 ore:
  1. stau e ombra pluviometrica a scala di versante (modello lineare di Smith e Barstad, 2004): con il
     vento tra 850 e 700 hPa si calcola la precipitazione orografica sul terreno vero e su quello
     "visto" dai modelli (lisciato); la differenza e' cio' che i modelli non vedono;
  2. vento nei bassi strati contro i pendii (venti di valle, drenaggi): dove l'aria a 10 m sale lungo
     il pendio la precipitazione aumenta (nubi basse che "lavano" la neve che cade dall'alto), dove
     scende diminuisce;
  3. esposizione al vento per l'accumulo (indice di Winstral, 2002): creste e pendii sopravento
     perdono neve, conche e pendii sottovento ne raccolgono di piu'.
I fattori 1 e 2 cambiano la precipitazione, il 3 solo l'accumulo di neve. Le ampiezze (A_BASSI,
B_ACCUMULO) sono una prima stima: si verificano con i pluviometri a ogni esecuzione.
"""
import os

import numpy as np

# ------------------------------------------------------------------ parametri
PASSO_FINE = 4            # celle del DEM fine (circa 160 m) per cella della griglia del vento (circa 650 m)
ORE_BLOCCO = 6
LT = {"Cw": 0.002, "Hw": 2500.0, "tc": 1500.0, "tf": 1500.0, "Nm": 0.003, "liscio_km": 3.0}
A_BASSI = 0.5             # aumento relativo della precipitazione per 1 m/s di salita dell'aria lungo il pendio
DERIVA_KM = 1.0           # la neve prodotta sul pendio cade un po' piu' avanti, nel senso del vento
B_ACCUMULO = 0.02         # variazione dell'accumulo per grado di riparo (indice di Winstral)
SX_DISTANZA_M = 600.0       # distanza sopravento esaminata (deposito dietro le creste)
LIMITI_P = (0.4, 2.5)
LIMITI_ACC = (0.6, 1.5)


def griglia(ter):
    """Griglia di circa 650 m allineata al DEM fine: quota media e coordinate."""
    q = ter["q"]
    s = PASSO_FINE
    ny, nx = q.shape[0] // s, q.shape[1] // s
    h = q[:ny * s, :nx * s].reshape(ny, s, nx, s).mean(axis=(1, 3))
    lon = ter["lon_f"][:nx * s].reshape(nx, s).mean(1)
    lat = ter["lat_f"][:ny * s].reshape(ny, s).mean(1)
    dx = abs(lon[1] - lon[0]) * 111320 * np.cos(np.radians(lat.mean()))
    dy = abs(lat[0] - lat[1]) * 111320
    return {"h": h.astype(np.float32), "lon": lon, "lat": lat, "dx": dx, "dy": dy, "nx": nx, "ny": ny}


# ------------------------------------------------------------------ 1. Smith e Barstad
def precipitazione_lineare(h, dx, dy, U, V, p=LT):
    """Precipitazione orografica (mm/h) per un vento uniforme (U, V) in m/s."""
    pad = 64
    hp = np.pad(h, pad, mode="linear_ramp", end_values=0)
    Ny, Nx = hp.shape
    K, Lw = np.meshgrid(2 * np.pi * np.fft.fftfreq(Nx, dx), 2 * np.pi * np.fft.fftfreq(Ny, dy))
    sig = U * K + V * Lw
    kk = K ** 2 + Lw ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        m2 = (p["Nm"] ** 2 - sig ** 2) / sig ** 2 * kk
        m = np.where(m2 >= 0, np.sign(sig) * np.sqrt(np.abs(m2)), 1j * np.sqrt(np.abs(m2)))
        m = np.where(sig == 0, 0, m)
        P = p["Cw"] * 1j * sig * np.fft.fft2(hp) / ((1 - 1j * m * p["Hw"]) * (1 + 1j * sig * p["tc"]) * (1 + 1j * sig * p["tf"]))
    P = np.nan_to_num(P)
    return np.real(np.fft.ifft2(P))[pad:-pad, pad:-pad] * 3600.0


def delta_lineare(g, U, V):
    """Quanto cambia la precipitazione orografica passando dal terreno lisciato a quello vero."""
    from scipy.ndimage import gaussian_filter
    if "h_liscio" not in g:
        s = LT["liscio_km"] * 1000
        g["h_liscio"] = gaussian_filter(g["h"].astype(float), sigma=(s / g["dy"], s / g["dx"]))
    if abs(U) + abs(V) < 1:
        return np.zeros_like(g["h"], dtype=float)
    return precipitazione_lineare(g["h"].astype(float), g["dx"], g["dy"], U, V) - \
        precipitazione_lineare(g["h_liscio"], g["dx"], g["dy"], U, V)


# ------------------------------------------------------------------ 2. vento nei bassi strati
def salita_pendio(g, u, v):
    """Velocita' verticale imposta dal pendio all'aria a 10 m (m/s): w = u dh/dx + v dh/dy,
    presa un po' sopravento (la neve generata sul pendio cade circa 1 km piu' avanti)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    h = gaussian_filter(g["h"].astype(float), 1.0)
    dhdy, dhdx = np.gradient(h, g["dy"], g["dx"])
    dhdy = -dhdy                                     # le righe vanno da nord a sud
    w = u * dhdx + v * dhdy
    vel = np.hypot(u, v)
    sx = np.where(vel > 0.5, u / np.maximum(vel, 1e-6), 0) * DERIVA_KM * 1000 / g["dx"]
    sy = np.where(vel > 0.5, v / np.maximum(vel, 1e-6), 0) * DERIVA_KM * 1000 / g["dy"]
    rr, cc = np.indices(w.shape).astype(float)
    return map_coordinates(w, [rr + sy, cc - sx], order=1, mode="nearest")   # valore preso sopravento


# ------------------------------------------------------------------ 3. esposizione (Winstral)
def indice_riparo(ter, cartella="dem"):
    """Indice di Winstral per 8 direzioni di provenienza del vento (N, NE, ..., NW), in gradi, sul
    DEM fine, poi mediato sulla griglia di 650 m. Positivo = riparato, negativo = esposto. In cache."""
    nome = os.path.join(cartella, "riparo_vento_650m.npz")
    s = PASSO_FINE
    q = ter["q"].astype(np.float32)
    ny, nx = q.shape[0] // s, q.shape[1] // s
    if os.path.exists(nome):
        d = np.load(nome)
        if d["sx"].shape == (8, ny, nx):
            return d["sx"]
    dxf = abs(ter["lon_f"][1] - ter["lon_f"][0]) * 111320 * np.cos(np.radians(ter["lat_f"].mean()))
    dyf = abs(ter["lat_f"][0] - ter["lat_f"][1]) * 111320
    passo = min(dxf, dyf)
    out = np.zeros((8, ny, nx), np.float32)
    H, W = q.shape
    for k in range(8):
        az = np.radians(45 * k)                     # direzione da cui arriva il vento
        e, n = np.sin(az), np.cos(az)
        mx = np.full(q.shape, -90.0, np.float32)
        for i in range(1, int(SX_DISTANZA_M / passo) + 1):
            dist = i * passo
            di, dj = int(round(-n * dist / dyf)), int(round(e * dist / dxf))
            sp = np.full(q.shape, np.nan, np.float32)
            r0, r1 = max(0, -di), min(H, H - di)
            c0, c1 = max(0, -dj), min(W, W - dj)
            sp[r0:r1, c0:c1] = q[r0 + di:r1 + di, c0 + dj:c1 + dj]
            ang = np.degrees(np.arctan((sp - q) / dist))
            mx = np.fmax(mx, np.where(np.isnan(ang), -90, ang))
        mx[mx <= -89] = 0
        out[k] = mx[:ny * s, :nx * s].reshape(ny, s, nx, s).mean(axis=(1, 3))
    os.makedirs(cartella, exist_ok=True)
    np.savez_compressed(nome, sx=out)
    return out


def riparo_per_direzione(sx, direzione):
    """Indice di riparo per una direzione di provenienza qualsiasi (interpolando tra gli 8 settori)."""
    f = (direzione % 360) / 45.0
    k0 = int(np.floor(f)) % 8
    k1 = (k0 + 1) % 8
    a = f - np.floor(f)
    return sx[k0] * (1 - a) + sx[k1] * a


# ------------------------------------------------------------------ insieme
def fattori(g, sx, blocchi):
    """blocchi: lista di dict con P (mm/h medi, griglia 650 m), u10, v10 (griglia 650 m), U, V
    (vento uniforme 850-700 hPa per Smith e Barstad) e Uq, Vq (vento in quota medio per il riparo).
    Restituisce per ogni blocco il fattore sulla precipitazione e quello sull'accumulo."""
    fp, fa = [], []
    for b in blocchi:
        P = b["P"]
        piove = P >= 0.2
        dP = delta_lineare(g, b["U"], b["V"])
        f_lin = np.where(piove, np.clip((P + dP) / np.maximum(P, 0.2), 0.5, 2.0), 1.0)
        w = salita_pendio(g, b["u10"], b["v10"])
        f_bassi = np.where(piove, np.clip(1 + A_BASSI * w, 0.6, 1.8), 1.0)
        f = np.clip(f_lin * f_bassi, *LIMITI_P)
        vel = float(np.hypot(b["Uq"], b["Vq"]))
        provenienza = (np.degrees(np.arctan2(-b["Uq"], -b["Vq"])) + 360) % 360
        forza = np.clip((vel - 4) / 8, 0, 1)
        rip = riparo_per_direzione(sx, provenienza)
        rip = rip - np.median(rip)                  # la neve si sposta, non si crea: in media il fattore resta 1
        f_acc = np.clip(1 + B_ACCUMULO * rip * forza, *LIMITI_ACC)
        fp.append(f.astype(np.float32))
        fa.append(f_acc.astype(np.float32))
    return fp, fa


def campiona_650(g, campo, lat, lon):
    """Valore (vicino piu' prossimo) di un campo della griglia 650 m nei punti dati."""
    i = np.clip(np.round((g["lat"][0] - np.asarray(lat)) / (g["lat"][0] - g["lat"][1])).astype(int), 0, g["ny"] - 1)
    j = np.clip(np.round((np.asarray(lon) - g["lon"][0]) / (g["lon"][1] - g["lon"][0])).astype(int), 0, g["nx"] - 1)
    return campo[i, j]
