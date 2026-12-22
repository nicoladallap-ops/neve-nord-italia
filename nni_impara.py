"""
nni_impara.py - la parte che impara dagli errori, evento dopo evento

Ogni esecuzione archivia le proprie previsioni nei punti delle stazioni (memoria/previsioni). Quelle successive le
confrontano con quello che e' successo davvero e aggiornano stazioni/apprendimento.json:

  modelli   errore medio di ogni modello e quanto gli errori si somigliano tra loro, per anticipo della previsione:
            da qui i pesi della miscela (due modelli che sbagliano insieme non contano doppio);
  valle     quanto le valli diventano piu' fredde dell'aria libera con la precipitazione (coefficienti di omotermia e
            cuscino freddo);
  fiducia   quanta parte della correzione conviene applicare a ogni anticipo: se in passato correggeva troppo scende
            da sola, e se peggiorava le cose va verso zero;
  margine   se il ± dichiarato e' troppo ottimista o pessimista;
  fase      a quale bulbo umido la neve diventa pioggia, dalle segnalazioni e dai sensori di altezza neve;
  vento     se la correzione del vento sulla precipitazione migliora o peggiora il confronto con i pluviometri.

Regole di prudenza, uguali per tutti:
  - si parte da valori fisici ragionevoli e ci si sposta solo quanto le prove lo giustificano;
  - ore vicine e stazioni vicine non sono prove indipendenti: una zona per un'ora conta 1/6 di prova;
  - la memoria si accorcia con gli eventi, non con i giorni: due settimane di sole non cancellano nulla.
"""
import csv
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np

FILE_STATO = "apprendimento.json"
FILE_REGISTRO = "registro_verifica.csv"
CARTELLA_MEMORIA = "memoria"
ANTICIPI = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36]      # ore di anticipo archiviate
FASCE = [(0, 3), (4, 8), (9, 15), (16, 26), (27, 40)]              # fasce di anticipo su cui si impara
NOMI_FASCE = ["1-3 h", "4-8 h", "9-15 h", "16-26 h", "27-36 h"]
GAMMA = 0.0055                                                      # °C/m, per passare da °C a metri di limite

# aria di valle: cause e coefficienti di partenza (°C), stimati sulle stazioni del 19-22 dicembre 2026. Il 18 dicembre,
# tenuto da parte, da' quasi gli stessi numeri: le valli sotto precipitazione sono piu' fredde dell'aria libera, e di piu'
# dove la fusione calcolata (omotermia, effetto volume) e' forte
CAUSE = ["aria libera", "valle, appena precipita", "valle, dopo ore di precipitazione", "valle, fusione calcolata"]
B0 = np.array([-0.10, -1.05, -0.30, -0.21])
SD0 = np.array([0.10, 0.25, 0.30, 0.06])
# la valle ha memoria: una parte delle variazioni dell'aria libera non entra. Quando in quota arriva aria mite la colonna
# diventa piu' stabile e la valle resta fredda (meta' del riscaldamento non entra); quando arriva aria fredda il
# rimescolamento e' piu' facile, ma una colonna satura e senza ricambio ne perde comunque quasi un terzo. Lo stato di
# partenza si perde in circa 17 ore. Valori stimati sulle stazioni di valle del 18-22 dicembre 2026 e provati su zone e
# giorni non usati per stimarli
MEM_CALDO, MEM_FREDDO, TAU_VALLE = 0.50, 0.30, 17.0
PROVA_VALLE, SD_ZONA = 1.0 / 12.0, 0.8     # una zona per un'ora vale 1/12 di prova; differenze tipiche tra una zona e l'altra (°C)
MEMORIA_EVENTI = 0.93                      # a ogni nuovo evento le prove vecchie contano il 7% in meno
PROVA = 1.0 / 6.0                          # peso di una zona per un'ora
N0_MODELLI, N0_COV = 6.0, 8.0              # prove "virtuali" dei valori di partenza
SD_COMUNE, SD_PROPRIO = 0.40, 0.55         # °C: errore condiviso da tutti i modelli e proprio di ognuno
PESO_MAX, PESO_MIN = 0.5, 0.05
ZONE_LON, ZONE_LAT = (11.05, 11.6, 12.1), (45.75, 46.4)
SOGLIA_T = 1.3


# ------------------------------------------------------------------ stato
def stato_iniziale():
    nb = len(FASCE)
    return {"versione": 2, "eventi": 0, "ultimo_evento": None, "ore_umide": 0, "ultima_lettura": None, "verificato_fino": None,
            "nato": None, "ripassato_fino": None,
            "valle": {"A": np.zeros((4, 4)).tolist(), "c": np.zeros(4).tolist()},
            "modelli": {"ids": [], "n": [[] for _ in range(nb)], "s": [[] for _ in range(nb)], "q": [[] for _ in range(nb)]},
            "fiducia": {"sxy": [0.0] * nb, "sxx": [0.0] * nb}, "margine": {"z2": [0.0] * nb, "n": [0.0] * nb},
            "fase": {"casi": []}}


def carica(cartella, verifica_v1=True):
    f = os.path.join(cartella, FILE_STATO)
    if os.path.exists(f):
        try:
            with open(f, encoding="utf-8") as fh:
                s = json.load(fh)
            base = stato_iniziale()
            base.update(s)
            return base
        except (ValueError, OSError) as err:
            print(f"  apprendimento non leggibile ({type(err).__name__}): riparto dai valori di partenza")
    s = stato_iniziale()
    if verifica_v1:
        eredita_v1(s, os.path.join(cartella, "verifica_modelli.csv"))
    return s


def salva(cartella, stato):
    os.makedirs(cartella, exist_ok=True)
    f = os.path.join(cartella, FILE_STATO)

    def arr(x):
        if isinstance(x, float):
            return round(x, 5)
        if isinstance(x, list):
            return [arr(v) for v in x]
        if isinstance(x, dict):
            return {k: arr(v) for k, v in x.items()}
        return x
    with open(f + ".part", "w", encoding="utf-8") as fh:
        json.dump(arr(stato), fh, ensure_ascii=False, indent=1)
    os.replace(f + ".part", f)


def fascia(anticipo):
    for k, (a, b) in enumerate(FASCE):
        if a <= anticipo <= b:
            return k
    return len(FASCE) - 1 if anticipo > FASCE[-1][1] else 0


def _espandi(stato, ids):
    """Aggiunge i modelli nuovi alle tabelle degli errori."""
    m = stato["modelli"]
    nuovi = [i for i in ids if i not in m["ids"]]
    if not nuovi and m["ids"]:
        return
    n0, n1 = len(m["ids"]), len(m["ids"]) + len(nuovi)
    m["ids"] = m["ids"] + nuovi
    for k in range(len(FASCE)):
        for nome, forma in (("n", (n1, n1)), ("q", (n1, n1)), ("s", (n1,))):
            v = np.zeros(forma)
            if n0:
                vecchio = np.asarray(m[nome][k], float)
                v[tuple(slice(0, n0) for _ in forma)] = vecchio
            m[nome][k] = v.tolist()


def eredita_v1(stato, nome):
    """Alla prima esecuzione parte da quello che la versione 1 aveva gia' misurato (stazioni/verifica_modelli.csv)."""
    if not os.path.exists(nome):
        return
    dati = {}
    with open(nome, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r.get("mse_lim") and int(r.get("n_lim") or 0) > 300:
                d = dati.setdefault(r["modello"], [])
                d.append((min(int(r["n_lim"]), 5000), float(r["bias_lim"]), float(r["mse_lim"])))
    if not dati:
        return
    ids = sorted(dati)
    _espandi(stato, ids)
    med = {i: (np.average([x[1] for x in d], weights=[x[0] for x in d]) * GAMMA,
               np.average([x[2] for x in d], weights=[x[0] for x in d]) * GAMMA ** 2) for i, d in dati.items()}
    m = stato["modelli"]
    for k, prove in enumerate((6.0, 4.0, 2.0, 2.0, 1.0)):          # quasi tutto misurato a breve anticipo
        n, s, q = (np.asarray(m[x][k], float) for x in ("n", "s", "q"))
        for a in ids:
            ia = m["ids"].index(a)
            s[ia] += prove * med[a][0]
            for b in ids:
                ib = m["ids"].index(b)
                va, vb = max(med[a][1] - med[a][0] ** 2, 0.05), max(med[b][1] - med[b][0] ** 2, 0.05)
                cov = va if a == b else 0.5 * np.sqrt(va * vb)
                n[ia, ib] += prove
                q[ia, ib] += prove * (cov + med[a][0] * med[b][0])
        m["n"][k], m["s"][k], m["q"][k] = n.tolist(), s.tolist(), q.tolist()


def segna_evento(stato, t, ore_umide):
    """Un evento nuovo comincia dopo almeno 24 ore senza precipitazione utile: li' la memoria si accorcia un po'."""
    ultimo = stato["ultimo_evento"]
    t_ = t.strftime("%Y-%m-%dT%H:%MZ")
    if ultimo is None or t - _t(ultimo) > timedelta(hours=24):
        stato["eventi"] += 1
        v = stato["valle"]
        v["A"] = (np.asarray(v["A"]) * MEMORIA_EVENTI).tolist()
        v["c"] = (np.asarray(v["c"]) * MEMORIA_EVENTI).tolist()
        m = stato["modelli"]
        for k in range(len(FASCE)):
            for x in ("n", "s", "q"):
                m[x][k] = (np.asarray(m[x][k], float) * MEMORIA_EVENTI).tolist()
        for d in (stato["fiducia"], stato["margine"]):
            for x in d:
                d[x] = [z * MEMORIA_EVENTI for z in d[x]]
    if ultimo is None or t > _t(ultimo):
        stato["ultimo_evento"] = t_
    stato["ore_umide"] += int(ore_umide)


def _t(testo):
    return datetime.strptime(testo, "%Y-%m-%dT%H:%MZ").replace(tzinfo=timezone.utc)


# ------------------------------------------------------------------ aria di valle
def cause(v, P6, C):
    """Variabili che spiegano lo scarto osservato - modello: aria libera, valle appena precipita, valle dopo ore di
    precipitazione (P6 = mm nelle ultime 6 ore), valle con la fusione calcolata (C, °C, effetto volume)."""
    v, P6, C = np.broadcast_arrays(np.asarray(v, float), np.asarray(P6, float), np.asarray(C, float))
    P6 = np.maximum(np.nan_to_num(P6), 0)
    return np.stack([np.ones_like(v), v * (1 - np.exp(-P6)), v * (1 - np.exp(-P6 / 5.0)), v * np.clip(np.nan_to_num(C), 0, 4)], axis=-1)


def coefficienti_valle(stato):
    """Media e deviazione dei quattro coefficienti: valori di partenza + quello che si e' imparato."""
    A0 = np.diag(1 / SD0 ** 2)
    A = A0 + np.asarray(stato["valle"]["A"], float)
    c = A0 @ B0 + np.asarray(stato["valle"]["c"], float)
    b = np.linalg.solve(A, c)
    return b, np.sqrt(np.diag(np.linalg.inv(A)))


def impara_valle(stato, X, y, zone, ore):
    """Aggiunge le prove delle letture nuove (scarto osservato - modelli, y) mentre precipita. Ogni zona in ogni ora
    conta come una sola prova, qualunque sia il numero di stazioni: quelle vicine vedono la stessa aria."""
    A, c = np.asarray(stato["valle"]["A"], float), np.asarray(stato["valle"]["c"], float)
    y = np.clip(y, -5, 3)
    gruppi = np.round(np.asarray(ore, float)).astype(int) * 100 + np.asarray(zone, int)
    prove = 0
    for q in np.unique(gruppi):
        qui = gruppi == q
        if qui.sum() < 5:
            continue
        w = PROVA_VALLE / (SD_ZONA ** 2 * qui.sum())
        A += w * X[qui].T @ X[qui]
        c += w * X[qui].T @ y[qui]
        prove += 1
    stato["valle"]["A"], stato["valle"]["c"] = A.tolist(), c.tolist()
    return prove


def fermo_a_zero(valle, aria):
    """Fusione ed evaporazione raffreddano la valle al massimo fino a 0 °C di bulbo umido. valle: raffreddamento (°C,
    negativo); aria: bulbo umido dell'aria libera alla stessa quota."""
    return np.where(aria > 0, np.maximum(valle, -np.maximum(aria, 0)), np.maximum(valle, 0)).astype(np.float32)


def bilancio_valle(partenza, aria, equilibrio, v, caldo=MEM_CALDO, freddo=MEM_FREDDO, tau=TAU_VALLE):
    """Scarto tra aria di valle e aria libera nelle ore future [ora, quota, cella], partendo da quello misurato adesso
    (partenza). aria: bulbo umido dell'aria libera [ora, quota, cella] con l'ora di partenza per prima; equilibrio:
    raffreddamento a cui la valle tende con quella precipitazione; v: grado di valle [quota, cella]."""
    e = np.float32(np.exp(-1.0 / tau))
    a, out = partenza.astype(np.float32), []
    for h in range(1, aria.shape[0]):
        d = aria[h] - aria[h - 1]
        a = a - np.where(d > 0, np.float32(caldo), np.float32(freddo)) * v * d      # l'aria nuova entra solo in parte
        eq = fermo_a_zero(equilibrio[h], aria[h])
        a = eq + (a - eq) * e
        out.append(a)
    return np.stack(out) if out else np.zeros((0,) + partenza.shape, np.float32)


# ------------------------------------------------------------------ modelli
def zona(lat, lon):
    return np.digitize(lon, ZONE_LON) * 3 + np.digitize(lat, ZONE_LAT)


def impara_modelli(stato, ids, e, w, zone, anticipo):
    """e: errore (previsto - osservato, °C) [modello, stazione]; w: peso di ogni stazione. Una prova per zona."""
    _espandi(stato, ids)
    m, k = stato["modelli"], fascia(anticipo)
    pos = [m["ids"].index(i) for i in ids]
    n, s, q = (np.asarray(m[x][k], float) for x in ("n", "s", "q"))
    for zz in np.unique(zone):
        qui = (zone == zz) & (w > 0)
        ok = np.isfinite(e) & qui[None, :]
        # stesse stazioni per tutti i modelli presenti: confronto alla pari
        presenti = ok.sum(1) >= 0.7 * max(qui.sum(), 1)
        if qui.sum() < 4 or presenti.sum() < 2:
            continue
        comuni = ok[presenti].all(0)
        if comuni.sum() < 4:
            continue
        ww = w[comuni] / w[comuni].sum()
        media = np.full(len(ids), np.nan)
        media[presenti] = np.clip(e[presenti][:, comuni], -5, 5) @ ww
        idx = np.where(presenti)[0]
        for a in idx:
            s[pos[a]] += PROVA * media[a]
            for b in idx:
                n[pos[a], pos[b]] += PROVA
                q[pos[a], pos[b]] += PROVA * media[a] * media[b]
    m["n"][k], m["s"][k], m["q"][k] = n.tolist(), s.tolist(), q.tolist()


def pesi_modelli(stato, ids, anticipo, breve=()):
    """Pesi e distorsione (°C) dei modelli a un certo anticipo: i pesi rendono minimo l'errore della miscela tenendo
    conto degli errori comuni. breve: modelli che ripartono ogni ora dalle osservazioni, un po' favoriti all'inizio."""
    nm = len(ids)
    prior = np.full((nm, nm), SD_COMUNE ** 2) + np.diag([(SD_PROPRIO * (0.8 if i in breve and anticipo <= 8 else 1.0)) ** 2 for i in ids])
    bias, C = np.zeros(nm), prior.copy()
    m, k = stato["modelli"], fascia(anticipo)
    if m["ids"]:
        n, s, q = (np.asarray(m[x][k], float) for x in ("n", "s", "q"))
        pos = [m["ids"].index(i) if i in m["ids"] else None for i in ids]
        grezzo = np.zeros(nm)
        for a in range(nm):
            if pos[a] is not None and n[pos[a], pos[a]] > 0:
                naa = n[pos[a], pos[a]]
                bias[a] = s[pos[a]] / (naa + N0_MODELLI)
                grezzo[a] = s[pos[a]] / naa
        for a in range(nm):
            for b in range(nm):
                if pos[a] is None or pos[b] is None:
                    continue
                nab = n[pos[a], pos[b]]
                if nab > 0:
                    # errore che resta dopo aver tolto la distorsione stimata
                    r = q[pos[a], pos[b]] / nab - bias[b] * grezzo[a] - bias[a] * grezzo[b] + bias[a] * bias[b]
                    C[a, b] = (nab * r + N0_COV * prior[a, b]) / (nab + N0_COV)
    C = (C + C.T) / 2 + 0.05 ** 2 * np.eye(nm)
    val, vec = np.linalg.eigh(C)
    C = (vec * np.maximum(val, 0.02)) @ vec.T
    w = np.linalg.solve(C, np.ones(nm))
    w = np.maximum(w / max(w.sum(), 1e-9), PESO_MIN)
    for _ in range(6):
        w = w / w.sum()
        if nm > 2:
            w = np.minimum(w, PESO_MAX)
    return w / w.sum(), bias, np.sqrt(np.diag(C))


# ------------------------------------------------------------------ fiducia, margine, fase, vento
def fiducia(stato, anticipo, forza=6.0):
    """Quanta parte della correzione (valli + stazioni) applicare: 1 = tutta."""
    k, f = fascia(anticipo), stato["fiducia"]
    return float(np.clip((f["sxy"][k] + forza) / (f["sxx"][k] + forza), 0.0, 1.3))


def fattore_margine(stato, anticipo, forza=8.0):
    k, m = fascia(anticipo), stato["margine"]
    return float(np.clip(np.sqrt((m["z2"][k] + forza) / (m["n"][k] + forza)), 0.6, 2.0))


def soglia_fase(stato, sd_partenza=0.25, larghezza=0.40):
    """Bulbo umido (°C) che separa neve e pioggia: parte da +1,3 °C e si sposta con le segnalazioni di fase."""
    casi = stato["fase"]["casi"]
    if not casi:
        return SOGLIA_T
    s = np.linspace(0.3, 2.3, 201)
    lp = -0.5 * ((s - SOGLIA_T) / sd_partenza) ** 2
    for tw, neve, peso in casi:
        p = 1 / (1 + np.exp(np.clip((tw - s) / larghezza, -30, 30)))
        lp += peso * np.log(np.clip(p if neve == 1 else (1 - p if neve == 0 else 4 * p * (1 - p)), 1e-6, 1))
    w = np.exp(lp - lp.max())
    return float((w * s).sum() / w.sum())


def aggiungi_fase(stato, tw, neve, peso):
    if np.isfinite(tw) and -1.5 < tw < 4:
        stato["fase"]["casi"] = (stato["fase"]["casi"] + [[round(float(tw), 2), neve, peso]])[-400:]


def forza_vento(cartella, giorni=90, forza=300.0):
    """Quanta parte della correzione del vento sulla precipitazione applicare: 0 finche' non dimostra di aiutare."""
    f = os.path.join(cartella, "verifica_pluviometri.csv")
    sxy = sxx = 0.0
    if os.path.exists(f):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter=";"):
                try:
                    sxy, sxx = sxy + float(r["sxy"]), sxx + float(r["sxx"])
                except (KeyError, ValueError, TypeError):
                    pass
    return float(np.clip(sxy / (sxx + forza), 0.0, 1.0)), sxx


# ------------------------------------------------------------------ previsioni archiviate e verifica
def archivia(t0, stazioni, ids, ore, campi, cartella=None):
    """Previsioni nei punti delle stazioni, da verificare nelle prossime ore. campi: tw_mod [ora, modello, stazione],
    tw_base, tw_piena, tw_fin, l_base, l_fin, sig, prec [ora, stazione]."""
    d = os.path.join(cartella or CARTELLA_MEMORIA, "previsioni")
    os.makedirs(d, exist_ok=True)
    idx, ant = [], []
    for a in ANTICIPI:
        t = t0 + timedelta(hours=a)
        if t in ore:
            idx.append(ore.index(t)); ant.append(a)

    def i16(x, scala):
        x = np.asarray(x, float) * scala
        return np.where(np.isfinite(x), np.clip(np.round(x), -32000, 32000), -32768).astype(np.int16)
    np.savez_compressed(os.path.join(d, f"{t0:%Y%m%dT%H}.npz"), anticipi=np.array(ant), ids=np.array(ids),
                        chiavi=np.array([f"{s['rete']}|{s['codice']}" for s in stazioni]),
                        tw_mod=i16(campi["tw_mod"][idx], 100),
                        **{k: i16(campi[k][idx], 100) for k in ("tw_base", "tw_piena", "tw_fin", "sig")},
                        l_fin=i16(campi["l_fin"][idx], 1), prec=i16(campi["prec"][idx], 10))
    limite = (t0 - timedelta(hours=max(ANTICIPI) + 12)).strftime("%Y%m%dT%H")
    for f in os.listdir(d):
        if f.endswith(".npz") and f[:-4] < limite:
            os.remove(os.path.join(d, f))


def _f(x, scala):
    x = x.astype(np.float32)
    return np.where(x == -32768, np.nan, x / scala)


def verifica(stato, t0, stazioni, v_s, A, ore_oss, cartella=None, cartella_stazioni="stazioni", impara=True):
    """Confronta le previsioni archiviate con le osservazioni delle ore non ancora verificate, aggiorna lo stato e
    aggiunge al registro una riga per metodo e fascia di anticipo. Restituisce quante ore ha verificato."""
    d = os.path.join(cartella or CARTELLA_MEMORIA, "previsioni")
    if not os.path.isdir(d) or not len(stazioni):
        return 0
    file = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    fino = _t(stato["verificato_fino"]) if stato["verificato_fino"] else t0 - timedelta(hours=48)
    ore = [t for t in ore_oss if fino < t <= t0]
    if not file or not ore:
        return 0
    chiave = {f"{s['rete']}|{s['codice']}": j for j, s in enumerate(stazioni)}
    lat = np.array([s["lat"] for s in stazioni]); lon = np.array([s["lon"] for s in stazioni])
    z = np.array([s["quota"] for s in stazioni], float)
    zz = zona(lat, lon)
    somme, ore_umide = {}, set()
    archivio = {}
    for f in file:
        archivio[datetime.strptime(f[:-4], "%Y%m%dT%H").replace(tzinfo=timezone.utc)] = os.path.join(d, f)
    for tr, nome in archivio.items():
        utili = [t for t in ore if int((t - tr).total_seconds() // 3600) in ANTICIPI]
        if not utili:
            continue
        try:
            with np.load(nome, allow_pickle=False) as dd:
                p = {k: dd[k] for k in dd.files}
        except (OSError, ValueError):
            continue
        js = np.array([chiave.get(c, -1) for c in p["chiavi"]])
        ok_st = js >= 0
        ids, ant = [str(x) for x in p["ids"]], [int(x) for x in p["anticipi"]]
        for t in utili:
            a = int((t - tr).total_seconds() // 3600)
            if a not in ant:
                continue
            h, k = ant.index(a), ore_oss.index(t)
            j = js[ok_st]
            tw = A["TW"][k, j].astype(float)
            dt = np.abs(A["DT"][k, j]) if "DT" in A else np.zeros(j.size)
            P = _f(p["prec"][h][ok_st], 10)
            p_oss = A["P"][k, j]
            ur = A["UR"][k, j]
            umido = (np.nan_to_num(p_oss) >= 0.2) | ((P >= 0.3) & (np.nan_to_num(ur, nan=100) >= 90))
            usa = umido & np.isfinite(tw) & (dt <= 0.6)
            if A.get("TW_stimato") is not None:
                usa &= ~A["TW_stimato"][k, j]
            base, piena, fin = (_f(p[x][h][ok_st], 100) for x in ("tw_base", "tw_piena", "tw_fin"))
            usa &= np.isfinite(base) & np.isfinite(fin) & (np.abs(tw - base) < 6)
            if usa.sum() < 15:
                continue
            ore_umide.add(t)
            jj = j[usa]
            twm = _f(p["tw_mod"][h][:, ok_st][:, usa], 100)
            lf, sg = _f(p["l_fin"][h][ok_st][usa], 1), _f(p["sig"][h][ok_st][usa], 100)
            to, zs, vs = tw[usa], z[jj], v_s[jj]
            b, pi, fi = base[usa], piena[usa], fin[usa]
            vicino = np.abs(zs - lf) <= 1000                       # lontano dal limite l'errore non conta
            if impara and vicino.sum() >= 10:
                # modelli: giudicati sull'aria libera (cime e pendii contano molto di piu' dei fondovalle)
                w = np.where(vicino, 1.0 / (0.25 + (1.1 * vs) ** 2), 0.0)
                val = pi - b                                       # parte di valle + stazioni, uguale per tutti
                impara_modelli(stato, ids, twm - (to - np.where(vs > 0.3, val, 0.0))[None, :], w, zz[jj], a)
                kf, fid, mar = fascia(a), stato["fiducia"], stato["margine"]
                for q in np.unique(zz[jj][vicino]):
                    qui = vicino & (zz[jj] == q)
                    if qui.sum() < 4:
                        continue
                    r, c = np.clip(to - b, -4, 4)[qui], (pi - b)[qui]
                    fid["sxy"][kf] += PROVA * float(np.mean(r * c)); fid["sxx"][kf] += PROVA * float(np.mean(c * c))
                    e2 = np.clip((to - fi)[qui], -4, 4) ** 2 / (sg[qui] ** 2 + 0.47 ** 2)
                    if np.isfinite(e2).any():
                        mar["z2"][kf] += PROVA * float(np.nanmean(e2)); mar["n"][kf] += PROVA
            # registro
            # stesso metro per tutti: dal bulbo umido previsto alla stazione, senza dipendere da come si definisce il limite
            metodi = {"mappa": fi, "solo modelli": b}
            metodi.update({mid: twm[im] for im, mid in enumerate(ids)})
            chiaro = (np.abs(to - SOGLIA_T) >= 0.2) & (np.abs(to - SOGLIA_T) <= 1.8)
            al_limite = np.abs(to - SOGLIA_T) <= 0.9
            for nome_m, twp in metodi.items():
                lp = zs + (twp - SOGLIA_T) / GAMMA
                e = twp - to
                g = np.isfinite(e)
                r = somme.setdefault((fascia(a), nome_m), np.zeros(8))
                r[:3] += [g.sum(), np.nansum(e), np.nansum(e ** 2)]
                el = np.clip(lp - (zs + (to - SOGLIA_T) / GAMMA), -1000, 1000)
                gl = np.isfinite(el) & al_limite
                r[3:6] += [gl.sum(), el[gl].sum(), (el[gl] ** 2).sum()]
                gf = np.isfinite(lp) & chiaro
                r[6:] += [gf.sum(), ((zs > lp) == (to < SOGLIA_T))[gf].sum()]
    if ore_umide:
        if impara:
            segna_evento(stato, max(ore_umide), len(ore_umide))
        _scrivi_registro(cartella_stazioni, t0, somme)
    stato["verificato_fino"] = max(ore).strftime("%Y-%m-%dT%H:%MZ")
    return len(ore_umide)


CAMPI_REGISTRO = ["ora_utc", "anticipo", "metodo", "n", "somma_e", "somma_e2", "n_lim", "somma_lim", "somma_lim2", "n_fase", "fase_giusta"]


def _scrivi_registro(cartella, t0, somme):
    f = os.path.join(cartella, FILE_REGISTRO)
    nuovo = not os.path.exists(f)
    os.makedirs(cartella, exist_ok=True)
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        if nuovo:
            w.writerow(CAMPI_REGISTRO)
        for (k, metodo), r in sorted(somme.items()):
            w.writerow([t0.strftime("%Y-%m-%dT%H:%MZ"), NOMI_FASCE[k], metodo, int(r[0]), f"{r[1]:.1f}", f"{r[2]:.1f}", int(r[3]),
                        f"{r[4]:.0f}", f"{r[5]:.0f}", int(r[6]), int(r[7])])


def riassunto_registro(cartella, t0, giorni=30):
    """Quanto ci ha azzeccato la mappa negli ultimi giorni, per anticipo: per la tabella della pagina."""
    f = os.path.join(cartella, FILE_REGISTRO)
    if not os.path.exists(f):
        return None
    tot = {}
    da = t0 - timedelta(days=giorni)
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            try:
                if _t(r["ora_utc"]) < da:
                    continue
                v = np.array([float(r[c]) for c in CAMPI_REGISTRO[3:]])
            except (KeyError, ValueError, TypeError):
                continue
            tot.setdefault((r["anticipo"], r["metodo"]), np.zeros(8))
            tot[(r["anticipo"], r["metodo"])] += v
    out = []
    for nome in NOMI_FASCE:
        riga = {"anticipo": nome}
        for metodo, et in (("mappa", "mappa"), ("solo modelli", "modelli")):
            v = tot.get((nome, metodo))
            if v is None or v[0] < 30:
                continue
            riga[et] = {"n": int(v[0]), "t": round(float(np.sqrt(v[2] / v[0])), 2),
                        "limite": round(float(np.sqrt(v[5] / v[3]))) if v[3] >= 15 else None,
                        "medio": round(float(v[4] / v[3])) if v[3] >= 15 else None,
                        "fase": round(100 * float(v[7] / v[6])) if v[6] >= 15 else None}
        if "mappa" in riga:
            out.append(riga)
    return {"giorni": giorni, "righe": out} if out else None


def racconto(stato):
    """Due righe leggibili su cosa ha imparato finora."""
    b, sd = coefficienti_valle(stato)
    righe = [f"  eventi visti: {stato['eventi']}, ore con precipitazione verificate: {stato['ore_umide']}"]
    righe.append("  fondovalle dopo 6 mm in 6 ore (1,5 °C di fusione calcolata): "
                 f"{float(cause(0.9, 6.0, 1.5) @ b):+.1f} °C rispetto ai modelli; coefficienti "
                 + ", ".join(f"{x:+.2f}±{s:.2f}" for x, s in zip(b, sd)))
    righe.append("  parte della correzione applicata: " + ", ".join(f"{n} {100 * fiducia(stato, (a + z) // 2):.0f}%"
                                                                      for n, (a, z) in zip(NOMI_FASCE, FASCE)))
    righe.append(f"  soglia neve/pioggia: {soglia_fase(stato):.2f} °C di bulbo umido ({len(stato['fase']['casi'])} casi di fase osservata)")
    return "\n".join(righe)
