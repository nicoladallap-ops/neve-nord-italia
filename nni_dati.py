"""
nni_dati.py - acquisizione dei dati per neve_nord_italia (Veneto e Trentino-Alto Adige)

  - stazioni: Meteotrentino, Provincia di Bolzano (Alto Adige), ARPAV (da collegare)
  - modelli: ICON-D2 e ICON-D2-RUC dal DWD; ICON-CH1 (MeteoSvizzera), ICON-2I (ItaliaMeteo-ARPAE),
    AROME 2,5 km (Meteo-France) e C-LAEF (GeoSphere Austria) dai file a griglia di Open-Meteo su
    Amazon S3 (dati aperti, senza limiti di chiamate)
  - terreno reale: Copernicus DEM GLO-90
Tutto quello che si scarica resta nelle sottocartelle cache/, stazioni/ e dem/.
"""
import asyncio
import csv
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import requests

TZ = ZoneInfo("Europe/Rome")
BBOX = (10.35, 13.15, 44.75, 47.12)          # lon min, lon max, lat min, lat max
MARGINE = 0.1
# griglia comune su cui si confrontano e mescolano i modelli (circa 2,3 x 2,2 km), righe da nord a sud
GRIGLIA = {"lon0": 10.35, "dlon": 0.03, "nx": 94, "lat_n": 47.11, "dlat": 0.02, "ny": 119}
CARTELLA_DEM, CARTELLA_CACHE, CARTELLA_STAZIONI = "dem", "cache", "stazioni"
DWD_BASE = "https://opendata.dwd.de/weather/nwp/v1/m"
DEM_BASE = "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com"
MT_BASE = "https://dati.meteotrentino.it/service.asmx"
MT_ELENCO = ["getListOfMeteoStations", "listaStazioni"]
MT_DATI = ["getLastDataOfMeteoStation", "ultimiDatiStazione"]

LIVELLI_AROME = [1000, 950, 925, 900, 850, 800, 750, 700]
MODELLI = [
    {"id": "icon_d2_ruc", "nome": "ICON-D2-RUC", "fonte": "dwd", "dwd": "icon-d2-ruc", "ore_max": 27,
     "colore": "#D55E00", "risoluzione": "2,2 km"},
    {"id": "icon_d2", "nome": "ICON-D2", "fonte": "dwd", "dwd": "icon-d2", "ore_max": 48,
     "colore": "#E69F00", "risoluzione": "2,2 km"},
    {"id": "icon_ch1", "nome": "ICON-CH1", "fonte": "om", "om": "meteoswiss_icon_ch1", "colore": "#CC79A7",
     "risoluzione": "1 km", "variabili": ["temperature_2m", "relative_humidity_2m", "precipitation",
                                          "snowfall_height", "freezing_level_height",
                                          "wind_u_component_10m", "wind_v_component_10m"]},
    {"id": "icon_2i", "nome": "ICON-2I", "fonte": "om", "om": "italia_meteo_arpae_icon_2i", "colore": "#009E73",
     "risoluzione": "2,2 km", "variabili": ["temperature_2m", "relative_humidity_2m", "precipitation",
                                            "snowfall_water_equivalent", "snowfall_height", "freezing_level_height"] +
     [f"wind_{p}_{l}" for p in ("speed", "direction") for l in ("10m", "850hPa", "700hPa")] +
     [f"{p}_{l}hPa" for p in ("temperature", "relative_humidity", "geopotential_height") for l in (1000, 925, 850, 700)]},
    {"id": "arome", "nome": "AROME 2,5 km", "fonte": "om", "om": "meteofrance_arome_france0025", "colore": "#0072B2",
     "risoluzione": "2,5 km", "variabili": ["temperature_2m", "relative_humidity_2m", "precipitation",
                                            "snowfall_water_equivalent"] +
     [f"{p}_{l}hPa" for p in ("temperature", "relative_humidity", "geopotential_height") for l in LIVELLI_AROME] +
     [f"wind_{c}_component_{l}" for c in ("u", "v") for l in ("10m", "850hPa", "700hPa")]},
    {"id": "claef", "nome": "C-LAEF", "fonte": "om", "om": "geosphere_claef_austria", "colore": "#56B4E9",
     "risoluzione": "2,5 km", "variabili": ["temperature_2m", "relative_humidity_2m", "precipitation",
                                            "snowfall_water_equivalent", "snowfall_height"] +
     [f"{p}_{l}hPa" for p in ("temperature", "relative_humidity", "geopotential_height") for l in (1000, 950, 925, 900, 850, 800, 700)]},
]

session = requests.Session()
session.headers["User-Agent"] = "neve_nord_italia (uso personale)"

_ORA_FINTA = None


def imposta_ora(t=None):
    """Fa credere al programma che adesso sia t (UTC): serve a ripassare i giorni passati. None = ora vera."""
    global _ORA_FINTA
    _ORA_FINTA = t


def adesso_utc():
    return _ORA_FINTA or datetime.now(timezone.utc)


def in_ripasso():
    return _ORA_FINTA is not None


# ================================================================== Meteotrentino (come in ruc_con_dem_con_dati_meteotrentino)
def _nome(tag):
    """Nome di un elemento XML senza lo spazio dei nomi."""
    return tag.rsplit("}", 1)[-1]


def _numero(testo):
    if testo is None:
        return None
    testo = testo.strip().replace(",", ".")
    try:
        v = float(testo)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def _tempo_utc(testo):
    """Data e ora di Meteotrentino in UTC: '2026-11-25T14:15:00+01' ha il fuso;
    senza fuso e' l'ora solare (UTC+1), come nel vecchio servizio in italiano."""
    if not testo or "T" not in testo.strip().replace(" ", "T"):
        return None
    giorno, ora = testo.strip().replace(" ", "T").split("T", 1)
    ora = re.sub(r"\.\d+", "", ora)                       # niente frazioni di secondo
    ora = ora[:-1] + "+00:00" if ora.endswith("Z") else ora
    ora = re.sub(r"([+-]\d{2})$", r"\1:00", ora)          # +01   -> +01:00
    ora = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", ora)   # +0100 -> +01:00
    try:
        t = datetime.fromisoformat(f"{giorno}T{ora}")
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone(timedelta(hours=1)))
    return t.astimezone(timezone.utc)


def _xml(contenuto):
    radice = ET.fromstring(contenuto)
    # alcuni servizi .asmx restituiscono l'XML come testo dentro un elemento <string>
    if _nome(radice.tag) == "string" and (radice.text or "").lstrip().startswith("<"):
        radice = ET.fromstring(radice.text.strip().encode("utf-8"))
    return radice


def scarica_mt(base_mt, servizi, parametri=None, timeout=30):
    """Primo servizio Meteotrentino che risponde con un XML: (radice, servizio, base, byte).
    Se il certificato https da' problemi riprova in http (sono dati pubblici)."""
    basi = [base_mt] + ([base_mt.replace("https://", "http://", 1)] if base_mt.startswith("https://") else [])
    ultimo = None
    for servizio in servizi:
        for b in basi:
            try:
                r = session.get(f"{b}/{servizio}", params=parametri, timeout=timeout)
            except requests.exceptions.SSLError:
                ultimo = "problema con il certificato https"
                continue
            except requests.exceptions.Timeout:
                ultimo = "non risponde in tempo"
                break
            except requests.exceptions.ConnectionError:
                ultimo = "connessione non riuscita: controlla internet"
                break
            except requests.RequestException as err:
                ultimo = type(err).__name__
                break
            if r.status_code != 200:
                ultimo = f"HTTP {r.status_code}"
                break
            try:
                return _xml(r.content), servizio, b, r.content
            except ET.ParseError as err:
                ultimo = f"risposta non XML ({err})"
                break
    raise RuntimeError(f"servizio Meteotrentino non raggiungibile ({ultimo})")


CAMPI_ANAGRAFICA = {"code": "codice", "codice": "codice", "name": "nome", "nome": "nome",
                    "shortname": "breve", "nomebreve": "breve", "elevation": "quota", "quota": "quota",
                    "latitude": "lat", "latitudine": "lat", "longitude": "lon", "longitudine": "lon",
                    "enddate": "fine", "fine": "fine"}


def anagrafica_stazioni(base_mt, riferimento):
    """Stazioni Meteotrentino nel riquadro, attive all'ora di riferimento (codice, nome,
    quota, lat, lon). L'elenco si scarica al massimo una volta al giorno (copia in stazioni/)."""
    os.makedirs(CARTELLA_STAZIONI, exist_ok=True)
    copia = os.path.join(CARTELLA_STAZIONI, "mt_anagrafica.xml")
    radice = None
    if os.path.exists(copia) and time.time() - os.path.getmtime(copia) < 86400:
        try:
            with open(copia, "rb") as f:
                radice = _xml(f.read())
        except (OSError, ET.ParseError):
            radice = None
    if radice is None:
        try:
            radice, _, _, grezzo = scarica_mt(base_mt, MT_ELENCO)
            with open(copia + ".part", "wb") as f:
                f.write(grezzo)
            os.replace(copia + ".part", copia)
        except (RuntimeError, OSError):
            if not os.path.exists(copia):
                raise
            print("  elenco delle stazioni non aggiornato: uso la copia salvata")
            with open(copia, "rb") as f:
                radice = _xml(f.read())
    stazioni = []
    for el in radice.iter():
        if _nome(el.tag) not in ("pointOfMeasureInfo", "anagrafica"):
            continue
        s = {}
        for figlio in el:
            chiave = CAMPI_ANAGRAFICA.get(_nome(figlio.tag))
            if chiave:
                s[chiave] = (figlio.text or "").strip()
        lat, lon, quota = _numero(s.get("lat")), _numero(s.get("lon")), _numero(s.get("quota"))
        if not s.get("codice") or lat is None or lon is None or quota is None:
            continue
        fine = _tempo_utc(s.get("fine"))
        if fine is not None and fine < riferimento - timedelta(days=2):
            continue                                   # stazione gia' chiusa
        if not (BBOX[0] - MARGINE <= lon <= BBOX[1] + MARGINE and BBOX[2] - MARGINE <= lat <= BBOX[3] + MARGINE):
            continue
        stazioni.append({"codice": s["codice"], "nome": s.get("nome") or s["codice"],
                         "quota": quota, "lat": lat, "lon": lon})
    return stazioni


# elemento con data e valori -> variabile (servizio in inglese e vecchio servizio in italiano)
VAR_CONTENITORE = {"air_temperature": "T", "temperatura_aria": "T", "relative_humidity": "UR",
                   "umidita_relativa": "UR", "precipitation": "P", "precipitazione": "P",
                   "snow_depth": "HS"}
VAR_VALORE = {"temperatura": "T", "rh": "UR", "pioggia": "P", "v": "V", "d": "D",
              "speed_value": "V", "direction_value": "D", "windgust": "RAF"}
VAR_ARCHIVIO = ["T", "UR", "P", "HS", "V", "D", "RAF"]
LIMITI_VAR = {"T": (-45, 45), "UR": (1, 105), "P": (0, 200), "HS": (0, 800),
              "V": (0, 80), "D": (0, 360), "RAF": (0, 100)}


def leggi_osservazioni(radice):
    """Osservazioni di una stazione: {variabile: {istante UTC: valore}}."""
    oss = {}
    for el in radice.iter():
        figli = list(el)
        testo_ora = next((f.text for f in figli if _nome(f.tag) in ("date", "data")), None)
        t = _tempo_utc(testo_ora) if testo_ora else None
        if t is None:
            continue
        contenitore = VAR_CONTENITORE.get(_nome(el.tag))
        for f in figli:
            nome = _nome(f.tag)
            var = VAR_VALORE.get(nome) or (contenitore if nome == "value" else None)
            v = _numero(f.text) if var else None
            if v is None:
                continue
            lo, hi = LIMITI_VAR[var]
            if lo <= v <= hi:
                oss.setdefault(var, {})[t] = min(v, 100.0) if var == "UR" else v
    return oss


def osservazioni_recenti(base_mt, stazioni):
    """Ultime ~48 ore di ogni stazione (in parallelo): {codice: osservazioni}."""
    tutte, errori = {}, 0
    if not stazioni:
        return tutte
    # il primo nome di servizio che funziona vale per tutte le stazioni (provo fino a 3 stazioni)
    for k, s in enumerate(stazioni[:3]):
        try:
            radice, servizio, base, grezzo = scarica_mt(base_mt, MT_DATI, {"codice": s["codice"]})
            break
        except RuntimeError:
            if k == min(2, len(stazioni) - 1):
                raise
    tutte[s["codice"]] = leggi_osservazioni(radice)
    try:   # una risposta d'esempio, per controllare il formato se qualcosa non torna
        with open(os.path.join(CARTELLA_STAZIONI, "mt_esempio_risposta.xml"), "wb") as f:
            f.write(grezzo)
    except OSError:
        pass
    stazioni = [x for x in stazioni if x["codice"] not in tutte]

    def una(codice):
        r, _, _, _ = scarica_mt(base, [servizio], {"codice": codice}, timeout=25)
        return leggi_osservazioni(r)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futuri = {ex.submit(una, s["codice"]): s["codice"] for s in stazioni}
        for f in as_completed(futuri):
            try:
                tutte[futuri[f]] = f.result()
            except Exception:
                errori += 1
    if errori:
        print(f"  {errori} stazioni non hanno risposto")
    return tutte



def valore_ora(serie, t, finestra_min=10):
    """Valore all'istante t (il piu' vicino entro qualche minuto), oppure None."""
    if not serie:
        return None
    migliore, dmin = None, finestra_min * 60 + 1
    for ti, v in serie.items():
        d = abs((ti - t).total_seconds())
        if d < dmin:
            migliore, dmin = v, d
    return migliore


def somma_ora(serie, t):
    """Precipitazione dell'ora che finisce all'istante t (somma dei valori ogni 15 minuti)."""
    if not serie:
        return None
    valori = [v for ti, v in serie.items() if t - timedelta(minutes=59) <= ti <= t]
    return float(sum(valori)) if len(valori) >= 3 else None


def rugiada(t_c, ur):
    """Temperatura di rugiada (°C) da temperatura (°C) e umidita' relativa (%), formula di Magnus."""
    g = np.log(np.clip(ur, 1, 100) / 100) + 17.67 * t_c / (243.5 + t_c)
    return 243.5 * g / (17.67 - g)



def bulbo_umido(t_c, td_c, z_m):
    """Temperatura di bulbo umido (°C) da T e Td (°C) e quota (m), per bisezione."""
    t_c, td_c = np.asarray(t_c, float), np.asarray(td_c, float)
    p = 1013.25 * (1 - 2.25577e-5 * np.asarray(z_m, float)) ** 5.25588  # hPa
    es = lambda x: 6.112 * np.exp(17.67 * x / (x + 243.5))
    e = es(td_c)
    gamma = 6.46e-4 * p  # costante psicrometrica (hPa/K)
    lo, hi = np.minimum(t_c, td_c), np.maximum(t_c, td_c)
    for _ in range(40):
        mid = (lo + hi) / 2
        sopra = es(mid) - gamma * (t_c - mid) - e > 0
        hi = np.where(sopra, mid, hi)
        lo = np.where(sopra, lo, mid)
    return (lo + hi) / 2





# ================================================================== Alto Adige (Provincia di Bolzano)
# dal 2026 il servizio e' passato da daten.buergernetz.bz.it a geoservices.buergernetz.bz.it
BZ_BASE = "https://geoservices.buergernetz.bz.it/services/meteo/v1"
TZ_ETICHETTE = {"CET": 1, "MEZ": 1, "CEST": 2, "MESZ": 2, "UTC": 0, "GMT": 0, "Z": 0}


def _tempo_bz(testo):
    """Date del servizio altoatesino: '2026-12-17T21:40:00CET', ISO con fuso, oppure locale senza fuso."""
    if not testo:
        return None
    s = str(testo).strip()
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2})?)\s*([A-Za-z]+)?$", s)
    if m:
        ora = m.group(2) if len(m.group(2)) == 8 else m.group(2) + ":00"
        t = datetime.fromisoformat(f"{m.group(1)}T{ora}")
        off = TZ_ETICHETTE.get((m.group(3) or "").upper())
        if off is None:
            return t.replace(tzinfo=TZ).astimezone(timezone.utc)     # senza fuso: ora locale italiana
        return t.replace(tzinfo=timezone(timedelta(hours=off))).astimezone(timezone.utc)
    return _tempo_utc(s)


def _get_bz(percorso, params=None):
    ultimo = None
    for base in (BZ_BASE, BZ_BASE.replace("https://", "http://")):
        try:
            r = session.get(f"{base}/{percorso}", params=params, timeout=40)
            if r.ok:
                return r.json()
            ultimo = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as err:
            ultimo = type(err).__name__
    raise RuntimeError(f"servizio meteo dell'Alto Adige non raggiungibile ({ultimo})")


def stazioni_altoadige():
    """Stazioni meteo della Provincia di Bolzano che misurano la temperatura dell'aria."""
    dati = _get_bz("stations")
    feats = dati.get("features", []) if isinstance(dati, dict) else dati
    try:    # l'elenco di tutti i sensori (con l'ultimo valore) dice quali stazioni misurano la temperatura
        sensori = _get_bz("sensors")
        con_lt = {str(s.get("SCODE")) for s in sensori if str(s.get("TYPE", "")).upper() == "LT"}
        con_hs = {str(s.get("SCODE")) for s in sensori if str(s.get("TYPE", "")).upper() == "HS"}
    except RuntimeError:
        con_lt, con_hs = set(), set()
    out = []
    for f in feats:
        p = f.get("properties", f)
        codice = str(p.get("SCODE", ""))
        lat, lon, z = _numero(str(p.get("LAT"))), _numero(str(p.get("LONG"))), _numero(str(p.get("ALT")))
        if not codice or lat is None or lon is None or z is None or (con_lt and codice not in con_lt):
            continue
        if not (BBOX[0] - MARGINE <= lon <= BBOX[1] + MARGINE and BBOX[2] - MARGINE <= lat <= BBOX[3] + MARGINE):
            continue
        out.append({"rete": "Alto Adige", "codice": codice, "nome": p.get("NAME_I") or p.get("NAME_D") or codice,
                    "lat": lat, "lon": lon, "quota": z, "hs": codice in con_hs})
    return out


def osservazioni_altoadige(stazioni, t0, t1):
    """Serie di temperatura e umidita' (ogni 10 minuti) tra t0 e t1 (UTC) per ogni stazione."""
    da = (t0 - timedelta(hours=1)).astimezone(TZ).strftime("%Y%m%d%H%M")
    a = (t1 + timedelta(hours=1)).astimezone(TZ).strftime("%Y%m%d%H%M")

    def una(s):
        oss = {}
        for sens, var in (("LT", "T"), ("LF", "UR"), ("N", "P")) + ((("HS", "HS"),) if s.get("hs") else ()):
            try:
                serie = _get_bz("timeseries", {"station_code": s["codice"], "sensor_code": sens,
                                               "output_format": "JSON", "date_from": da, "date_to": a})
            except RuntimeError:
                continue
            for v in serie if isinstance(serie, list) else []:
                t, x = _tempo_bz(v.get("DATE")), v.get("VALUE")
                x = _numero(str(x)) if x is not None else None
                if t is not None and x is not None and LIMITI_VAR[var][0] <= x <= LIMITI_VAR[var][1]:
                    oss.setdefault(var, {})[t] = min(x, 100.0) if var == "UR" else x
        return s["codice"], oss

    tutte = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for codice, oss in ex.map(una, stazioni):
            if oss:
                tutte[codice] = oss
    return tutte


# ================================================================== ARPAV (Veneto)
# Stesso servizio della mappa "Variabili meteorologiche" del sito ARPAV: per ogni variabile restituisce
# tutte le stazioni a una certa ora; orario=0 e' l'ultima ora, -1 quella prima, ... fino a -23.
# Le ore sono "solari" (UTC+1 tutto l'anno). Dati CC BY 4.0.
ARPAV_API = "https://api.arpa.veneto.it/REST/v1/meteo_meteogrammi"
ARPAV_VAR = {"T": 18, "UR": 19, "P": 23}       # la precipitazione e' cumulata dalla mezzanotte solare
SOLARE = timezone(timedelta(hours=1))


def stazioni_arpav(ore_indietro=23):
    """Stazioni ARPAV con temperatura (e umidita') e le loro osservazioni orarie delle ultime 24 ore."""
    def una(lavoro):
        var, o = lavoro
        try:
            r = session.get(ARPAV_API, params={"rete": "MGRAMMI", "coordcd": ARPAV_VAR[var], "orario": -o}, timeout=40)
            r.raise_for_status()
            return var, r.json().get("data") or []
        except (requests.RequestException, ValueError):
            return var, []

    stazioni, oss = {}, {}
    lavori = [(v, o) for v in ARPAV_VAR for o in range(ore_indietro + 1)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for var, righe in ex.map(una, lavori):
            for x in righe:
                codice = str(x.get("codice_stazione", ""))
                lat, lon, z = _numero(str(x.get("latitudine"))), _numero(str(x.get("longitudine"))), _numero(str(x.get("quota")))
                v = _numero(str(x.get("valore")))
                try:
                    t = datetime.fromisoformat(str(x.get("dataora"))).replace(tzinfo=SOLARE).astimezone(timezone.utc)
                except ValueError:
                    continue
                if not codice or lat is None or lon is None or z is None:
                    continue
                if not (BBOX[0] - MARGINE <= lon <= BBOX[1] + MARGINE and BBOX[2] - MARGINE <= lat <= BBOX[3] + MARGINE):
                    continue
                stazioni.setdefault(codice, {"rete": "ARPAV", "codice": codice, "nome": x.get("nome_stazione") or codice,
                                             "lat": lat, "lon": lon, "quota": z})
                if v is not None and LIMITI_VAR[var][0] <= v <= LIMITI_VAR[var][1]:
                    oss.setdefault(codice, {}).setdefault(var, {})[t] = min(v, 100.0) if var == "UR" else v
    for o in oss.values():
        if "P" in o:
            o["P"] = pioggia_oraria(o["P"])
    return list(stazioni.values()), oss


def pioggia_oraria(cumulata):
    """Dai millimetri cumulati dalla mezzanotte solare (ARPAV) a quelli caduti in ogni ora."""
    out = {}
    for t, v in cumulata.items():
        ora_solare = t.astimezone(SOLARE).hour
        prima = cumulata.get(t - timedelta(hours=1))
        if ora_solare == 1:                                        # prima ora del giorno: la cumulata e' ripartita da zero
            out[t] = v
        elif prima is not None and v >= prima - 0.05:
            out[t] = max(0.0, v - prima)
    return out


# ================================================================== rete Meteo4 (stazioni amatoriali)
# La stessa fonte della mappa Meteo4: l'ultima lettura di ogni stazione della rete. Le stazioni ARPAV
# presenti nella rete sono doppioni (le prendiamo gia' da ARPAV con le ultime 24 ore) e si saltano.
# Non c'e' storico: ogni esecuzione salva la lettura del momento e l'archivio si allunga di volta in volta.
METEO4_URL = ["https://www.meteo4.com/stazioni/rete/MappaLeaflet/online_json.json",
              "https://meteo4-proxy.paolo-pao71.workers.dev/"]          # copia della mappa Meteo4, se il sito e' lento


def _meteo4_json():
    ultimo = None
    for url in METEO4_URL:
        try:
            r = session.get(url, timeout=90)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as err:
            ultimo = err
    raise RuntimeError(f"rete Meteo4 non raggiungibile ({type(ultimo).__name__})")


def stazioni_meteo4():
    dati = _meteo4_json()
    adesso = adesso_utc()
    stazioni, oss = [], {}
    for s in dati.get("rete") or []:
        if not isinstance(s, dict):
            continue
        testo = f"{s.get('Strumentazione', '')} {s.get('Paese', '')}"
        if "arpav" in testo.lower():
            continue
        lat, lon = _numero(str(s.get("Lat"))), _numero(str(s.get("Long")))
        z = _numero(str(s.get("Altezza")))
        if lat is None or lon is None or z is None:
            continue
        if not (BBOX[0] - MARGINE <= lon <= BBOX[1] + MARGINE and BBOX[2] - MARGINE <= lat <= BBOX[3] + MARGINE):
            continue
        codice = str(s.get("ID", "")).strip()
        if not codice:
            continue
        nome = str(s.get("Paese") or codice)
        if s.get("Provincia"):
            nome += f" ({s['Provincia']})"
        stazioni.append({"rete": "Meteo4", "codice": codice, "nome": nome, "lat": lat, "lon": lon, "quota": z})
        try:
            t = datetime.strptime(f"{s.get('Giorno')} {str(s.get('Ora')).replace(':', '.')}", "%d/%m/%y %H.%M")
            t = t.replace(tzinfo=TZ).astimezone(timezone.utc)
        except ValueError:
            continue
        if adesso - t > timedelta(minutes=45) or t > adesso + timedelta(minutes=10):
            continue                                               # lettura vecchia o con l'ora sbagliata
        for chiave, var in (("T", "T"), ("UR", "UR")):
            v = _numero(str(s.get(chiave)))
            if v is not None and LIMITI_VAR[var][0] <= v <= LIMITI_VAR[var][1]:
                oss.setdefault(codice, {}).setdefault(var, {})[t] = min(v, 100.0) if var == "UR" else v
    return stazioni, oss


def pulisci_archivio(rete, giorni=8):
    """Toglie i file d'archivio di una rete piu' vecchi di qualche giorno."""
    sigla = {"Meteotrentino": "mt", "Alto Adige": "bz", "ARPAV": "arpav"}.get(rete, rete.lower())
    cartella = os.path.join(CARTELLA_STAZIONI, "osservazioni")
    if in_ripasso():
        return
    limite = (adesso_utc() - timedelta(days=giorni)).strftime("%Y-%m-%d")
    if os.path.isdir(cartella):
        for f in os.listdir(cartella):
            if f.startswith(sigla + "_") and f.endswith(".csv") and f[len(sigla) + 1:-4] < limite:
                os.remove(os.path.join(cartella, f))


# ================================================================== archivio delle osservazioni
VAR_SALVATE = ["T", "UR", "P", "HS"]


def _file_oss(rete, giorno):
    sigla = {"Meteotrentino": "mt", "Alto Adige": "bz", "ARPAV": "arpav"}.get(rete, rete.lower())
    return os.path.join(CARTELLA_STAZIONI, "osservazioni", f"{sigla}_{giorno}.csv")


def salva_osservazioni(rete, nuove):
    """Aggiunge le osservazioni all'archivio stazioni/osservazioni/<rete>_AAAA-MM-GG.csv (giorni UTC)."""
    giorni = sorted({t.strftime("%Y-%m-%d") for oss in nuove.values() for serie in oss.values() for t in serie})
    os.makedirs(os.path.join(CARTELLA_STAZIONI, "osservazioni"), exist_ok=True)
    for giorno in giorni:
        nome = _file_oss(rete, giorno)
        righe = {}
        if os.path.exists(nome):
            with open(nome, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter=";"):
                    righe[(r["codice"], r["tempo_utc"])] = {k: r.get(k) or "" for k in VAR_SALVATE}
        for codice, oss in nuove.items():
            for var in VAR_SALVATE:
                for t, v in oss.get(var, {}).items():
                    if t.strftime("%Y-%m-%d") == giorno:
                        righe.setdefault((codice, t.strftime("%Y-%m-%dT%H:%MZ")), dict.fromkeys(VAR_SALVATE, ""))[var] = f"{v:g}"
        with open(nome + ".part", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["codice", "tempo_utc"] + VAR_SALVATE)
            for (codice, t) in sorted(righe):
                w.writerow([codice, t] + [righe[(codice, t)][k] for k in VAR_SALVATE])
        os.replace(nome + ".part", nome)


def carica_archivio(rete, t0, t1):
    dati, g = {}, (t0 - timedelta(days=1)).date()
    while g <= t1.date():
        nome = _file_oss(rete, g.strftime("%Y-%m-%d"))
        if os.path.exists(nome):
            with open(nome, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter=";"):
                    t = _tempo_utc(r["tempo_utc"])
                    for var in VAR_SALVATE:
                        v = _numero(r.get(var))
                        if t is not None and v is not None:
                            dati.setdefault(r["codice"], {}).setdefault(var, {})[t] = v
        g += timedelta(days=1)
    return dati


def _salva_anagrafica(rete, stazioni):
    os.makedirs(CARTELLA_STAZIONI, exist_ok=True)
    nome = os.path.join(CARTELLA_STAZIONI, f"anagrafica_{rete.replace(' ', '_').lower()}.csv")
    with open(nome + ".part", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["codice", "nome", "lat", "lon", "quota"])
        for s in stazioni:
            w.writerow([s["codice"], s["nome"], s["lat"], s["lon"], s["quota"]])
    os.replace(nome + ".part", nome)


def _anagrafica_salvata(rete):
    nome = os.path.join(CARTELLA_STAZIONI, f"anagrafica_{rete.replace(' ', '_').lower()}.csv")
    if not os.path.exists(nome):
        return []
    with open(nome, newline="", encoding="utf-8") as f:
        return [{"rete": rete, "codice": r["codice"], "nome": r["nome"], "lat": float(r["lat"]),
                 "lon": float(r["lon"]), "quota": float(r["quota"])} for r in csv.DictReader(f, delimiter=";")]


UR_MAX_BULBO = 97.0       # % di umidita' massima usata per il bulbo umido delle stazioni
# minuti entro cui una lettura vale per un'ora: le reti ufficiali danno un dato ogni 10-60 minuti; Meteo4 una sola
# lettura per esecuzione, che va tenuta anche se GitHub parte in ritardo (l'ora vera della lettura resta in DT)
FINESTRA_MIN = {"Meteo4": 60}


def tutte_le_stazioni(ore, base_mt=MT_BASE):
    """Stazioni delle quattro reti e osservazioni orarie alle ore indicate. Restituisce (elenco delle stazioni,
    matrici [ora, stazione], matrici dell'ultima lettura disponibile [1, stazione], serie complete)."""
    t0, t1 = ore[0], ore[-1]
    adesso, vero = adesso_utc(), datetime.now(timezone.utc)
    recente = lambda ore_: t1 > vero - timedelta(hours=ore_)      # i servizi danno solo le ultime ore vere
    stazioni, osservate = [], {}

    def unisci(rete, elenco, nuove):
        salva_osservazioni(rete, nuove)
        oss = carica_archivio(rete, t0, t1)
        for c, o in nuove.items():
            for var, serie in o.items():
                oss.setdefault(c, {}).setdefault(var, {}).update(serie)
        stazioni.extend(elenco)
        osservate.update({(rete, c): o for c, o in oss.items()})

    # Meteotrentino
    try:
        mt = anagrafica_stazioni(base_mt, t0)
        for s in mt:
            s["rete"] = "Meteotrentino"
        nuove = osservazioni_recenti(base_mt, mt) if recente(47) else {}
        print(f"  Meteotrentino: {len(mt)} stazioni, {sum(1 for o in nuove.values() if o.get('UR'))} con l'umidità, "
              f"{sum(1 for o in nuove.values() if o.get('HS'))} con l'altezza neve")
        unisci("Meteotrentino", mt, nuove)
    except Exception as err:
        print(f"  Meteotrentino non disponibile ({err})")
    # Alto Adige (il servizio conserva anche i mesi passati)
    try:
        try:
            bz = stazioni_altoadige()
            _salva_anagrafica("Alto Adige", bz)
        except RuntimeError:
            bz = _anagrafica_salvata("Alto Adige")
            if not bz:
                raise
        nuove = {} if in_ripasso() else osservazioni_altoadige(bz, t0, min(t1 + timedelta(hours=1), adesso))
        print(f"  Alto Adige: {len(bz)} stazioni, {sum(1 for s in bz if s.get('hs'))} con l'altezza neve")
        unisci("Alto Adige", bz, nuove)
    except Exception as err:
        print(f"  Alto Adige non disponibile ({err})")
    # ARPAV
    try:
        av, nuove = stazioni_arpav() if recente(23) else ([], {})
        if av:
            _salva_anagrafica("ARPAV", av)
        else:                                                      # finestra nel passato: ultima copia salvata
            av = _anagrafica_salvata("ARPAV")
        print(f"  ARPAV: {len(av)} stazioni, {sum(1 for o in nuove.values() if o.get('P'))} pluviometri")
        unisci("ARPAV", av, nuove)
    except Exception as err:
        print(f"  ARPAV non disponibile ({err})")
    # rete Meteo4 (solo la lettura del momento: lo storico si costruisce esecuzione dopo esecuzione)
    try:
        m4, nuove = [], {}
        if recente(1.5) and not in_ripasso():
            try:
                m4, nuove = stazioni_meteo4()
            except RuntimeError as err:
                print(f"  {err}")
        if m4:
            _salva_anagrafica("Meteo4", m4)
        else:
            m4 = _anagrafica_salvata("Meteo4")
        pulisci_archivio("Meteo4")
        print(f"  Meteo4: {len(m4)} stazioni, {len(nuove)} con una lettura recente")
        unisci("Meteo4", m4, nuove)
    except Exception as err:
        print(f"  Meteo4 non disponibile ({type(err).__name__})")
    if in_ripasso():                                               # niente letture dal futuro
        for o in osservate.values():
            for var in o:
                o[var] = {t: v for t, v in o[var].items() if t <= adesso}
    A = matrice_osservazioni(stazioni, osservate, ore)
    ultima = matrice_osservazioni(stazioni, osservate, [adesso.replace(second=0, microsecond=0)], 25)
    return stazioni, A, ultima, osservate


def _lettura(serie, t, finestra_min):
    """(valore, scarto in ore) della lettura piu' vicina all'istante t."""
    migliore, dmin = (None, 0.0), finestra_min * 60 + 1
    for ti, v in (serie or {}).items():
        d = (ti - t).total_seconds()
        if abs(d) < dmin:
            migliore, dmin = (v, d / 3600), abs(d)
    return migliore


def matrice_osservazioni(stazioni, osservate, ore, finestra=10):
    """Osservazioni [ora, stazione]: T, UR, P (mm nell'ora), HS (cm), TW (bulbo umido) e DT (ore tra la lettura e l'ora)."""
    no, ns = len(ore), len(stazioni)
    A = {k: np.full((no, ns), np.nan) for k in ("T", "UR", "P", "HS", "TW")}
    A["DT"] = np.zeros((no, ns))
    adesso = adesso_utc()
    for j, s in enumerate(stazioni):
        o = osservate.get((s["rete"], s["codice"]), {})
        if not o:
            continue
        fin = max(finestra, FINESTRA_MIN.get(s["rete"], 0))
        for h, t in enumerate(ore):
            if t > adesso:
                break
            v, d = _lettura(o.get("T"), t, fin)
            if v is not None:
                A["T"][h, j], A["DT"][h, j] = v, d
                u, du = _lettura(o.get("UR"), t, fin)
                if u is not None and abs(du - d) < 0.35:
                    A["UR"][h, j] = u
            hs, _ = _lettura(o.get("HS"), t, 30)
            if hs is not None:
                A["HS"][h, j] = hs
            v = _lettura(o.get("P"), t, 5)[0] if s["rete"] == "ARPAV" else somma_ora(o.get("P"), t)
            if v is not None:
                A["P"][h, j] = v
    return bulbo_stazioni(stazioni, A)


def bulbo_stazioni(stazioni, A):
    """Bulbo umido delle stazioni. Dove manca l'igrometro si stima dalle vicine (A["TW_stimato"])."""
    z = np.array([s["quota"] for s in stazioni], dtype=float)
    ok = ~np.isnan(A["T"]) & ~np.isnan(A["UR"])
    if ok.any():
        # i sensori professionali sotto precipitazione si saturano al 100% (bulbo umido = temperatura), le Davis
        # restano verso il 95-97%: per avere reti confrontabili l'umidita' si limita al 97%
        td = rugiada(np.where(ok, A["T"], 0.0), np.where(ok, np.minimum(A["UR"], UR_MAX_BULBO), 50.0))
        A["TW"] = np.where(ok, bulbo_umido(np.where(ok, A["T"], 0.0), td, np.broadcast_to(z, A["T"].shape)), np.nan)
    # stazioni senza igrometro (molte di Meteotrentino misurano solo temperatura e pioggia): lo scarto
    # temperatura - bulbo umido si prende dalle stazioni vicine (entro ~20 km e 500 m di dislivello) nella
    # stessa ora; senza vicine resta vuoto
    A["TW_stimato"] = np.zeros(A["T"].shape, bool)
    if ok.any() and len(stazioni) > 1:
        lat = np.array([s["lat"] for s in stazioni]); lon = np.array([s["lon"] for s in stazioni])
        x = (lon - 11.5) * 111.32 * np.cos(np.radians(46.3)); y = (lat - 46.3) * 110.57
        d2 = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
        vicino = (d2 < 20.0 ** 2) & (np.abs(z[:, None] - z[None, :]) < 500)
        np.fill_diagonal(vicino, False)
        dep = A["T"] - A["TW"]                                      # [ora, stazione]
        for h in range(A["T"].shape[0]):
            for j in np.where(np.isfinite(A["T"][h]) & ~np.isfinite(A["TW"][h]))[0]:
                v = dep[h][vicino[j] & np.isfinite(dep[h])]
                if v.size >= 2:
                    A["TW"][h, j] = A["T"][h, j] - float(np.median(v))
                    A["TW_stimato"][h, j] = True
    return A


# ================================================================== terreno reale (Copernicus DEM)
def griglia_fine():
    """Griglia fine allineata alla griglia comune: 15 x 13 celle fini per cella comune (circa 160 m)."""
    g = GRIGLIA
    fx, fy = 15, 13
    dlon, dlat = g["dlon"] / fx, g["dlat"] / fy
    lon = g["lon0"] - g["dlon"] / 2 + dlon / 2 + dlon * np.arange(g["nx"] * fx)
    lat = g["lat_n"] + g["dlat"] / 2 - dlat / 2 - dlat * np.arange(g["ny"] * fy)
    return lon, lat, fx, fy


def carica_dem(base_dem=DEM_BASE):
    """Quota del terreno reale sulla griglia fine (circa 160 m). La prima volta scarica i riquadri
    Copernicus GLO-90 (16 riquadri di 1 grado, qualche decina di MB) e salva una copia compatta in dem/."""
    lon_f, lat_f, fx, fy = griglia_fine()
    os.makedirs(CARTELLA_DEM, exist_ok=True)
    copia = os.path.join(CARTELLA_DEM, "dem_veneto_taa_160m.npz")
    if os.path.exists(copia):
        d = np.load(copia)
        if d["quota"].shape == (lat_f.size, lon_f.size):
            return lon_f, lat_f, d["quota"].astype(np.float32)
    try:
        import rasterio
        from rasterio.merge import merge
    except ImportError:
        print("  Per il DEM serve rasterio (solo la prima volta):  pip install rasterio")
        return None
    tif = []
    for la in range(int(np.floor(lat_f.min())), int(np.floor(lat_f.max())) + 1):
        for lo in range(int(np.floor(lon_f.min())), int(np.floor(lon_f.max())) + 1):
            nome = f"Copernicus_DSM_COG_30_N{la:02d}_00_E{lo:03d}_00_DEM"
            locale = os.path.join(CARTELLA_DEM, nome + ".tif")
            if not os.path.exists(locale):
                print(f"  scarico il DEM {nome} ...")
                r = session.get(f"{base_dem}/{nome}/{nome}.tif", timeout=300)
                if r.status_code in (403, 404):
                    continue
                r.raise_for_status()
                with open(locale + ".part", "wb") as f:
                    f.write(r.content)
                os.replace(locale + ".part", locale)
            tif.append(locale)
    if not tif:
        return None
    sorgenti = [rasterio.open(f) for f in tif]
    try:
        m = 0.02
        mosaico, tr = merge(sorgenti, bounds=(lon_f.min() - m, lat_f.min() - m, lon_f.max() + m, lat_f.max() + m),
                            nodata=np.nan)
    finally:
        for s in sorgenti:
            s.close()
    z = mosaico[0].astype(np.float32)
    z[~np.isfinite(z) | (z < -500)] = np.nan
    q = np.empty((lat_f.size, lon_f.size), dtype=np.float32)
    col = (lon_f - tr.c) / tr.a - 0.5
    j0 = np.clip(np.floor(col).astype(int), 0, z.shape[1] - 2)
    fxw = np.clip(col - j0, 0, 1).astype(np.float32)
    for i0r in range(0, lat_f.size, 200):                     # a strisce, per non usare troppa memoria
        rig = (lat_f[i0r:i0r + 200] - tr.f) / tr.e - 0.5
        i0 = np.clip(np.floor(rig).astype(int), 0, z.shape[0] - 2)[:, None]
        fyw = np.clip(rig - np.floor(rig), 0, 1).astype(np.float32)[:, None]
        q[i0r:i0r + 200] = (z[i0, j0] * (1 - fxw) * (1 - fyw) + z[i0, j0 + 1] * fxw * (1 - fyw) +
                            z[i0 + 1, j0] * (1 - fxw) * fyw + z[i0 + 1, j0 + 1] * fxw * fyw)
    q = np.where(np.isnan(q), 0.0, q).astype(np.float32)      # mare (Adriatico): quota 0
    np.savez_compressed(copia, quota=q)
    print(f"  DEM pronto: quote da {np.nanmin(q):.0f} a {np.nanmax(q):.0f} m (copia in {copia})")
    return lon_f, lat_f, q


# ================================================================== modelli di Open-Meteo (file su S3)
S3 = "https://openmeteo.s3.amazonaws.com"


class FsBlocchi:
    """Accesso ai file .om via HTTP per il lettore asincrono di omfiles. Il lettore chiede centinaia di
    piccoli pezzi: qui diventano poche richieste di blocchi da 32 KB, fatte in parallelo, con cache e
    senza scaricare due volte lo stesso blocco."""

    def __init__(self, blocco=32 * 1024, thread=32):
        self.B, self.ex = blocco, ThreadPoolExecutor(thread)
        self.loc, self.lock = threading.local(), threading.Lock()
        self.blocchi, self.dim, self.byte, self.richieste = {}, {}, 0, 0

    def _s(self):
        if not hasattr(self.loc, "s"):
            self.loc.s = requests.Session()
            self.loc.s.headers["User-Agent"] = session.headers["User-Agent"]
        return self.loc.s

    def _scarica(self, path, b):
        a, z = b * self.B, b * self.B + self.B - 1
        if path in self.dim:
            z = min(z, self.dim[path] - 1)
        for prova in range(4):
            try:
                r = self._s().get(path, headers={"Range": f"bytes={a}-{z}"}, timeout=60)
                r.raise_for_status()
                with self.lock:
                    self.byte += len(r.content)
                    self.richieste += 1
                return r.content
            except requests.RequestException:
                if prova == 3:
                    raise
                time.sleep(1.5 * (prova + 1))

    def _blocco(self, path, b):
        with self.lock:
            f = self.blocchi.get((path, b))
            nuovo = f is None
            if nuovo:
                f = Future()
                self.blocchi[(path, b)] = f
        if nuovo:
            try:
                f.set_result(self._scarica(path, b))
            except Exception as err:
                f.set_exception(err)
                with self.lock:
                    self.blocchi.pop((path, b), None)
        return f.result()

    def _leggi(self, path, start, end):
        start = start or 0
        end = self.dim[path] if end is None else end
        if end <= start:
            return b""
        b0 = start // self.B
        dati = b"".join(self._blocco(path, b) for b in range(b0, (end - 1) // self.B + 1))
        return dati[start - b0 * self.B:end - b0 * self.B]

    def _misura(self, path):
        if path not in self.dim:
            r = self._s().head(path, timeout=30)
            r.raise_for_status()
            self.dim[path] = int(r.headers["Content-Length"])
        return self.dim[path]

    async def _cat_file(self, path, start=None, end=None, **kw):
        return await asyncio.get_running_loop().run_in_executor(self.ex, self._leggi, path, start, end)

    async def _size(self, path):
        return await asyncio.get_running_loop().run_in_executor(self.ex, self._misura, path)

    def dimentica(self, path):
        with self.lock:
            for k in [k for k in self.blocchi if k[0] == path]:
                del self.blocchi[k]

    def chiudi(self):
        self.ex.shutdown(wait=False)


def _esegui(coro):
    """Esegue una coroutine anche dentro Jupyter (che ha gia' un ciclo asyncio attivo)."""
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


async def _leggi_om(fs, url, variabili, finestra):
    from omfiles import OmFileReaderAsync
    r0, r1, c0, c1 = finestra
    radice = await OmFileReaderAsync.from_fsspec(fs, url)

    async def una(v):
        try:
            figlio = await radice.get_child_by_name(v)
        except Exception:
            return v, None
        return v, np.asarray(await figlio.read_array((slice(r0, r1), slice(c0, c1))), dtype=np.float32)

    try:
        return {v: a for v, a in await asyncio.gather(*[una(v) for v in variabili]) if a is not None}
    finally:
        radice.close()
        fs.dimentica(url)


async def _forma_e_quota(fs, url_dati, url_hsurf):
    from omfiles import OmFileReaderAsync
    radice = await OmFileReaderAsync.from_fsspec(fs, url_dati)
    forma = tuple(int(x) for x in (await radice.get_child_by_name("temperature_2m")).shape)
    radice.close()
    try:
        hs = await OmFileReaderAsync.from_fsspec(fs, url_hsurf)
        arr = hs if hs.is_array else await hs.get_child_by_index(0)
        return forma, arr
    except Exception as err:
        print(f"    quota del terreno del modello non disponibile ({err})")
        return forma, None


def griglia_om(m, meta, fs):
    """Coordinate, finestra sul riquadro (con margine) e quota del terreno del modello; in cache."""
    nome = os.path.join(CARTELLA_CACHE, f"griglia_{m['om']}.npz")
    if os.path.exists(nome):
        d = np.load(nome, allow_pickle=False)
        if str(d["crs"]) == meta["crs_wkt"]:
            return {k: d[k] for k in ("lat", "lon", "hsurf")}, tuple(int(x) for x in d["finestra"])
    from omfiles.grids import OmGrid
    rif = datetime.fromisoformat(meta["reference_time"].replace("Z", "+00:00"))
    vt = datetime.fromisoformat(meta["valid_times"][0].replace("Z", "+00:00"))
    url = f"{S3}/data_spatial/{m['om']}/{rif:%Y/%m/%d/%H%M}Z/{vt:%Y-%m-%dT%H%M}.om"

    async def tutto():
        forma, arr = await _forma_e_quota(fs, url, f"{S3}/data/{m.get('om_statico', m['om'])}/static/HSURF.om")
        g = OmGrid(meta["crs_wkt"], forma)
        lat, lon = np.asarray(g.latitude), np.asarray(g.longitude)
        if lat.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        mg = 0.15
        dentro = (lon >= BBOX[0] - mg) & (lon <= BBOX[1] + mg) & (lat >= BBOX[2] - mg) & (lat <= BBOX[3] + mg)
        rr, cc = np.where(dentro)
        fin = (int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)
        hs = np.full((fin[1] - fin[0], fin[3] - fin[2]), np.nan, np.float32)
        if arr is not None and tuple(arr.shape) == forma:
            hs = np.asarray(await arr.read_array((slice(fin[0], fin[1]), slice(fin[2], fin[3]))), dtype=np.float32)
        return lat, lon, fin, hs

    lat, lon, fin, hs = _esegui(tutto())
    d = {"lat": lat[fin[0]:fin[1], fin[2]:fin[3]].astype(np.float32),
         "lon": lon[fin[0]:fin[1], fin[2]:fin[3]].astype(np.float32), "hsurf": hs}
    if np.isfinite(hs).any():                       # senza quota del terreno non si salva: si riprova la volta dopo
        os.makedirs(CARTELLA_CACHE, exist_ok=True)
        np.savez_compressed(nome, crs=np.array(meta["crs_wkt"]), finestra=np.array(fin), **d)
    return d, fin


# ogni quante ore parte una corsa, dopo quante e' disponibile, fin dove arriva (per ripassare i giorni passati)
CORSE_OM = {"meteoswiss_icon_ch1": (3, 3, 33), "italia_meteo_arpae_icon_2i": (12, 8, 72),
            "meteofrance_arome_france0025": (3, 6, 51), "geosphere_claef_austria": (3, 6, 60)}


def corsa_passata(m, meta, adesso):
    """L'ultima corsa che era disponibile all'ora indicata (Open-Meteo conserva i file circa 7 giorni)."""
    ogni, attesa, fine = CORSE_OM[m["om"]]
    c = (adesso - timedelta(hours=attesa)).replace(minute=0, second=0, microsecond=0)
    c -= timedelta(hours=c.hour % ogni)
    for _ in range(4):
        salvate = os.path.isdir(os.path.join(CARTELLA_CACHE, m["om"], f"{c:%Y%m%dT%H}"))
        prova = c + timedelta(hours=6)
        if salvate or esiste(f"{S3}/data_spatial/{m['om']}/{c:%Y/%m/%d/%H%M}Z/{prova:%Y-%m-%dT%H%M}.om"):
            return dict(meta, reference_time=c.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        valid_times=[(c + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ") for h in range(fine + 1)])
        c -= timedelta(hours=ogni)
    raise RuntimeError("corsa passata non piu' disponibile")


def scarica_om(m, ore):
    """Un modello di Open-Meteo alle ore della finestra, dall'ultima corsa disponibile.
    Ogni ora letta resta in cache/<modello>/<corsa>/."""
    fs = FsBlocchi()
    try:
        meta = session.get(f"{S3}/data_spatial/{m['om']}/latest.json", timeout=30).json()
        g, fin = griglia_om(m, meta, fs)
        if in_ripasso():
            meta = corsa_passata(m, meta, adesso_utc())
        rif = datetime.fromisoformat(meta["reference_time"].replace("Z", "+00:00"))
        valide = {datetime.fromisoformat(v.replace("Z", "+00:00")) for v in meta["valid_times"]}
        variabili = [v for v in m["variabili"] if v in set(meta["variables"])]
        cartella = os.path.join(CARTELLA_CACHE, m["om"], f"{rif:%Y%m%dT%H}")
        os.makedirs(cartella, exist_ok=True)
        campi, da_leggere = {}, []
        for t in ore:
            if t not in valide:
                continue
            f = os.path.join(cartella, f"{t:%Y%m%dT%H}.npz")
            if os.path.exists(f):
                with np.load(f) as d:
                    campi[t] = {k: d[k] for k in d.files}
            else:
                da_leggere.append(t)

        async def tutte():
            sem = asyncio.Semaphore(6)

            async def una(t):
                async with sem:
                    url = f"{S3}/data_spatial/{m['om']}/{rif:%Y/%m/%d/%H%M}Z/{t:%Y-%m-%dT%H%M}.om"
                    try:
                        return t, await _leggi_om(fs, url, variabili, fin)
                    except Exception as err:
                        print(f"    {m['nome']} {t:%d/%m %H}Z non letto ({type(err).__name__})")
                        return t, None
            return await asyncio.gather(*[una(t) for t in da_leggere])

        for t, dati in (_esegui(tutte()) if da_leggere else []):
            if dati:
                f = os.path.join(cartella, f"{t:%Y%m%dT%H}.npz")
                np.savez_compressed(f + ".part.npz", **dati)
                os.replace(f + ".part.npz", f)
                campi[t] = dati
    finally:
        fs.chiudi()
    return {"modello": m, "corsa": rif, "lat": g["lat"].ravel(), "lon": g["lon"].ravel(),
            "hsurf": g["hsurf"].ravel(), "ore": {t: {k: v.ravel() for k, v in d.items()} for t, d in campi.items()},
            "mb": fs.byte / 1e6}


# ================================================================== modelli del DWD (ICON-D2 e ICON-D2-RUC)
DWD_PARAMS = ["T_2M", "TD_2M", "SNOWLMT", "TOT_PREC", "SNOW_GSP"]


def _get_dwd(url, timeout=60, prove=4):
    """Richiesta al server del DWD con piu' tentativi: ogni tanto risponde lento o non risponde."""
    for prova in range(prove):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 404:
                r.raise_for_status()
            r.raise_for_status()
            return r
        except requests.HTTPError:
            if r.status_code == 404 or prova == prove - 1:
                raise
        except requests.RequestException:
            if prova == prove - 1:
                raise
        time.sleep(3 * (prova + 1))


def elenco_corse(base, model, param):
    r = _get_dwd(f"{base}/{model}/p/{param}/r/")
    return sorted(set(re.findall(r'href="(\d{4}-\d{2}-\d{2}T\d{2})(?:%3A|:)00/"', r.text)))


def url_file(base, model, param, corsa, ora):
    return f"{base}/{model}/p/{param}/r/{corsa}%3A00/s/PT{ora:03d}H00M.grib2"


def esiste(url):
    for prova in range(3):
        try:
            return session.head(url, timeout=30).status_code == 200
        except requests.RequestException:
            time.sleep(2 * (prova + 1))
    return False


def leggi_grib(url):
    import eccodes
    r = _get_dwd(url, timeout=120)
    gid = eccodes.codes_new_from_message(r.content)
    try:
        valori = np.array(eccodes.codes_get_values(gid), dtype=float)
        if eccodes.codes_get(gid, "bitmapPresent"):
            valori[valori == eccodes.codes_get(gid, "missingValue")] = np.nan
    finally:
        eccodes.codes_release(gid)
    return valori


_GRIGLIA_ICON = {}


def griglia_icon(base):
    """Coordinate e quota delle celle ICON-D2 nel riquadro (la griglia e' la stessa per D2 e RUC)."""
    if "lat" in _GRIGLIA_ICON:
        return _GRIGLIA_ICON
    nome = os.path.join(CARTELLA_CACHE, "griglia_icon_d2.npz")
    if os.path.exists(nome):
        d = np.load(nome)
        _GRIGLIA_ICON.update({k: d[k] for k in d.files})
        return _GRIGLIA_ICON
    corse = elenco_corse(base, "icon-d2-ruc", "CLAT")
    clat = leggi_grib(url_file(base, "icon-d2-ruc", "CLAT", corse[-1], 0))
    clon = leggi_grib(url_file(base, "icon-d2-ruc", "CLON", corse[-1], 0))
    if np.nanmax(np.abs(clat)) <= np.pi / 2 + 0.01:
        clat, clon = np.degrees(clat), np.degrees(clon)
    hs = leggi_grib(url_file(base, "icon-d2-ruc", "HSURF", corse[-1], 0))
    mg = 0.15
    idx = np.where((clon >= BBOX[0] - mg) & (clon <= BBOX[1] + mg) & (clat >= BBOX[2] - mg) & (clat <= BBOX[3] + mg))[0]
    d = {"idx": idx, "lat": clat[idx].astype(np.float32), "lon": clon[idx].astype(np.float32),
         "hsurf": hs[idx].astype(np.float32), "n": np.array(clat.size)}
    os.makedirs(CARTELLA_CACHE, exist_ok=True)
    np.savez_compressed(nome, **d)
    _GRIGLIA_ICON.update(d)
    return _GRIGLIA_ICON


def _scarica_corsa(base, modello, corsa, passi, parametri, g):
    """File GRIB di una corsa (solo i punti del riquadro), con cache su disco."""
    idx, n = g["idx"], int(g["n"])
    cartella = os.path.join(CARTELLA_CACHE, modello, corsa.replace("-", ""))
    os.makedirs(cartella, exist_ok=True)

    def una(lavoro):
        p_, passo = lavoro
        f = os.path.join(cartella, f"{p_}_{passo:03d}.npy")
        if os.path.exists(f):
            return lavoro, np.load(f)
        try:
            v = leggi_grib(url_file(base, modello, p_, corsa, passo))
            v = v[idx].astype(np.float32) if v.size == n else np.full(idx.size, np.nan, np.float32)
        except Exception:
            v = np.full(idx.size, np.nan, np.float32)
        np.save(f, v)
        return lavoro, v

    grezzi = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for (p_, passo), v in ex.map(una, [(p_, passo) for p_ in parametri for passo in passi]):
            grezzi[(p_, passo)] = v
    return grezzi


def _campi_dwd(grezzi, inizio, passi, ore):
    campi = {}
    for passo in passi:
        t = inizio + timedelta(hours=passo)
        if t not in ore or ("T_2M", passo) not in grezzi:
            continue
        prima = grezzi.get(("TOT_PREC", passo - 1))
        prima_n = grezzi.get(("SNOW_GSP", passo - 1))
        prec = grezzi[("TOT_PREC", passo)] - (prima if prima is not None else 0)
        neve = grezzi[("SNOW_GSP", passo)] - (prima_n if prima_n is not None else 0)
        lim = grezzi[("SNOWLMT", passo)].copy()
        lim[lim < -100] = np.nan
        campi[t] = {"temperature_2m": grezzi[("T_2M", passo)] - 273.15,
                    "dew_point_2m": grezzi[("TD_2M", passo)] - 273.15,
                    "snowfall_height": lim, "precipitation": np.clip(prec, 0, None),
                    "snowfall_water_equivalent": np.clip(neve, 0, None)}
    return campi


# il RUC da' temperatura, umidita' specifica e geopotenziale a molte quote: il suo profilo e' il migliore che c'e'.
# File da circa 0,75 MB l'uno: bastano 5 livelli ogni 3 ore, con le ore in mezzo interpolate
RUC_LIVELLI, RUC_PASSI = [950, 900, 850, 800, 700], [0, 3, 6, 9, 12, 15, 18]


def url_livello(base, model, param, corsa, ora, hpa):
    return f"{base}/{model}/p/{param}/lvt1/100/lv1/{hpa * 100}/r/{corsa}%3A00/s/PT{ora:03d}H00M.grib2"


def profilo_ruc(mod, ore, base=DWD_BASE):
    """Aggiunge al RUC temperatura, umidita' relativa e quota dei livelli di pressione (nomi di Open-Meteo)."""
    g = griglia_icon(base)
    idx, n = g["idx"], int(g["n"])
    modello, corsa = mod["modello"]["dwd"], mod["_corsa"]
    inizio = _inizio(corsa)
    passi = [p for p in RUC_PASSI if any(inizio + timedelta(hours=p + d) in ore for d in (-2, -1, 0, 1, 2))]
    cartella = os.path.join(CARTELLA_CACHE, modello, corsa.replace("-", ""))
    os.makedirs(cartella, exist_ok=True)

    def una(lavoro):
        par, liv, passo = lavoro
        f = os.path.join(cartella, f"{par}_{liv}_{passo:03d}.npy")
        if os.path.exists(f):
            return lavoro, np.load(f)
        try:
            v = leggi_grib(url_livello(base, modello, par, corsa, passo, liv))
            v = v[idx].astype(np.float32) if v.size == n else None
        except Exception:
            v = None
        if v is not None:
            np.save(f, v)
        return lavoro, v
    grezzi = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for lavoro, v in ex.map(una, [(p, l, s) for p in ("T", "QV", "FI") for l in RUC_LIVELLI for s in passi]):
            grezzi[lavoro] = v
    completi = [s for s in passi if all(grezzi[(p, l, s)] is not None for p in ("T", "QV", "FI") for l in RUC_LIVELLI)]
    if len(completi) < 2:
        return 0
    # il geopotenziale e' in m2/s2: si divide per g; controllo sulla quota di 850 hPa (1000-1900 m)
    z850 = float(np.nanmedian(grezzi[("FI", 850, completi[0])]))
    per_g = next((k for k in (1 / 9.80665, 1.0) if 900 < z850 * k < 1900), None)
    if per_g is None:
        return 0

    def campi(s):
        out = {}
        for l in RUC_LIVELLI:
            t = grezzi[("T", l, s)] - 273.15
            qv = np.clip(grezzi[("QV", l, s)], 1e-6, None)
            e = qv * l / (0.622 + 0.378 * qv)                       # hPa
            es = 6.112 * np.exp(17.67 * t / (t + 243.5))
            out[f"temperature_{l}hPa"] = t
            out[f"relative_humidity_{l}hPa"] = np.clip(100 * e / es, 1, 100)
            out[f"geopotential_height_{l}hPa"] = grezzi[("FI", l, s)] * per_g
        return out
    per_passo = {s: campi(s) for s in completi}
    aggiunte = 0
    for t in list(mod["ore"]):
        p = (t - inizio).total_seconds() / 3600
        if p < completi[0] or p > completi[-1]:
            continue
        b = next(s for s in completi if s >= p)
        a = max(s for s in completi if s <= p)
        f = 0.0 if a == b else (p - a) / (b - a)
        mod["ore"][t].update({k: ((1 - f) * per_passo[a][k] + f * per_passo[b][k]).astype(np.float32) for k in per_passo[a]})
        aggiunte += 1
    return aggiunte


def _inizio(corsa):
    return datetime.strptime(corsa, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)


def scarica_dwd(m, ore, base=DWD_BASE):
    """ICON-D2 o ICON-D2-RUC del DWD: ultima corsa completa per le ore della finestra."""
    g = griglia_icon(base)
    modello = m["dwd"]
    tutte = elenco_corse(base, modello, "T_2M")
    corse = tutte[::-1][:4]
    corsa = None
    for c in corse:
        inizio = _inizio(c)
        passi = [int((t - inizio).total_seconds() // 3600) for t in ore if t >= inizio]
        passi = [p for p in passi if p <= m["ore_max"]]
        if passi and all(esiste(url_file(base, modello, p_, c, max(passi))) for p_ in DWD_PARAMS):
            corsa = c
            break
    if corsa is None:
        raise RuntimeError("nessuna corsa completa")
    inizio = _inizio(corsa)
    # la precipitazione e' cumulata dall'inizio: serve anche il passo prima della prima ora
    passi = sorted({p for p in passi} | {max(0, min(passi) - 1)})
    grezzi = _scarica_corsa(base, modello, corsa, passi, DWD_PARAMS, g)
    return {"modello": m, "corsa": inizio, "lat": g["lat"], "lon": g["lon"], "hsurf": g["hsurf"],
            "ore": _campi_dwd(grezzi, inizio, passi, ore), "mb": None, "_corse": tutte, "_corsa": corsa}


# pesi delle corse RUC recenti per le ore future (la piu' nuova conta di piu')
RUC_PESI_PRECEDENTI = [0.5, 0.3, 0.2]
RUC_ORE_MEDIA = 12          # le corse precedenti si mescolano solo nelle prime 12 ore
RUC_ANTICIPO_VERIFICA = 3   # il RUC si verifica con previsioni fatte 3 ore prima, come gli altri modelli


def storia_ruc(mod, ore, t0, base=DWD_BASE):
    """Uso moderato delle corse orarie precedenti del RUC:
      - ore passate non coperte dall'ultima corsa: dalla corsa partita un'ora prima (quasi un'analisi);
      - temperatura e limite per la verifica: dalle corse partite 3 ore prima, cosi' il RUC non viene
        premiato per aver gia' visto le osservazioni;
      - prime 12 ore future: media pesata dell'ultima corsa con le due precedenti (smorza i salti).
    Modifica mod sul posto e aggiunge mod['verifica_t']."""
    g = griglia_icon(base)
    modello = mod["modello"]["dwd"]
    disponibili = set(mod.get("_corse") or elenco_corse(base, modello, "T_2M"))
    nome = lambda t: t.strftime("%Y-%m-%dT%H")
    aggiunte = {"passato": 0, "verifica": 0, "precedenti": 0}
    # 1) ore passate
    for t in ore:
        # anche l'ora d'inizio dell'ultima corsa: li' la sua precipitazione non c'e' ancora
        if t > t0 or (t in mod["ore"] and t != mod["corsa"]):
            continue
        c = nome(t - timedelta(hours=1))
        if c not in disponibili:
            continue
        grezzi = _scarica_corsa(base, modello, c, [0, 1], DWD_PARAMS, g)
        campi = _campi_dwd(grezzi, _inizio(c), [1], ore)
        if t in campi and np.isfinite(campi[t]["temperature_2m"]).any():
            mod["ore"][t] = campi[t]
            aggiunte["passato"] += 1
    # 2) temperatura e limite per la verifica, a pari anticipo
    mod["verifica_t"], mod["verifica_campi"] = {}, {}
    a = RUC_ANTICIPO_VERIFICA
    for t in ore:
        if t > t0:
            continue
        c = nome(t - timedelta(hours=a))
        if c not in disponibili:
            continue
        grezzi = _scarica_corsa(base, modello, c, [a], ["T_2M", "TD_2M", "SNOWLMT"], g)
        v = grezzi.get(("T_2M", a))
        if v is not None and np.isfinite(v).any():
            mod["verifica_t"][t] = v - 273.15
            aggiunte["verifica"] += 1
            td, sl = grezzi.get(("TD_2M", a)), grezzi.get(("SNOWLMT", a))
            if td is not None and sl is not None:
                lim = sl.copy()
                lim[lim < -100] = np.nan
                mod["verifica_campi"][t] = {"temperature_2m": v - 273.15, "dew_point_2m": td - 273.15,
                                            "snowfall_height": lim, "precipitation": np.zeros_like(v)}
    # 3) media con le corse precedenti nelle prime ore future
    corsa = mod["_corsa"]
    future = [t for t in ore if t0 < t <= t0 + timedelta(hours=RUC_ORE_MEDIA) and t in mod["ore"]]
    precedenti = []
    for k in (1, 2):
        c = nome(_inizio(corsa) - timedelta(hours=k))
        if c not in disponibili or not future:
            continue
        ini = _inizio(c)
        passi = [int((t - ini).total_seconds() // 3600) for t in future]
        passi = [p for p in passi if p <= mod["modello"]["ore_max"]]
        if not passi:
            continue
        passi = sorted(set(passi) | {max(0, min(passi) - 1)})
        precedenti.append((RUC_PESI_PRECEDENTI[k], _campi_dwd(_scarica_corsa(base, modello, c, passi, DWD_PARAMS, g), ini, passi, ore)))
    for t in future:
        pesi = [(RUC_PESI_PRECEDENTI[0], mod["ore"][t])] + [(p, c[t]) for p, c in precedenti if t in c]
        if len(pesi) < 2:
            continue
        nuovo = {}
        for k in mod["ore"][t]:
            if k == "snowfall_height":
                continue
            somma = sum(p * np.nan_to_num(c[k]) for p, c in pesi)
            peso = sum(p * np.isfinite(c[k]) for p, c in pesi)
            nuovo[k] = np.where(peso > 0, somma / np.maximum(peso, 1e-6), np.nan).astype(np.float32)
        # il limite: media solo dove tutte le corse lo danno (altrove resta quello dell'ultima corsa)
        L = [c["snowfall_height"] for _, c in pesi]
        ok = np.all([np.isfinite(x) for x in L], axis=0)
        media = sum(p * np.nan_to_num(x) for (p, _), x in zip(pesi, L)) / sum(p for p, _ in pesi)
        nuovo["snowfall_height"] = np.where(ok, media, mod["ore"][t]["snowfall_height"]).astype(np.float32)
        mod["ore"][t] = nuovo
        aggiunte["precedenti"] += 1
    mod["storia"] = aggiunte
    return mod


def pulisci_cache(giorni=3):
    """Toglie dalla cache le corse piu' vecchie di qualche giorno."""
    if in_ripasso():
        return
    limite = time.time() - giorni * 86400
    for radice, cartelle, file in os.walk(CARTELLA_CACHE):
        for f in file:
            p = os.path.join(radice, f)
            if not f.startswith("griglia_") and os.path.getmtime(p) < limite:
                try:
                    os.remove(p)
                except OSError:
                    pass
