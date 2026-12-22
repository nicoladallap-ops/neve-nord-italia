"""Scarica le previsioni archiviate di Open-Meteo e le osservazioni dell'Alto Adige per gli eventi elencati in
eventi/eventi.csv, nei luoghi di eventi/luoghi.csv. Gira su GitHub (Actions -> Scarica eventi passati) e salva tutto in
eventi/dati/. Se si interrompe, al giro dopo riparte da quello che manca.

Attenzione: l'archivio unisce le prime ore di ogni corsa, quindi e' una previsione a pochissime ore. Per l'anticipo di
24 ore ci sono solo le variabili al suolo (file *_24h)."""
import csv
import gzip
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

QUI = os.path.dirname(os.path.abspath(__file__))
DATI = os.path.join(QUI, "dati")
sys.path.insert(0, os.path.dirname(QUI))

ARCHIVIO = "https://historical-forecast-api.open-meteo.com/v1/forecast"
CORSE_PRIMA = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODELLI = {                                    # nomi possibili nel servizio: si usa il primo che risponde
    "icon_d2": ["icon_d2", "dwd_icon_d2"],
    "arome": ["meteofrance_arome_france", "meteofrance_arome_france0025"],
    "icon_2i": ["italia_meteo_arpae_icon_2i"],
    "icon_ch1": ["meteoswiss_icon_ch1"],
    "arome_hd": ["meteofrance_arome_france_hd"],
}
SOLO_SUOLO = {"arome_hd"}
LIVELLI = (1000, 950, 925, 900, 850, 800, 700)
SUOLO = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "weather_code"]
SUOLO_24H = [f"{v}_previous_day1" for v in ("temperature_2m", "relative_humidity_2m", "precipitation")]
GRUPPO = 20                                    # punti per richiesta
AL_MINUTO = 250                                # richieste "pesate" al minuto: sotto il limite del servizio gratuito
QUOTA_MAX_STAZIONI = 1700

sessione = requests.Session()
sessione.headers["User-Agent"] = "neve-nord-italia (uso personale, non commerciale)"
diario = []


def nota(testo):
    diario.append(testo)
    print(testo, flush=True)


class Rifiutata(Exception):
    """Il servizio non accetta la richiesta (variabile, modello o data che non ha)."""


def chiedi(url, parametri, punti, variabili):
    """Una richiesta per piu' punti. Restituisce una lista di risposte, una per punto."""
    p = dict(parametri, latitude=",".join(f"{x['lat']:.4f}" for x in punti),
             longitude=",".join(f"{x['lon']:.4f}" for x in punti), hourly=",".join(variabili), timezone="GMT")
    peso = len(punti) * max(1.0, len(variabili) / 10.0)
    for tentativo in range(9):
        try:
            r = sessione.get(url, params=p, timeout=120)
        except requests.RequestException as err:
            nota(f"    rete: {type(err).__name__}, riprovo")
            time.sleep(15 * (tentativo + 1))
            continue
        try:
            corpo = r.json()
        except ValueError:
            corpo = {}
        if r.ok and corpo:
            time.sleep(60.0 * peso / AL_MINUTO)
            out = corpo if isinstance(corpo, list) else [corpo]
            if len(out) != len(punti):
                raise Rifiutata(f"attesi {len(punti)} punti, arrivati {len(out)}")
            return out
        motivo = str(corpo.get("reason", "") if isinstance(corpo, dict) else "") or f"HTTP {r.status_code}"
        if r.status_code == 429:
            attesa = 610 if "our" in motivo else 65        # "Hourly"/"hour": serve piu' tempo
            if "aily" in motivo:
                raise RuntimeError(f"limite giornaliero raggiunto: {motivo}")
            nota(f"    limite del servizio ({motivo}), aspetto {attesa} s")
            time.sleep(attesa)
            continue
        if 400 <= r.status_code < 500:
            raise Rifiutata(motivo[:300])
        time.sleep(20 * (tentativo + 1))
    raise RuntimeError("il servizio non risponde")


def serie(url, parametri, punti, variabili, quota=None):
    """{variabile: [[valori orari] per punto]}, ore. quota: None = valori grezzi della cella del modello; 'vera' =
    riportati dal servizio alla quota del luogo (dal confronto si ricava la quota del terreno nel modello)."""
    out, ore, celle = {v: [] for v in variabili}, None, []
    for i in range(0, len(punti), GRUPPO):
        pezzo = punti[i:i + GRUPPO]
        q = ["nan" if quota is None else f"{x['quota']:.0f}" for x in pezzo]
        for x, d in zip(pezzo, chiedi(url, dict(parametri, elevation=",".join(q)), pezzo, variabili)):
            h = d.get("hourly") or {}
            ore = ore or h.get("time")
            celle.append([d.get("latitude"), d.get("longitude"), d.get("elevation")])
            for v in variabili:
                y = h.get(v) or [None] * len(ore or [])
                out[v].append([None if a is None else round(float(a), 2) for a in y])
    return out, ore, celle


def ha_dati(vv):
    return any(a is not None for riga in vv for a in riga)


def scrivi(nome, dati):
    with gzip.open(nome + ".parte", "wt", encoding="utf-8") as f:
        json.dump(dati, f, separators=(",", ":"))
    os.replace(nome + ".parte", nome)


def nome_che_risponde(nomi, date, punto):
    for n in nomi:
        try:
            d, ore, _ = serie(ARCHIVIO, dict(date, models=n), [punto], ["temperature_2m"])
        except Rifiutata as err:
            nota(f"    {n}: {err}")
            continue
        if ha_dati(d["temperature_2m"]):
            return n
        nota(f"    {n}: nessun dato in queste date")
    return None


def modello(ev, date, m, luoghi, stazioni):
    nome = os.path.join(DATI, ev, f"{m}.json.gz")
    if os.path.exists(nome):
        return nota(f"  {m}: gia' scaricato")
    om = nome_che_risponde(MODELLI[m], date, luoghi[0])
    if om is None:
        return nota(f"  {m}: non disponibile")
    punti = luoghi + ([] if m in SOLO_SUOLO else stazioni)
    par = dict(date, models=om)
    var, ore, celle = serie(ARCHIVIO, par, punti, SUOLO)
    rif, _, _ = serie(ARCHIVIO, par, punti, ["temperature_2m"], quota="vera")
    var["temperature_2m_alla_quota_vera"] = rif["temperature_2m"]
    if m not in SOLO_SUOLO:
        quota = [f"{v}_{p}hPa" for p in LIVELLI for v in ("temperature", "relative_humidity", "geopotential_height")]
        quota += [f"{v}_{p}hPa" for p in (850, 700) for v in ("wind_speed", "wind_direction")]
        try:
            var.update(serie(ARCHIVIO, par, punti, quota)[0])
        except Rifiutata as err:                           # un livello che non c'e': li chiedo uno per uno
            nota(f"    {m}: {err}; chiedo i livelli uno per uno")
            for p in LIVELLI:
                gruppo = [v for v in quota if v.endswith(f"_{p}hPa")]
                try:
                    var.update(serie(ARCHIVIO, par, punti, gruppo)[0])
                except Rifiutata as err2:
                    nota(f"    {m} {p} hPa: {err2}")
    vuote = [v for v in var if not ha_dati(var[v])]
    for v in vuote:
        del var[v]
    if vuote:
        nota(f"    {m}: senza dati {', '.join(vuote)}")
    scrivi(nome, {"evento": ev, "modello": m, "nome_om": om, "punti": punti, "celle": celle, "ore": ore, "variabili": var})
    nota(f"  {m} ({om}): {len(punti)} punti, {len(ore)} ore, {len(var)} variabili")
    try:
        v24, ore24, _ = serie(CORSE_PRIMA, par, luoghi, SUOLO_24H)
        if any(ha_dati(x) for x in v24.values()):
            scrivi(os.path.join(DATI, ev, f"{m}_24h.json.gz"),
                   {"evento": ev, "modello": m, "punti": luoghi, "ore": ore24, "variabili": v24})
            nota(f"  {m}: previsione di 24 ore prima salvata")
        else:
            nota(f"  {m}: previsione di 24 ore prima vuota")
    except Rifiutata as err:
        nota(f"  {m}: previsione di 24 ore prima non disponibile ({err})")


def alto_adige(ev, da, a):
    """Osservazioni ogni 10 minuti; restituisce le stazioni che hanno temperatura e umidita' in quei giorni."""
    nome = os.path.join(DATI, ev, "alto_adige.json.gz")
    if os.path.exists(nome):
        with gzip.open(nome, "rt", encoding="utf-8") as f:
            d = json.load(f)
        st, con = d["stazioni"], d["osservazioni"]
        nota("  Alto Adige: gia' scaricato")
    else:
        import nni_dati as D
        st = D.stazioni_altoadige()
        oss = D.osservazioni_altoadige(st, da, a)
        con = {c: {v: [[int(t.timestamp()), x] for t, x in sorted(s.items())] for v, s in o.items()} for c, o in oss.items()}
        n = sum(1 for o in con.values() if o.get("T") and o.get("UR"))
        nota(f"  Alto Adige: {len(st)} stazioni, {len(con)} con dati, {n} con temperatura e umidita'")
        if n:
            scrivi(nome, {"stazioni": st, "osservazioni": con})
    return [{"luogo": f"BZ {s['codice']} {s['nome']}", "lat": s["lat"], "lon": s["lon"], "quota": s["quota"]}
            for s in st if con.get(s["codice"], {}).get("T") and con[s["codice"]].get("UR") and s["quota"] <= QUOTA_MAX_STAZIONI]


def leggi(nome):
    with open(os.path.join(QUI, nome), encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if any(r.values())]


def main():
    luoghi = [{"luogo": r["luogo"], "lat": float(r["lat"]), "lon": float(r["lon"]), "quota": float(r["quota"])}
              for r in leggi("luoghi.csv")]
    errori = 0
    for e in leggi("eventi.csv"):
        ev, da, a = e["evento"], e["da"], e["a"]
        nota(f"{ev}: dal {da} al {a}")
        os.makedirs(os.path.join(DATI, ev), exist_ok=True)
        t0 = datetime.fromisoformat(da).replace(tzinfo=timezone.utc)
        t1 = datetime.fromisoformat(a).replace(tzinfo=timezone.utc) + timedelta(hours=23)
        try:
            stazioni = alto_adige(ev, t0, t1)
        except Exception as err:                           # le stazioni aiutano, ma non sono indispensabili
            nota(f"  Alto Adige non disponibile ({type(err).__name__}: {err})")
            stazioni, errori = [], errori + 1
        for m in MODELLI:
            try:
                modello(ev, {"start_date": da, "end_date": a}, m, luoghi, stazioni)
            except Exception as err:
                errori += 1
                nota(f"  {m}: interrotto ({type(err).__name__}: {err})")
    with open(os.path.join(DATI, "diario.txt"), "w", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n" + "\n".join(diario) + "\n")
    print("finito" if not errori else f"finito con {errori} parti mancanti: rilancia per completare")


if __name__ == "__main__":
    main()
