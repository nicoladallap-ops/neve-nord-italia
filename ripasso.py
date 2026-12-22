"""Ripassa i giorni scorsi: rifa' le previsioni con le corse di allora, le confronta con quello che e' successo e
impara. Si usa una volta sola, all'avvio della versione 2.

    python ripasso.py                 gli ultimi 6 giorni, una previsione ogni 6 ore
    python ripasso.py 4 3             gli ultimi 4 giorni, una ogni 3 ore

Si ferma dove comincia l'apprendimento dal vivo, cosi' nessuna ora conta due volte. Limiti: Open-Meteo conserva le corse
circa 7 giorni; il DWD solo 24 ore, quindi RUC e ICON-D2 qui non ci sono e i loro pesi si imparano solo dal vivo. Stazioni:
Alto Adige (archivio storico), Meteo4 (letture salvate nel progetto) e, per le ultime ore, le altre reti."""
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone

import neve_nord_italia as N
import nni_dati as D
import nni_impara as IM


def scarica_altoadige(da, a):
    """Tutte le osservazioni dell'Alto Adige del periodo in una volta sola, nell'archivio locale."""
    try:
        bz = D.stazioni_altoadige()
        D._salva_anagrafica("Alto Adige", bz)
        oss = D.osservazioni_altoadige(bz, da, a)
        D.salva_osservazioni("Alto Adige", oss)
        print(f"Alto Adige: osservazioni di {len(oss)} stazioni dal {N.ora_testo(da)} al {N.ora_testo(a)}")
    except Exception as err:
        print(f"Alto Adige: archivio non disponibile ({type(err).__name__}), uso solo le altre stazioni")


def ripassa(giorni=6, ogni=6, adesso=None):
    qui = os.path.dirname(os.path.abspath(__file__))
    os.chdir(qui)
    adesso = (adesso or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    stato = IM.carica(D.CARTELLA_STAZIONI)
    fine = adesso - timedelta(hours=1)
    if stato["nato"]:
        fine = min(fine, IM._t(stato["nato"]))
    t = adesso - timedelta(days=min(giorni, 6))
    if stato["ripassato_fino"]:
        t = max(t, IM._t(stato["ripassato_fino"]) + timedelta(hours=1))
    t = t.replace(hour=(t.hour // ogni) * ogni)
    if t >= fine:
        print("Niente da ripassare: questi giorni sono già stati imparati.")
        return 0
    print(f"Ripasso dal {N.ora_testo(t)} al {N.ora_testo(fine)}, una previsione ogni {ogni} ore\n")
    scarica_altoadige(t - timedelta(hours=N.ORE_OSSERVAZIONI), fine)
    # i segnalibri dell'apprendimento dal vivo si mettono da parte e si ripristinano alla fine
    vivo = {k: stato[k] for k in ("verificato_fino", "ultima_lettura", "ultimo_evento")}
    stato.update({"verificato_fino": None, "ultima_lettura": None, "ultimo_evento": None})
    IM.salva(D.CARTELLA_STAZIONI, stato)
    IM.CARTELLA_MEMORIA = "memoria_ripasso"
    fatti = saltati = 0
    try:
        while t <= fine:
            try:
                N.esegui(qui, apri=False, adesso=t + timedelta(minutes=30), ripasso=True)
                fatti += 1
            except Exception as err:
                print(f"\n{N.ora_testo(t)}: saltato ({type(err).__name__}: {str(err)[:100]})\n")
                saltati += 1
            t += timedelta(hours=ogni)
    finally:
        D.imposta_ora(None)
        shutil.rmtree(IM.CARTELLA_MEMORIA, ignore_errors=True)
        stato = IM.carica(D.CARTELLA_STAZIONI)
        if stato["ultimo_evento"] and (not vivo["ultimo_evento"] or stato["ultimo_evento"] > vivo["ultimo_evento"]):
            vivo["ultimo_evento"] = stato["ultimo_evento"]
        stato.update(vivo)
        if fatti:
            stato["ripassato_fino"] = fine.strftime("%Y-%m-%dT%H:%MZ")
        IM.salva(D.CARTELLA_STAZIONI, stato)
    print(f"\nRipasso finito: {fatti} previsioni rifatte, {saltati} saltate")
    print(IM.racconto(stato))
    return fatti


if __name__ == "__main__":
    ripassa(*(int(x) for x in sys.argv[1:3]))
