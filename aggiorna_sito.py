"""Usato da GitHub ogni ora. Decide da solo quanto lavorare:
  - precipita, o e' previsto nelle prossime ore: calcolo completo ogni ora;
  - tempo asciutto: calcolo completo ogni 3 ore, nelle altre ore solo osservazioni e verifica.
Nel calcolo completo prepara la cartella sito/ da pubblicare."""
import json
import os
import shutil
import sys
from datetime import timedelta

import neve_nord_italia as N
import nni_dati as D
import nni_impara as IM

QUI = os.path.dirname(os.path.abspath(__file__))
ORE_ASCIUTTO = 3
PRIMA, DOPO = 3, 9          # ore attorno ad adesso in cui la precipitazione fa scattare il calcolo ogni ora


def serve_completo(adesso, file_stato):
    if not os.path.exists(file_stato):
        return True, "prima esecuzione"
    try:
        with open(file_stato, encoding="utf-8") as f:
            s = json.load(f)
        ultimo = IM._t(s["completo"])
        umide = [IM._t(x) for x in s.get("precipita", [])]
    except (ValueError, KeyError, OSError):
        return True, "stato non leggibile"
    ora = adesso.replace(minute=0, second=0, microsecond=0)
    if ora - ultimo >= timedelta(hours=ORE_ASCIUTTO):
        return True, f"sono passate {int((ora - ultimo).total_seconds() // 3600)} ore dall'ultimo"
    if any(-PRIMA <= (t - ora).total_seconds() / 3600 <= DOPO for t in umide):
        return True, "precipitazione in corso o vicina"
    return False, "tempo asciutto"


def scrivi_esito(completo):
    f = os.environ.get("GITHUB_OUTPUT")
    if f:
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(f"completo={'si' if completo else 'no'}\n")


def principale(forza=False):
    os.chdir(QUI)
    completo, perche = serve_completo(D.adesso_utc(), os.path.join(D.CARTELLA_STAZIONI, "stato.json"))
    completo = completo or forza
    print(("Calcolo completo: " if completo else "Giro leggero: ") + ("richiesto a mano" if forza else perche) + "\n")
    if not completo:
        try:
            N.osserva(QUI)
        except Exception as err:                                   # un giro leggero mancato non e' un problema
            print(f"giro leggero non riuscito ({type(err).__name__}: {err})")
        scrivi_esito(False)
        return
    r = N.esegui(QUI, apri=False)
    sito = os.path.join(QUI, "sito")
    os.makedirs(sito, exist_ok=True)
    shutil.copy(os.path.join(QUI, r["html"]), os.path.join(sito, "index.html"))
    for f in ("neve_dati.json", "neve_layer.js"):
        shutil.copy(os.path.join(QUI, "uscite", f), os.path.join(sito, f))
    open(os.path.join(sito, ".nojekyll"), "w").close()
    print("sito pronto:", sorted(os.listdir(sito)))
    scrivi_esito(True)


if __name__ == "__main__":
    principale("--completo" in sys.argv or os.environ.get("FORZA") == "si")
