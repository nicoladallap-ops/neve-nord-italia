"""Usato da GitHub ogni 2 ore: fa il calcolo e prepara la cartella sito/ da pubblicare."""
import os
import shutil

import neve_nord_italia as N

qui = os.path.dirname(os.path.abspath(__file__))
r = N.esegui(qui, apri=False)
sito = os.path.join(qui, "sito")
os.makedirs(sito, exist_ok=True)
shutil.copy(os.path.join(qui, r["html"]), os.path.join(sito, "index.html"))
for f in ("neve_dati.json", "neve_layer.js"):
    shutil.copy(os.path.join(qui, "uscite", f), os.path.join(sito, f))
open(os.path.join(sito, ".nojekyll"), "w").close()
print("sito pronto:", sorted(os.listdir(sito)))
