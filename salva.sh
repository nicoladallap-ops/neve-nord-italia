#!/usr/bin/env bash
# Salva nel progetto la memoria delle stazioni e quello che il modello ha imparato.
set -u
git config user.name "github-actions[bot]"
git config user.email "41898341+github-actions[bot]@users.noreply.github.com"
for f in stazioni/rappresentativita.csv stazioni/anagrafica_*.csv stazioni/verifica_pluviometri.csv \
         stazioni/registro_verifica.csv stazioni/apprendimento.json stazioni/stato.json; do
  [ -f "$f" ] && git add "$f"
done
git add -A -- ':(glob)stazioni/osservazioni/meteo4_*.csv' || true
git commit -m "memoria $(date -u +%Y-%m-%dT%H:%M)" || { echo "niente da salvare"; exit 0; }
# se nel frattempo qualcuno ha modificato il progetto (per esempio una segnalazione), ci si riallinea e si riprova
for prova in 1 2 3; do
  git push && exit 0
  git pull --rebase --autostash || git rebase --abort || true
  sleep 5
done
echo "salvataggio non riuscito"
