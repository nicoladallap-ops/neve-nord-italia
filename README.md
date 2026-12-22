# Limite neve – Veneto e Trentino-Alto Adige (versione 2.1)

Mappa: https://nicoladallap-ops.github.io/neve-nord-italia/

## Come ragiona

1. **Modelli.** Sei modelli ad alta risoluzione danno la quota neve. I pesi non sono fissi: dipendono da quanto ognuno ha sbagliato in passato e da quanto sbagliano insieme.
2. **Aria di valle.** Sotto precipitazione i fondovalle sono più freddi dell'aria libera alla stessa quota, di circa 1-2 °C: è l'effetto della neve che fonde (omotermia) e del cuscino freddo. I modelli a 2 km lo vedono poco. Qui si prevede con quattro coefficienti che si aggiornano da soli.
   - **Memoria della valle.** Nelle ore future ogni valle parte dallo stato misurato adesso dalle stazioni e lo perde in circa 17 ore. Se in quota arriva aria mite, metà del riscaldamento non entra: il cuscinetto regge. Se arriva aria più fredda, quasi un terzo non entra: una colonna satura e senza ricambio resta mite. Sulle cime e sui versanti aperti l'effetto è nullo.
   - **Fermata a 0 °C.** Nelle ore future fusione ed evaporazione raffreddano la colonna fino a 0 °C e non oltre.
3. **Stazioni.** Tutte le stazioni correggono insieme il profilo verticale del bulbo umido. Quelle di fondovalle correggono le valli, quelle in quota l'aria libera. L'umidità è limitata al 97%, perché i sensori ufficiali segnano spesso 100%. Le copie di stazioni ufficiali nella rete Meteo4 contano una volta sola.
4. **Limite.** È la quota dove il bulbo umido supera +1,3 °C, con piccoli ritocchi per gradiente e intensità. Dallo stesso profilo vengono fascia mista, margine di errore e gelicidio.

## Come impara

Ogni calcolo archivia le previsioni nei punti delle stazioni. Nelle ore successive le confronta con i dati veri e aggiorna `stazioni/apprendimento.json`:

| Cosa impara | Effetto |
|---|---|
| errori di ogni modello, per anticipo | pesi e correzione di ogni modello |
| scarto tra valli e aria libera | quanto abbassare il limite nelle valli |
| se le correzioni aiutano, per anticipo | se peggiorano le cose, si riducono da sole |
| se il margine ± è onesto | margine più largo o più stretto |
| fase osservata (segnalazioni, altezza neve) | soglia tra neve e pioggia |
| confronto con i pluviometri | la correzione del vento resta spenta finché non dimostra di aiutare |

La memoria si accorcia con gli eventi e non con i giorni: due settimane di sole non cancellano nulla. Tutte le verifiche sono in `stazioni/registro_verifica.csv`; il riassunto è nella pagina, alla voce «Quanto ci azzecca».

## Ogni quanto gira

Ogni ora. Se precipita, o è previsto entro 9 ore, fa il calcolo completo. Con tempo asciutto il calcolo completo è ogni 3 ore; nelle altre raccoglie solo le osservazioni e verifica. L'orario vale anche con l'ora legale.

## Segnalare cosa cade davvero

È l'informazione più preziosa, perché nessuna stazione misura la fase. Apri `stazioni/segnalazioni.csv` su GitHub, premi la matita e aggiungi una riga:

```
2026-12-22 08:30;Canazei;1465;neve;;;fiocchi grossi
```

- L'ora è quella italiana. Il fenomeno è `neve`, `mista` o `pioggia`.
- `lat` e `lon` servono solo se il luogo non è tra le località della mappa o i nomi delle stazioni.
- Conta per correggere la mappa se ha meno di 6 ore; poi resta come insegnamento sulla soglia.

## Limiti

- Le costanti di partenza vengono da un solo periodo, 17-22 dicembre 2026: situazioni diverse (scirocco secco, irruzioni da nord, neve da addolcimento) vanno ancora viste.
- La memoria delle valli è una sola per tutte: con i dati raccolti finora, una durata diversa da valle a valle non migliora le previsioni.
- Tra 12 e 36 ore la mappa dipende soprattutto dai modelli: le stazioni aiutano nelle prime 10-12 ore.
- Con la colonna quasi isoterma pochi decimi di grado spostano il limite di centinaia di metri. In quei casi conta di più la fascia mista del numero.
- Elaborazione sperimentale, non un servizio ufficiale.

## File

| File | Cosa fa |
|---|---|
| `neve_nord_italia.py` | calcolo principale |
| `nni_dati.py` | modelli, stazioni, terreno |
| `nni_analisi.py` | profilo del bulbo umido e limite |
| `nni_impara.py` | verifica e apprendimento |
| `nni_profili.py`, `nni_vento.py` | gelicidio e lame calde; vento |
| `aggiorna_sito.py`, `salva.sh` | giro orario su GitHub |
| `ripasso.py` | facoltativo: impara dagli ultimi giorni. È lento e non serve per far funzionare la mappa |
