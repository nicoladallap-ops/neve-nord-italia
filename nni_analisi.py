"""
nni_analisi.py - analisi del bulbo umido in tre dimensioni (piu' il tempo) e limite neve dal profilo

E' il cuore della versione 2. Invece di spostare il limite con quattro correzioni una dopo l'altra, si corregge
il profilo verticale del bulbo umido, cella per cella, con tutte le stazioni insieme; il limite, la fascia
mista e il margine di errore vengono poi tutti dallo stesso profilo.

L'errore dei modelli e' trattato come somma di parti che si comportano in modo diverso:
  1. aria libera: una parte comune a tutta la regione e una che vale per qualche decina di km;
  2. aria di valle, parte comune: quanto le valli sono piu' fredde dell'aria libera alla stessa quota in tutta la
     regione (omotermia da fusione, cuscino freddo);
  3. aria di valle, parte locale: la singola valle, pochi km.
Le parti 2 e 3 contano in proporzione a quanto un punto e' "dentro la valle": la frazione del terreno
circostante (circa 7 km) piu' alta di quel punto. Vale 0 sulle cime e in pianura, quasi 1 nei fondovalle.
Cosi' una stazione di fondovalle corregge le valli e non le cime, e viceversa.

Le costanti sono state stimate con le osservazioni vere del 18-22 dicembre 2026 (prova/verifica_storica.py).
"""
import numpy as np

QUOTE = np.arange(0.0, 3501.0, 100.0)
GAMMA_UMIDO = 0.0055                      # °C/m: bulbo umido in aria satura

# parti dell'errore: s = ampiezza (°C), L = raggio (km), H = spessore (m), T = durata (ore), F = dislivello tra
# i fondovalle (m) oltre il quale due valli non si somigliano piu'
PARTI = [
    {"nome": "regione", "s": 0.30, "L": 200.0, "H": 2500.0, "T": 24.0, "valle": False, "F": None},
    {"nome": "libera", "s": 0.64, "L": 20.0, "H": 640.0, "T": 11.0, "valle": False, "F": None},
    {"nome": "valli", "s": 0.90, "L": 80.0, "H": 800.0, "T": 19.0, "valle": True, "F": None},
    {"nome": "valle_locale", "s": 0.65, "L": 6.0, "H": 330.0, "T": 7.0, "valle": True, "F": 270.0},
]
S_STAZIONE, T_STAZIONE = 0.40, 72.0       # °C, ore: posizione e sensore di ogni stazione (non si trasmette alle altre)
S_LETTURA = 0.20                          # °C: errore di ogni singola lettura
SCARTO_MAX = 4.0                          # letture piu' lontane di 4 deviazioni dal previsto: scartate

# soglia neve/pioggia: +1,3 °C di bulbo umido (definizione del DWD), corretta di poco e in modo limitato.
# Gradiente: a parita' di bulbo umido la neve e' meno probabile se l'aria sopra e' quasi isoterma, perche' il fiocco ha
# attraversato piu' aria sopra zero (Sims e Liu 2015: circa 0,1 °C ogni 0,1 °C/100 m). Intensita': i fiocchi grandi
# resistono di piu'. Un calcolo completo della fusione lungo la colonna e' stato provato e scartato: con la colonna vicina a
# 0 °C bastano 0,1 °C di errore per spostare il limite di centinaia di metri
SOGLIA = 1.3
GRADIENTE_RIF, EFFETTO_GRADIENTE = 0.0042, 100.0      # °C/m; °C di soglia per ogni °C/m di gradiente
EFFETTO_INTENSITA = 0.15                              # °C per ogni fattore 10 di intensita' (riferimento 1 mm/h)
SOGLIA_SPOST = (-0.45, 0.25)                          # °C: spostamento minimo e massimo della soglia
SOTTO_NEVE, SOPRA_PIOGGIA = 0.8, 0.7                  # °C attorno alla soglia: sotto solo neve, sopra solo pioggia


# ------------------------------------------------------------------ terreno
def valle(ter, iy, ix, z, quote_ipso):
    """Quanto un punto a quota z nella cella (iy, ix) e' dentro la valle: frazione di terreno piu' alto (0-1)."""
    A = ter["A"]
    k = np.clip((np.asarray(z, float) - quote_ipso[0]) / (quote_ipso[1] - quote_ipso[0]), 0, quote_ipso.size - 1.001)
    k0 = k.astype(int)
    f = k - k0
    return np.clip(1 - (A[k0, iy, ix] * (1 - f) + A[k0 + 1, iy, ix] * f), 0, 1)


def valle_celle(ter, quote_ipso, quote=QUOTE):
    """[quota, cella]: come valle(), per tutte le celle e le quote del profilo."""
    ny, nx = ter["fondo"].shape
    iy, ix = np.indices((ny, nx))
    return np.stack([valle(ter, iy.ravel(), ix.ravel(), np.full(ny * nx, q), quote_ipso) for q in quote]).astype(np.float32)


# ------------------------------------------------------------------ analisi
def _kh(xa, xb, fa, fb, p):
    d2 = ((xa[:, None, :].astype(np.float32) - xb[None, :, :].astype(np.float32)) ** 2).sum(-1) / p["L"] ** 2
    if p["F"]:
        d2 = d2 + ((fa[:, None] - fb[None, :]).astype(np.float32) / p["F"]) ** 2
    return np.exp(-0.5 * d2).astype(np.float32)


class Analisi:
    """Correzione del bulbo umido (osservato - previsto) nello spazio e nel tempo.

    xy [km], z [m], fondo [m], v: posizione, quota, quota del fondovalle e grado di valle delle stazioni;
    oss: elenco di (indice stazione, ora, scarto osservato - previsto, errore aggiuntivo della lettura)."""

    def __init__(self, xy, z, fondo, v, js, ore, y, extra=None, parti=None, s_staz=S_STAZIONE, s_lett=S_LETTURA, qc=True):
        self.parti = parti or PARTI
        js, ore, y = np.asarray(js, int), np.asarray(ore, float), np.asarray(y, float)
        extra = np.zeros(y.size) if extra is None else np.asarray(extra, float)
        ok = np.isfinite(y) & np.isfinite(extra)
        js, ore, y, extra = js[ok], ore[ok], y[ok], extra[ok]
        self.st, j = np.unique(js, return_inverse=True)
        self.xy, self.z, self.fondo, self.v = xy[self.st], z[self.st].astype(np.float32), fondo[self.st], v[self.st].astype(np.float32)
        self.scartate = []
        self.vuota = y.size < 5
        if self.vuota:
            return
        dt = np.abs(ore[:, None] - ore[None, :]).astype(np.float32)
        K = np.zeros((y.size, y.size), np.float64)
        dz2 = (self.z[:, None] - self.z[None, :]) ** 2
        for p in self.parti:
            Ks = p["s"] ** 2 * _kh(self.xy, self.xy, self.fondo, self.fondo, p) * np.exp(-0.5 * dz2 / p["H"] ** 2)
            if p["valle"]:
                Ks = Ks * (self.v[:, None] * self.v[None, :])
            K += Ks[np.ix_(j, j)] * np.exp(-dt / p["T"])
        K += s_staz ** 2 * (j[:, None] == j[None, :]) * np.exp(-dt / T_STAZIONE)
        K[np.diag_indices_from(K)] += s_lett ** 2 + extra ** 2
        self._risolvi(K, y, loo=qc)
        if qc:                                                  # scarta le letture incompatibili con tutte le altre
            z_ = np.abs(self.loo_res) / np.sqrt(self.loo_var)
            cattive = z_ > SCARTO_MAX
            if cattive.any() and cattive.mean() < 0.1:
                self.scartate = [(int(self.st[a]), float(b)) for a, b in zip(j[cattive], ore[cattive])]
                b_ = ~cattive
                K, y, j, ore = K[np.ix_(b_, b_)], y[b_], j[b_], ore[b_]
                self._risolvi(K, y, loo=False)
        self.y, self.j, self.ore = y, j, ore

    def _risolvi(self, K, y, loo=True):
        from scipy.linalg import cho_factor, cho_solve
        self.cho = cho_factor(K, lower=True, check_finite=False)
        self.alfa = cho_solve(self.cho, y, check_finite=False)
        self.logver = float(-0.5 * y @ self.alfa - np.log(np.diag(self.cho[0])).sum() - 0.5 * y.size * np.log(2 * np.pi))
        if loo:
            Li = self._inv_l(y.size)
            inv_diag = (Li ** 2).sum(0)
            self.loo_res = self.alfa / inv_diag                  # errore lasciando fuori ogni lettura
            self.loo_var = 1.0 / inv_diag

    def _inv_l(self, n):
        from scipy.linalg import solve_triangular
        return solve_triangular(self.cho[0], np.eye(n), lower=True, check_finite=False)

    def _pesi_tempo(self, ore_out, p):
        """Somma dei coefficienti di ogni stazione, attenuati nel tempo: [stazione, ora]."""
        w = np.exp(-np.abs(self.ore[:, None] - np.asarray(ore_out, float)[None, :]) / p["T"]) * self.alfa[:, None]
        out = np.zeros((self.st.size, len(ore_out)))
        np.add.at(out, self.j, w)
        return out.astype(np.float32)

    def campo(self, xy_c, fondo_c, v_c, ore_out, quote=QUOTE, solo_valle=False):
        """Correzione [ora, quota, cella]. v_c: grado di valle [quota, cella]."""
        out = np.zeros((len(ore_out), len(quote), xy_c.shape[0]), np.float32)
        if self.vuota:
            return out
        for p in self.parti:
            if solo_valle and not p["valle"]:
                continue
            Kh = _kh(xy_c, self.xy, fondo_c, self.fondo, p)
            W = self._pesi_tempo(ore_out, p)
            for q, H in enumerate(quote):
                kv = p["s"] ** 2 * np.exp(-0.5 * ((H - self.z) / p["H"]) ** 2)
                if p["valle"]:
                    kv = kv * self.v
                c = Kh @ (kv[:, None] * W)                         # [cella, ora]
                if p["valle"]:
                    c = c * v_c[q][:, None]
                out[:, q] += c.T
        return out

    def punti(self, xy, z, fondo, v, ore, varianza=False):
        """Correzione (e varianza) in punti qualsiasi: per la verifica con le stazioni nascoste e per il margine."""
        n = len(z)
        if self.vuota:
            somma = sum(p["s"] ** 2 * (np.asarray(v) ** 2 if p["valle"] else 1.0) for p in self.parti) * np.ones(n)
            return (np.zeros(n), somma) if varianza else np.zeros(n)
        ks = np.zeros((n, self.y.size), np.float64)
        prior = np.zeros(n)
        dt = np.abs(np.asarray(ore, float)[:, None] - self.ore[None, :])
        for p in self.parti:
            k = p["s"] ** 2 * _kh(xy, self.xy, fondo, self.fondo, p) * np.exp(-0.5 * ((np.asarray(z)[:, None] - self.z[None, :]) / p["H"]) ** 2)
            a = p["s"] ** 2 * np.ones(n)
            if p["valle"]:
                k = k * (np.asarray(v)[:, None] * self.v[None, :])
                a = a * np.asarray(v) ** 2
            ks += k[:, self.j] * np.exp(-dt / p["T"])
            prior += a
        m = ks @ self.alfa
        if not varianza:
            return m
        from scipy.linalg import solve_triangular
        u = solve_triangular(self.cho[0], ks.T, lower=True, check_finite=False)
        return m, np.maximum(prior - (u ** 2).sum(0), 1e-4)


# ------------------------------------------------------------------ profili
def leggi_profilo(prof, z, cella=None, quote=QUOTE):
    """Valore del profilo [quota, cella] alla quota z di ogni cella (o delle celle indicate)."""
    k = np.clip((np.asarray(z, float) - quote[0]) / (quote[1] - quote[0]), 0, quote.size - 1.001)
    k0 = k.astype(int)
    f = k - k0
    c = np.arange(prof.shape[1]) if cella is None else cella
    return prof[k0, c] * (1 - f) + prof[k0 + 1, c] * f


def completa_profilo(prof, quote=QUOTE):
    """Riempie i vuoti in cima (sopra l'ultimo livello del modello) e in fondo con il gradiente dell'aria satura."""
    p = np.array(prof, np.float32)
    for k in range(1, quote.size):
        m = np.isnan(p[k])
        p[k][m] = p[k - 1][m] - GAMMA_UMIDO * (quote[k] - quote[k - 1])
    for k in range(quote.size - 2, -1, -1):
        m = np.isnan(p[k])
        p[k][m] = p[k + 1][m] + GAMMA_UMIDO * (quote[k + 1] - quote[k])
    return p


def sposta_profilo(prof, dz, quote=QUOTE):
    """Alza (dz > 0) o abbassa un profilo [quota, cella] di dz metri, cella per cella."""
    return np.stack([leggi_profilo(prof, q - dz) for q in quote]).astype(np.float32)


def quota_soglia(TW, soglia, quote=QUOTE):
    """Quota [cella] dove, scendendo dall'alto, il bulbo umido supera la soglia (un numero o uno per cella). Sotto e
    sopra il profilo si prolunga con il gradiente dell'aria satura."""
    nq, n = TW.shape
    s = np.broadcast_to(np.asarray(soglia, float), (n,))
    caldo = TW >= s[None, :]
    c = np.arange(n)
    i = nq - 1 - np.argmax(caldo[::-1], axis=0)                   # il piu' alto livello caldo
    su = np.minimum(i + 1, nq - 1)
    t0, t1 = TW[i, c], TW[su, c]
    f = np.where((su > i) & (t0 > t1), (t0 - s) / np.maximum(t0 - t1, 1e-6), 0.0)
    z = quote[i] + np.clip(f, 0, 1) * (quote[su] - quote[i])
    z = np.where(caldo[-1], quote[-1] + (TW[-1] - s) / GAMMA_UMIDO, z)
    return np.where(caldo.any(0), z, quote[0] + (TW[0] - s) / GAMMA_UMIDO)


def limite_neve(TW, P, soglia=SOGLIA, quote=QUOTE):
    """Limite neve [cella], spessore della fascia mista sopra e sotto il limite (m), soglia usata (°C). P: mm/h."""
    L = quota_soglia(TW, soglia, quote)
    P = np.clip(np.nan_to_num(P), 0.2, 10.0)
    per_intensita = EFFETTO_INTENSITA * np.log10(P)
    for _ in range(2):                                             # il gradiente si misura nei 400 m sopra il limite
        z = np.clip(L, quote[0], quote[-1] - 400)
        grad = (leggi_profilo(TW, z) - leggi_profilo(TW, z + 400)) / 400.0
        s = soglia + np.clip(EFFETTO_GRADIENTE * (np.clip(grad, -0.004, 0.008) - GRADIENTE_RIF) + per_intensita, *SOGLIA_SPOST)
        L = quota_soglia(TW, s, quote)
    su = quota_soglia(TW, s - SOTTO_NEVE, quote) - L
    giu = L - quota_soglia(TW, s + SOPRA_PIOGGIA, quote)
    return L, su, giu, s


def gradiente_al_limite(TW, lim, quote=QUOTE, mezzo=150.0, minimo=0.0025, massimo=0.0075):
    """Gradiente (°C/m) del bulbo umido attorno al limite: trasforma un errore in °C in un errore in metri."""
    alto = leggi_profilo(TW, np.nan_to_num(lim) + mezzo)
    basso = leggi_profilo(TW, np.maximum(np.nan_to_num(lim) - mezzo, 0))
    dz = mezzo + np.minimum(mezzo, np.maximum(np.nan_to_num(lim), 0))
    return np.clip((basso - alto) / dz, minimo, massimo)
