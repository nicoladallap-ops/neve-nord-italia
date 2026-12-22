/*
 * neve_layer.js - livelli Leaflet del progetto neve_nord_italia (Veneto e Trentino-Alto Adige)
 *
 * Uso in una mappa Leaflet qualsiasi (per esempio Meteo4 Mappa):
 *   var neve = NeveNordItalia.crea(map, dati, {quote: "https://.../terrarium/{z}/{x}/{y}.png"});
 *   neve.ora(3);                 // indice dell'ora
 *   neve.fonte("misto");         // "misto", "migliore" oppure l'id di un modello
 *
 * "dati" e' il JSON prodotto da neve_nord_italia.py. Il livello del limite neve colora ogni
 * pixel con la differenza tra la quota del terreno (tasselli Terrarium, o il DEM incluso nei
 * dati se i tasselli non sono raggiungibili) e il limite neve: verde = pioggia, blu = neve.
 */
(function (global) {
  "use strict";

  // ------------------------------------------------------------------ utilita'
  function b64u8(s) {
    var bin = atob(s), a = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) a[i] = bin.charCodeAt(i);
    return a;
  }
  function b64i16(s) { var u = b64u8(s); return new Int16Array(u.buffer, u.byteOffset, u.byteLength >> 1); }
  function rgb(h) { h = h.replace("#", ""); return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)]; }
  function rampa(colori) {
    var stop = colori.map(rgb), lut = new Uint8Array(256 * 3);
    for (var q = 0; q < 256; q++) {
      var f = q / 255 * (stop.length - 1), j = Math.min(Math.floor(f), stop.length - 2), u = f - j;
      for (var c = 0; c < 3; c++) lut[3 * q + c] = Math.round(stop[j][c] + (stop[j + 1][c] - stop[j][c]) * u);
    }
    return lut;
  }
  var VERDI = ["#badbba", "#8bc38c", "#5aab5e", "#259033", "#137122", "#045313", "#04440f"];
  var BLU = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"];
  var SOGLIE = [0, 100, 200, 400, 700, 1000, 1500];
  var VIOLA = [138, 99, 201];
  var LUT_V = rampa(VERDI), LUT_B = rampa(BLU), NS = SOGLIE.length - 1, DMAX = SOGLIE[NS];
  function posizione(s) {
    if (s >= DMAX) return 1;
    for (var j = 0; j < NS; j++) if (s < SOGLIE[j + 1]) return (j + (s - SOGLIE[j]) / (SOGLIE[j + 1] - SOGLIE[j])) / NS;
    return 1;
  }
  var PASSO = 5, IDX = new Uint16Array(Math.ceil(DMAX / PASSO) + 1);
  for (var k = 0; k < IDX.length; k++) IDX[k] = 3 * Math.round(posizione(k * PASSO) * 255);
  function coloreDistanza(v, out, o) {          // v = terreno - limite (m)
    var a = v < 0 ? -v : v, q = IDX[Math.min(IDX.length - 1, (a / PASSO) | 0)], L = v >= 0 ? LUT_B : LUT_V;
    out[o] = L[q]; out[o + 1] = L[q + 1]; out[o + 2] = L[q + 2];
  }

  // ------------------------------------------------------------------ neve fresca (cm)
  // stessi parametri di neve_nord_italia.py: fascia di transizione attorno al limite, rapporto
  // neve/acqua da neve bagnata (7:1) a neve asciutta (13:1), perdita per fusione vicino al limite
  var NEVE_DEF = {banda: 100, slr0: 0.7, slr1: 1.3, d_slr: 1000, eff0: 0.3, d_eff: 300};
  function neveOra(d, P, N) {            // d = terreno - limite (m), P = mm nell'ora -> cm
    if (!(P >= 0.05) || !(d > -N.banda)) return 0;
    var fs = Math.min(1, (d + N.banda) / (2 * N.banda)), dd = d > 0 ? d : 0;
    var slr = N.slr0 + (N.slr1 - N.slr0) * Math.min(1, dd / N.d_slr);
    var e = N.eff0 + (1 - N.eff0) * Math.min(1, dd / N.d_eff);
    return P * fs * slr * e;
  }
  var SOGLIE_CM = [0.2, 1, 5, 10, 20, 30, 50, 75, 100];
  var NOMI_CM = ["tracce", "1", "5", "10", "20", "30", "50", "75", "100+"];
  var COLORI_CM = ["#efe9f6", "#dcd0ec", "#c6b3e0", "#ae94d2", "#9575c2", "#7c58b0", "#643f9b", "#4d2b82", "#361a63"].map(rgb);
  function classeCm(v) { for (var k = SOGLIE_CM.length - 1; k >= 0; k--) if (v >= SOGLIE_CM[k]) return k; return -1; }

  // Web Mercator
  function lonDaX(X, n) { return X / n * 360 - 180; }
  function latDaY(Y, n) { var m = Math.PI * (1 - 2 * Y / n); return Math.atan(0.5 * (Math.exp(m) - Math.exp(-m))) * 180 / Math.PI; }

  // ------------------------------------------------------------------ dati
  function Dati(D) {
    var G = D.griglia;
    this.D = D;
    this.nx = G.nx; this.ny = G.ny; this.lon0 = G.lon0; this.lat_n = G.lat_n; this.dlon = G.dlon; this.dlat = G.dlat;
    this.N = G.nx * G.ny;
    this.nore = D.ore.length;
    var self = this, C = D.campi;
    function u8(x) { return x ? b64u8(x) : null; }
    this.lim = {};
    Object.keys(C.lim).forEach(function (m) { self.lim[m] = u8(C.lim[m]); });
    this.omo = u8(C.omo);
    this.prec = u8(C.prec);
    this.spread = u8(C.spread);
    this.incertezza = u8(C.incertezza);
    this.fasciaSu = u8(C.fascia_su);
    this.rit = u8(C.ritocco);
    this.fasciaGiu = u8(C.fascia_giu);
    this.soglie = D.affidabilita || {alta: 120, media: 250};
    this.migliore = u8(C.migliore);
    this.pesi = {};
    if (C.pesi) Object.keys(C.pesi).forEach(function (m) { self.pesi[m] = u8(C.pesi[m]); });
    this.PG = D.griglia_pesi || null;
    this.dem = D.dem ? {g: D.dem, z: b64i16(D.dem.quota)} : null;
    this.modelli = D.modelli;
    this.adesso = D.indice_adesso || 0;
    // effetto del vento sulla neve fresca (precipitazione x accumulo), per blocchi di ore, griglia ~650 m
    this.oro = null;
    if (D.oro) {
      var O = D.oro, F = [];
      for (var bk = 0; bk < O.fp.length; bk++) {
        var fp = b64u8(O.fp[bk]), fa = b64u8(O.fa[bk]), f = new Float32Array(fp.length);
        for (var q = 0; q < fp.length; q++) f[q] = fp[q] * fa[q] / 10000;
        F.push({f: f, fp: fp, fa: fa});
      }
      this.oro = {g: O.griglia, B: O.ore_blocco, F: F};
    }
    this.fen = null;
    if (D.fen) {
      var nt = b64u8(D.fen.naso_t), tf = b64u8(D.fen.t_fondo);
      this.fen = {cat: b64u8(D.fen.cat), naso_t: new Int8Array(nt.buffer, nt.byteOffset, nt.length), naso_z: b64u8(D.fen.naso_z),
                  t_fondo: new Int8Array(tf.buffer, tf.byteOffset, tf.length), nomi: D.fen.nomi || {}};
    }
    this.venti = null;
    if (D.vento && D.vento.livelli && D.vento.livelli.length) {
      var VV = {g: D.vento.griglia, livelli: {}};
      D.vento.livelli.forEach(function (l) {
        var u = b64u8(l.u), v = b64u8(l.v);
        VV.livelli[l.id] = {nome: l.nome, u: new Int8Array(u.buffer, u.byteOffset, u.length), v: new Int8Array(v.buffer, v.byteOffset, v.length)};
      });
      this.venti = VV;
    }
    this.NEVE = (D.parametri && D.parametri.neve) || NEVE_DEF;
    this.idx = {};
    D.modelli.forEach(function (m, i) { self.idx[m.id] = i; });
  }
  // valore di un campo uint8 (codifica: v*passo, 255 = mancante) in un punto, interpolato
  Dati.prototype.campo = function (arr, ora, gx, gy, passo) {
    if (!arr) return NaN;
    var nx = this.nx, ny = this.ny;
    if (gx < 0 || gy < 0 || gx > nx - 1 || gy > ny - 1) return NaN;
    var x0 = Math.min(nx - 2, gx | 0), y0 = Math.min(ny - 2, gy | 0), fx = gx - x0, fy = gy - y0, off = ora * this.N + y0 * nx + x0;
    var a = arr[off], b = arr[off + 1], c = arr[off + nx], d = arr[off + nx + 1];
    var s = 0, w = 0, wa = (1 - fx) * (1 - fy), wb = fx * (1 - fy), wc = (1 - fx) * fy, wd = fx * fy;
    if (a !== 255) { s += wa * a; w += wa; }
    if (b !== 255) { s += wb * b; w += wb; }
    if (c !== 255) { s += wc * c; w += wc; }
    if (d !== 255) { s += wd * d; w += wd; }
    return w > 0.3 ? s / w * passo : NaN;
  };
  // ore sommate per la neve fresca: tra adesso e l'ora scelta (avanti o indietro)
  // ore sommate per la neve fresca, sempre in avanti: da adesso (o dall'inizio della mappa) fino
  // all'ora scelta; la precipitazione dell'ora h e' quella caduta nell'ora che finisce a h
  Dati.prototype.modoCm = "adesso";
  Dati.prototype.intervallo = function (ora) {
    var a = this.modoCm === "inizio" ? 0 : this.adesso;
    return [a, Math.max(a, ora)];
  };
  // categoria del profilo verticale nella cella piu' vicina (0 = niente)
  Dati.prototype.fenomeno = function (ora, gx, gy) {
    if (!this.fen) return 0;
    var x = Math.round(gx), y = Math.round(gy);
    if (x < 0 || y < 0 || x >= this.nx || y >= this.ny) return 0;
    return this.fen.cat[ora * this.N + y * this.nx + x];
  };
  // la neve che arriva al suolo con gelicidio o granuli non e' neve fresca; con neve parzialmente fusa la meta'
  function fattoreFen(c) { return c >= 3 ? 0 : c === 2 ? 0.5 : 1; }
  // indice nella griglia del vento (~650 m) del punto con coordinate di griglia comune gx, gy (-1 fuori)
  Dati.prototype.idxOro = function (gx, gy) {
    if (!this.oro) return -1;
    var G = this.oro.g, lon = this.lon0 + gx * this.dlon, lat = this.lat_n - gy * this.dlat;
    var i = Math.round((G.lat_n - lat) / G.dlat), k = Math.round((lon - G.lon0) / G.dlon);
    return i < 0 || k < 0 || i >= G.ny || k >= G.nx ? -1 : i * G.nx + k;
  };
  Dati.prototype.fattoreVento = function (h, io) {
    if (io < 0 || !this.oro) return 1;
    var b = Math.min(this.oro.F.length - 1, Math.floor(h / this.oro.B));
    return this.oro.F[b].f[io] || 1;
  };
  Dati.prototype.cm = function (gx, gy, z, ora) {
    var iv = this.intervallo(ora), tot = 0, io = this.idxOro(gx, gy);
    for (var h = iv[0] + 1; h <= iv[1]; h++) {
      var Lm = this.limite("misto", h, gx, gy), P = this.campo(this.prec, h, gx, gy, 0.1);
      if (Lm === Lm && P === P) tot += neveOra(z - Lm, P * this.fattoreVento(h, io), this.NEVE) * fattoreFen(this.fenomeno(h, gx, gy));
    }
    return tot;
  };
  // vento (u, v in m/s) a un livello, interpolato
  Dati.prototype.vento = function (livello, ora, lat, lon) {
    if (!this.venti || !this.venti.livelli[livello]) return null;
    var G = this.venti.g, Lv = this.venti.livelli[livello], gx = (lon - G.lon0) / G.dlon, gy = (G.lat_n - lat) / G.dlat;
    if (gx < 0 || gy < 0 || gx > G.nx - 1 || gy > G.ny - 1) return null;
    var x0 = Math.min(G.nx - 2, gx | 0), y0 = Math.min(G.ny - 2, gy | 0), fx = gx - x0, fy = gy - y0, o = ora * G.nx * G.ny + y0 * G.nx + x0;
    var w = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], oo = [o, o + 1, o + G.nx, o + G.nx + 1], u = 0, v = 0, s = 0;
    for (var k = 0; k < 4; k++) if (Lv.u[oo[k]] !== -128) { u += w[k] * Lv.u[oo[k]]; v += w[k] * Lv.v[oo[k]]; s += w[k]; }
    return s > 0.3 ? [u / s, v / s] : null;
  };
  Dati.prototype.gxy = function (lat, lon) { return [(lon - this.lon0) / this.dlon, (this.lat_n - lat) / this.dlat]; };
  Dati.prototype.quotaDEM = function (lat, lon) {
    if (!this.dem) return NaN;
    var g = this.dem.g, gx = (lon - g.lon0) / g.dlon, gy = (g.lat_n - lat) / g.dlat;
    if (gx < 0 || gy < 0 || gx > g.nx - 1 || gy > g.ny - 1) return NaN;
    var x0 = Math.min(g.nx - 2, gx | 0), y0 = Math.min(g.ny - 2, gy | 0), fx = gx - x0, fy = gy - y0, o = y0 * g.nx + x0, z = this.dem.z;
    return (z[o] * (1 - fx) + z[o + 1] * fx) * (1 - fy) + (z[o + g.nx] * (1 - fx) + z[o + g.nx + 1] * fx) * fy;
  };
  // limite neve (m) per la fonte scelta (la miscela contiene gia' l'omotermia)
  // interpolazione liscia (B-spline cubica su 4x4 celle): niente spigoli tra una cella e l'altra;
  // dove manca qualche valore si torna alla bilineare
  function pesiB(t) {
    var t2 = t * t, t3 = t2 * t;
    return [(1 - 3 * t + 3 * t2 - t3) / 6, (4 - 6 * t2 + 3 * t3) / 6, (1 + 3 * t + 3 * t2 - 3 * t3) / 6, t3 / 6];
  }
  Dati.prototype.campoLiscio = function (arr, ora, gx, gy, passo) {
    if (!arr) return NaN;
    var nx = this.nx, ny = this.ny;
    if (gx < 0 || gy < 0 || gx > nx - 1 || gy > ny - 1) return NaN;
    var x0 = Math.floor(gx), y0 = Math.floor(gy);
    if (x0 < 1 || y0 < 1 || x0 > nx - 3 || y0 > ny - 3) return this.campo(arr, ora, gx, gy, passo);
    var wx = pesiB(gx - x0), wy = pesiB(gy - y0), base = ora * this.N, s = 0;
    for (var j = 0; j < 4; j++) {
      var r = base + (y0 - 1 + j) * nx + x0 - 1;
      for (var i = 0; i < 4; i++) {
        var v = arr[r + i];
        if (v === 255) return this.campo(arr, ora, gx, gy, passo);
        s += wx[i] * wy[j] * v;
      }
    }
    return s * passo;
  };
  Dati.prototype.fascia = function (h, gx, gy) {
    // meta' superiore e inferiore della fascia mista (m), interpolate
    var a = this.campoLiscio(this.fasciaSu, h, gx, gy, 10), b = this.campoLiscio(this.fasciaGiu, h, gx, gy, 10);
    return [a === a ? a : 145, b === b ? b : 127];
  };
  Dati.prototype.limite = function (fonte, ora, gx, gy) {
    var L;
    if (fonte === "migliore") {
      var nx = this.nx, x = Math.round(gx), y = Math.round(gy);
      if (x < 0 || y < 0 || x >= nx || y >= this.ny) return NaN;
      var b = this.migliore ? this.migliore[ora * this.N + y * nx + x] : 255;
      if (b === 255) return NaN;
      L = this.campoLiscio(this.lim[this.modelli[b].id], ora, gx, gy, 20);
    } else {
      L = this.campoLiscio(this.lim[fonte], ora, gx, gy, 20);
    }
    return L;
  };

  // ------------------------------------------------------------------ quote dai tasselli Terrarium
  function Quote(modello) {
    this.modello = modello;
    this.cache = {};
    this.rotto = !modello;
  }
  Quote.prototype.tassello = function (z, x, y) {
    var chiave = z + "/" + x + "/" + y, self = this;
    if (this.cache[chiave]) return this.cache[chiave];
    var p = new Promise(function (ok, ko) {
      if (self.rotto) { ko(new Error("niente tasselli")); return; }
      var img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = function () {
        try {
          var cv = document.createElement("canvas");
          cv.width = 256; cv.height = 256;
          var cx = cv.getContext("2d", {willReadFrequently: true});
          cx.drawImage(img, 0, 0);
          var d = cx.getImageData(0, 0, 256, 256).data, q = new Float32Array(65536);
          for (var i = 0, j = 0; i < 65536; i++, j += 4) q[i] = d[j] * 256 + d[j + 1] + d[j + 2] / 256 - 32768;
          ok(q);
        } catch (e) { self.rotto = true; ko(e); }      // CORS non permesso: si passa al DEM incluso
      };
      img.onerror = function () { ko(new Error("tassello non caricato")); };
      img.src = self.modello.replace("{z}", z).replace("{x}", x).replace("{y}", y);
    });
    this.cache[chiave] = p;
    return p;
  };

  // ------------------------------------------------------------------ il livello del limite neve
  function crea(map, D, opz) {
    opz = opz || {};
    var dati = new Dati(D), quote = new Quote(opz.quote === undefined ? "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png" : opz.quote);
    var stato = {ora: opz.ora || 0, fonte: opz.fonte || "misto", opacita: opz.opacita || 0.72, linea: true, fascia: opz.fascia !== false, fonteQuote: "?", cursore: opz.cursore !== false, vista: opz.vista || "limite"};
    var ZMAX_Q = 15;

    var Livello = L.GridLayer.extend({
      createTile: function (coords, fatto) {
        var t = document.createElement("canvas");
        t.width = 256; t.height = 256;
        var n = 256 * Math.pow(2, coords.z), zq = Math.min(coords.z, ZMAX_Q), sc = Math.pow(2, zq - coords.z);
        var gx = new Float32Array(65536), gy = new Float32Array(65536), lat = new Float32Array(256), lon = new Float32Array(256);
        for (var i = 0; i < 256; i++) {
          lon[i] = lonDaX(coords.x * 256 + i + 0.5, n);
          lat[i] = latDaY(coords.y * 256 + i + 0.5, n);
        }
        for (var r = 0; r < 256; r++) for (var c = 0; c < 256; c++) {
          var p = r * 256 + c;
          gx[p] = (lon[c] - dati.lon0) / dati.dlon;
          gy[p] = (dati.lat_n - lat[r]) / dati.dlat;
        }
        t._g = {gx: gx, gy: gy, z: null};
        // fuori dall'area dei dati: tassello vuoto
        if (gx[65535] < -1 || gx[0] > dati.nx || gy[65535] < -1 || gy[0] > dati.ny) { t._g.vuoto = true; setTimeout(function () { fatto(null, t); }, 0); return t; }
        // tasselli Terrarium della zona (a zoom > 15 si ingrandisce il tassello di zoom 15)
        var X0 = coords.x * 256 * sc, Y0 = coords.y * 256 * sc;
        var tx0 = Math.floor(X0 / 256), ty0 = Math.floor(Y0 / 256), tx1 = Math.floor((X0 + 255 * sc) / 256), ty1 = Math.floor((Y0 + 255 * sc) / 256);
        var richieste = [], chiavi = [];
        for (var ty = ty0; ty <= ty1; ty++) for (var tx = tx0; tx <= tx1; tx++) { richieste.push(quote.tassello(zq, tx, ty)); chiavi.push([tx, ty]); }
        function daDEM() {
          var z = new Float32Array(65536);
          for (var r = 0; r < 256; r++) for (var c = 0; c < 256; c++) z[r * 256 + c] = dati.quotaDEM(lat[r], lon[c]);
          stato.fonteQuote = "DEM incluso nei dati (circa 400 m)";
          return z;
        }
        Promise.all(richieste).then(function (tt) {
          var z = new Float32Array(65536);
          for (var r = 0; r < 256; r++) for (var c = 0; c < 256; c++) {
            var X = X0 + (c + 0.5) * sc, Y = Y0 + (r + 0.5) * sc, tx = Math.floor(X / 256), ty = Math.floor(Y / 256);
            var q = tt[(ty - ty0) * (tx1 - tx0 + 1) + (tx - tx0)];
            z[r * 256 + c] = q[(Math.floor(Y - ty * 256)) * 256 + Math.floor(X - tx * 256)];
          }
          stato.fonteQuote = "tasselli Terrarium (AWS)";
          return z;
        }).catch(function () { return daDEM(); }).then(function (z) {
          t._g.z = z;
          dipingi(t);
          fatto(null, t);
        });
        return t;
      }
    });

    function bil(arr, off, nx, wa, wb, wc, wd) {
      var a = arr[off], b = arr[off + 1], c = arr[off + nx], d = arr[off + nx + 1], s = 0, w = 0;
      if (a !== 255) { s += wa * a; w += wa; }
      if (b !== 255) { s += wb * b; w += wb; }
      if (c !== 255) { s += wc * c; w += wc; }
      if (d !== 255) { s += wd * d; w += wd; }
      return w > 0.3 ? s / w : NaN;
    }
    function dipingiCm(t) {
      var g = t._g, ctx = t.getContext("2d"), img = ctx.createImageData(256, 256), px = img.data, z = g.z;
      var nx = dati.nx, ny = dati.ny, N = dati.N, lim = dati.lim.misto, prec = dati.prec, NV = dati.NEVE;
      var iv = dati.intervallo(stato.ora);
      for (var p = 0; p < 65536; p++) {
        var gx = g.gx[p], gy = g.gy[p], o4 = 4 * p;
        if (gx < 0 || gy < 0 || gx > nx - 1 || gy > ny - 1 || z[p] !== z[p]) { px[o4 + 3] = 0; continue; }
        var x0 = Math.min(nx - 2, gx | 0), y0 = Math.min(ny - 2, gy | 0), fx = gx - x0, fy = gy - y0, off = y0 * nx + x0;
        var wa = (1 - fx) * (1 - fy), wb = fx * (1 - fy), wc = (1 - fx) * fy, wd = fx * fy, tot = 0, io = dati.idxOro(gx, gy);
        var cell = Math.round(gy) * nx + Math.round(gx), fcat = dati.fen ? dati.fen.cat : null;
        for (var h = iv[0] + 1; h <= iv[1]; h++) {
          var b0 = h * N + off, Lq = bil(lim, b0, nx, wa, wb, wc, wd), Pq = bil(prec, b0, nx, wa, wb, wc, wd);
          if (Lq === Lq && Pq === Pq) tot += neveOra(z[p] - Lq * 20, Pq * 0.1 * dati.fattoreVento(h, io), NV) * (fcat ? fattoreFen(fcat[h * N + cell]) : 1);
        }
        var k = classeCm(tot);
        if (k < 0) { px[o4 + 3] = 0; continue; }
        var c = COLORI_CM[k];
        px[o4] = c[0]; px[o4 + 1] = c[1]; px[o4 + 2] = c[2]; px[o4 + 3] = 235;
      }
      ctx.putImageData(img, 0, 0);
    }

    function dipingi(t) {
      var g = t._g, ctx = t.getContext("2d");
      if (!g || g.vuoto || !g.z) { ctx.clearRect(0, 0, 256, 256); return; }
      if (stato.vista === "cm") { dipingiCm(t); return; }
      var img = ctx.createImageData(256, 256), px = img.data, z = g.z, v = new Float32Array(65536), col = [0, 0, 0];
      var fs = new Float32Array(65536), fg = new Float32Array(65536), conFascia = stato.fascia && dati.fasciaSu && dati.fasciaGiu;
      for (var p = 0; p < 65536; p++) {
        var Lm = dati.limite(stato.fonte, stato.ora, g.gx[p], g.gy[p]);
        v[p] = z[p] - Lm;
        if (conFascia) { var ff = dati.fascia(stato.ora, g.gx[p], g.gy[p]); fs[p] = ff[0]; fg[p] = ff[1]; }
      }
      for (var r = 0; r < 256; r++) for (var c = 0; c < 256; c++) {
        var q = r * 256 + c, o = 4 * q, val = v[q];
        if (val !== val) { px[o + 3] = 0; continue; }
        if (stato.linea) {
          var dx = c < 255 ? v[q + 1] : val, dy = r < 255 ? v[q + 256] : val;
          if ((val >= 0) !== (dx >= 0) && dx === dx || (val >= 0) !== (dy >= 0) && dy === dy) {
            px[o] = 29; px[o + 1] = 28; px[o + 2] = 26; px[o + 3] = 255; continue;
          }
        }
        if (conFascia && val < fs[q] && val > -fg[q]) {
          // fascia mista: righe oblique verdi e azzurre chiare (pioggia e neve insieme); verso la neve
          // le righe azzurre si allargano
          var u = (val + fg[q]) / (fs[q] + fg[q]), blu = ((r + c) & 7) < 2 + Math.round(4 * u);
          px[o] = blu ? 120 : 150; px[o + 1] = blu ? 170 : 205; px[o + 2] = blu ? 235 : 135; px[o + 3] = 255;
          continue;
        }
        coloreDistanza(conFascia ? (val >= 0 ? val - fs[q] : val + fg[q]) : val, col, 0);
        px[o] = col[0]; px[o + 1] = col[1]; px[o + 2] = col[2]; px[o + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }

    var livello = new Livello({opacity: stato.opacita, zIndex: 300, bounds: L.latLngBounds(
      [D.griglia.lat_n - (D.griglia.ny - 1) * D.griglia.dlat, D.griglia.lon0], [D.griglia.lat_n, D.griglia.lon0 + (D.griglia.nx - 1) * D.griglia.dlon])});
    function ridipingi() {
      Object.keys(livello._tiles).forEach(function (k) { var t = livello._tiles[k].el; if (t._g) dipingi(t); });
    }

    // ------------------------------------------------ livelli "a celle" (modello migliore, disaccordo, precipitazione)
    function immagineCelle(colore, categorico) {
      // immagine 6 volte piu' fine della griglia, con le righe in spaziatura Mercatore, interpolata tra le
      // celle con una B-spline cubica (4x4 celle): i livelli continui si sfumano, quelli a categorie
      // prendono in ogni punto la categoria che pesa di piu' (bordi morbidi, senza colori intermedi)
      var nx = dati.nx, ny = dati.ny, F = 6, W = nx * F, H = ny * F, cv = document.createElement("canvas");
      cv.width = W; cv.height = H;
      var ctx = cv.getContext("2d"), img = ctx.createImageData(W, H), px = img.data;
      var N = nx * ny, cr = new Uint8ClampedArray(N), cg = new Uint8ClampedArray(N), cb = new Uint8ClampedArray(N),
          ca = new Uint8ClampedArray(N), cat = new Int16Array(N), codici = {}, ncat = 0, out = [0, 0, 0, 0];
      for (var i = 0; i < N; i++) {
        out[3] = 255;
        if (colore(i, out)) {
          cr[i] = out[0]; cg[i] = out[1]; cb[i] = out[2]; ca[i] = out[3];
          var cod = out[0] * 65536 + out[1] * 256 + out[2];
          if (!(cod in codici)) codici[cod] = ++ncat;
          cat[i] = codici[cod];
        }
      }
      var latS = dati.lat_n - (ny - 1) * dati.dlat, latN = dati.lat_n;
      function merc(l) { return Math.log(Math.tan(Math.PI / 4 + l * Math.PI / 360)); }
      var yN = merc(latN + dati.dlat / 2), yS = merc(latS - dati.dlat / 2);
      var punt = new Float32Array(ncat + 1), rapp = new Int32Array(ncat + 1);
      for (var r = 0; r < H; r++) {
        var ym = yN - (r + 0.5) / H * (yN - yS), lat = (2 * Math.atan(Math.exp(ym)) - Math.PI / 2) * 180 / Math.PI;
        var gy = Math.max(0, Math.min(ny - 1, (dati.lat_n - lat) / dati.dlat)), y0 = Math.floor(gy), wy = pesiB(gy - y0);
        for (var c = 0; c < W; c++) {
          var gx = Math.max(0, Math.min(nx - 1, (c + 0.5) / F - 0.5)), x0 = Math.floor(gx), wx = pesiB(gx - x0);
          var o = 4 * (r * W + c), sr = 0, sg = 0, sb = 0, sa = 0;
          if (categorico) for (var z0 = 0; z0 <= ncat; z0++) punt[z0] = 0;
          for (var j = 0; j < 4; j++) {
            var yy = Math.min(ny - 1, Math.max(0, y0 - 1 + j));
            for (var k = 0; k < 4; k++) {
              var xx = Math.min(nx - 1, Math.max(0, x0 - 1 + k)), q = yy * nx + xx, w = wx[k] * wy[j];
              if (categorico) { punt[cat[q]] += w; rapp[cat[q]] = q; }
              else { var aa = ca[q] * w; sr += cr[q] * aa; sg += cg[q] * aa; sb += cb[q] * aa; sa += aa; }
            }
          }
          if (categorico) {
            var best = 0;
            for (var z1 = 1; z1 <= ncat; z1++) if (punt[z1] > punt[best]) best = z1;
            if (best === 0) continue;
            var qb = rapp[best];
            px[o] = cr[qb]; px[o + 1] = cg[qb]; px[o + 2] = cb[qb]; px[o + 3] = ca[qb];
          } else {
            if (sa <= 0.5) continue;
            px[o] = sr / sa; px[o + 1] = sg / sa; px[o + 2] = sb / sa; px[o + 3] = sa;
          }
        }
      }
      ctx.putImageData(img, 0, 0);
      return cv.toDataURL();
    }
    var confini = L.latLngBounds([dati.lat_n - (dati.ny - 1) * dati.dlat - dati.dlat / 2, dati.lon0 - dati.dlon / 2],
                                 [dati.lat_n + dati.dlat / 2, dati.lon0 + (dati.nx - 1) * dati.dlon + dati.dlon / 2]);
    function celle(nome, colore, categorico) {
      var ov = L.imageOverlay(immagineCelle(colore, categorico), confini, {opacity: 0.6, className: "neve-celle", zIndex: 310});
      ov._aggiorna = function () { ov.setUrl(immagineCelle(colore, categorico)); };
      ov._nome = nome;
      return ov;
    }
    function immagineGriglia(G, colore) {
      var nx = G.nx, ny = G.ny, H = ny * 2, cv = document.createElement("canvas");
      cv.width = nx; cv.height = H;
      var ctx = cv.getContext("2d"), img = ctx.createImageData(nx, H), px = img.data;
      var latS = G.lat_n - (ny - 1) * G.dlat, latN = G.lat_n;
      function merc(l) { return Math.log(Math.tan(Math.PI / 4 + l * Math.PI / 360)); }
      var yN = merc(latN + G.dlat / 2), yS = merc(latS - G.dlat / 2), out = [0, 0, 0, 0];
      for (var r = 0; r < H; r++) {
        var ym = yN - (r + 0.5) / H * (yN - yS), lat = (2 * Math.atan(Math.exp(ym)) - Math.PI / 2) * 180 / Math.PI;
        var gy = Math.round((G.lat_n - lat) / G.dlat);
        if (gy < 0 || gy >= ny) continue;
        for (var c = 0; c < nx; c++) {
          if (!colore(gy * nx + c, out)) continue;
          var o = 4 * (r * nx + c);
          px[o] = out[0]; px[o + 1] = out[1]; px[o + 2] = out[2]; px[o + 3] = out[3];
        }
      }
      ctx.putImageData(img, 0, 0);
      return cv.toDataURL();
    }
    // stau / sottovento: marrone = meno neve, verde acqua = piu' neve (grigio neutro vicino a 1)
    var LUT_D = rampa(["#8c510a", "#bf812d", "#dfc27d", "#e8e6df", "#80cdc1", "#35978f", "#01665e"]);
    var lvVentoNeve = null;
    if (dati.oro) {
      var GO = dati.oro.g;
      var confiniOro = L.latLngBounds([GO.lat_n - (GO.ny - 1) * GO.dlat - GO.dlat / 2, GO.lon0 - GO.dlon / 2],
                                      [GO.lat_n + GO.dlat / 2, GO.lon0 + (GO.nx - 1) * GO.dlon + GO.dlon / 2]);
      var coloreVento = function (i, out) {
        var b = Math.min(dati.oro.F.length - 1, Math.floor(stato.ora / dati.oro.B)), f = dati.oro.F[b].f[i];
        if (!(f > 0) || Math.abs(f - 1) < 0.08) return false;
        var x = Math.log(f) / Math.log(2.5);                       // -1..1 tra 0,4 e 2,5
        var q = 3 * Math.max(0, Math.min(255, Math.round((x + 1) / 2 * 255)));
        out[0] = LUT_D[q]; out[1] = LUT_D[q + 1]; out[2] = LUT_D[q + 2]; out[3] = 255; return true;
      };
      lvVentoNeve = L.imageOverlay(immagineGriglia(GO, coloreVento), confiniOro, {opacity: 0.7, zIndex: 312});
      lvVentoNeve._aggiorna = function () { lvVentoNeve.setUrl(immagineGriglia(GO, coloreVento)); };
    }

    // gelicidio, granuli, lame calde, colonna a 0 °C (celle colorate solo dove c'e' qualcosa)
    var COLORI_FEN = {1: [126, 200, 227], 2: [179, 157, 219], 3: [198, 40, 40], 4: [239, 108, 0], 5: [249, 168, 37]};
    var lvFenomeni = null;
    if (dati.fen) {
      lvFenomeni = celle("fenomeni", function (i, out) {
        var c = dati.fen.cat[stato.ora * dati.N + i];
        if (!c) return false;
        var k = COLORI_FEN[c]; out[0] = k[0]; out[1] = k[1]; out[2] = k[2]; out[3] = 255; return true;
      }, true);
      lvFenomeni.setOpacity(0.75);
    }

    // frecce del vento a un livello
    stato.livelloVento = dati.venti ? Object.keys(dati.venti.livelli)[0] : null;
    var Frecce = L.GridLayer.extend({
      createTile: function (coords) {
        var t = document.createElement("canvas"), n = 256 * Math.pow(2, coords.z), passo = 64;
        t.width = 256; t.height = 256;
        var ctx = t.getContext("2d");
        if (!dati.venti || !stato.livelloVento) return t;
        for (var py = passo / 2; py < 256; py += passo) for (var px = passo / 2; px < 256; px += passo) {
          var lat = latDaY(coords.y * 256 + py, n), lon = lonDaX(coords.x * 256 + px, n);
          var w = dati.vento(stato.livelloVento, stato.ora, lat, lon);
          if (!w) continue;
          var vel = Math.hypot(w[0], w[1]);
          if (vel < 0.5) continue;
          var Lf = Math.min(30, 7 + vel * 1.2), ux = w[0] / vel, uy = -w[1] / vel;
          var x1 = px - ux * Lf / 2, y1 = py - uy * Lf / 2, x2 = px + ux * Lf / 2, y2 = py + uy * Lf / 2;
          [["rgba(255,255,255,0.9)", 4], ["#1d1c1a", 1.6]].forEach(function (s) {
            ctx.strokeStyle = s[0]; ctx.fillStyle = s[0]; ctx.lineWidth = s[1];
            ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(x2, y2);
            ctx.lineTo(x2 - ux * 7 - uy * 4, y2 - uy * 7 + ux * 4); ctx.lineTo(x2 - ux * 7 + uy * 4, y2 - uy * 7 - ux * 4); ctx.closePath(); ctx.fill();
          });
          ctx.font = "10px system-ui, sans-serif"; ctx.fillStyle = "#1d1c1a"; ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 3;
          var txt = Math.round(vel * 3.6) + "";
          ctx.strokeText(txt, px + 9, py + 14); ctx.fillText(txt, px + 9, py + 14);
        }
        return t;
      }
    });
    var lvFrecce = new Frecce({zIndex: 420, pane: "markerPane"});
    lvFrecce._aggiorna = function () { lvFrecce.redraw(); };

    var COLORI_MODELLI = dati.modelli.map(function (m) { return rgb(m.colore); });
    var lvMigliore = celle("migliore", function (i, out) {
      var b = dati.migliore ? dati.migliore[stato.ora * dati.N + i] : 255;
      if (b === 255) return false;
      var c = COLORI_MODELLI[b]; out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = 255; return true;
    }, true);
    var LUT_S = rampa(["#fde8d6", "#f7b97e", "#ec7c3b", "#c4471a", "#8a2a0f"]);
    var lvSpread = celle("spread", function (i, out) {
      var s = dati.spread ? dati.spread[stato.ora * dati.N + i] : 255;
      if (s === 255) return false;
      var q = 3 * Math.min(255, Math.round(s * 20 / 600 * 255));     // 0..600 m
      out[0] = LUT_S[q]; out[1] = LUT_S[q + 1]; out[2] = LUT_S[q + 2]; out[3] = s * 20 < 50 ? 0 : 255; return true;
    });
    // affidabilita' del limite: colorate solo le zone meno affidabili (media gialla, bassa arancio)
    var lvAffidabilita = celle("incertezza", function (i, out) {
      var u = dati.incertezza ? dati.incertezza[stato.ora * dati.N + i] : 255;
      if (u === 255 || u * 10 <= dati.soglie.alta) return false;
      var bassa = u * 10 > dati.soglie.media;
      out[0] = bassa ? 217 : 242; out[1] = bassa ? 72 : 201; out[2] = bassa ? 15 : 76; out[3] = bassa ? 215 : 150; return true;
    });
    var LUT_P = rampa(["#d7f0fb", "#8fd0f0", "#3fa3db", "#1f6fb5", "#36318f", "#7b2a8c"]);
    var lvPrec = celle("prec", function (i, out) {
      var p = dati.prec ? dati.prec[stato.ora * dati.N + i] : 255;
      if (p === 255 || p < 2) return false;                          // sotto 0,2 mm/h trasparente
      var q = 3 * Math.min(255, Math.round(Math.log(1 + p / 10) / Math.log(1 + 15) * 255));
      out[0] = LUT_P[q]; out[1] = LUT_P[q + 1]; out[2] = LUT_P[q + 2]; out[3] = 255; return true;
    });

    // ------------------------------------------------ stazioni
    var gruppoStazioni = L.layerGroup(), marcatori = [];
    var oss = D.oss || {ore: [], tw: []};
    function kOss(ora) { return oss.ore ? oss.ore.indexOf(ora) : -1; }
    (D.stazioni || []).forEach(function (s, j) {
      var m = L.circleMarker([s.lat, s.lon], {radius: s.libera ? 6 : 4.5, weight: s.libera ? 2.2 : 1, color: s.libera ? "#1d1c1a" : "#ffffff",
                                              fillOpacity: 0.95, fillColor: "#a3a29b", bubblingMouseEvents: false});
      m._j = j;
      m.bindTooltip(function () { return testoStazione(j); }, {sticky: true, className: "neve-tt", direction: "top", offset: [0, -6]});
      m.addTo(gruppoStazioni);
      marcatori.push(m);
    });
    function aggiornaStazioni() {
      var k = kOss(stato.ora);
      marcatori.forEach(function (m) {
        var tw = k >= 0 ? oss.tw[k][m._j] : null, tt = k >= 0 && oss.t ? oss.t[k][m._j] : null;
        var x = tw !== null && tw !== undefined ? tw : (tt !== null && tt !== undefined ? tt - 0.5 : null);
        m.setStyle({fillColor: x === null ? "#a3a29b" : (x <= 1.3 ? "#2a78d6" : "#259033"),
                    fillOpacity: k >= 0 ? 0.95 : 0.35});
      });
    }
    function f1(x) { return x === null || x === undefined || x !== x ? "–" : (x > 0 ? "+" : "") + x.toFixed(1).replace(".", ",") + " °C"; }
    function testoStazione(j) {
      var s = D.stazioni[j], k = kOss(stato.ora);
      var h = "<b>" + s.nome + "</b> · " + s.quota + " m<br><span class='neve-nota'>" + s.rete + (s.libera ? " · stazione di libera atmosfera" : "") +
        (s.fondovalle ? " · fondovalle: usata per tarare l'omotermia" : "") + "</span>";
      if (k < 0) return h + "<br><span class='neve-nota'>ora non osservata</span>";
      h += "<br>temperatura osservata " + f1(oss.t ? oss.t[k][j] : null) +
           (oss.tw[k][j] !== null && oss.tw[k][j] !== undefined ? " · bulbo umido " + (oss.tw_stimato && oss.tw_stimato[k][j] ? "≈ " + f1(oss.tw[k][j]) + " <span class='n'>(umidità dalle stazioni vicine)</span>" : f1(oss.tw[k][j])) : "");
      if (oss.mod) {
        h += "<br><span class='neve-nota'>temperatura dei modelli qui:</span>";
        var righe = dati.modelli.map(function (m) {
          var v = oss.mod[m.id] ? oss.mod[m.id][k][j] : null;
          return v === null || v === undefined ? "" : "<tr><td>" + m.nome + "</td><td>" + f1(v) + "</td></tr>";
        }).join("");
        if (righe) h += "<table class='neve-tab'>" + righe + "</table>";
      }
      return h;
    }

    // ------------------------------------------------ interfaccia pubblica
    var api = {
      livello: livello, migliore: lvMigliore, disaccordo: lvSpread, affidabilita: lvAffidabilita, precipitazione: lvPrec, stazioni: gruppoStazioni, dati: dati,
      ora: function (o) {
        if (o === undefined) return stato.ora;
        stato.ora = Math.max(0, Math.min(dati.nore - 1, o));
        ridipingi(); [lvMigliore, lvSpread, lvAffidabilita, lvPrec, lvVentoNeve, lvFrecce, lvFenomeni].forEach(function (l) { if (l && map.hasLayer(l)) l._aggiorna(); });
        aggiornaStazioni();
      },
      fonte: function (f) { if (f === undefined) return stato.fonte; stato.fonte = f; ridipingi(); },
      fenomeni: lvFenomeni,
      coloriFenomeni: COLORI_FEN,
      nomiFenomeni: dati.fen ? dati.fen.nomi : {},
      fenomenoPunto: function (lat, lon) {
        var gg = dati.gxy(lat, lon), c = dati.fenomeno(stato.ora, gg[0], gg[1]);
        if (!c) return null;
        var o = stato.ora * dati.N + Math.round(gg[1]) * dati.nx + Math.round(gg[0]);
        var nt = dati.fen.naso_t[o], nz = dati.fen.naso_z[o], tf = dati.fen.t_fondo[o];
        return {cat: c, nome: dati.fen.nomi[c], naso_t: nt === -128 ? null : nt / 10, naso_z: nz === 255 ? null : nz * 20, t_fondo: tf === -128 ? null : tf / 10};
      },
      ventoNeve: lvVentoNeve,
      frecce: lvFrecce,
      livelliVento: dati.venti ? Object.keys(dati.venti.livelli).map(function (k) { return [k, dati.venti.livelli[k].nome]; }) : [],
      livelloVento: function (l) { if (l === undefined) return stato.livelloVento; stato.livelloVento = l; lvFrecce.redraw(); },
      fattoreVento: function (lat, lon) { var gg = dati.gxy(lat, lon); return dati.fattoreVento(stato.ora, dati.idxOro(gg[0], gg[1])); },
      ventoPunto: function (lat, lon) { return stato.livelloVento ? dati.vento(stato.livelloVento, stato.ora, lat, lon) : null; },
      vista: function (v) { if (v === undefined) return stato.vista; stato.vista = v; ridipingi(); },
      cm: function (lat, lon) { var gg = dati.gxy(lat, lon); return dati.cm(gg[0], gg[1], quotaTerreno(lat, lon), stato.ora); },
      modoCm: function (m) { if (m === undefined) return dati.modoCm; dati.modoCm = m; ridipingi(); },
      intervalloCm: function () { var iv = dati.intervallo(stato.ora); return [D.ore[iv[0]], D.ore[iv[1]]]; },
      legendaCm: {soglie: SOGLIE_CM, nomi: NOMI_CM, colori: ["#efe9f6", "#dcd0ec", "#c6b3e0", "#ae94d2", "#9575c2", "#7c58b0", "#643f9b", "#4d2b82", "#361a63"]},
      cursore: function (b) { stato.cursore = !!b; if (!b) cur.style.display = "none"; },
      linea: function (b) { stato.linea = !!b; ridipingi(); },
      fascia: function (b) { if (b === undefined) return stato.fascia; stato.fascia = !!b; ridipingi(); },
      attecchimento: function (lat, lon) { return attecchimento(lat, lon); },
      fasciaPunto: function (lat, lon) { var gg = dati.gxy(lat, lon); return dati.fasciaSu ? dati.fascia(stato.ora, gg[0], gg[1]) : null; },
      opacita: function (o) { stato.opacita = o; livello.setOpacity(o); },
      fonteQuote: function () { return stato.fonteQuote; },
      aggiornaCelle: function () { [lvMigliore, lvSpread, lvAffidabilita, lvPrec].forEach(function (l) { if (map.hasLayer(l)) l._aggiorna(); }); },
      // tutti i valori in un punto, per il riquadro informativo
      valori: function (lat, lon) {
        var gg = dati.gxy(lat, lon), out = {limiti: {}, pesi: {}};
        dati.modelli.forEach(function (m) { out.limiti[m.id] = dati.campoLiscio(dati.lim[m.id], stato.ora, gg[0], gg[1], 20); });
        out.misto = dati.campoLiscio(dati.lim.misto, stato.ora, gg[0], gg[1], 20);
        out.omo = dati.campo(dati.omo, stato.ora, gg[0], gg[1], 10);
        out.prec = dati.campo(dati.prec, stato.ora, gg[0], gg[1], 0.1);
        out.spread = dati.campo(dati.spread, stato.ora, gg[0], gg[1], 20);
        out.incertezza = dati.incertezza ? dati.campo(dati.incertezza, stato.ora, gg[0], gg[1], 10) : NaN;
        out.ritocco = dati.rit ? dati.campo(dati.rit, stato.ora, gg[0], gg[1], 10) - 1270 : NaN;
        var x = Math.round(gg[0]), y = Math.round(gg[1]);
        if (x >= 0 && y >= 0 && x < dati.nx && y < dati.ny && dati.migliore) {
          var b = dati.migliore[stato.ora * dati.N + y * dati.nx + x];
          out.migliore = b === 255 ? null : dati.modelli[b];
        }
        if (dati.PG) {
          var P = dati.PG, px = (lon - P.lon0) / P.dlon, py = (P.lat_n - lat) / P.dlat;
          var xi = Math.round(px), yi = Math.round(py);
          if (xi >= 0 && yi >= 0 && xi < P.nx && yi < P.ny)
            dati.modelli.forEach(function (m) { var a = dati.pesi[m.id]; if (a) out.pesi[m.id] = a[stato.ora * P.nx * P.ny + yi * P.nx + xi]; });
        }
        out.quotaDEM = dati.quotaDEM(lat, lon);
        return out;
      },
      probabilitaNeve: probabilitaNeve,
      quotaTerreno: quotaTerreno,
      classeAffidabilita: function (u) { return u <= dati.soglie.alta ? "alta" : u <= dati.soglie.media ? "media" : "bassa"; }
    };
    // probabilita' (0-1) che a quella quota la precipitazione sia neve: quanto il punto sta sopra o sotto il
    // limite, rispetto al margine di errore (distribuzione normale)
    function normale(x) {
      var t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.39894228 * Math.exp(-x * x / 2);
      var p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
      return x > 0 ? 1 - p : p;
    }
    function probabilitaNeve(quota, limite, margine) {
      if (!(quota === quota && limite === limite && margine === margine)) return NaN;
      return normale((quota - limite) / Math.max(margine, 40));
    }
    // ---------------------------------------------------------------- cursore: quota del punto e limite
    // pendenza ed esposizione del versante sotto il punto (dal tassello del terreno gia' caricato)
    function pendioEsposizione(lat, lon) {
      var zm = map.getZoom(), pt = map.project([lat, lon], zm), tx = Math.floor(pt.x / 256), ty = Math.floor(pt.y / 256);
      var t = livello._tiles[tx + ":" + ty + ":" + zm];
      if (!(t && t.el._g && t.el._g.z)) return null;
      var Z = t.el._g.z, c = Math.min(254, Math.max(1, Math.floor(pt.x - tx * 256))), r = Math.min(254, Math.max(1, Math.floor(pt.y - ty * 256)));
      var mpp = 40075016.686 * Math.cos(lat * Math.PI / 180) / (256 * Math.pow(2, zm));
      var gx = (Z[r * 256 + c + 1] - Z[r * 256 + c - 1]) / (2 * mpp), gy = (Z[(r + 1) * 256 + c] - Z[(r - 1) * 256 + c]) / (2 * mpp);
      var gm = Math.sqrt(gx * gx + gy * gy);
      if (!(gm === gm)) return null;
      return {pendenza: Math.atan(gm), sud: gm > 1e-6 ? -gy / gm : 0};    // sud = +1 versante a sud, -1 a nord
    }
    var ATT_SOLE = 60;            // m: di giorno, versante ripido al sole / in ombra
    function oraLocale(h) {
      try { return +new Date(D.ore[h].utc).toLocaleString("it-IT", {timeZone: "Europe/Rome", hour: "2-digit", hour12: false}); }
      catch (e) { return (new Date(D.ore[h].utc).getUTCHours() + 1) % 24; }
    }
    // quota da cui la neve attecchisce (imbianca): con precipitazione debole serve aria piu' fredda (bordo
    // alto della fascia mista), con precipitazione forte imbianca vicino al limite; di giorno i versanti
    // ripidi al sole imbiancano piu' in alto, quelli in ombra piu' in basso
    function attecchimento(lat, lon) {
      var gg = dati.gxy(lat, lon), Lm = dati.limite(stato.fonte, stato.ora, gg[0], gg[1]);
      if (Lm !== Lm) return null;
      var ff = dati.fasciaSu ? dati.fascia(stato.ora, gg[0], gg[1]) : [145, 127];
      var P = dati.campo(dati.prec, stato.ora, gg[0], gg[1], 0.1);
      if (P !== P) P = 0;
      var dP = ff[0] * Math.min(1, Math.max(0, (1.5 - P) / 1.0));
      var ora = oraLocale(stato.ora), giorno = ora >= 10 && ora <= 14 ? 1 : (ora >= 8 && ora <= 16 ? 0.5 : 0);
      var pe = pendioEsposizione(lat, lon), dS = 0;
      if (pe && giorno > 0) dS = giorno * ATT_SOLE * Math.max(-1, Math.min(1, Math.sin(pe.pendenza) * pe.sud / Math.sin(25 * Math.PI / 180)));
      return {quota: Lm + dP + dS, dP: dP, dS: dS, P: P};
    }
    function quotaTerreno(lat, lon) {
      // dal tassello gia' caricato sotto il punto, se c'e'
      var z = map.getZoom(), pt = map.project([lat, lon], z), tx = Math.floor(pt.x / 256), ty = Math.floor(pt.y / 256);
      var t = livello._tiles[tx + ":" + ty + ":" + z];
      if (t && t.el._g && t.el._g.z) return t.el._g.z[Math.floor(pt.y - ty * 256) * 256 + Math.floor(pt.x - tx * 256)];
      return dati.quotaDEM(lat, lon);
    }
    if (!document.getElementById("neve-stile")) {
      var st = document.createElement("style");
      st.id = "neve-stile";
      st.textContent = ".neve-cursore{position:absolute;z-index:1000;pointer-events:none;background:rgba(255,255,255,.94);" +
        "border:1px solid #c9c8c2;border-radius:4px;padding:4px 7px;font:12px/1.35 system-ui,sans-serif;color:#1d1c1a;" +
        "white-space:nowrap;box-shadow:0 1px 3px rgba(0,0,0,.15)}.neve-cursore .n{color:#7d7c77}";
      document.head.appendChild(st);
    }
    var cur = L.DomUtil.create("div", "neve-cursore", map.getContainer());
    cur.style.display = "none";
    var attesa = null, ultimo = null;
    function mm(x) { return Math.round(x / 10) * 10 + " m"; }
    function classeAffidabilita(u) { return u <= dati.soglie.alta ? "alta" : u <= dati.soglie.media ? "media" : "bassa"; }
    function testoCm(c) { return c < 0.2 ? "0 cm" : c < 1 ? "tracce" : Math.round(c) + " cm"; }
    function mostraCursore() {
      attesa = null;
      var e = ultimo;
      if (!e || !stato.cursore) return;
      var ll = e.latlng, gg = dati.gxy(ll.lat, ll.lng);
      var Lm = dati.limite(stato.fonte, stato.ora, gg[0], gg[1]), z = quotaTerreno(ll.lat, ll.lng);
      if (Lm !== Lm || z !== z) { cur.style.display = "none"; return; }
      var h = "quota <b>" + mm(z) + "</b> · limite neve <b>" + mm(Lm) + "</b>";
      if (stato.fonte === "misto") {
        var o = dati.campo(dati.omo, stato.ora, gg[0], gg[1], 10);
        if (o === o && o >= 20) h += " <span class='n'>(aria di valle −" + mm(o) + ")</span>";
        var rt = dati.rit ? dati.campo(dati.rit, stato.ora, gg[0], gg[1], 10) - 1270 : NaN;
        if (rt === rt && Math.abs(rt) >= 20) h += " <span class='n'>(stazioni " + (rt > 0 ? "+" : "−") + mm(Math.abs(rt)) + ")</span>";
      }
      if (stato.fonte === "misto" && dati.incertezza) {
        var u = dati.campo(dati.incertezza, stato.ora, gg[0], gg[1], 10);
        if (u === u) h += " <span class='n'>· affidabilità " + classeAffidabilita(u) + " (± " + mm(u) + ")</span>";
      }
      var d = z - Lm, ff = stato.fascia && dati.fasciaSu ? dati.fascia(stato.ora, gg[0], gg[1]) : [0, 0];
      var cosa = d >= ff[0] ? "neve" : (d > -ff[1] ? "fascia mista (neve bagnata o mista a pioggia)" : "pioggia");
      h += "<br>" + cosa + ": " + (d >= 0 ? mm(d) + " sopra il limite" : mm(-d) + " sotto il limite");
      var p = dati.campo(dati.prec, stato.ora, gg[0], gg[1], 0.1);
      if (stato.fonte === "misto" && dati.incertezza && u === u) h += " <span class='n'>· probabilità di neve " + Math.round(100 * probabilitaNeve(z, Lm, u)) + "%</span>";
      h += p === p && p >= 0.1 ? " <span class='n'>· " + p.toFixed(1).replace(".", ",") + " mm/h</span>" : " <span class='n'>· non precipita</span>";
      if (p === p && p >= 0.1 && stato.vista !== "cm") {
        var at = attecchimento(ll.lat, ll.lng);
        if (at) h += "<br><span class='n'>imbianca da circa " + mm(at.quota) + (Math.abs(at.dS) >= 15 ? (at.dS > 0 ? " (versante al sole)" : " (versante in ombra)") : "") + "</span>";
      }
      if (stato.vista === "cm") {
        var iv = dati.intervallo(stato.ora), c = dati.cm(gg[0], gg[1], z, stato.ora);
        var fv = dati.fattoreVento(stato.ora, dati.idxOro(gg[0], gg[1]));
        if (Math.abs(fv - 1) >= 0.08) h += "<br><span class='n'>vento qui: " + (fv > 1 ? "+" : "−") + Math.round(Math.abs(fv - 1) * 100) + "% di neve (" + (fv > 1 ? "stau o riparo" : "sottovento o esposto") + ")</span>";
        h += "<br>neve fresca <b>" + testoCm(c) + "</b> <span class='n'>(" + D.ore[iv[0]].testo.slice(4) + " → " + D.ore[iv[1]].testo.slice(4) + ")</span>";
      }
      if (dati.fen) {
        var fc = dati.fenomeno(stato.ora, gg[0], gg[1]);
        if (fc) {
          var oo = stato.ora * dati.N + Math.round(gg[1]) * dati.nx + Math.round(gg[0]), nt = dati.fen.naso_t[oo], nz = dati.fen.naso_z[oo];
          h += "<br><b style='color:rgb(" + COLORI_FEN[fc].join(",") + ")'>⚠ " + dati.fen.nomi[fc] + "</b>";
          if (nt !== -128 && nz !== 255) h += " <span class='n'>(lama calda " + (nt > 0 ? "+" : "") + (nt / 10).toFixed(1).replace(".", ",") + " °C a " + nz * 20 + " m)</span>";
        }
      }
      if (map.hasLayer(lvFrecce) && stato.livelloVento) {
        var wv = dati.vento(stato.livelloVento, stato.ora, ll.lat, ll.lng);
        if (wv) {
          var vel = Math.hypot(wv[0], wv[1]), da = (Math.atan2(-wv[0], -wv[1]) * 180 / Math.PI + 360) % 360;
          var R = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"][Math.round(da / 45) % 8];
          h += "<br><span class='n'>vento " + dati.venti.livelli[stato.livelloVento].nome.split(" (")[0] + ": " + Math.round(vel * 3.6) + " km/h da " + R + "</span>";
        }
      }
      cur.innerHTML = h;
      var W = map.getSize().x, x = e.containerPoint.x, y = e.containerPoint.y;
      cur.style.display = "block";
      cur.style.left = (x + 16 + cur.offsetWidth > W ? x - 16 - cur.offsetWidth : x + 16) + "px";
      cur.style.top = (y + 16) + "px";
    }
    map.on("mousemove", function (e) { ultimo = e; if (!attesa) attesa = requestAnimationFrame(mostraCursore); });
    map.on("mouseout", function () { cur.style.display = "none"; });

    aggiornaStazioni();
    return api;
  }

  global.NeveNordItalia = {crea: crea, versione: "2.0"};
})(window);
