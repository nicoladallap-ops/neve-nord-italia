/*
 * neve_layer.js - livelli Leaflet del progetto neve_nord_italia (Veneto e Trentino-Alto Adige)
 *
 * Uso in una mappa Leaflet qualsiasi (per esempio Meteo4 Mappa):
 *   var neve = NeveNordItalia.crea(map, dati, {quote: "https://.../terrarium/{z}/{x}/{y}.png"});
 *   neve.ora(3);                 // indice dell'ora
 *   neve.fonte("misto");         // "misto", "migliore" oppure l'id di un modello
 *   neve.omotermia(true);        // limite abbassato dall'omotermia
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
    this.migliore = u8(C.migliore);
    this.pesi = {};
    if (C.pesi) Object.keys(C.pesi).forEach(function (m) { self.pesi[m] = u8(C.pesi[m]); });
    this.PG = D.griglia_pesi || null;
    this.dem = D.dem ? {g: D.dem, z: b64i16(D.dem.quota)} : null;
    this.modelli = D.modelli;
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
  Dati.prototype.gxy = function (lat, lon) { return [(lon - this.lon0) / this.dlon, (this.lat_n - lat) / this.dlat]; };
  Dati.prototype.quotaDEM = function (lat, lon) {
    if (!this.dem) return NaN;
    var g = this.dem.g, gx = (lon - g.lon0) / g.dlon, gy = (g.lat_n - lat) / g.dlat;
    if (gx < 0 || gy < 0 || gx > g.nx - 1 || gy > g.ny - 1) return NaN;
    var x0 = Math.min(g.nx - 2, gx | 0), y0 = Math.min(g.ny - 2, gy | 0), fx = gx - x0, fy = gy - y0, o = y0 * g.nx + x0, z = this.dem.z;
    return (z[o] * (1 - fx) + z[o + 1] * fx) * (1 - fy) + (z[o + g.nx] * (1 - fx) + z[o + g.nx + 1] * fx) * fy;
  };
  // limite neve (m) per la fonte scelta, con o senza omotermia
  Dati.prototype.limite = function (fonte, ora, gx, gy, omo) {
    var L;
    if (fonte === "migliore") {
      var nx = this.nx, x = Math.round(gx), y = Math.round(gy);
      if (x < 0 || y < 0 || x >= nx || y >= this.ny) return NaN;
      var b = this.migliore ? this.migliore[ora * this.N + y * nx + x] : 255;
      if (b === 255) return NaN;
      L = this.campo(this.lim[this.modelli[b].id], ora, gx, gy, 20);
    } else {
      L = this.campo(this.lim[fonte], ora, gx, gy, 20);
    }
    if (omo && this.omo && L === L) {
      var d = this.campo(this.omo, ora, gx, gy, 10);
      if (d === d) L -= d;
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
    var stato = {ora: opz.ora || 0, fonte: opz.fonte || "misto", omo: !!opz.omotermia, opacita: opz.opacita || 0.72, linea: true, fonteQuote: "?"};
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

    function dipingi(t) {
      var g = t._g, ctx = t.getContext("2d");
      if (!g || g.vuoto || !g.z) { ctx.clearRect(0, 0, 256, 256); return; }
      var img = ctx.createImageData(256, 256), px = img.data, z = g.z, v = new Float32Array(65536), col = [0, 0, 0];
      var omoArr = stato.omo ? dati.omo : null;
      for (var p = 0; p < 65536; p++) {
        var Lm = dati.limite(stato.fonte, stato.ora, g.gx[p], g.gy[p], !!omoArr);
        v[p] = z[p] - Lm;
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
        coloreDistanza(val, col, 0);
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
    function immagineCelle(colore) {
      // un'immagine con le righe in spaziatura Mercatore, per sovrapporla senza distorsioni
      var nx = dati.nx, ny = dati.ny, H = ny * 3, cv = document.createElement("canvas");
      cv.width = nx; cv.height = H;
      var ctx = cv.getContext("2d"), img = ctx.createImageData(nx, H), px = img.data;
      var latS = dati.lat_n - (ny - 1) * dati.dlat, latN = dati.lat_n;
      function merc(l) { return Math.log(Math.tan(Math.PI / 4 + l * Math.PI / 360)); }
      var yN = merc(latN + dati.dlat / 2), yS = merc(latS - dati.dlat / 2), out = [0, 0, 0, 0];
      for (var r = 0; r < H; r++) {
        var ym = yN - (r + 0.5) / H * (yN - yS), lat = (2 * Math.atan(Math.exp(ym)) - Math.PI / 2) * 180 / Math.PI;
        var gy = Math.round((dati.lat_n - lat) / dati.dlat);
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
    var confini = L.latLngBounds([dati.lat_n - (dati.ny - 1) * dati.dlat - dati.dlat / 2, dati.lon0 - dati.dlon / 2],
                                 [dati.lat_n + dati.dlat / 2, dati.lon0 + (dati.nx - 1) * dati.dlon + dati.dlon / 2]);
    function celle(nome, colore) {
      var ov = L.imageOverlay(immagineCelle(colore), confini, {opacity: 0.6, className: "neve-celle", zIndex: 310});
      ov._aggiorna = function () { ov.setUrl(immagineCelle(colore)); };
      ov._nome = nome;
      return ov;
    }
    var COLORI_MODELLI = dati.modelli.map(function (m) { return rgb(m.colore); });
    var lvMigliore = celle("migliore", function (i, out) {
      var b = dati.migliore ? dati.migliore[stato.ora * dati.N + i] : 255;
      if (b === 255) return false;
      var c = COLORI_MODELLI[b]; out[0] = c[0]; out[1] = c[1]; out[2] = c[2]; out[3] = 255; return true;
    });
    var LUT_S = rampa(["#fde8d6", "#f7b97e", "#ec7c3b", "#c4471a", "#8a2a0f"]);
    var lvSpread = celle("spread", function (i, out) {
      var s = dati.spread ? dati.spread[stato.ora * dati.N + i] : 255;
      if (s === 255) return false;
      var q = 3 * Math.min(255, Math.round(s * 20 / 600 * 255));     // 0..600 m
      out[0] = LUT_S[q]; out[1] = LUT_S[q + 1]; out[2] = LUT_S[q + 2]; out[3] = s * 20 < 50 ? 0 : 255; return true;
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
      var h = "<b>" + s.nome + "</b> · " + s.quota + " m<br><span class='neve-nota'>" + s.rete + (s.libera ? " · stazione di libera atmosfera" : "") + "</span>";
      if (k < 0) return h + "<br><span class='neve-nota'>ora non osservata</span>";
      h += "<br>temperatura osservata " + f1(oss.t ? oss.t[k][j] : null) +
           (oss.tw[k][j] !== null && oss.tw[k][j] !== undefined ? " · bulbo umido " + f1(oss.tw[k][j]) : "");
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
      livello: livello, migliore: lvMigliore, disaccordo: lvSpread, precipitazione: lvPrec, stazioni: gruppoStazioni, dati: dati,
      ora: function (o) {
        if (o === undefined) return stato.ora;
        stato.ora = Math.max(0, Math.min(dati.nore - 1, o));
        ridipingi(); [lvMigliore, lvSpread, lvPrec].forEach(function (l) { if (map.hasLayer(l)) l._aggiorna(); });
        aggiornaStazioni();
      },
      fonte: function (f) { if (f === undefined) return stato.fonte; stato.fonte = f; ridipingi(); },
      omotermia: function (b) { if (b === undefined) return stato.omo; stato.omo = !!b; ridipingi(); },
      linea: function (b) { stato.linea = !!b; ridipingi(); },
      opacita: function (o) { stato.opacita = o; livello.setOpacity(o); },
      fonteQuote: function () { return stato.fonteQuote; },
      aggiornaCelle: function () { [lvMigliore, lvSpread, lvPrec].forEach(function (l) { if (map.hasLayer(l)) l._aggiorna(); }); },
      // tutti i valori in un punto, per il riquadro informativo
      valori: function (lat, lon) {
        var gg = dati.gxy(lat, lon), out = {limiti: {}, pesi: {}};
        dati.modelli.forEach(function (m) { out.limiti[m.id] = dati.campo(dati.lim[m.id], stato.ora, gg[0], gg[1], 20); });
        out.misto = dati.campo(dati.lim.misto, stato.ora, gg[0], gg[1], 20);
        out.omo = dati.campo(dati.omo, stato.ora, gg[0], gg[1], 10);
        out.prec = dati.campo(dati.prec, stato.ora, gg[0], gg[1], 0.1);
        out.spread = dati.campo(dati.spread, stato.ora, gg[0], gg[1], 20);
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
      quotaTerreno: function (lat, lon) {
        // dal tassello gia' caricato sotto il punto, se c'e'
        var z = map.getZoom(), pt = map.project([lat, lon], z), tx = Math.floor(pt.x / 256), ty = Math.floor(pt.y / 256);
        var t = livello._tiles[tx + ":" + ty + ":" + z];
        if (t && t.el._g && t.el._g.z) return t.el._g.z[Math.floor(pt.y - ty * 256) * 256 + Math.floor(pt.x - tx * 256)];
        return dati.quotaDEM(lat, lon);
      }
    };
    aggiornaStazioni();
    return api;
  }

  global.NeveNordItalia = {crea: crea, versione: "1.0"};
})(window);
