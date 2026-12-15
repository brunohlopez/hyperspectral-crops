/* AVIRIS Flyover: a continuous flight along NASA AVIRIS-NG flight lines over California farmland.
   Each flight line is a strip of 3 m pixels, x along track in the order the spectrometer saw it and y across track,
   pre-rendered by scripts/14_flyover_views.py (band composites and indices) and scripts/13_flyover_export.py
   (crop map, model crop, agreement, deviation, field outlines and the stops). One renderer draws the screen and
   the recorded films (FLY.filmSetup / FLY.filmFrame, driven by scripts/film_flyover.py). */
'use strict';

const CFG = {
  speeds: [30, 45, 60, 90, 120, 150, 180, 240, 360, 480],   // ground speed, metres a second
  speed: 5,
  zooms: [1, 1.25, 1.6, 2, 2.5, 3.2, 4],                      // on top of filling the swath
  zoom: 0,
  approachS: 1.9, holdS: 7, departS: 1.7,                     // a stop at a field
  wipeS: 1.15,                                                // the scan line that changes the view
  overlay: 0.86,                                              // crop-layer opacity over the true-colour picture
  fadeS: 0.7,                                                 // between flights
  idleMs: 2600,
  maxDpr: 1.5,
  endCardS: 2.6,
};
const FONT = { ui: '"Jost", "Futura", "Century Gothic", "Avenir Next", "Segoe UI", sans-serif' };
const COL = { space: '#050817', midnight: '#0e1633', star: '#f3f6ff', nebula: '#a8b2d6', dust: '#6f7aa3', ion: '#4c9dff', select: '#8cc4ff', leaf: '#59d98e', flare: '#ff6b57' };
const KIND = {
  clean: { name: 'Clean field', view: 'pred' },
  'look-alike': { name: 'Look-alike crops', view: 'pred' },
  'label-check': { name: 'Worth a second look', view: 'agree' },
  patch: { name: 'Patch inside a field', view: 'deviation' },
  change: { name: 'Changed crop', view: null },                 // films comparing years (17_film_layers.py)
  fire: { name: 'Burn scar', view: 'dnbr' },
  front: { name: 'Fire front', view: 'fire_front' },
};
const NICE = {
  onions_garlic: 'Onions and garlic', corn_sorghum_sudan: 'Corn, sorghum, sudan', melons_squash_cucumbers: 'Melons and squash',
  lettuce_leafy: 'Lettuce and leafy greens', other_grain_hay: 'Grain and hay', plums_prunes_apricots: 'Plums and apricots',
  peaches_nectarines: 'Peaches and nectarines', flowers_nursery: 'Flowers and nursery', other_truck: 'Other vegetables',
  other_deciduous: 'Other deciduous', pasture_grass: 'Pasture grass', cole_crops: 'Cole crops',
};
const VIEW_ORDER = ['true', 'cir', 'swir', 'agri', 'ndvi', 'ndre', 'rep', 'water', 'pri', 'residue', 'clay', 'pca', 'label', 'pred', 'agree', 'deviation'];
const GROUPS = [['Band composites', ['true', 'cir', 'swir', 'agri']], ['Indices', ['ndvi', 'ndre']],
  ['Narrow-band, hyperspectral only', ['rep', 'water', 'pri', 'residue', 'clay', 'pca']], ['Crop map and model', ['label', 'pred', 'agree', 'deviation']]];
/* where each view reads the spectrum, for the band ruler in the key (nm) */
const BANDS = {
  true: { rgb: [640, 550, 470] }, cir: { rgb: [860, 650, 550] }, swir: { rgb: [2200, 865, 650] }, agri: { rgb: [1610, 860, 470] },
  ndvi: { at: [670, 800] }, ndre: { at: [720, 790] }, rep: { span: [680, 760] }, water: { at: [860, 1240] }, pri: { at: [531, 570] },
  residue: { at: [2030, 2100, 2210] }, clay: { at: [2120, 2205, 2250] }, pca: { all: true }, pred: { all: true }, agree: { all: true },
  deviation: { all: true }, nbr: { at: [860, 2200] },
  swirfire: { rgb: [2430, 1650, 1250] }, fire: { at: [2060, 2430] },                   // film 5 (17_film_layers.py fire)
};
const S2 = [[443, 20], [490, 65], [560, 35], [665, 30], [705, 15], [740, 15], [783, 20], [842, 115], [865, 20], [945, 20], [1375, 30], [1610, 90], [2190, 180]];
const GAPS = [[1335, 1460], [1785, 1965]];                                                   // water vapour: no usable bands
const MAGMA = [[0, '#000004'], [0.2, '#3b0f70'], [0.4, '#8c2981'], [0.6, '#de4968'], [0.8, '#fe9f6d'], [1, '#fcfdbf']];

const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = t => t * t * (3 - 2 * t);
const ease = t => t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const pct = v => v == null ? '–' : Math.round(v * 100) + '%';
const num = v => v == null ? '–' : Number(v).toLocaleString('en-US');
const km = m => m >= 9950 ? (m / 1000).toFixed(0) + ' km' : m >= 1000 ? (m / 1000).toFixed(1) + ' km' : Math.round(m / 10) * 10 + ' m';
const fmtLL = (lat, lon) => `${Math.abs(lat).toFixed(4)}°${lat >= 0 ? 'N' : 'S'} ${Math.abs(lon).toFixed(4)}°${lon >= 0 ? 'E' : 'W'}`;
const MON = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const MONTH = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const fmtDate = (iso, long) => { const [y, m, d] = iso.split('-').map(Number); return `${d} ${(long ? MONTH : MON)[m - 1]} ${y}`; };
const roundBox = (c, x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
/* colour for a wavelength: the visible range as it looks, the infrared beyond fading through crimson into night */
const SPECTRUM = [[380, '#4b1fb8'], [420, '#5b4dff'], [460, '#3d7dff'], [490, '#1fb6e6'], [520, '#2fd08a'], [560, '#b8e04a'], [585, '#ffd23f'], [610, '#ff9a3c'],
  [650, '#ff5a44'], [700, '#d8283f'], [780, '#8c1d45'], [1100, '#57244f'], [1700, '#352a5c'], [2510, '#232a55']];
function spectrumAt(nm) {
  const i = SPECTRUM.findIndex(s => s[0] >= nm);
  if (i < 0) return SPECTRUM[SPECTRUM.length - 1][1];
  if (i === 0) return SPECTRUM[0][1];
  const [a, ca] = SPECTRUM[i - 1], [b, cb] = SPECTRUM[i], t = (nm - a) / (b - a), hex = s => [1, 3, 5].map(j => parseInt(s.slice(j, j + 2), 16));
  const A = hex(ca), B = hex(cb);
  return `rgb(${A.map((v, j) => Math.round(v + (B[j] - v) * t)).join(',')})`;
}
function spectrumStops(g, nm0 = 380, nm1 = 2510) {
  g.addColorStop(0, spectrumAt(nm0));
  for (const [nm, col] of SPECTRUM) if (nm > nm0 && nm < nm1) g.addColorStop((nm - nm0) / (nm1 - nm0), col);
  g.addColorStop(1, spectrumAt(nm1));
  return g;
}
/* canvas text with every digit on the same advance, so numbers that change don't jitter (canvas has no tnum) */
function fillTab(c, text, x, y) {
  const align = c.textAlign, dw = c.measureText('0').width, isD = ch => ch >= '0' && ch <= '9';
  let w = 0; for (const ch of text) w += isD(ch) ? dw : c.measureText(ch).width;
  let cx = align === 'right' || align === 'end' ? x - w : align === 'center' ? x - w / 2 : x;
  c.textAlign = 'left';
  for (const ch of text) { const cw = c.measureText(ch).width; c.fillText(ch, cx + (isD(ch) ? (dw - cw) / 2 : 0), y); cx += isD(ch) ? dw : cw; }
  c.textAlign = align;
  return w;
}
/* liquid glass on a canvas: what lies beneath, blurred, brightened and tinted night blue, with a sheen and a rim of light */
const _gtmp = document.createElement('canvas');
function glassRect(c, x, y, w, h, r, o = {}) {
  const k = o.k || 1, blur = (o.blur ?? 18) * k, cv = c.canvas, pad = Math.ceil(blur * 2.2);
  const sx = Math.max(0, Math.floor(x - pad)), sy = Math.max(0, Math.floor(y - pad));
  const sw = Math.min(cv.width - sx, Math.ceil(w + 2 * pad)), sh = Math.min(cv.height - sy, Math.ceil(h + 2 * pad));
  if (sw <= 0 || sh <= 0) return;
  if (_gtmp.width < sw || _gtmp.height < sh) { _gtmp.width = Math.max(_gtmp.width, sw); _gtmp.height = Math.max(_gtmp.height, sh); }
  const t = _gtmp.getContext('2d'); t.clearRect(0, 0, sw, sh); t.drawImage(cv, sx, sy, sw, sh, 0, 0, sw, sh);
  c.save();
  if (o.shadow !== false) {                                    // depth: the panel's own soft shadow (shape drawn off to the side, so only the shadow lands)
    c.save(); c.shadowColor = 'rgba(2,5,20,.5)'; c.shadowBlur = 34 * k; c.shadowOffsetX = 20000; c.shadowOffsetY = 14 * k;
    roundBox(c, x - 20000, y, w, h, r); c.fillStyle = '#000'; c.fill(); c.restore();
  }
  roundBox(c, x, y, w, h, r); c.clip();
  c.filter = `blur(${blur}px) saturate(1.7) brightness(1.07)`; c.drawImage(_gtmp, 0, 0, sw, sh, sx, sy, sw, sh); c.filter = 'none';
  c.fillStyle = o.tint || 'rgba(14,22,51,.42)'; c.fillRect(x, y, w, h);
  const g = c.createLinearGradient(x, y, x + w * 0.55, y + h);
  g.addColorStop(0, 'rgba(255,255,255,.14)'); g.addColorStop(0.42, 'rgba(255,255,255,.035)'); g.addColorStop(1, 'rgba(255,255,255,.065)');
  c.fillStyle = g; c.fillRect(x, y, w, h);
  c.restore();
  c.save(); roundBox(c, x + 0.5 * k, y + 0.5 * k, w - k, h - k, r);
  const rim = c.createLinearGradient(x, y, x + w, y + h);
  rim.addColorStop(0, 'rgba(255,255,255,.62)'); rim.addColorStop(0.3, 'rgba(255,255,255,.1)'); rim.addColorStop(0.62, 'rgba(255,255,255,.04)'); rim.addColorStop(1, 'rgba(150,185,255,.4)');
  c.strokeStyle = rim; c.lineWidth = 1.1 * k; c.stroke(); c.restore();
}
/* the night sky the flights hang in: between flights, while loading, and behind the closing card */
function rng(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const STARS = (() => { const r = rng(20180922); return Array.from({ length: 520 }, () => [r(), r(), 0.35 + r() ** 4 * 1.5, 0.25 + r() * 0.75, r() * 6.283]); })();
function drawSky(c, w, h, a, t) {
  if (a <= 0) return;
  c.save(); c.globalAlpha = a;
  const g = c.createRadialGradient(w * 0.72, h * 0.18, 0, w * 0.5, h * 0.55, Math.hypot(w, h) * 0.75);
  g.addColorStop(0, '#16204a'); g.addColorStop(0.5, '#0b1131'); g.addColorStop(1, COL.space);
  c.fillStyle = g; c.fillRect(0, 0, w, h);
  const s = Math.max(1, Math.min(w, h) / 900);
  c.fillStyle = '#eef2ff';
  for (const [x, y, r, b, ph] of STARS) { c.globalAlpha = a * b * (0.78 + 0.22 * Math.sin(t * 1.1 + ph)); c.beginPath(); c.arc(x * w, y * h, r * s, 0, 6.2832); c.fill(); }
  c.restore();
}
/* the product mark: an aperture with the spectrometer's slit across it */
function markIcon(c, s) {
  const k = s / 24; c.save(); c.scale(k, k);
  c.beginPath(); c.arc(12, 12, 10.2, 0, 6.2832); c.strokeStyle = COL.star; c.lineWidth = 1.6; c.stroke();
  roundBox(c, 5.4, 10.6, 13.2, 2.8, 1.4); c.fillStyle = spectrumStops(c.createLinearGradient(5.4, 0, 18.6, 0), 420, 760); c.fill();
  c.restore();
}
const llText = (lat, lon) => `${Math.abs(lat).toFixed(4)}° ${lat >= 0 ? 'N' : 'S'}   ${Math.abs(lon).toFixed(4)}° ${lon >= 0 ? 'E' : 'W'}`;
const sentence = t => t ? String(t)[0].toUpperCase() + String(t).slice(1) : t;
const plain = t => String(t || '').replace(/\s·\s/g, ', ');
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); }
async function getImage(url) { const r = await fetch(url); if (!r.ok) throw new Error(url + ' ' + r.status); return createImageBitmap(await r.blob()); }

/* ---- state ---- */
const S = {
  lines: [], metas: {}, crops: {}, lib: null, ca: null, views: {}, order: [],
  L: null,                                   // the flight line on screen
  cache: new Map(),                          // line id -> loaded line
  view: 'true', userView: 'true', prevView: null, wipe: 1,
  cam: { x: 0, y: 0, s: 1 }, orient: 'h', vp: { x: 0, y: 0, w: 1, h: 1 }, focus: null,
  speedI: CFG.speed, zoomI: CFG.zoom, paused: false, stopsOn: true, autoView: true, outlines: true, after: 'next',
  sel: null, hov: null, fade: 0, t: 0,
};
const F = { phase: 'cruise', t: 0, T: 1, next: 0, stop: -1, from: null, to: null, inout: false, lock: 0, allowed: null };
const FILM = { on: false };

const cropName = c => NICE[c] || (S.crops[c] && S.crops[c].name) || String(c || '').replace(/_/g, ' ');
const cropColor = c => (S.crops[c] && S.crops[c].color) || '#bdbdbd';
/* a crop's colour lightened until a thin line of it reads on the dark panels */
function onDark(hex) {
  const n = parseInt(String(hex).slice(1), 16), r = n >> 16 & 255, g = n >> 8 & 255, b = n & 255, lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
  if (!(lum < 0.5)) return hex;
  const t = (0.5 - lum) / (1 - lum), mix = v => Math.round(v + (255 - v) * t);
  return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
}
const modelName = L => L && L.meta.model === 'robust' ? 'robust 1D-CNN' : '1D-CNN';

/* ---- the views ---- */
function buildViews(list) {
  for (const v of list) S.views[v.id] = { ...v, file: 'views/' + v.id + '.webp' };
  const crop = [
    { id: 'label', kind: 'crop', name: 'Crop map', formula: 'California DWR i15 crop mapping (Land IQ), 2018', note: 'The state’s field-by-field crop map, painted on the picture. These are the labels the model learned from.', file: 'label.webp' },
    { id: 'pred', kind: 'crop', name: 'Model crop', formula: 'a 1D-CNN reads each pixel’s spectrum, out-of-fold', note: 'What the model calls each pixel inside a mapped field. Every field was held out while the model that scored it trained.', file: 'pred.webp' },
    { id: 'agree', kind: 'agree', name: 'Agreement', formula: 'model crop = crop map, pixel by pixel', note: 'Light where the model agrees with the crop map, red where it does not: edges, gaps, bare patches and look-alike crops.', file: 'agree.webp' },
    { id: 'deviation', kind: 'deviation', name: 'Odd pixels', formula: 'spectral angle to the field’s median spectrum', note: 'Bright pixels have a spectrum unlike the rest of their own field: wet spots, missing trees, weeds, another variety.', file: 'deviation.webp', lo: 0, unit: '°', ramp: MAGMA },
  ];
  for (const v of crop) S.views[v.id] = v;
  S.order = VIEW_ORDER.filter(id => S.views[id]);
}
const isOverlay = v => !!v && (v.kind === 'crop' || v.kind === 'agree' || v.kind === 'deviation' || !!v.overlay);
const baseOf = id => (S.views[id] && S.views[id].base) || 'true';           // the picture an overlay is drawn over
const rulerOf = v => v && (v.ruler || (BANDS[v.id] ? v.id : null));
function viewHi(v, L) { return v.id === 'deviation' ? (L && L.meta.deviation_max_deg) || 20 : v.hi; }
function rampFor(v, L) { return v.id === 'deviation' ? MAGMA.map(([t, c]) => [t * viewHi(v, L), c]) : v.ramp; }

/* ---- a flight line ---- */
async function loadLine(id) {
  if (S.cache.has(id)) return S.cache.get(id);
  const meta = S.lines.find(l => l.line_id === id) || (S.filmLines || []).find(l => l.line_id === id), base = 'data/' + id + '/';
  const [view, fields, stops] = await Promise.all([S.metas[id] ? S.metas[id] : getJSON(base + 'view.json'), getJSON(base + 'fields.json'), getJSON(base + 'stops.json')]);
  S.metas[id] = view;
  for (const v of view.extra_views || []) S.views[v.id] = { ...v };          // other dates on this picture (17_film_layers.py)
  const L = { id, meta, view, base, fields, stops, img: {}, loading: {}, W: meta.width, H: meta.height, pxm: meta.px_m || view.px_m || 3 };
  L.all = new Path2D();
  for (const f of fields) {
    const p = new Path2D(); let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const r of f.rings || []) { r.forEach(([x, y], j) => { j ? p.lineTo(x, y) : p.moveTo(x, y); x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }); p.closePath(); }
    f.path = p; f.bb = [x0, y0, x1, y1]; if (f.kind !== 'front') L.all.addPath(p);   // a fire front is shown by its glow, not outlined
  }
  L.byId = new Map(fields.map(f => [f.fidx, f]));
  L.stops = stops.filter(s => L.byId.has(s.fidx)).sort((a, b) => a.x - b.x);
  for (const s of L.stops) { const b = L.byId.get(s.fidx).bb; s.cx = (b[0] + b[2]) / 2; s.cy = (b[1] + b[3]) / 2; }
  const tv = await image(L, 'true');
  L.band = cleanBand(tv);
  S.cache.set(id, L);
  return L;
}
/* the rows and columns where the swath is whole (no ragged no-data edge), so the camera can fill the screen */
function cleanBand(img) {
  const w = Math.min(640, img.width), h = img.height, cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  const c = cv.getContext('2d', { willReadFrequently: true }); c.drawImage(img, 0, 0, w, h);
  const d = c.getImageData(0, 0, w, h).data, nd = i => d[i] < 16 && d[i + 1] < 20 && d[i + 2] < 24 && Math.abs(d[i] - 4) + Math.abs(d[i + 1] - 8) + Math.abs(d[i + 2] - 11) < 14;
  const row = y => { let n = 0; for (let x = 0; x < w; x++) if (nd((y * w + x) * 4)) n++; return n / w; };
  const col = x => { let n = 0; for (let y = 0; y < h; y++) if (nd((y * w + x) * 4)) n++; return n / h; };
  let y0 = 0, y1 = h, x0 = 0, x1 = w;
  while (y0 < h * 0.4 && row(y0) > 0.02) y0++;
  while (y1 > h * 0.6 && row(y1 - 1) > 0.02) y1--;
  while (x0 < w * 0.2 && col(x0) > 0.3) x0++;
  while (x1 > w * 0.8 && col(x1 - 1) > 0.3) x1--;
  const k = img.width / w;
  return { y0, y1, x0: x0 * k, x1: x1 * k };
}
function fileOf(L, id) { const v = S.views[id]; return v ? (L.view.views && L.view.views[id]) || v.file : null; }
function image(L, id) {
  const f = fileOf(L, id); if (!f) return Promise.resolve(null);
  if (L.img[f]) return Promise.resolve(L.img[f]);
  if (!L.loading[f]) L.loading[f] = getImage(L.base + f).then(b => (L.img[f] = b)).catch(e => { console.warn(e); return null; });
  return L.loading[f];
}
const ready = (L, id) => { const v = S.views[id]; if (!v) return false; return !!L.img[fileOf(L, id)] && (!isOverlay(v) || !!L.img[fileOf(L, baseOf(id))]); };
function want(L, id) { image(L, id); if (isOverlay(S.views[id])) image(L, baseOf(id)); }
function forget(L) { for (const k in L.img) { try { L.img[k].close(); } catch (e) { /* already gone */ } } L.img = {}; L.loading = {}; }

/* ---- camera ---- */
const along = () => S.orient === 'h' ? S.vp.w : S.vp.h;                        // screen size along track
const across = () => S.orient === 'h' ? S.vp.h : S.vp.w;
const fillScale = L => across() / Math.max(40, L.band.y1 - L.band.y0);
const cruiseScale = () => fillScale(S.L) * CFG.zooms[S.zoomI];
const bandMid = L => (L.band.y0 + L.band.y1) / 2;
const startX = L => L.band.x0 + along() / 2 / cruiseScale() + 4;
const endX = L => L.band.x1 - along() / 2 / S.cam.s - 4;
/* where the swath lies across the picture at x, [y0, y1]: a band path follows two flights' drifting swaths */
function bandAt(L, x) {
  const p = L.bandPath; if (!p || !p.length) return [L.band.y0, L.band.y1];
  if (x <= p[0][0]) return [p[0][1], p[0][2]];
  for (let i = 1; i < p.length; i++) if (x <= p[i][0]) { const t = (x - p[i - 1][0]) / (p[i][0] - p[i - 1][0]); return [lerp(p[i - 1][1], p[i][1], t), lerp(p[i - 1][2], p[i][2], t)]; }
  const q = p[p.length - 1]; return [q[1], q[2]];
}
const midAt = (L, x) => { const [a, b] = bandAt(L, x); return (a + b) / 2; };
function clampCam() {
  const L = S.L, c = S.cam; if (!L) return;
  const ha = along() / 2 / c.s, hc = across() / 2 / c.s, near = (F.phase === 'approach' || F.phase === 'hold' || F.phase === 'depart') && F.yb;
  const [b0, b1] = bandAt(L, c.x), y0 = near ? F.yb[0] : b0, y1 = near ? F.yb[1] : b1;        // a field at the swath edge may show the edge
  c.x = L.band.x1 - L.band.x0 > 2 * ha ? clamp(c.x, L.band.x0 + ha, L.band.x1 - ha) : (L.band.x0 + L.band.x1) / 2;
  c.y = y1 - y0 > 2 * hc ? clamp(c.y, y0 + hc, y1 - hc) : (y0 + y1) / 2;
}
/* picture -> device pixels for a viewport; k = device pixels per layout pixel */
function mapMatrix(vp, k) {
  const c = S.cam, s = c.s * k, cx = (vp.x + vp.w / 2) * k, cy = (vp.y + vp.h / 2) * k;
  return S.orient === 'h' ? [s, 0, 0, s, cx - c.x * s, cy - c.y * s] : [0, -s, s, 0, cx - c.y * s, cy + c.x * s];
}
function toScreen(px, py, vp) {
  const c = S.cam, cx = vp.x + vp.w / 2, cy = vp.y + vp.h / 2;
  return S.orient === 'h' ? [cx + (px - c.x) * c.s, cy + (py - c.y) * c.s] : [cx + (py - c.y) * c.s, cy - (px - c.x) * c.s];
}
function toPicture(sx, sy, vp) {
  const c = S.cam, cx = vp.x + vp.w / 2, cy = vp.y + vp.h / 2;
  return S.orient === 'h' ? [c.x + (sx - cx) / c.s, c.y + (sy - cy) / c.s] : [c.x - (sy - cy) / c.s, c.y + (sx - cx) / c.s];
}
/* where the camera must sit, and how close, to show a field inside the focus rectangle */
function frameField(f) {
  const vp = S.vp, fr = S.focus || vp, b = f.bb, bw = b[2] - b[0], bh = b[3] - b[1];
  const sw = S.orient === 'h' ? bw : bh, sh = S.orient === 'h' ? bh : bw, cs = cruiseScale();
  const s = clamp(Math.min(fr.w / (sw * 1.55), fr.h / (sh * 1.55)), cs, cs * 3.2);
  const dx = (fr.x + fr.w / 2) - (vp.x + vp.w / 2), dy = (fr.y + fr.h / 2) - (vp.y + vp.h / 2), fx = (b[0] + b[2]) / 2, fy = (b[1] + b[3]) / 2;
  return S.orient === 'h' ? { x: fx - dx / s, y: fy - dy / s, s } : { x: fx + dy / s, y: fy - dx / s, s };
}

/* ---- the flight ---- */
function nextStopIndex(from) {
  const L = S.L; if (!L) return -1;
  for (let i = Math.max(0, from); i < L.stops.length; i++) if (!F.allowed || F.allowed.includes(i)) return i;
  return -1;
}
function beginStop(i, transit) {
  const L = S.L, st = L.stops[i], f = L.byId.get(st.fidx);
  F.phase = 'approach'; F.t = 0; F.stop = i; F.from = { ...S.cam }; F.inout = !!transit;
  F.T = transit ? clamp(Math.abs(st.cx - S.cam.x) / 900, 1.6, 3.2) : CFG.approachS;
  F.dip = transit ? clamp(Math.log(1 + Math.abs(st.cx - S.cam.x) * S.cam.s / along()) * 0.3, 0, 0.45) : 0;
  S.sel = f; S.selStop = st; F.lock = 0; F.card = { f, st, i };
  F.yb = [Math.min(L.band.y0, f.bb[1] - 20), Math.max(L.band.y1, f.bb[3] + 20)];
  const kv = st.view || (KIND[st.kind] && KIND[st.kind].view);
  if (S.autoView) setView(kv || S.userView, true);
  F.to = frameField(f);
  if (!FILM.on) showCard(f, st, i);
}
function beginDepart() {
  F.phase = 'depart'; F.t = 0; F.from = { ...S.cam }; F.next = nextStopIndex(F.stop + 1);
  if (S.autoView && S.view !== S.userView) setView(S.userView, true);
  if (!FILM.on) hideCard();
  S.sel = null; S.selStop = null;
}
function step(dt) {
  const L = S.L; if (!L) return;
  S.t += dt;
  if (S.prevView && S.wipe < 1 && ready(L, S.view)) { S.wipe = Math.min(1, S.wipe + dt / CFG.wipeS); if (S.wipe >= 1) S.prevView = null; }
  if (F.phase === 'fadeout' || F.phase === 'fadein' || F.phase === 'loading') return stepFade(dt);
  if (S.paused || F.phase === 'drag') return;
  const v = CFG.speeds[S.speedI] / L.pxm, c = S.cam;
  if (F.phase === 'cruise') {
    c.x += v * dt;
    c.y = lerp(c.y, midAt(L, c.x), 1 - Math.exp(-dt * 2.2));
    c.s = lerp(c.s, cruiseScale(), 1 - Math.exp(-dt * 3));
    const i = S.stopsOn ? F.next : -1, st = i >= 0 ? L.stops[i] : null;
    if (st) {
      const to = frameField(L.byId.get(st.fidx));
      if (to.x < c.x - 1) F.next = nextStopIndex(i + 1);                              // already behind us
      else if (to.x - c.x <= v * CFG.approachS / 2) beginStop(i);
    }
    if (c.x >= endX(L)) endOfLine();
  } else if (F.phase === 'approach') {
    F.t += dt; const u = Math.min(1, F.t / F.T), e = ease(u);
    c.x = F.inout ? lerp(F.from.x, F.to.x, e) : F.from.x + (F.to.x - F.from.x) * (2 * u - u * u);   // brake to a stop over the field
    c.y = lerp(F.from.y, F.to.y, e);
    c.s = Math.exp(lerp(Math.log(F.from.s), Math.log(F.to.s), e) - F.dip * Math.sin(Math.PI * u));
    F.lock = smooth(Math.min(1, u * 1.4));
    if (u >= 1) { F.phase = 'hold'; F.t = 0; }
  } else if (F.phase === 'hold') {
    F.t += dt; F.lock = 1;
    c.s = F.to.s * (1 + 0.03 * smooth(Math.min(1, F.t / CFG.holdS)));                  // a slow push in
    if (F.t >= CFG.holdS) beginDepart();
  } else if (F.phase === 'depart') {
    F.t += dt; const u = Math.min(1, F.t / CFG.departS), e = ease(u);
    c.x = F.from.x + v * CFG.departS * u * u / 2;                                       // back up to cruising speed
    c.y = lerp(F.from.y, midAt(L, c.x), e);
    c.s = Math.exp(lerp(Math.log(F.from.s), Math.log(cruiseScale()), e));
    F.lock = 1 - smooth(Math.min(1, u * 2));
    if (u >= 1) F.phase = 'cruise';
  }
  clampCam();
}
function endOfLine() {
  if (FILM.on) { FILM.ended = true; return; }
  F.phase = 'fadeout'; F.t = 0;
}
let fadeTo = null;                                                                          // a flight asked for from the controls
function stepFade(dt) {
  F.t += dt;
  if (F.phase === 'fadeout') {
    S.fade = Math.min(1, F.t / CFG.fadeS);
    if (S.fade >= 1) {
      F.phase = 'loading';
      const i = S.lines.findIndex(l => l.line_id === S.L.id), id = fadeTo || (S.after === 'loop' ? S.lines[i] : S.lines[(i + 1) % S.lines.length]).line_id;
      fadeTo = null;
      openLine(id, true).catch(err => { console.error(err); status('Could not load that flight'); });
    }
  } else if (F.phase === 'fadein') {
    S.fade = 1 - Math.min(1, F.t / CFG.fadeS);
    if (S.fade <= 0) F.phase = 'cruise';
  }
}
function restartFlight() {
  const L = S.L; F.card = null;
  S.cam.s = cruiseScale(); S.cam.x = startX(L); S.cam.y = midAt(L, S.cam.x); clampCam();
  F.next = nextStopIndex(0); F.stop = -1; F.lock = 0; S.sel = null; S.selStop = null;
}
async function openLine(id, faded) {
  status('Loading the flight of ' + fmtDate(S.lines.find(l => l.line_id === id).date));
  const old = S.L, L = await loadLine(id);
  await Promise.all([image(L, S.userView), isOverlay(S.views[S.userView]) ? image(L, baseOf(S.userView)) : null]);
  if (old && old !== L) { forget(old); S.cache.delete(old.id); }
  for (const [k, M] of S.cache) if (k !== id) { forget(M); S.cache.delete(k); }
  S.L = L; S.view = S.userView; S.prevView = null; S.wipe = 1;
  layout(); restartFlight(); hideCard();
  F.phase = faded ? 'fadein' : 'cruise'; F.t = 0; if (!faded) S.fade = 0;
  status('');
  if (!FILM.on) {
    try { history.replaceState(null, '', '#' + id); } catch (e) { /* file pages */ }
    lineHud(); legend(); drawCAbase(); drawStripBase(); syncControls();
    const i = S.lines.findIndex(l => l.line_id === id), nxt = S.lines[(i + 1) % S.lines.length];
    setTimeout(() => loadLine(nxt.line_id).then(N => want(N, S.userView)).catch(() => {}), 4000);   // the next flight, ready before we get there
  }
  return L;
}
function setView(id, temp) {
  if (!S.views[id]) return;
  if (!temp) S.userView = id;
  if (temp === undefined && (F.phase === 'approach' || F.phase === 'hold') && S.autoView) return syncControls();   // takes over when we leave the field
  if (id === S.view) return syncControls();
  if (S.L) want(S.L, id);
  S.prevView = S.view; S.view = id; S.wipe = 0;
  if (!FILM.on) { legend(); blurb(); syncControls(); }
}

/* ---- drawing the map ---- */
function drawPicture(c, L, id) {
  const v = S.views[id], img = L.img[fileOf(L, id)], base = L.img[fileOf(L, baseOf(id))];
  if (isOverlay(v)) {
    if (!base) return false;
    c.drawImage(base, 0, 0);
    c.fillStyle = 'rgba(5,10,30,.4)'; c.fillRect(0, 0, L.W, L.H);
    if (img) { c.globalAlpha = id === 'deviation' ? 0.92 : CFG.overlay; c.drawImage(img, 0, 0); c.globalAlpha = 1; }
    return true;
  }
  if (img) { c.drawImage(img, 0, 0); return true; }
  if (base) { c.drawImage(base, 0, 0); return true; }
  return false;
}
function renderMap(c, vp, k, o = {}) {
  const L = S.L;
  c.save();
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.beginPath(); c.rect(vp.x * k, vp.y * k, vp.w * k, vp.h * k); c.clip();
  c.fillStyle = COL.space; c.fillRect(vp.x * k, vp.y * k, vp.w * k, vp.h * k);
  if (!L) { c.restore(); return; }
  const M = mapMatrix(vp, k), s = S.cam.s;
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
  const wiping = S.prevView && S.wipe < 1, p = wiping ? ease(S.wipe) : 1;
  c.setTransform(...M);
  drawPicture(c, L, wiping ? S.prevView : S.view);
  if (wiping && p > 0 && FILM.on && FILM.fade) { c.save(); c.globalAlpha = p; drawPicture(c, L, S.view); c.restore(); }
  else if (wiping && p > 0) {
    c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.beginPath();
    if (S.orient === 'v') c.rect(vp.x * k, vp.y * k, vp.w * k, vp.h * k * p); else c.rect((vp.x + vp.w * (1 - p)) * k, vp.y * k, vp.w * k * p, vp.h * k);
    c.clip(); c.setTransform(...M); drawPicture(c, L, S.view); c.restore();
  }
  // field outlines: dark on the crop layers, a faint light line on the pictures
  const ov = isOverlay(S.views[S.view]);
  if (S.outlines && s > 0.5) {
    c.lineJoin = 'round';
    const fire = L.fields.some(f => f.kind === 'fire');                                     // fire perimeters stand out
    c.lineWidth = (fire ? 2.4 : ov ? 1.2 : 1) / s; c.strokeStyle = fire ? 'rgba(255,214,120,.85)' : ov ? 'rgba(5,10,30,.62)' : 'rgba(243,246,255,.24)'; c.stroke(L.all);
  }
  if (S.hov && S.hov !== S.sel) { c.lineWidth = 1.6 / s; c.strokeStyle = 'rgba(243,246,255,.92)'; c.stroke(S.hov.path); }
  let mark = S.sel || (F.card && F.lock > 0.01 ? F.card.f : null);
  if (mark && mark.kind === 'front') mark = null;                                         // a fire front shows by its glow
  if (mark) {
    c.globalAlpha = S.sel ? 1 : F.lock;
    c.lineWidth = 4.5 / s; c.strokeStyle = 'rgba(5,10,30,.55)'; c.stroke(mark.path);
    c.lineWidth = 2.2 / s; c.strokeStyle = COL.select; c.stroke(mark.path);
    c.globalAlpha = 1;
  }
  c.setTransform(1, 0, 0, 1, 0, 0);
  if (wiping && !(FILM.on && FILM.fade)) scanLine(c, vp, k, p, o.u || 1);
  if (F.card && F.lock > 0.01 && (S.selStop || F.phase === 'depart')) brackets(c, vp, k, F.card.f, F.card.st, F.card.i, o.u || 1);
  c.restore();
}
/* the pushbroom line that sweeps a new view in: the spectrum itself, with the view's name riding on it */
function scanLine(c, vp, k, p, u) {
  const v = S.views[S.view], a = Math.min(1, Math.sin(Math.PI * p) * 2.2), vert = S.orient === 'v';
  const pos = vert ? (vp.y + vp.h * p) * k : (vp.x + vp.w * (1 - p)) * k;
  const s0 = (vert ? vp.x : vp.y) * k, len = (vert ? vp.w : vp.h) * k, band = 40 * u * k, th = 3 * u * k;
  c.save(); c.globalAlpha = a;
  const glow = vert ? c.createLinearGradient(0, pos - band, 0, pos) : c.createLinearGradient(pos + band, 0, pos, 0);
  glow.addColorStop(0, 'rgba(140,180,255,0)'); glow.addColorStop(1, 'rgba(140,180,255,.16)');
  c.fillStyle = glow; if (vert) c.fillRect(s0, pos - band, len, band); else c.fillRect(pos, s0, band, len);
  const g = spectrumStops(vert ? c.createLinearGradient(s0, 0, s0 + len, 0) : c.createLinearGradient(0, s0, 0, s0 + len), 400, 900);
  c.shadowColor = 'rgba(160,190,255,.85)'; c.shadowBlur = 10 * u * k;
  c.fillStyle = g; if (vert) c.fillRect(s0, pos - th / 2, len, th); else c.fillRect(pos - th / 2, s0, th, len);
  c.shadowBlur = 0;
  c.font = `500 ${Math.round(13 * u * k)}px ${FONT.ui}`;
  const tw = c.measureText(v.name).width, ph = Math.round(28 * u * k), pw = tw + 26 * u * k;
  const cx = vert ? (vp.x + vp.w) * k - pw - 20 * u * k : pos + 12 * u * k, cy = vert ? pos - ph - 10 * u * k : (vp.y + 90 * u) * k;
  glassRect(c, cx, cy, pw, ph, ph / 2, { k, blur: 10 * u, shadow: false });
  c.fillStyle = COL.star; c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(v.name, cx + 13 * u * k, cy + ph / 2 + 0.5 * k);
  c.restore();
}
/* corner brackets that close in on a stop's field, and a small glass tag with what the crop map says grows there */
function brackets(c, vp, k, f, st, idx, u) {
  const b = f.bb, pts = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]].map(([x, y]) => toScreen(x, y, vp));
  let x0 = Math.min(...pts.map(q => q[0])), x1 = Math.max(...pts.map(q => q[0])), y0 = Math.min(...pts.map(q => q[1])), y1 = Math.max(...pts.map(q => q[1]));
  const a = F.lock; if (a <= 0.01) return;
  const pad = (12 + 46 * (1 - a)) * u, L = Math.min(20 * u, (x1 - x0) / 3 + 6 * u, (y1 - y0) / 3 + 6 * u);
  x0 -= pad; y0 -= pad; x1 += pad; y1 += pad;
  c.save(); c.globalAlpha = a; c.lineCap = 'round'; c.lineJoin = 'round';
  const corners = () => {
    c.beginPath();
    for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x1, y1, -1, -1], [x0, y1, 1, -1]]) { c.moveTo((x + dx * L) * k, y * k); c.lineTo(x * k, y * k); c.lineTo(x * k, (y + dy * L) * k); }
    c.stroke();
  };
  c.strokeStyle = 'rgba(5,10,30,.55)'; c.lineWidth = 5 * u * k; corners();
  c.strokeStyle = COL.star; c.lineWidth = 2.2 * u * k; corners();
  const shown = F.allowed ? F.allowed.filter(q => q < S.L.stops.length) : null;          // number as the film's card does
  const noun = f.kind === 'front' ? 'Front' : f.kind === 'fire' ? 'Scar' : 'Field';
  const name = f.kind === 'front' ? `${f.hot_ha.toFixed(1)} ha glowing` : f.kind === 'fire' ? f.name : cropName(f.model_class), sub = `${noun} ${shown && shown.includes(idx) ? shown.indexOf(idx) + 1 : idx + 1}`;
  c.font = `500 ${Math.round(15 * u * k)}px ${FONT.ui}`; const nw = c.measureText(name).width;
  c.font = `400 ${Math.round(13 * u * k)}px ${FONT.ui}`; const sw = c.measureText(sub).width;
  const th = Math.round(30 * u * k), tw = sw + nw + 36 * u * k;
  const tx = clamp(x0 * k, (vp.x + 10 * u) * k, (vp.x + vp.w - 10 * u) * k - tw), up = y0 * k - th - 10 * u * k;
  const ty = up < (vp.y + 10 * u) * k ? y1 * k + 10 * u * k : up;
  glassRect(c, tx, ty, tw, th, th / 2, { k, blur: 12 * u });
  c.textBaseline = 'middle'; c.textAlign = 'left';
  c.fillStyle = COL.nebula; c.fillText(sub, tx + 14 * u * k, ty + th / 2 + 0.5 * k);
  c.font = `500 ${Math.round(15 * u * k)}px ${FONT.ui}`; c.fillStyle = COL.star; c.fillText(name, tx + 22 * u * k + sw, ty + th / 2 + 0.5 * k);
  c.restore();
}

/* ---- the spectrum of a field, against the typical spectrum of its crop ---- */
function drawSpectrum(c, x, y, w, h, f, u = 1) {
  const lib = S.lib; if (!lib || !f) return;
  c.save();
  const m = { l: 32 * u, r: 6 * u, t: 10 * u, b: 20 * u }, iw = w - m.l - m.r, ih = h - m.t - m.b;
  const wl = lib.wavelengths, series = f.series ? f.series.map(sr => ({ ...sr, dash: sr.dash ? sr.dash.map(d => d * u) : null })) : [];
  if (!f.series) {
  if (f.agree_spec) series.push({ q: f.agree_spec, c: COL.star, band: true, w: 1.7 });
  if (f.dis_spec) series.push({ q: f.dis_spec, c: COL.flare, band: true, w: 1.7 });
  const lb = lib.crops[f.model_class]; if (lb) series.push({ q: [null, lb.median, null], c: onDark(cropColor(f.model_class)), dash: [5 * u, 3.5 * u], w: 1.6 });
  if (f.vote !== f.model_class && lib.crops[f.vote]) series.push({ q: [null, lib.crops[f.vote].median, null], c: onDark(cropColor(f.vote)), dash: [1.6 * u, 3 * u], w: 1.8 });
  }
  let ymax = 0; for (const sr of series) for (const arr of sr.q) if (arr) for (const v of arr) if (v != null && v > ymax) ymax = v;
  ymax = Math.max(0.1, ymax * 1.08);
  const X = v => x + m.l + (v - 400) / (2450 - 400) * iw, Y = v => y + m.t + ih - v / ymax * ih;
  c.font = `400 ${10 * u}px ${FONT.ui}`; c.textBaseline = 'middle'; c.textAlign = 'center';
  for (const [a, b] of GAPS) { c.fillStyle = 'rgba(255,255,255,.05)'; c.fillRect(X(a), y + m.t, X(b) - X(a), ih); c.fillStyle = COL.dust; c.fillText('H₂O', (X(a) + X(b)) / 2, y + m.t + 7 * u); }
  const yt = ymax > 2.4 ? [0, 1, 2, 3, 4, 5, 6] : ymax > 1.2 ? [0, 0.5, 1, 1.5, 2] : ymax > 0.7 ? [0, 0.2, 0.4, 0.6, 0.8, 1] : ymax > 0.45 ? [0, 0.2, 0.4, 0.6] : ymax > 0.22 ? [0, 0.1, 0.2, 0.3, 0.4] : [0, 0.05, 0.1, 0.15, 0.2];
  c.textAlign = 'right'; c.font = `400 ${10.5 * u}px ${FONT.ui}`;
  for (const v of yt.filter(v => v <= ymax)) {
    c.fillStyle = 'rgba(255,255,255,.08)'; c.fillRect(x + m.l, Math.round(Y(v)), iw, Math.max(1, u));
    c.fillStyle = COL.nebula; c.fillText(v.toFixed(v && v < 0.1 ? 2 : 1), x + m.l - 5 * u, Y(v));
  }
  c.textAlign = 'center'; c.textBaseline = 'top';
  for (const v of [500, 1000, 1500, 2000]) c.fillText(v + (v === 2000 ? ' nm' : ''), X(v), y + m.t + ih + 5 * u);
  const breaks = i => i && wl[i] - wl[i - 1] > 15;
  const line = arr => { c.beginPath(); let pen = false; arr.forEach((v, i) => { if (v == null || breaks(i)) pen = false; if (v == null) return; pen ? c.lineTo(X(wl[i]), Y(v)) : c.moveTo(X(wl[i]), Y(v)); pen = true; }); };
  for (const sr of series) if (sr.band && sr.q[0] && sr.q[2]) {
    let seg = [];
    const flush = () => { if (seg.length > 1) { c.beginPath(); seg.forEach((i, j) => j ? c.lineTo(X(wl[i]), Y(sr.q[2][i])) : c.moveTo(X(wl[i]), Y(sr.q[2][i]))); for (let j = seg.length - 1; j >= 0; j--) c.lineTo(X(wl[seg[j]]), Y(sr.q[0][seg[j]])); c.closePath(); c.globalAlpha = 0.16; c.fillStyle = sr.c; c.fill(); c.globalAlpha = 1; } seg = []; };
    wl.forEach((_, i) => { if (breaks(i) || sr.q[0][i] == null) flush(); if (sr.q[0][i] != null) seg.push(i); }); flush();
  }
  c.lineJoin = 'round'; c.lineCap = 'round';
  for (const sr of series) { line(sr.q[1]); c.setLineDash(sr.dash || []); c.strokeStyle = sr.c; c.lineWidth = sr.w * u; c.stroke(); }
  c.setLineDash([]); c.restore();
}
function spectrumKeys(f) {
  if (f.keys) return f.keys;
  const out = [];
  if (f.agree_spec) out.push([COL.star, 'Agreeing pixels', '']);
  if (f.dis_spec) out.push([COL.flare, 'Disagreeing pixels', '']);
  if (S.lib.crops[f.model_class]) out.push([onDark(cropColor(f.model_class)), 'Typical ' + cropName(f.model_class).toLowerCase(), 'dashed']);
  if (f.vote !== f.model_class && S.lib.crops[f.vote]) out.push([onDark(cropColor(f.vote)), 'Typical ' + cropName(f.vote).toLowerCase(), 'dotted']);
  return out;
}

/* ---- the band ruler: where on the spectrum a view reads, on a strip of the spectrum, with Sentinel-2's bands for scale ---- */
function drawRuler(c, x, y, w, h, id, u = 1) {
  const lab = 64 * u, X0 = x + lab, W0 = w - lab, X = v => X0 + (v - 380) / (2510 - 380) * W0, b = BANDS[id];
  const top = y + 2 * u, stripY = y + h * 0.42, stripH = 6 * u, rowS = stripY + stripH + 4 * u, axis = rowS + 9 * u;
  c.save();
  c.font = `400 ${10.5 * u}px ${FONT.ui}`; c.textBaseline = 'middle'; c.textAlign = 'left';
  c.fillStyle = COL.nebula; c.fillText('This view', x, (top + stripY) / 2);
  c.fillStyle = COL.dust; c.fillText('Sentinel-2', x, rowS + 2 * u);
  const g = spectrumStops(c.createLinearGradient(X(380), 0, X(2510), 0));
  let a0 = 380;
  for (const [a, z] of [...GAPS, [2510, 2510]]) { roundBox(c, X(a0), stripY, X(a) - X(a0), stripH, 2 * u); c.fillStyle = g; c.fill(); a0 = z; }
  c.fillStyle = 'rgba(168,178,214,.6)';
  for (const [ctr, bw] of S2) c.fillRect(X(ctr - bw / 2), rowS, Math.max(1.5 * u, X(ctr + bw / 2) - X(ctr - bw / 2)), 4 * u);
  if (b) {
    const bot = stripY - 3 * u, tick = (v, col) => { roundBox(c, X(v) - 1.25 * u, top, 2.5 * u, bot - top, 1.25 * u); c.fillStyle = col; c.fill(); };
    if (b.all) { c.fillStyle = 'rgba(243,246,255,.55)'; let s0 = 420; for (const [a, z] of [...GAPS, [2400, 2400]]) { c.fillRect(X(s0), bot - 4 * u, X(a) - X(s0), 2.5 * u); s0 = z; } }
    if (b.span) { roundBox(c, X(b.span[0]), top, X(b.span[1]) - X(b.span[0]), bot - top, 2 * u); c.fillStyle = 'rgba(243,246,255,.3)'; c.fill(); }
    if (b.rgb) b.rgb.forEach((v, i) => tick(v, ['#ff6b57', '#59d98e', '#5b9dff'][i]));
    if (b.at) b.at.forEach(v => tick(v, COL.star));
  }
  c.fillStyle = COL.dust; c.textBaseline = 'top'; c.textAlign = 'center';
  for (const v of [500, 1000, 1500]) c.fillText(String(v), X(v), axis);
  c.textAlign = 'right'; c.fillText('2000 nm', Math.min(x + w, X(2000) + 20 * u), axis);
  c.restore();
}

/* ---- the screen HUD ---- */
let hudT = 0, idleTimer = 0;
function status(msg) { const el = $('#status'); el.textContent = msg; el.hidden = !msg || FILM.on; }
function lineHud() {
  const L = S.L, m = L.meta, v = L.view, i = S.lines.findIndex(l => l.line_id === L.id);
  $('#name').textContent = v.county ? v.county + ' County' : 'California';
  $('#date').textContent = `${fmtDate(m.date, true)}, ${(v.time_utc || '').slice(0, 5)} UTC`;
  $('#meta').innerHTML = [['Flight', `${i + 1} of ${S.lines.length}`], ['Pixel', L.pxm.toFixed(1) + ' m'], ['Heading', Math.round(v.heading_deg || 0) + '°'],
    ['Fields', num(m.n_fields)], ['Called right', pct(m.fields_correct)]].map(([a, b]) => `<span><b>${esc(a)}</b>${esc(b)}</span>`).join('');
  $('#credit').textContent = `Sources: NASA/JPL-Caltech AVIRIS-NG L2 surface reflectance (ORNL DAAC); California DWR i15 crop mapping ${m.date.slice(0, 4)} (Land IQ); US Census Bureau. Crop model: ${modelName(L)}, out-of-fold. Flight line ${L.id}.`;
  blurb();
}
function blurb() {
  const el = $('#blurb'), v = S.views[S.view];
  el.classList.add('gone');
  clearTimeout(blurb.t); blurb.t = setTimeout(() => { el.textContent = v.note || ''; el.classList.remove('gone'); }, 260);
}
function legend() {
  const el = $('#legend'), v = S.views[S.view], L = S.L; if (!v || !L) return;
  let h = `<div class="lg-head"><span class="lg-name">${esc(v.name)}</span>${v.hyper ? '<span class="lg-tag" title="Needs bands a few nanometres wide, so broadband satellites such as Sentinel-2 cannot make this view">Narrow band</span>' : ''}</div><div class="lg-formula">${esc(plain(v.formula))}</div>`;
  if (v.kind === 'index' || v.kind === 'deviation') {
    const lo = v.lo, hi = viewHi(v, L), ramp = rampFor(v, L), unit = v.unit || '';
    const stops = ramp.map(([t, col]) => `${col} ${((t - lo) / (hi - lo) * 100).toFixed(1)}%`).join(',');
    const fmt = t => Math.abs(t) >= 10 ? t.toFixed(0) : Math.abs(t) >= 1 ? t.toFixed(1) : t.toFixed(2).replace(/0$/, '');
    h += `<div class="lg-bar" style="background:linear-gradient(90deg,${stops})"></div><div class="lg-ticks"><span>${fmt(lo)}${unit}</span>`;
    const z = -lo / (hi - lo); if (z > 0.14 && z < 0.86) h += `<span style="left:${(z * 100).toFixed(1)}%">0</span>`;
    h += `<span class="hi" style="left:100%">${fmt(hi)}${unit}</span></div>`;
    if (v.mask) h += `<div class="lg-formula">Shown on ${esc(v.mask.replace(/ only/, ''))}</div>`;
  } else if (v.kind === 'crop') {
    const set = v.id === 'label' ? L.meta.crops : [...new Set(L.fields.map(f => f.vote).concat(L.meta.crops))].filter(Boolean).sort();
    h += `<div class="lg-cls">${set.map(cr => `<span><i style="background:${esc(cropColor(cr))}"></i>${esc(cropName(cr))}</span>`).join('')}</div>`;
  } else if (v.kind === 'agree') {
    h += `<div class="lg-cls"><span><i style="background:#d7dde2"></i>Agrees</span><span><i style="background:#d62728"></i>Disagrees</span></div>`;
    h += `<div class="lg-formula">${pct(L.meta.pixels_agree)} of ${num(L.meta.n_pixels)} pixels agree, and ${pct(L.meta.fields_correct)} of fields voted right</div>`;
  }
  const note = v.kind === 'crop' && v.id === 'pred' ? v.note.replace('the model', 'the ' + modelName(L)) : v.note || '';
  h += `${BANDS[S.view] ? '<canvas class="lg-ruler" aria-label="Where on the spectrum this view reads, against the bands of Sentinel-2"></canvas>' : ''}<div class="lg-note">${esc(note)}</div>`;
  el.innerHTML = h; el.hidden = false;
  const rc = el.querySelector('.lg-ruler'); if (!rc) return;
  const rw = rc.clientWidth || 280, dpr = Math.min(2, devicePixelRatio || 1);
  rc.width = Math.round(rw * dpr); rc.height = Math.round(54 * dpr);
  const c = rc.getContext('2d'); c.scale(dpr, dpr); drawRuler(c, 0, 0, rw, 54, S.view, 1);
}
function showCard(f, st, i) {
  const card = $('#card'), L = S.L, ok = f.vote === f.model_class;
  $('#cd-step').textContent = st ? `Field ${i + 1} of ${L.stops.length}` : 'The field you picked';
  const kind = $('#cd-kind'); kind.textContent = st ? (KIND[st.kind] || {}).name || st.kind : ''; kind.hidden = !st;
  $('#cd-name').textContent = cropName(f.model_class);
  $('#cd-verdict').innerHTML = (ok ? '<span class="pill ok">Called right</span>' : `<span class="pill bad">Called ${esc(cropName(f.vote).toLowerCase())}</span>`) + `<span class="share">${pct(f.vote_share)} average probability</span>`;
  const cv = $('#cd-spec'), dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth || 280, h = Math.round(w * 0.5);
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + 'px';
  const c = cv.getContext('2d'); c.scale(dpr, dpr); drawSpectrum(c, 0, 0, w, h, f, 1);
  $('#cd-keys').innerHTML = spectrumKeys(f).map(([col, t, d]) => `<span><i style="border-color:${esc(col)};border-top-style:${d || 'solid'}"></i>${esc(t)}</span>`).join('');
  const rows = [['Pixels', num(f.n_px)], ['Agreeing with the map', pct(f.frac_agree)], ['NDVI, median', f.ndvi_med == null ? '–' : f.ndvi_med.toFixed(2)],
    ['Mixed up with', f.main_confusion && f.main_confusion !== f.model_class ? cropName(f.main_confusion) : '–'], ['Likely reason', sentence(f.top_reason) || '–'], ['Field ID', f.field_uid]];
  $('#cd-stats').innerHTML = rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join('');
  card.hidden = false; $('#side').classList.add('carded'); requestAnimationFrame(() => card.classList.remove('fade'));
  $('#o-stop').textContent = st ? `${i + 1} of ${L.stops.length}` : '–';
}
function hideCard() { const card = $('#card'); card.classList.add('fade'); clearTimeout(hideCard.t); hideCard.t = setTimeout(() => { if (card.classList.contains('fade')) { card.hidden = true; $('#side').classList.remove('carded'); } }, 460); }   // the key grows back only once the card is gone
function syncControls() {
  const L = S.L;
  $('#b-play').textContent = S.paused ? 'Fly' : 'Pause';
  $('#o-speed').textContent = CFG.speeds[S.speedI] + ' m/s';
  $('#o-zoom').textContent = L ? (L.pxm / cruiseScale()).toFixed(1) + ' m' : '–';
  $('#sel-view').value = S.userView;
  if (L) $('#sel-line').value = L.id;
  $('#chk-stops').checked = S.stopsOn; $('#chk-auto').checked = S.autoView; $('#chk-outl').checked = S.outlines;
  $('#paused').hidden = !S.paused || FILM.on;
  if (L) $('#o-stop').textContent = F.stop >= 0 && (F.phase === 'approach' || F.phase === 'hold') ? `${F.stop + 1} of ${L.stops.length}` : `${L.stops.length} fields`;
}
/* the live parts: coordinates, progress, the locators */
function hudTick(now) {
  if (now - hudT < 90 || !S.L) return; hudT = now;
  const L = S.L, [lat, lon] = latLon(S.cam.x, S.cam.y);
  $('#coords').textContent = llText(lat, lon);
  const frac = clamp((S.cam.x - L.band.x0) / (L.band.x1 - L.band.x0), 0, 1);
  $('#progress i').style.width = (frac * 100).toFixed(2) + '%';
  const gone = (S.cam.x - L.band.x0) * L.pxm, total = (L.band.x1 - L.band.x0) * L.pxm;
  $('#plan-a').textContent = `${km(gone)} of ${km(total)}`;
  const st = F.next >= 0 && S.stopsOn ? L.stops[F.next] : null;
  $('#plan-b').textContent = F.phase === 'hold' || F.phase === 'approach' ? 'Over a field' : st ? `Next field in ${km(Math.max(0, st.cx - S.cam.x) * L.pxm)}` : 'No more fields';
  drawCA(); drawStrip(); drawNorth(); drawScale();
}
function latLon(x, y) {
  const L = S.L, k = L.view.corners, u = clamp(x / L.W, 0, 1), v = clamp(y / L.H, 0, 1);
  const lat = (1 - u) * (1 - v) * k[0][0] + u * (1 - v) * k[1][0] + u * v * k[2][0] + (1 - u) * v * k[3][0];
  const lon = (1 - u) * (1 - v) * k[0][1] + u * (1 - v) * k[1][1] + u * v * k[2][1] + (1 - u) * v * k[3][1];
  return [lat, lon];
}

/* ---- California seen at night: every flight line a light, this one glowing ---- */
const CA_BOX = { lon0: -124.55, lon1: -114.05, lat0: 32.45, lat1: 42.05 };
function caProjector(x, y, w, h, pad) {
  const latm = 37.3, kx = Math.cos(latm * Math.PI / 180), lonC = (CA_BOX.lon0 + CA_BOX.lon1) / 2, latC = (CA_BOX.lat0 + CA_BOX.lat1) / 2;
  const k = Math.min((w - 2 * pad) / ((CA_BOX.lon1 - CA_BOX.lon0) * kx), (h - 2 * pad) / (CA_BOX.lat1 - CA_BOX.lat0));
  return (lon, lat) => [x + w / 2 + (lon - lonC) * kx * k, y + h / 2 - (lat - latC) * k];
}
function paintCA(c, x, y, w, h, u, cur) {
  const P = caProjector(x, y, w, h, 10 * u), path = rings => { c.beginPath(); for (const r of rings) r.forEach(([lo, la], i) => { const p = P(lo, la); i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); }); };
  c.save();
  if (S.ca) {
    path(S.ca.state); c.closePath();
    const g = c.createLinearGradient(x, y, x + w, y + h); g.addColorStop(0, 'rgba(54,70,136,.95)'); g.addColorStop(1, 'rgba(26,35,78,.95)');
    c.fillStyle = g; c.fill();
    path(S.ca.counties); c.strokeStyle = 'rgba(200,215,255,.13)'; c.lineWidth = 0.7 * u; c.stroke();
    path(S.ca.state); c.closePath(); c.strokeStyle = 'rgba(210,222,255,.55)'; c.lineWidth = 1 * u; c.lineJoin = 'round'; c.stroke();
  }
  c.lineCap = 'round';
  for (const l of S.lines) {
    const m = S.metas[l.line_id]; if (!m || !m.track || (cur && l.line_id === cur.id)) continue;
    const a = P(m.track[0][2], m.track[0][1]), b = P(m.track[m.track.length - 1][2], m.track[m.track.length - 1][1]);
    c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.strokeStyle = 'rgba(243,246,255,.62)'; c.lineWidth = 2.2 * u; c.stroke();
  }
  if (cur) {
    const m = cur.view, a = P(m.track[0][2], m.track[0][1]), b = P(m.track[m.track.length - 1][2], m.track[m.track.length - 1][1]), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    const halo = c.createRadialGradient(mid[0], mid[1], 0, mid[0], mid[1], 18 * u); halo.addColorStop(0, 'rgba(76,157,255,.6)'); halo.addColorStop(1, 'rgba(76,157,255,0)');
    c.fillStyle = halo; c.beginPath(); c.arc(mid[0], mid[1], 18 * u, 0, 6.2832); c.fill();
    c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.strokeStyle = COL.select; c.lineWidth = 3 * u; c.stroke();
  }
  c.restore();
  return P;
}
function drawCAbase() {
  const cv = $('#ca'), dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight; if (!w || !h) return;
  const base = document.createElement('canvas'); base.width = Math.round(w * dpr); base.height = Math.round(h * dpr);
  const c = base.getContext('2d'); c.scale(dpr, dpr);
  drawCA.P = paintCA(c, 0, 0, w, h, 1, S.L); drawCA.base = base;
  cv.width = base.width; cv.height = base.height;
  c.font = `500 11.5px ${FONT.ui}`; c.fillStyle = COL.nebula; c.textAlign = 'left'; c.textBaseline = 'bottom';
  c.fillText(S.L.view.county ? S.L.view.county + ' County' : '', 10, h - 9);
}
function drawCA() {
  const cv = $('#ca'); if (!drawCA.base) return;
  const c = cv.getContext('2d'), dpr = cv.width / cv.clientWidth;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, cv.width, cv.height); c.drawImage(drawCA.base, 0, 0);
  const [lat, lon] = latLon(S.cam.x, S.cam.y), p = drawCA.P(lon, lat);
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.beginPath(); c.arc(p[0], p[1], 3.4, 0, 6.2832); c.fillStyle = '#fff'; c.fill(); c.lineWidth = 1.8; c.strokeStyle = COL.ion; c.stroke();
}
/* the whole flight line in the current view, the window on screen, and the fields along the way */
function drawStripBase() {
  const cv = $('#strip'), L = S.L, w = cv.clientWidth || 248, h = clamp(Math.round(w * L.H / L.W), 24, 64), dpr = Math.min(2, devicePixelRatio || 1);
  cv.style.height = h + 'px'; cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  drawStrip.key = null;
}
function drawStrip() {
  const cv = $('#strip'), L = S.L, c = cv.getContext('2d'), W = cv.width, H = cv.height; if (!W) return;
  const key = S.view + L.id + W, q = W / (cv.clientWidth || 248);
  if (drawStrip.key !== key && ready(L, S.view)) {
    const b = document.createElement('canvas'); b.width = W; b.height = H; const bc = b.getContext('2d');
    bc.imageSmoothingQuality = 'high'; bc.setTransform(W / L.W, 0, 0, H / L.H, 0, 0); drawPicture(bc, L, S.view);
    drawStrip.base = b; drawStrip.key = key;
  }
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
  c.save(); roundBox(c, 0, 0, W, H, 8 * q); c.clip();
  c.fillStyle = 'rgba(5,10,30,.6)'; c.fillRect(0, 0, W, H);
  if (drawStrip.base) c.drawImage(drawStrip.base, 0, 0);
  const kx = W / L.W, ky = H / L.H, ha = along() / 2 / S.cam.s, hc = across() / 2 / S.cam.s;
  const x0 = (S.cam.x - ha) * kx, x1 = (S.cam.x + ha) * kx, y0 = Math.max(0, (S.cam.y - hc) * ky), y1 = Math.min(H, (S.cam.y + hc) * ky);
  c.fillStyle = 'rgba(5,10,30,.5)'; c.fillRect(0, 0, x0, H); c.fillRect(x1, 0, W - x1, H);
  c.strokeStyle = '#fff'; c.lineWidth = 1.5 * q; c.strokeRect(x0, y0 + 0.75 * q, x1 - x0, Math.max(2, y1 - y0 - 1.5 * q));
  for (const [i, st] of L.stops.entries()) {
    const x = st.cx * kx, y = H - 6 * q, on = i === F.stop && (F.phase === 'approach' || F.phase === 'hold');
    c.beginPath(); c.arc(x, y, (on ? 3.6 : 2.8) * q, 0, 6.2832); c.fillStyle = on ? '#fff' : COL.ion; c.fill();
    c.lineWidth = 1.3 * q; c.strokeStyle = on ? COL.ion : 'rgba(5,10,30,.75)'; c.stroke();
  }
  c.restore();
}
/* north, wherever the flight puts it: the picture is turned so the aircraft flies up (or right) */
function northAngle() { const n = (S.L && S.L.view.north_deg) || 0; return (S.orient === 'h' ? n : n - 90) * Math.PI / 180; }
function paintNorth(c, cx, cy, r, u) {
  c.save(); c.translate(cx, cy); c.rotate(northAngle());
  const nw = r * 0.34;
  c.beginPath(); c.moveTo(0, -r); c.lineTo(nw, 0); c.lineTo(-nw, 0); c.closePath(); c.fillStyle = COL.star; c.fill();
  c.beginPath(); c.moveTo(0, r); c.lineTo(nw, 0); c.lineTo(-nw, 0); c.closePath(); c.fillStyle = 'rgba(168,178,214,.45)'; c.fill();
  c.font = `500 ${Math.round(r * 0.8)}px ${FONT.ui}`; c.fillStyle = COL.star; c.textAlign = 'center'; c.textBaseline = 'middle';
  c.translate(0, -r - r * 0.6); c.rotate(-northAngle()); c.fillText('N', 0, 1);
  c.restore();
}
function drawNorth() {
  const cv = $('#north'), dpr = Math.min(2, devicePixelRatio || 1), s = 40;
  if (cv.width !== s * dpr) { cv.width = s * dpr; cv.height = s * dpr; }
  const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, s, s);
  paintNorth(c, s / 2, s / 2 + 1, 10, 1);
}
/* a scale bar in the usual cartographic form, sized to a round distance */
function paintScale(c, x, y, maxW, u, right) {
  const mpp = S.L.pxm / S.cam.s, nice = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000];
  let d = nice[0]; for (const n of nice) if (n / mpp <= maxW) d = n;
  const w = d / mpp, h = 5 * u; if (right) x -= w;
  c.save();
  c.fillStyle = 'rgba(5,10,30,.4)'; c.fillRect(x, y, w, h);
  c.fillStyle = COL.star; for (let i = 0; i < 4; i += 2) c.fillRect(x + w * i / 4, y, w / 4, h);
  c.strokeStyle = 'rgba(243,246,255,.9)'; c.lineWidth = Math.max(1, u); c.strokeRect(x, y, w, h);
  c.font = `500 ${11.5 * u}px ${FONT.ui}`; c.fillStyle = COL.star; c.textBaseline = 'bottom';
  c.textAlign = 'left'; c.fillText('0', x, y - 4 * u);
  c.textAlign = 'right'; c.fillText(d >= 1000 ? d / 1000 + ' km' : d + ' m', x + w, y - 4 * u);
  c.restore();
}
function drawScale() {
  const cv = $('#scale'), dpr = Math.min(2, devicePixelRatio || 1), W = 180, H = 34;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  paintScale(c, W - 2, 23, 170, 1, true);
}

/* ---- layout and input ---- */
function layout() {
  const W = innerWidth, H = innerHeight;
  if (!FILM.on) {
    S.vp = { x: 0, y: 0, w: W, h: H }; S.orient = W >= H * 0.95 ? 'h' : 'v';
    const side = W > 900 ? 340 : 0;
    const top = W < 2200 ? 124 : 72;                                                   // clear of the control bar, which wraps on narrower screens
    S.focus = { x: 0, y: top, w: W - side, h: H - top - Math.min(260, H * 0.28) };
  }
  if (S.L) clampCam();
}
function resizeCanvas() {
  const cv = $('#view'), dpr = FILM.on ? 1 : Math.min(CFG.maxDpr, devicePixelRatio || 1);
  const w = Math.round((FILM.on ? FILM.W : innerWidth) * dpr), h = Math.round((FILM.on ? FILM.H : innerHeight) * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return dpr;
}
function draw() {
  const dpr = resizeCanvas(), c = $('#view').getContext('2d'), t = performance.now() / 1000;
  if (!S.L) { c.setTransform(1, 0, 0, 1, 0, 0); drawSky(c, c.canvas.width, c.canvas.height, 1, t); return; }
  renderMap(c, S.vp, dpr);
  if (S.fade > 0) { c.setTransform(1, 0, 0, 1, 0, 0); drawSky(c, c.canvas.width, c.canvas.height, S.fade, t); }          // between flights, the sky
}
function wake() {
  document.body.classList.remove('idle'); clearTimeout(idleTimer);
  idleTimer = setTimeout(() => { if (!document.querySelector('#bar:hover') && !document.activeElement.closest('#bar')) document.body.classList.add('idle'); }, CFG.idleMs);
}
function fieldAt(px, py) {
  const L = S.L; if (!L) return null;
  const hc = fieldAt.c || (fieldAt.c = document.createElement('canvas').getContext('2d'));
  for (const f of L.fields) { const b = f.bb; if (px < b[0] || px > b[2] || py < b[1] || py > b[3]) continue; if (hc.isPointInPath(f.path, px, py)) return f; }
  return null;
}
function setPaused(p) {
  S.paused = p;
  if (!p && S.sel && !S.selStop) { S.sel = null; hideCard(); }                       // a field looked at by hand: fly on
  syncControls();
}
function goStop(i) {
  const L = S.L; if (!L || !L.stops.length) return;
  i = (i + L.stops.length) % L.stops.length; S.paused = false;
  beginStop(i, true); syncControls();
}
function speed(d) { S.speedI = clamp(S.speedI + d, 0, CFG.speeds.length - 1); syncControls(); }
function zoom(d) { S.zoomI = clamp(S.zoomI + d, 0, CFG.zooms.length - 1); syncControls(); }
function viewStep(d) { const i = S.order.indexOf(S.userView); setView(S.order[(i + d + S.order.length) % S.order.length]); }
function nextLine(d = 1) {
  const i = S.lines.findIndex(l => l.line_id === S.L.id); S.paused = false;
  const nxt = S.lines[(i + d + S.lines.length) % S.lines.length];
  F.phase = 'fadeout'; F.t = 0; fadeTo = nxt.line_id;
  hideCard();
}
function bindInput() {
  const sel = $('#sel-view');
  sel.innerHTML = GROUPS.map(([g, ids]) => `<optgroup label="${esc(g)}">${ids.filter(id => S.views[id]).map(id => `<option value="${id}">${esc(S.views[id].name)}</option>`).join('')}</optgroup>`).join('');
  sel.addEventListener('change', () => { setView(sel.value); sel.blur(); });
  const ls = $('#sel-line');
  ls.innerHTML = S.lines.map((l, i) => { const m = S.metas[l.line_id]; return `<option value="${l.line_id}">${i + 1}. ${fmtDate(l.date)}, ${esc(m && m.county ? m.county : '')}</option>`; }).join('');
  ls.addEventListener('change', () => { fadeTo = ls.value; ls.blur(); S.paused = false; F.phase = 'fadeout'; F.t = 0; hideCard(); });
  $('#b-play').onclick = () => setPaused(!S.paused);
  $('#b-slow').onclick = () => speed(-1); $('#b-fast').onclick = () => speed(1);
  $('#b-out').onclick = () => zoom(-1); $('#b-in').onclick = () => zoom(1);
  $('#b-prev').onclick = () => goStop((F.phase === 'hold' || F.phase === 'approach' ? F.stop : F.next) - 1);
  $('#b-next').onclick = () => goStop(F.phase === 'hold' || F.phase === 'approach' ? F.stop + 1 : Math.max(0, F.next));
  $('#chk-stops').onchange = e => { S.stopsOn = e.target.checked; };
  $('#chk-auto').onchange = e => { S.autoView = e.target.checked; };
  $('#chk-outl').onchange = e => { S.outlines = e.target.checked; };
  $('#sel-after').onchange = e => { S.after = e.target.value; };
  $('#b-full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {});
  addEventListener('keydown', e => {
    if (e.target.closest('select, input') || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key; wake();
    if (k === ' ') { e.preventDefault(); setPaused(!S.paused); }
    else if (k === 'ArrowRight') speed(1); else if (k === 'ArrowLeft') speed(-1);
    else if (k === 'ArrowUp') { e.preventDefault(); zoom(1); } else if (k === 'ArrowDown') { e.preventDefault(); zoom(-1); }
    else if (/^[0-9]$/.test(k)) { const i = (Number(k) + 9) % 10; if (S.order[i]) setView(S.order[i]); }
    else if (k === ']') viewStep(1); else if (k === '[') viewStep(-1);
    else if (k === 's' || k === 'S') e.shiftKey ? $('#b-prev').onclick() : $('#b-next').onclick();
    else if (k === 'l' || k === 'L') nextLine(e.shiftKey ? -1 : 1);
    else if (k === 'o' || k === 'O') { S.outlines = !S.outlines; syncControls(); }
    else if (k === 'h' || k === 'H') document.body.classList.toggle('nohud');
    else if (k === 'f' || k === 'F') $('#b-full').onclick();
    else if (k === 'Escape' && !$('#card').hidden) { if (F.phase === 'hold' || F.phase === 'approach') { S.paused = false; beginDepart(); } else { hideCard(); S.sel = null; } syncControls(); }
  });
  const cv = $('#view'); let down = null;
  addEventListener('mousemove', wake); addEventListener('pointerdown', wake);
  cv.addEventListener('pointerdown', e => { down = { x: e.clientX, y: e.clientY, cam: { ...S.cam }, t: performance.now(), moved: false }; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', e => {
    if (!S.L) return;
    if (down) {
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (!down.moved && Math.hypot(dx, dy) > 5) { down.moved = true; down.phase = F.phase; F.phase = 'drag'; }
      if (down.moved) { const c = S.cam; if (S.orient === 'h') { c.x = down.cam.x - dx / c.s; c.y = down.cam.y - dy / c.s; } else { c.x = down.cam.x + dy / c.s; c.y = down.cam.y - dx / c.s; } clampCam(); }
      return;
    }
    const [px, py] = toPicture(e.clientX, e.clientY, S.vp), f = fieldAt(px, py), tip = $('#tip');
    S.hov = f;
    if (f) {
      tip.hidden = false; tip.style.left = Math.min(e.clientX + 16, innerWidth - 290) + 'px'; tip.style.top = Math.min(e.clientY + 16, innerHeight - 90) + 'px';
      tip.innerHTML = `<b>${esc(cropName(f.model_class))}</b>Model: ${esc(cropName(f.vote).toLowerCase())}, ${pct(f.frac_agree)} of pixels agree`;
    } else tip.hidden = true;
  });
  const up = e => {
    if (!down) return;
    if (down.moved) {                                                     // after a drag, cruise on from where the user left us
      F.phase = 'cruise'; F.lock = 0; F.card = null; S.sel = null; S.selStop = null; hideCard(); F.next = nextStopIndex(S.L.stops.findIndex(s => s.cx > S.cam.x + 2));
    } else if (performance.now() - down.t < 500) {
      const [px, py] = toPicture(e.clientX, e.clientY, S.vp), f = fieldAt(px, py);
      if (f) { S.sel = f; S.selStop = null; showCard(f, null, -1); setPaused(true); }
      else if (!$('#card').hidden && F.phase !== 'hold') { hideCard(); S.sel = null; }
    }
    down = null;
  };
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  cv.addEventListener('pointerleave', () => { S.hov = null; $('#tip').hidden = true; });
  cv.addEventListener('wheel', e => { e.preventDefault(); zoom(e.deltaY < 0 ? 1 : -1); }, { passive: false });
  const strip = $('#strip');
  const jump = e => { const r = strip.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * S.L.W; S.cam.x = x; F.phase = 'cruise'; F.lock = 0; F.card = null; S.sel = null; S.selStop = null; hideCard(); F.next = nextStopIndex(S.L.stops.findIndex(s => s.cx > x + 2)); clampCam(); };
  strip.addEventListener('pointerdown', e => { strip.setPointerCapture(e.pointerId); jump(e); });
  strip.addEventListener('pointermove', e => { if (e.buttons) jump(e); });
  addEventListener('resize', () => { layout(); if (S.L) { drawCAbase(); drawStripBase(); legend(); } });
}

/* ---- start ---- */
async function loadFonts() {
  try { await Promise.race([Promise.all(['300 40px "Jost"', '400 20px "Jost"', '500 20px "Jost"', '600 20px "Jost"'].map(f => document.fonts.load(f))), new Promise(r => setTimeout(r, 4000))]); } catch (e) { /* system fonts then */ }
}
async function boot() {
  const [lines, views, crops, lib, ca] = await Promise.all(['data/lines.json', 'data/views.json', 'data/crops.json', 'data/library.json', 'geo/california.json'].map(getJSON));
  S.lines = lines; S.crops = crops; S.lib = lib; S.ca = ca; buildViews(views);
  await Promise.all(lines.map(l => getJSON(`data/${l.line_id}/view.json`).then(v => { S.metas[l.line_id] = v; }).catch(() => {})));
  S.lines = lines.filter(l => S.metas[l.line_id]);   // only the flight lines whose data is here (a fresh clone carries one)
  S.filmLines = await getJSON('data/film_lines.json').catch(() => []);   // lines made for films only (17_film_layers.py)
  await loadFonts();
}
let last = 0;
function frame(now) {
  const dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
  if (!FILM.on) { step(dt); draw(); hudTick(now); }
  requestAnimationFrame(frame);
}
const booted = boot();
if (!/[?&]film\b/.test(location.search)) {
  layout(); status('Loading flight lines'); requestAnimationFrame(frame);
  if (/Chrome\//.test(navigator.userAgent) && !/[?&]flat\b/.test(location.search)) document.body.classList.add('refract');
  booted.then(async () => {
    bindInput(); layout();
    const want = location.hash.slice(1), first = S.lines.find(l => l.line_id === want) || S.lines.find(l => l.line_id === 'ang20180922t200321') || S.lines[0];
    await openLine(first.line_id);
    wake();
  }).catch(err => { console.error(err); status('Could not load the flight data. Open this page through the local server: VS Code task 35, Open the flyover.'); });
}

/* =====================================================================================================
   Films: the same flight with its instruments drawn as liquid glass, one frame at a time on a fixed clock.
   ===================================================================================================== */
function filmLayout() {
  const u = FILM.u, W = FILM.W, H = FILM.H, m = Math.round(24 * u), fh = Math.round(236 * u), pad = Math.round(22 * u);
  const foot = { x: m, y: H - m - fh, w: W - 2 * m, h: fh, r: Math.round(28 * u) };
  const L = fh - 2 * pad, lx = foot.x + foot.w - pad - L, wx = lx - Math.round(14 * u) - L;
  const cardH = Math.round(252 * u), card = { x: m, y: foot.y - Math.round(16 * u) - cardH, w: W - 2 * m, h: cardH, r: Math.round(24 * u) };
  const chip = { x: m, y: m, w: Math.round(300 * u), h: Math.round(58 * u), r: Math.round(29 * u) };
  return { u, m, foot, pad, L, lx, wx, textW: wx - foot.x - pad - Math.round(18 * u), card, chip };
}
/* the key for a view, drawn once per view: name, formula, ramp or classes, and the band ruler */
function filmLegend(id) {
  const v = S.views[id], L = S.L, u = FILM.u, w = Math.round(372 * u), pad = 18 * u;
  const crops = v.kind === 'crop' ? (v.crops || (v.id === 'label' ? L.meta.crops : [...new Set(L.fields.map(f => f.vote).concat(L.meta.crops))].filter(Boolean).sort())) : [];
  const rid = rulerOf(v), rows = Math.ceil(crops.length / 2), ruler = rid ? 64 : 0;
  const body = v.kind === 'index' || v.kind === 'deviation' ? 48 + (v.mask ? 24 : 0) : v.kind === 'crop' ? 10 + rows * 25 : v.kind === 'agree' ? 60 : 0;
  const cv = document.createElement('canvas'); cv.width = w; cv.height = Math.round((80 + body + ruler + 8) * u);
  const c = cv.getContext('2d'); c.textBaseline = 'alphabetic';
  c.fillStyle = COL.star; c.font = `500 ${Math.round(24 * u)}px ${FONT.ui}`; c.fillText(v.name, pad, 40 * u);
  if (v.hyper) {
    c.font = `500 ${Math.round(13 * u)}px ${FONT.ui}`; const t = 'Narrow band', tw = c.measureText(t).width + 22 * u, th = 26 * u, tx = w - pad - tw, ty = 19 * u;
    roundBox(c, tx, ty, tw, th, th / 2); c.fillStyle = 'rgba(76,157,255,.22)'; c.fill(); c.strokeStyle = 'rgba(76,157,255,.6)'; c.lineWidth = Math.max(1, u); c.stroke();
    c.fillStyle = '#d6e6ff'; c.textBaseline = 'middle'; c.fillText(t, tx + 11 * u, ty + th / 2 + 1 * u); c.textBaseline = 'alphabetic';
  }
  let fs = 15 * u; c.font = `400 ${fs}px ${FONT.ui}`;
  const formula = plain(v.formula);
  while (fs > 11 * u && c.measureText(formula).width > w - 2 * pad) { fs -= 0.5; c.font = `400 ${fs}px ${FONT.ui}`; }
  c.fillStyle = COL.nebula; c.fillText(formula, pad, 66 * u);
  let y = 80 * u;
  if (v.kind === 'index' || v.kind === 'deviation') {
    const lo = v.lo, hi = viewHi(v, L), ramp = rampFor(v, L), bw = w - 2 * pad, g = c.createLinearGradient(pad, 0, pad + bw, 0);
    for (const [t, col] of ramp) g.addColorStop(clamp((t - lo) / (hi - lo), 0, 1), col);
    roundBox(c, pad, y, bw, 12 * u, 6 * u); c.fillStyle = g; c.fill(); c.strokeStyle = 'rgba(255,255,255,.16)'; c.lineWidth = 1; c.stroke();
    const fmt = t => Math.abs(t) >= 10 ? t.toFixed(0) : Math.abs(t) >= 1 ? t.toFixed(1) : t.toFixed(2).replace(/0$/, '');
    c.fillStyle = COL.star; c.font = `400 ${Math.round(14 * u)}px ${FONT.ui}`;
    c.textAlign = 'left'; c.fillText(fmt(lo) + (v.unit || ''), pad, y + 34 * u);
    const z = -lo / (hi - lo); if (z > 0.14 && z < 0.86) { c.textAlign = 'center'; c.fillText('0', pad + bw * z, y + 34 * u); }
    c.textAlign = 'right'; c.fillText(fmt(hi) + (v.unit || ''), pad + bw, y + 34 * u); c.textAlign = 'left';
    y += 48 * u;
    if (v.mask) { c.fillStyle = COL.nebula; c.font = `400 ${Math.round(14 * u)}px ${FONT.ui}`; c.fillText('Shown on ' + v.mask.replace(/ only/, ''), pad, y + 8 * u); y += 24 * u; }
  } else if (v.kind === 'crop') {
    c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`;
    crops.forEach((cr, i) => {
      const x = pad + (i % 2) * (w / 2 - 8 * u), yy = y + 14 * u + Math.floor(i / 2) * 25 * u;
      roundBox(c, x, yy - 11 * u, 12 * u, 12 * u, 3 * u); c.fillStyle = cropColor(cr); c.fill();
      c.fillStyle = COL.star; c.fillText(cropName(cr), x + 20 * u, yy);
    });
    y += 10 * u + rows * 25 * u;
  } else if (v.kind === 'agree') {
    c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`;
    const keys = v.keys || [['#d7dde2', 'Agrees with the map'], ['#d62728', 'Disagrees']];
    let kf = 15 * u; c.font = `400 ${kf}px ${FONT.ui}`;
    while (kf > 11 * u && Math.max(...keys.map(k => c.measureText(k[1]).width)) > w / 2 - 36 * u) { kf -= 0.5; c.font = `400 ${kf}px ${FONT.ui}`; }
    keys.forEach(([col, t], i) => {
      const x = pad + i * (w / 2 - 8 * u); roundBox(c, x, y + 3 * u, 12 * u, 12 * u, 3 * u); c.fillStyle = col; c.fill(); c.fillStyle = COL.star; c.fillText(t, x + 20 * u, y + 14 * u);
    });
    const sum = v.summary || `${pct(L.meta.pixels_agree)} of pixels agree, ${pct(L.meta.fields_correct)} of fields voted right`;
    let sf = 13.5 * u; c.font = `400 ${sf}px ${FONT.ui}`;
    while (sf > 10 * u && c.measureText(sum).width > w - 2 * pad) { sf -= 0.5; c.font = `400 ${sf}px ${FONT.ui}`; }
    c.fillStyle = COL.nebula; c.fillText(sum, pad, y + 42 * u);
    y += 60 * u;
  }
  if (ruler) drawRuler(c, pad, y, w - 2 * pad, 58 * u, rid, u);
  return cv;
}
/* the top of a card: which stop this is, and a chip naming its kind */
function cardHead(c, noun, i, kind, u, pad) {
  const L = S.L, shown = F.allowed ? F.allowed.filter(k => k < L.stops.length) : null;
  const step = shown ? (shown.length === 1 ? noun : `${noun} ${shown.indexOf(i) + 1} of ${shown.length}`) : `${noun} ${i + 1} of ${L.stops.length}`;
  c.font = `400 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(step, pad, 40 * u);
  const sw = c.measureText(step).width;
  c.font = `500 ${Math.round(13 * u)}px ${FONT.ui}`; const kw = c.measureText(kind).width + 22 * u, kh = 26 * u, kx = pad + sw + 12 * u, ky = 21 * u;
  roundBox(c, kx, ky, kw, kh, kh / 2); c.fillStyle = 'rgba(255,255,255,.1)'; c.fill(); c.strokeStyle = 'rgba(255,255,255,.18)'; c.lineWidth = 1; c.stroke();
  c.fillStyle = COL.star; c.textBaseline = 'middle'; c.fillText(kind, kx + 11 * u, ky + kh / 2 + 1 * u); c.textBaseline = 'alphabetic';
}
/* the rest of a card's left side: a big name, what it is, a coloured verdict, a line of detail and three numbers */
function cardBody(c, o, u, pad, lw) {
  let ns = 46 * u; c.font = `400 ${ns}px ${FONT.ui}`;
  while (ns > 26 * u && c.measureText(o.title).width > lw - pad) { ns -= 1; c.font = `400 ${ns}px ${FONT.ui}`; }
  c.fillStyle = COL.star; c.fillText(o.title, pad - 2 * u, 90 * u);
  let ss = 15 * u; c.font = `400 ${ss}px ${FONT.ui}`; while (ss > 11 * u && c.measureText(o.sub).width > lw - pad) { ss -= 0.5; c.font = `400 ${ss}px ${FONT.ui}`; }
  c.fillStyle = COL.nebula; c.fillText(o.sub, pad, 115 * u);
  c.beginPath(); c.arc(pad + 6 * u, 149 * u, 6 * u, 0, 6.2832); c.fillStyle = o.col; c.fill();
  let vs = 22 * u; c.font = `500 ${vs}px ${FONT.ui}`; while (vs > 14 * u && c.measureText(o.verdict).width > lw - pad - 24 * u) { vs -= 0.5; c.font = `500 ${vs}px ${FONT.ui}`; }
  c.fillStyle = o.col; c.fillText(o.verdict, pad + 22 * u, 157 * u);
  let ds = 16 * u; c.font = `400 ${ds}px ${FONT.ui}`; while (ds > 11 * u && c.measureText(o.detail).width > lw - pad) { ds -= 0.5; c.font = `400 ${ds}px ${FONT.ui}`; }
  c.fillStyle = COL.nebula; c.fillText(o.detail, pad, 185 * u);
  let fs = 15 * u; const rowW = () => { c.font = `400 ${fs}px ${FONT.ui}`; return o.stats.reduce((a, [vv, kk]) => a + c.measureText(vv + ' ' + kk).width + 22 * u, 0); };
  while (fs > 11 * u && rowW() > lw - pad) fs -= 0.5;
  let x = pad; c.font = `400 ${fs}px ${FONT.ui}`;
  for (const [vv, kk] of o.stats) {
    c.fillStyle = COL.star; c.fillText(vv, x, 224 * u); x += c.measureText(vv + ' ').width;
    c.fillStyle = COL.nebula; c.fillText(kk, x, 224 * u); x += c.measureText(kk).width + 22 * u;
  }
}
/* a card's spectra, right of the text, with their key underneath */
function cardSpectra(c, f, u, W, H, pad, lw) {
  const sx = lw + 8 * u, sw2 = W - sx - pad;
  drawSpectrum(c, sx, 12 * u, sw2, H - 50 * u, f, u);
  const keys = spectrumKeys(f); let ks = 13 * u;
  const keysW = () => { c.font = `400 ${ks}px ${FONT.ui}`; return keys.reduce((a, k2) => a + c.measureText(k2[1]).width + 40 * u, 0); };
  while (ks > 9.5 * u && keysW() > sw2 - 30 * u) ks -= 0.5;
  let kx2 = sx + 32 * u; const ky2 = H - 16 * u;
  for (const [col, t, d] of keys) {
    c.strokeStyle = col; c.lineWidth = 2 * u; c.lineCap = 'round'; c.setLineDash(d === 'dashed' ? [5 * u, 3.5 * u] : d === 'dotted' ? [1.6 * u, 3 * u] : []);
    c.beginPath(); c.moveTo(kx2, ky2 - 5 * u); c.lineTo(kx2 + 18 * u, ky2 - 5 * u); c.stroke(); c.setLineDash([]);
    c.fillStyle = COL.nebula; c.fillText(t, kx2 + 24 * u, ky2); kx2 += c.measureText(t).width + 40 * u;
  }
}
const GOLD = '#ffc857';
/* a field whose crop changed between two flights: both years' crop maps, the model's call and both spectra */
function filmCardChange(f, st, i) {
  const u = FILM.u, b = FILM.lay.card, W = b.w, H = b.h, pad = 22 * u, lw = W * 0.4, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const c = cv.getContext('2d'); c.textBaseline = 'alphabetic';
  cardHead(c, 'Field', i, 'Changed crop', u, pad);
  const ok = st.vote22 === st.crop22, nd = v => v == null ? '–' : v.toFixed(2);
  cardBody(c, {
    title: cropName(st.crop18), sub: `on the ${st.year18} crop map`, col: GOLD, verdict: `${cropName(st.crop22)} in ${st.year22}`,
    detail: `Model in ${st.year22}: ${ok ? 'called right' : 'called ' + cropName(st.vote22).toLowerCase()}, ${pct(st.share22)} average probability`,
    stats: [[nd(st.ndvi18), `NDVI ${st.year18}`], [nd(st.ndvi22), `NDVI ${st.year22}`], [pct(st.agree22), 'agreeing']],
  }, u, pad, lw);
  cardSpectra(c, {
    series: [{ q: [null, st.spec18, null], c: COL.nebula, dash: [5, 3.5], w: 1.7 }, { q: [null, st.spec22, null], c: GOLD, w: 2 }],
    keys: [[COL.nebula, `This field, ${fmtDate(st.date18)}`, 'dashed'], [GOLD, `This field, ${fmtDate(st.date22)}`, '']],
  }, u, W, H, pad, lw);
  return cv;
}
/* a fire scar between or before two flights: when it burned, how the burn ratio changed and the spectra before and after */
function filmCardFire(f, st, i) {
  const u = FILM.u, b = FILM.lay.card, W = b.w, H = b.h, pad = 22 * u, lw = W * 0.4, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const c = cv.getContext('2d'); c.textBaseline = 'alphabetic';
  cardHead(c, 'Fire scar', i, f.between ? 'Burned between the flights' : 'Burned before both flights', u, pad);
  const d = f.dnbr_med, grew = !f.between && d <= -0.03;
  const col = f.between ? COL.flare : grew ? COL.leaf : COL.select;
  const verdict = f.between ? `Burn ratio fell ${d.toFixed(2)}` : grew ? `Burn ratio rose ${(-d).toFixed(2)} as plants grew back` : `Burn ratio about the same (${d >= 0 ? '−' : '+'}${Math.abs(d).toFixed(2)})`;
  const mb = Math.round(Math.abs(f.months_before)), ma = Math.round(f.months_after);
  cardBody(c, {
    title: f.name, sub: `Started ${fmtDate(f.started, true)}, ${num(f.acres)} acres mapped`, col, verdict,   // CAL FIRE's perimeter, not the incident report
    detail: f.between ? `Flown ${mb} months before it started and ${ma} months after` : `Flown ${mb} and ${ma} months after it started`,
    stats: [f.between ? [pct(f.burned), 'burned'] : [pct(f.regrowth), 'growing back'],
            [`${f.ndvi_before.toFixed(2)} → ${f.ndvi_after.toFixed(2)}`, 'NDVI'], [`${f.km2_in_view}`, 'km² in view']],
  }, u, pad, lw);
  const after = f.between ? COL.flare : COL.leaf;
  cardSpectra(c, {
    series: [{ q: [null, f.spec_before, null], c: COL.nebula, dash: [5, 3.5], w: 1.7 }, { q: [null, f.spec_after, null], c: after, w: 2 }],
    keys: [[COL.nebula, (f.between ? 'Before, ' : '') + fmtDate(f.date_before), 'dashed'], [after, (f.between ? 'After, ' : '') + fmtDate(f.date_after), '']],
  }, u, W, H, pad, lw);
  return cv;
}
/* a fire front seen as it burned: how much glowed and how brightly, and its spectrum beside the forest's */
function filmCardFront(f, st, i) {
  const u = FILM.u, b = FILM.lay.card, W = b.w, H = b.h, pad = 22 * u, lw = W * 0.4, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const c = cv.getContext('2d'); c.textBaseline = 'alphabetic';
  cardHead(c, 'Fire front', i, `Burning at ${f.time_local} ${f.tz}`, u, pad);
  cardBody(c, {
    title: f.name, sub: `Started ${fmtDate(f.started, true)}, ${f.days_in} days before the flight`, col: COL.flare,
    verdict: `${f.hot_ha.toFixed(1)} ha glowing through the smoke`,
    detail: `Apparent reflectance up to ${f.peak_2430.toFixed(1)} at 2,430 nm: more than sunlight can give`,
    stats: [[`${f.extent_km}`, 'km across'], [`${num(f.acres)}`, 'acres burned by October']],
  }, u, pad, lw);
  cardSpectra(c, {
    series: [{ q: [null, f.spec_forest, null], c: COL.leaf, dash: [5, 3.5], w: 1.7 }, { q: [null, f.spec_fire, null], c: COL.flare, w: 2 }],
    keys: [[COL.leaf, 'Forest within 300 m', 'dashed'], [COL.flare, 'Glowing pixels', '']],
  }, u, W, H, pad, lw);
  return cv;
}
/* the field card in a film: what the crop map says, what the model called it, and the spectra */
function filmCard(f, st, i) {
  if (st.kind === 'change') return filmCardChange(f, st, i);
  if (st.kind === 'fire') return filmCardFire(f, st, i);
  if (st.kind === 'front') return filmCardFront(f, st, i);
  const u = FILM.u, b = FILM.lay.card, W = b.w, H = b.h, pad = 22 * u, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const c = cv.getContext('2d'), L = S.L, ok = f.vote === f.model_class, lw = W * 0.4;
  c.textBaseline = 'alphabetic';
  const shown = F.allowed ? F.allowed.filter(k => k < L.stops.length) : null;          // a film counts only the stops it makes
  const step = shown ? `Field ${shown.indexOf(i) + 1} of ${shown.length}` : `Field ${i + 1} of ${L.stops.length}`, kind = (KIND[st.kind] || {}).name || st.kind;
  c.font = `400 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(step, pad, 40 * u);
  const sw = c.measureText(step).width;
  c.font = `500 ${Math.round(13 * u)}px ${FONT.ui}`; const kw = c.measureText(kind).width + 22 * u, kh = 26 * u, kx = pad + sw + 12 * u, ky = 21 * u;
  roundBox(c, kx, ky, kw, kh, kh / 2); c.fillStyle = 'rgba(255,255,255,.1)'; c.fill(); c.strokeStyle = 'rgba(255,255,255,.18)'; c.lineWidth = 1; c.stroke();
  c.fillStyle = COL.star; c.textBaseline = 'middle'; c.fillText(kind, kx + 11 * u, ky + kh / 2 + 1 * u); c.textBaseline = 'alphabetic';
  let ns = 46 * u; const nm = cropName(f.model_class); c.font = `400 ${ns}px ${FONT.ui}`;
  while (ns > 26 * u && c.measureText(nm).width > lw - pad) { ns -= 1; c.font = `400 ${ns}px ${FONT.ui}`; }
  c.fillStyle = COL.star; c.fillText(nm, pad - 2 * u, 90 * u);
  c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText('on the crop map', pad, 115 * u);
  const vcol = ok ? COL.leaf : COL.flare, vt = ok ? 'Called right' : 'Called ' + cropName(f.vote).toLowerCase();
  c.beginPath(); c.arc(pad + 6 * u, 149 * u, 6 * u, 0, 6.2832); c.fillStyle = vcol; c.fill();
  let vs = 22 * u; c.font = `500 ${vs}px ${FONT.ui}`; while (vs > 15 * u && c.measureText(vt).width > lw - pad - 24 * u) { vs -= 0.5; c.font = `500 ${vs}px ${FONT.ui}`; }
  c.fillStyle = vcol; c.fillText(vt, pad + 22 * u, 157 * u);
  c.font = `400 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(`${pct(f.vote_share)} average probability, ${modelName(L)}`, pad, 185 * u);
  let x = pad; c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`;
  for (const [vv, kk] of [[num(f.n_px), 'pixels'], [pct(f.frac_agree), 'agreeing'], [f.ndvi_med == null ? '–' : f.ndvi_med.toFixed(2), 'NDVI']]) {
    c.fillStyle = COL.star; c.fillText(vv, x, 224 * u); x += c.measureText(vv + ' ').width;
    c.fillStyle = COL.nebula; c.fillText(kk, x, 224 * u); x += c.measureText(kk).width + 22 * u;
  }
  const sx = lw + 8 * u, sw2 = W - sx - pad;
  drawSpectrum(c, sx, 12 * u, sw2, H - 50 * u, f, u);
  const keys = spectrumKeys(f); let ks = 13 * u;
  const keysW = () => { c.font = `400 ${ks}px ${FONT.ui}`; return keys.reduce((a, k2) => a + c.measureText(k2[1]).width + 40 * u, 0); };
  while (ks > 9.5 * u && keysW() > sw2 - 30 * u) ks -= 0.5;
  let kx2 = sx + 32 * u; const ky2 = H - 16 * u;
  for (const [col, t, d] of keys) {
    c.strokeStyle = col; c.lineWidth = 2 * u; c.lineCap = 'round'; c.setLineDash(d === 'dashed' ? [5 * u, 3.5 * u] : d === 'dotted' ? [1.6 * u, 3 * u] : []);
    c.beginPath(); c.moveTo(kx2, ky2 - 5 * u); c.lineTo(kx2 + 18 * u, ky2 - 5 * u); c.stroke(); c.setLineDash([]);
    c.fillStyle = COL.nebula; c.fillText(t, kx2 + 24 * u, ky2); kx2 += c.measureText(t).width + 40 * u;
  }
  return cv;
}
/* what never changes in the footer: the product, the title, the sources, California and the line itself */
function filmFooterStatic() {
  const lay = FILM.lay, u = lay.u, f = lay.foot, cv = document.createElement('canvas'); cv.width = f.w; cv.height = f.h;
  const c = cv.getContext('2d'), L = S.L, x = lay.pad, tw = lay.textW;
  c.textBaseline = 'alphabetic';
  c.save(); c.translate(x, 20 * u); markIcon(c, 24 * u); c.restore();
  c.font = `500 ${Math.round(18 * u)}px ${FONT.ui}`; c.fillStyle = COL.star; c.fillText('AVIRIS Flyover', x + 34 * u, 39 * u);
  let ts = Math.round(60 * u); c.font = `300 ${ts}px ${FONT.ui}`;
  while (ts > 30 * u && c.measureText(FILM.title).width > tw) { ts--; c.font = `300 ${ts}px ${FONT.ui}`; }
  c.fillStyle = COL.star; c.fillText(FILM.title, x - ts * 0.02, 100 * u);
  const src = FILM.source || `NASA/JPL-Caltech AVIRIS-NG; California DWR i15 crop map ${L.meta.date.slice(0, 4)} (Land IQ)`;
  let cs = 15 * u; c.font = `400 ${cs}px ${FONT.ui}`; while (cs > 10 * u && c.measureText(src).width > tw) { cs -= 0.5; c.font = `400 ${cs}px ${FONT.ui}`; }
  c.fillStyle = COL.nebula; c.fillText(src, x, f.h - 22 * u);
  const ly = lay.pad, wx = lay.wx - f.x, lx = lay.lx - f.x, Lb = lay.L;
  for (const bx of [wx, lx]) { roundBox(c, bx, ly, Lb, Lb, 16 * u); c.fillStyle = 'rgba(5,10,30,.42)'; c.fill(); c.strokeStyle = 'rgba(255,255,255,.1)'; c.lineWidth = 1; c.stroke(); }
  c.save(); roundBox(c, wx, ly, Lb, Lb, 16 * u); c.clip(); FILM.caP = paintCA(c, wx, ly, Lb, Lb, Lb / 196, L); c.restore();
  c.save(); roundBox(c, lx, ly, Lb, Lb, 16 * u); c.clip();
  const pw = L.band.x1 - L.band.x0, vert = S.orient === 'v', long = Lb * 0.88, k = long / pw, short = L.H * k;
  const ox = vert ? lx + (Lb - short) / 2 : lx + (Lb - long) / 2, oy = vert ? ly + (Lb - long) / 2 : ly + (Lb - short) / 2;
  FILM.loc = { k, ox: ox + f.x, oy: oy + f.y, vert, long, short };
  c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
  if (vert) c.setTransform(0, -k, k, 0, ox, oy + long + L.band.x0 * k); else c.setTransform(k, 0, 0, k, ox - L.band.x0 * k, oy);
  drawPicture(c, L, 'true');
  c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = 'rgba(5,10,30,.22)'; c.fillRect(lx, ly, Lb, Lb);
  c.restore();
  return cv;
}
/* what changes: where we are, what we're looking at, the plane over California and the route flown */
function filmLiveFooter(c) {
  const lay = FILM.lay, u = lay.u, f = lay.foot, L = S.L, [lat, lon] = latLon(S.cam.x, S.cam.y), x = f.x + lay.pad;
  c.save(); c.textBaseline = 'alphabetic'; c.textAlign = 'left';
  c.font = `400 ${Math.round(19 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula;
  const v = S.views[S.prevView && S.wipe < 0.5 ? S.prevView : S.view];
  const when = `${fmtDate(v.date || L.meta.date, true)}, ${(v.time_utc || L.view.time_utc || '').slice(0, 5)} UTC`; c.fillText(when, x, f.y + 140 * u);
  c.fillStyle = COL.star; fillTab(c, llText(lat, lon), x + c.measureText(when).width + 24 * u, f.y + 140 * u);
  const meta = [['View', v.name], ['Pixel', L.pxm.toFixed(1) + ' m'], ['Bands', '425'], [L.meta.count_label || 'Fields', num(L.meta.n_fields)]];
  let ms = 17 * u;
  const width = s => { let w = 0; for (const [a, b] of meta) { c.font = `400 ${s}px ${FONT.ui}`; w += c.measureText(a + ' ').width; c.font = `500 ${s}px ${FONT.ui}`; w += c.measureText(b).width + 24 * u; } return w; };
  while (ms > 12 * u && width(ms) > lay.textW) ms -= 0.5;
  let mx = x;
  for (const [a, b] of meta) {
    c.font = `400 ${ms}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(a, mx, f.y + 176 * u); mx += c.measureText(a + ' ').width;
    c.font = `500 ${ms}px ${FONT.ui}`; c.fillStyle = COL.star; c.fillText(b, mx, f.y + 176 * u); mx += c.measureText(b).width + 24 * u;
  }
  const p = FILM.caP(lon, lat);
  c.beginPath(); c.arc(p[0] + f.x, p[1] + f.y, 4 * u, 0, 6.2832); c.fillStyle = '#fff'; c.fill(); c.lineWidth = 2 * u; c.strokeStyle = COL.ion; c.stroke();
  const o = FILM.loc, at = xx => o.vert ? [o.ox + o.short / 2, o.oy + o.long - (xx - L.band.x0) * o.k] : [o.ox + (xx - L.band.x0) * o.k, o.oy + o.short / 2];
  const a = at(FILM.x0), b = at(S.cam.x);
  c.lineCap = 'round'; c.strokeStyle = COL.select; c.lineWidth = 3 * u; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke();
  const ha = along() / 2 / S.cam.s * o.k, hc = Math.min(across() / 2 / S.cam.s, L.H / 2) * o.k;
  const bw = o.vert ? hc * 2 : ha * 2, bh = o.vert ? ha * 2 : hc * 2, bx = o.vert ? o.ox + S.cam.y * o.k : b[0], by = o.vert ? b[1] : o.oy + S.cam.y * o.k;
  c.strokeStyle = 'rgba(5,10,30,.75)'; c.lineWidth = 3 * u; c.strokeRect(bx - bw / 2, by - bh / 2, bw, bh);
  c.strokeStyle = '#fff'; c.lineWidth = 1.5 * u; c.strokeRect(bx - bw / 2, by - bh / 2, bw, bh);
  c.restore();
}
/* the closing card: the last frame out of focus, night falling over it, and what was flown */
function filmEndCard(c, a, t) {
  if (a <= 0) return;
  const W = FILM.W, H = FILM.H, u = FILM.u, cx = W / 2, maxW = W - 140 * u, info = FILM.end;
  if (_gtmp.width < W || _gtmp.height < H) { _gtmp.width = Math.max(_gtmp.width, W); _gtmp.height = Math.max(_gtmp.height, H); }
  const t2 = _gtmp.getContext('2d'); t2.clearRect(0, 0, W, H); t2.drawImage(c.canvas, 0, 0);
  c.save(); c.globalAlpha = a; c.filter = `blur(${Math.round(26 * u)}px) saturate(1.4)`; c.drawImage(_gtmp, 0, 0, W, H, 0, 0, W, H); c.filter = 'none';
  c.fillStyle = 'rgba(8,12,32,.62)'; c.fillRect(0, 0, W, H); c.restore();
  drawSky(c, W, H, a * 0.5, t);
  c.save(); c.globalAlpha = a; c.textAlign = 'center'; c.textBaseline = 'alphabetic';
  const fit = (text, size, min, weight) => { let f = size; do { c.font = `${weight} ${f}px ${FONT.ui}`; if (c.measureText(text).width <= maxW || f <= min) break; f -= 1; } while (true); };
  let y = H / 2 - 170 * u;
  c.save(); c.translate(cx - 18 * u, y); markIcon(c, 36 * u); c.restore();
  y += 80 * u; fit('AVIRIS Flyover', Math.round(26 * u), 14, 500); c.fillStyle = COL.nebula; c.fillText('AVIRIS Flyover', cx, y);
  y += 96 * u; fit(info.title, Math.round(92 * u), Math.round(36 * u), 300); c.fillStyle = COL.star; c.fillText(info.title, cx, y);
  y += 30 * u; roundBox(c, cx - 150 * u, y, 300 * u, 4 * u, 2 * u); c.fillStyle = spectrumStops(c.createLinearGradient(cx - 150 * u, 0, cx + 150 * u, 0), 400, 900); c.fill();
  y += 58 * u; fit(info.where, Math.round(28 * u), 14, 400); c.fillStyle = COL.star; c.fillText(info.where, cx, y);
  y += 46 * u; fit(info.meta, Math.round(23 * u), 12, 400); c.fillStyle = COL.nebula; c.fillText(info.meta, cx, y);
  if (info.meta2) { y += 36 * u; fit(info.meta2, Math.round(23 * u), 12, 400); c.fillText(info.meta2, cx, y); }
  y += 64 * u; fit(info.credit, Math.round(18 * u), 11, 400); c.fillStyle = COL.dust; c.fillText(info.credit, cx, y);
  c.restore();
}
/* the running score: fields the plane has passed so far, called right and wrong */
function filmScore(c, a = 1) {
  const lay = FILM.lay, u = lay.u, ch = lay.chip, x = ch.x, y = ch.y + ch.h + 12 * u, w = ch.w, h = 112 * u, pad = 18 * u;
  let n = 0, r = 0;
  for (const s of FILM.score) { if (s.x < FILM.x0) continue; if (s.x > S.cam.x) break; n++; if (s.ok) r++; }
  c.save(); c.globalAlpha = a;
  glassRect(c, x, y, w, h, 22 * u, { tint: 'rgba(12,18,44,.55)', blur: 18 * u });
  c.save(); c.textBaseline = 'alphabetic';
  c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.textAlign = 'left'; c.fillText(FILM.scoreTitle || 'Fields flown over', x + pad, y + 30 * u);
  c.font = `500 ${Math.round(17 * u)}px ${FONT.ui}`; c.fillStyle = COL.star; c.textAlign = 'right'; fillTab(c, num(n), x + w - pad, y + 30 * u);
  const row = (col, value, word, bx) => {
    c.beginPath(); c.arc(bx + 6 * u, y + 57 * u, 6 * u, 0, 6.2832); c.fillStyle = col; c.fill();
    c.textAlign = 'left'; c.font = `500 ${Math.round(24 * u)}px ${FONT.ui}`; c.fillStyle = COL.star; const vw = fillTab(c, num(value), bx + 20 * u, y + 66 * u);
    c.font = `400 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(word, bx + 26 * u + vw, y + 66 * u);
  };
  row(COL.leaf, r, 'right', x + pad); row(COL.flare, n - r, 'wrong', x + w / 2 + 4 * u);
  const bw = w - 2 * pad, by = y + 84 * u, bh = 6 * u;
  roundBox(c, x + pad, by, bw, bh, bh / 2); c.fillStyle = 'rgba(255,255,255,.12)'; c.fill();
  if (n) {
    c.save(); roundBox(c, x + pad, by, bw, bh, bh / 2); c.clip();
    c.fillStyle = COL.leaf; c.fillRect(x + pad, by, bw * r / n, bh);
    c.fillStyle = COL.flare; c.fillRect(x + pad + bw * r / n, by, bw * (n - r) / n, bh);
    c.restore();
  }
  c.restore(); c.restore();
}
/* the time-lapse's calendar: every flight date, the one on screen, and the patch's mean value up to it */
function filmTimeline(c, t) {
  const tl = FILM.timeline, lay = FILM.lay, u = lay.u, x = lay.m, w = FILM.W - 2 * lay.m, h = FILM.tlH, y = lay.foot.y - 16 * u - h, pad = 22 * u;
  const v = S.views[S.prevView && S.wipe < 0.5 ? S.prevView : S.view], cur = v.date || S.L.meta.date, water = v.id.startsWith('water');   // as the footer: the new date once its picture is half in
  const vals = water ? tl.water : tl.ndvi, col = water ? COL.ion : COL.leaf, label = water ? 'Mean leaf water' : 'Mean NDVI';
  const day = d => Date.UTC(+d.slice(0, 4), +d.slice(5, 7) - 1, +d.slice(8, 10)) / 864e5;
  const ds = tl.dates.map(day), d0 = Math.min(...ds) - 10, d1 = Math.max(...ds) + 10;
  let k = tl.dates.indexOf(cur); if (k < 0) k = 0;
  glassRect(c, x, y, w, h, 24 * u, { tint: 'rgba(12,18,44,.55)', blur: 20 * u });
  c.save(); c.textBaseline = 'alphabetic'; c.textAlign = 'left';
  c.font = `400 ${Math.round(15 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(`Flight ${k + 1} of ${tl.dates.length}`, x + pad, y + 36 * u);
  c.font = `400 ${Math.round(30 * u)}px ${FONT.ui}`; c.fillStyle = COL.star; c.fillText(fmtDate(cur, true), x + pad, y + 76 * u);
  c.font = `400 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = COL.nebula; c.fillText(label, x + pad, y + 112 * u);
  const lw2 = c.measureText(label + ' ').width; c.font = `500 ${Math.round(16 * u)}px ${FONT.ui}`; c.fillStyle = col; fillTab(c, vals[k].toFixed(2), x + pad + lw2, y + 112 * u);
  const px0 = x + 300 * u, px1 = x + w - pad, py0 = y + 22 * u, py1 = y + h - 40 * u;
  const X = d => px0 + (d - d0) / (d1 - d0) * (px1 - px0);
  let lo = Math.min(...vals), hi = Math.max(...vals); const padv = (hi - lo) * 0.18 + 0.02; lo -= padv; hi += padv;
  const Y = val => py1 - (val - lo) / (hi - lo) * (py1 - py0);
  c.fillStyle = 'rgba(255,255,255,.08)'; c.fillRect(px0, py1, px1 - px0, Math.max(1, u));
  c.font = `400 ${Math.round(12.5 * u)}px ${FONT.ui}`; c.textAlign = 'center';
  const y0 = +tl.dates[0].slice(0, 4);
  for (let m = 0; m < 24; m++) {
    const dd = Date.UTC(y0, m, 1) / 864e5; if (dd < d0 || dd > d1) continue;
    c.fillStyle = 'rgba(255,255,255,.12)'; c.fillRect(X(dd), py0, Math.max(1, u), py1 - py0);
    const nx = Date.UTC(y0, m + 1, 1) / 864e5, mid = (Math.max(dd, d0) + Math.min(nx, d1)) / 2;
    if (Math.min(nx, d1) - Math.max(dd, d0) > 14) { c.fillStyle = COL.dust; c.fillText(MON[m % 12], X(mid), py1 + 22 * u); }
  }
  c.lineJoin = 'round'; c.lineCap = 'round'; c.strokeStyle = col; c.lineWidth = 2.4 * u; c.beginPath();
  for (let j = 0; j <= k; j++) { const px = X(ds[j]), py = Y(vals[j]); j ? c.lineTo(px, py) : c.moveTo(px, py); }
  c.stroke();
  for (let j = 0; j < ds.length; j++) {
    c.beginPath(); c.arc(X(ds[j]), j <= k ? Y(vals[j]) : py1, (j === k ? 6 : j < k ? 3.6 : 3) * u, 0, 6.2832);
    if (j <= k) { c.fillStyle = col; c.fill(); } else { c.strokeStyle = 'rgba(243,246,255,.5)'; c.lineWidth = 1.4 * u; c.stroke(); }
  }
  c.beginPath(); c.arc(X(ds[k]), Y(vals[k]), 10 * u, 0, 6.2832); c.strokeStyle = 'rgba(243,246,255,.7)'; c.lineWidth = 1.5 * u; c.stroke();
  c.restore();
}
/* captions: one line of plain words above the footer while the plane cruises; they give way to the field card */
function filmCaption(c, t) {
  let cur = null, next = null;
  for (const q of FILM.captions) { if (q[0] <= t) cur = q; else { next = q; break; } }
  if (!cur || !cur[1]) return;
  const lay = FILM.lay, u = lay.u, card = F.card && F.lock > 0 ? smooth(clamp(F.lock / 0.5, 0, 1)) : 0;
  const a = smooth(clamp((t - cur[0]) / 0.5, 0, 1)) * (next ? smooth(clamp((next[0] - t) / 0.5, 0, 1)) : 1) * (1 - card);
  if (a <= 0.01) return;
  const maxW = FILM.W - 2 * lay.m - 48 * u; let fs = 24 * u;
  c.save(); c.font = `400 ${fs}px ${FONT.ui}`;
  while (fs > 15 * u && c.measureText(cur[1]).width > maxW) { fs -= 0.5; c.font = `400 ${fs}px ${FONT.ui}`; }
  const ph = 58 * u, pw = c.measureText(cur[1]).width + 48 * u, x = (FILM.W - pw) / 2, y = lay.foot.y - 16 * u - ph - (FILM.timeline ? FILM.tlH + 16 * u : 0);
  c.globalAlpha = a; glassRect(c, x, y, pw, ph, ph / 2, { tint: 'rgba(12,18,44,.55)', blur: 18 * u });
  c.fillStyle = COL.star; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(cur[1], FILM.W / 2, y + ph / 2 + 1 * u);
  c.restore();
}
/* Set up a film: o = { line, W, H, fps, seconds, speed (m/s), zoom, start (0-1 along the line), cues: [[t, view], ...],
   stops: [stop numbers, from 0] or 'none', hold (s), endCard (s), title, score (true: count fields called right),
   captions: [[t, text], ...] (text '' clears), end: { title, where, meta, meta2, credit },
   and for films that compare dates (17_film_layers.py): names: { view: name }, stopSet, score: '<year>' with
   scoreAt (s) and scoreTitle, band: '<year>' (frame the ground both years cover), transition: 'fade', wipe (s),
   timeline: true, source (the footer's credit line) } */
async function filmSetup(o) {
  await booted;
  FILM.on = true; document.body.classList.add('film');
  FILM.W = o.W || 1080; FILM.H = o.H || 1350; FILM.fps = o.fps || 30; FILM.u = Math.min(FILM.W, FILM.H) / 1080;
  FILM.lay = filmLayout();
  const lay = FILM.lay, u = FILM.u;
  S.vp = { x: 0, y: 0, w: FILM.W, h: FILM.H }; S.orient = FILM.W / FILM.H < 1.15 ? 'v' : 'h';
  S.focus = { x: lay.m, y: lay.m + 210 * u, w: FILM.W - 2 * lay.m, h: lay.card.y - 20 * u - (lay.m + 210 * u) };
  S.speedI = 0; CFG.speeds[0] = o.speed || 150; S.zoomI = 0; CFG.zooms[0] = o.zoom || 1;
  if (o.hold) CFG.holdS = o.hold;
  S.stopsOn = o.stops !== 'none'; S.autoView = o.autoView !== false; S.outlines = o.outlines !== false;
  S.userView = (o.cues && o.cues[0] && o.cues[0][1]) || 'true'; S.view = S.userView;
  const L = await loadLine(o.line); S.L = L;
  for (const [id, nm] of Object.entries(o.names || {})) if (S.views[id]) S.views[id] = { ...S.views[id], name: nm };
  if (o.stopSet) {                                                                          // another set of stops, e.g. fields that changed crop
    L.stops = ((L.view.stop_sets || {})[o.stopSet] || []).filter(s => L.byId.has(s.fidx)).map(s => ({ ...s })).sort((a, b) => a.x - b.x);
    for (const s of L.stops) { const b = L.byId.get(s.fidx).bb; s.cx = (b[0] + b[2]) / 2; s.cy = (b[1] + b[3]) / 2; }
  }
  if (o.band) {                                                                            // frame the ground both years cover
    const pb = (L.view.pairs || {})[o.band];
    if (pb && pb.band) { const { path, ...b } = pb.band; L.band = { ...L.band, ...b }; L.bandPath = path || null; }
  }
  const ids = new Set(['true', ...(o.cues || []).map(q => q[1]), ...L.stops.map(s => s.view || (KIND[s.kind] || {}).view).filter(Boolean)]);
  for (const id of [...ids]) if (S.views[id] && S.views[id].base) ids.add(S.views[id].base);
  await Promise.all([...ids].map(id => image(L, id)));
  F.allowed = Array.isArray(o.stops) ? o.stops : null;
  restartFlight();
  if (o.start != null) S.cam.x = L.band.x0 + (L.band.x1 - L.band.x0) * o.start;
  clampCam(); FILM.x0 = S.cam.x;
  F.next = nextStopIndex(L.stops.findIndex(s => s.cx > S.cam.x + 2));
  F.phase = 'cruise'; S.prevView = null; S.wipe = 1; S.fade = 0;
  FILM.title = o.title || `${L.view.county} County, California`;
  FILM.cues = (o.cues || []).slice(1).map(q => q.slice()); FILM.seconds = o.seconds || 60; FILM.endS = o.endCard ?? CFG.endCardS;
  FILM.frames = Math.round((FILM.seconds + FILM.endS) * FILM.fps); FILM.done = 0; FILM.ended = false; FILM.frozenAt = null;
  const [lat, lon] = latLon((L.band.x0 + L.band.x1) / 2, bandMid(L));
  FILM.end = o.end || { title: FILM.title, where: `${fmtDate(L.meta.date, true)}, ${Math.abs(lat).toFixed(2)}° N ${Math.abs(lon).toFixed(2)}° W`,
    meta: `425-band spectra at ${L.pxm.toFixed(1)} m, ${num(L.meta.n_fields)} mapped fields`, meta2: `${pct(L.meta.fields_correct)} of fields called right by the ${modelName(L)}`,
    credit: 'NASA/JPL-Caltech AVIRIS-NG, California DWR i15 crop map (Land IQ)' };
  FILM.score = !o.score ? null : typeof o.score === 'string' ? ((L.view.score_sets || {})[o.score] || []).slice().sort((a, b) => a.x - b.x)
    : L.fields.map(f => ({ x: (f.bb[0] + f.bb[2]) / 2, ok: f.vote === f.model_class })).sort((a, b) => a.x - b.x);
  FILM.scoreAt = o.scoreAt || 0; FILM.scoreTitle = o.scoreTitle || null;
  FILM.captions = (o.captions || []).map(q => q.slice()).sort((a, b) => a[0] - b[0]);
  FILM.fade = o.transition === 'fade'; if (o.wipe) CFG.wipeS = o.wipe;
  FILM.timeline = o.timeline ? L.view.timeline || null : null; FILM.tlH = Math.round(150 * u);
  FILM.source = o.source || null;
  FILM.footer = filmFooterStatic(); FILM.legends = {}; FILM.cards = {};
  resizeCanvas();
  return { frames: FILM.frames, W: FILM.W, H: FILM.H, fps: FILM.fps, orient: S.orient, line: L.id, stops: L.stops.length };
}
function filmFrame(i) {
  const dt = 1 / FILM.fps;
  while (FILM.done < i) {                                                                   // advance the clock to frame i
    FILM.done++;
    const t = FILM.done * dt;
    while (FILM.cues.length && FILM.cues[0][0] <= t) setView(FILM.cues.shift()[1]);
    if (t <= FILM.seconds && !FILM.ended) step(dt); else if (FILM.frozenAt == null) FILM.frozenAt = t;
  }
  const t = i * dt, c = $('#view').getContext('2d'), lay = FILM.lay, u = lay.u, W = FILM.W, H = FILM.H;
  c.setTransform(1, 0, 0, 1, 0, 0);
  renderMap(c, S.vp, 1, { u });
  const f = lay.foot;                                                                       // the instruments, as glass over the flight
  glassRect(c, f.x, f.y, f.w, f.h, f.r, { tint: 'rgba(12,18,44,.55)', blur: 22 * u }); c.drawImage(FILM.footer, f.x, f.y); filmLiveFooter(c);
  if (F.card && F.lock > 0) {
    const key = F.card.st.fidx, card = FILM.cards[key] || (FILM.cards[key] = filmCard(F.card.f, F.card.st, F.card.i)), b = lay.card;
    const a = smooth(clamp((F.lock - 0.35) / 0.65, 0, 1)), dy = (1 - a) * 18 * u;
    if (a > 0) { c.save(); c.globalAlpha = a; glassRect(c, b.x, b.y + dy, b.w, b.h, b.r, { tint: 'rgba(12,18,44,.55)', blur: 20 * u }); c.drawImage(card, b.x, b.y + dy); c.restore(); }
  }
  const lg = FILM.legends[S.view] || (FILM.legends[S.view] = filmLegend(S.view));
  const pv = S.prevView && S.views[S.prevView], cv0 = S.views[S.view];
  const same = !!pv && pv.name === cv0.name && pv.kind === cv0.kind && pv.formula === cv0.formula;       // dates of one view keep their key
  const wiping = S.prevView && S.wipe < 1 && !same, gone = wiping ? smooth(clamp(S.wipe / 0.35, 0, 1)) : 1, la = wiping ? smooth(clamp((S.wipe - 0.45) / 0.4, 0, 1)) : 1;
  const panel = (cv, a, dy) => { const x = W - lay.m - cv.width, y = lay.m + dy; c.save(); c.globalAlpha = a; glassRect(c, x, y, cv.width, cv.height, 22 * u, { tint: 'rgba(12,18,44,.55)', blur: 20 * u }); c.drawImage(cv, x, y); c.restore(); };
  if (wiping && gone < 1) panel(FILM.legends[S.prevView] || (FILM.legends[S.prevView] = filmLegend(S.prevView)), 1 - gone, 0);
  if (la > 0) panel(lg, la, (1 - la) * 10 * u);
  const ch = lay.chip;                                                                      // north and scale
  glassRect(c, ch.x, ch.y, ch.w, ch.h, ch.r, { blur: 16 * u });
  paintNorth(c, ch.x + 30 * u, ch.y + ch.h / 2 + 2 * u, 12 * u, u);
  paintScale(c, ch.x + 62 * u, ch.y + 36 * u, ch.w - 86 * u, u);
  if (FILM.score && t >= FILM.scoreAt) filmScore(c, smooth(clamp((t - FILM.scoreAt) / 0.6, 0, 1)));
  if (FILM.timeline) filmTimeline(c, t);
  if (FILM.captions.length) filmCaption(c, t);
  if (t < 1.2) drawSky(c, W, H, 1 - smooth(t / 1.2), t);                                    // descending from orbit
  if (FILM.frozenAt != null) filmEndCard(c, smooth(clamp((t - FILM.frozenAt) / 0.6, 0, 1)), t);
  return $('#view').toDataURL('image/jpeg', 0.92);
}
window.FLY = { booted, filmSetup, filmFrame, state: S, flight: F };
