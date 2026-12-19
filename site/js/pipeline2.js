/* Pure-JS port of the Python reader's preprocessing (src/read_line.py, src/harvest2.py,
 * src/realdata2.py). No OpenCV download: the four steps the reader actually needs are
 * implemented here, so the page ships well under a megabyte and starts instantly.
 * Layout of every function follows the Python original so the two can be compared step by step. */

export const MODES = ['flatten', 'flat', 'sat', 'grey', 'thin'];
export const SIZE = 28, BOX = 20;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/* ------------------------------------------------------------------ basics */
export function grayFromRGBA(data, w, h) {
  const g = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < g.length; i++, p += 4) {
    g[i] = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2] + 0.5) | 0;
  }
  return g;
}

export function blueMinusRed(data, w, h) {          // B - R, clipped, as harvest2._blue_mask
  const d = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < d.length; i++, p += 4) {
    const v = data[p + 2] - data[p];
    d[i] = v > 0 ? (v > 255 ? 255 : v) : 0;
  }
  return d;
}

export function otsu(gray) {                        // cv2 THRESH_OTSU threshold value
  const hist = new Float64Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  const total = gray.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0, wB = 0, best = 0, thr = 0;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = total - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; thr = t; }
  }
  return thr;
}

export function medianBlur(src, w, h, k) {          // cv2.medianBlur, odd k, sliding histogram
  const r = (k - 1) >> 1;
  const out = new Uint8Array(w * h);
  const hist = new Int32Array(256);
  const half = (k * k) >> 1;
  for (let y = 0; y < h; y++) {
    hist.fill(0);
    const y0 = clamp(y - r, 0, h - 1), y1 = clamp(y + r, 0, h - 1);
    for (let yy = y0; yy <= y1; yy++) {
      const row = yy * w;
      for (let x = 0; x < k; x++) hist[src[row + clamp(x - r, 0, w - 1)]]++;
    }
    for (let x = 0; x < w; x++) {
      let acc = 0, v = 0;
      for (; v < 256; v++) { acc += hist[v]; if (acc > half) break; }
      out[y * w + x] = v;
      // slide: remove column x-r, add column x+r+1
      const xo = clamp(x - r, 0, w - 1), xi = clamp(x + r + 1, 0, w - 1);
      for (let yy = y0; yy <= y1; yy++) { const row = yy * w; hist[src[row + xo]]--; hist[src[row + xi]]++; }
    }
  }
  return out;
}

export function gauss3(src, w, h) {                 // cv2.GaussianBlur(3x3, sigma=0) -> kernel [1 2 1]/4
  const tmp = new Float32Array(w * h), out = new Uint8Array(w * h);
  const k = [1, 2, 1];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -1; i <= 1; i++) s += k[i + 1] * src[y * w + clamp(x + i, 0, w - 1)];
      tmp[y * w + x] = s / 4;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -1; i <= 1; i++) s += k[i + 1] * tmp[clamp(y + i, 0, h - 1) * w + x];
      out[y * w + x] = clamp(Math.round(s / 4), 0, 255);
    }
  }
  return out;
}

function morph(src, w, h, kw, kh, dilate) {         // rectangular structuring element
  const rx = (kw - 1) >> 1, ry = (kh - 1) >> 1;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let best = dilate ? 0 : 255;
      for (let yy = clamp(y - ry, 0, h - 1); yy <= clamp(y + ry, 0, h - 1); yy++) {
        const row = yy * w;
        for (let xx = clamp(x - rx, 0, w - 1); xx <= clamp(x + rx, 0, w - 1); xx++) {
          const v = src[row + xx];
          if (dilate) { if (v > best) best = v; } else if (v < best) best = v;
        }
      }
      out[y * w + x] = best;
    }
  }
  return out;
}
export const dilate = (s, w, h, kw, kh) => morph(s, w, h, kw, kh, true);
export const erode = (s, w, h, kw, kh) => morph(s, w, h, kw, kh, false);
export const close = (s, w, h, kw, kh) => erode(dilate(s, w, h, kw, kh), w, h, kw, kh);
export const open = (s, w, h, kw, kh) => dilate(erode(s, w, h, kw, kh), w, h, kw, kh);

export function resizeArea(src, w, h, nw, nh) {     // cv2.INTER_AREA for downscaling
  const out = new Uint8Array(nw * nh);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const y0 = Math.floor(y * sy), y1 = Math.min(h, Math.ceil((y + 1) * sy));
    for (let x = 0; x < nw; x++) {
      const x0 = Math.floor(x * sx), x1 = Math.min(w, Math.ceil((x + 1) * sx));
      let sum = 0, n = 0;
      for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) { sum += src[yy * w + xx]; n++; }
      out[y * nw + x] = n ? Math.round(sum / n) : 0;
    }
  }
  return out;
}

export function resizeBilinear(src, w, h, nw, nh) { // cv2.INTER_LINEAR (half-pixel centres)
  const out = new Uint8Array(nw * nh);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = clamp(Math.floor(fy), 0, h - 1), y1 = clamp(y0 + 1, 0, h - 1);
    const wy = clamp(fy - y0, 0, 1);
    for (let x = 0; x < nw; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = clamp(Math.floor(fx), 0, w - 1), x1 = clamp(x0 + 1, 0, w - 1);
      const wx = clamp(fx - x0, 0, 1);
      const a = src[y0 * w + x0] * (1 - wx) + src[y0 * w + x1] * wx;
      const b = src[y1 * w + x0] * (1 - wx) + src[y1 * w + x1] * wx;
      out[y * nw + x] = clamp(Math.round(a * (1 - wy) + b * wy), 0, 255);
    }
  }
  return out;
}

/* ------------------------------------------------- connected components (8) */
export function components(mask, w, h, minArea = 1) {
  const labels = new Int32Array(w * h).fill(-1);
  const out = [];
  const stack = [];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || labels[i] >= 0) continue;
    const id = out.length;
    let x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
    stack.length = 0; stack.push(i); labels[i] = id;
    while (stack.length) {
      const p = stack.pop();
      const y = (p / w) | 0, x = p - y * w;
      area++;
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= w) continue;
          const q = yy * w + xx;
          if (mask[q] && labels[q] < 0) { labels[q] = id; stack.push(q); }
        }
      }
    }
    out.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area, label: id });
  }
  return { comps: out.filter((c) => c.area >= minArea), labels };
}

/* ------------------------------------------------------- digit normalisation */
export function normalizeRef(crop, cw, ch, refH) {   // realdata2.normalize_ref
  const out = new Uint8Array(SIZE * SIZE);
  if (!cw || !ch || !(refH > 0)) return out;
  const s = BOX / refH;
  let nh = Math.max(1, Math.round(ch * s)), nw = Math.max(1, Math.round(cw * s));
  if (Math.max(nh, nw) > SIZE) {
    const k = SIZE / Math.max(nh, nw);
    nh = Math.max(1, Math.round(nh * k)); nw = Math.max(1, Math.round(nw * k));
  }
  const small = s < 1 ? resizeArea(crop, cw, ch, nw, nh) : resizeBilinear(crop, cw, ch, nw, nh);
  for (let i = 0; i < small.length; i++) small[i] = small[i] > 127 ? 255 : 0;
  let m00 = 0, m01 = 0, m10 = 0;
  for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
    const v = small[y * nw + x] / 255;
    if (!v) continue;
    m00 += v; m01 += v * y; m10 += v * x;
  }
  const cy = m00 ? m01 / m00 : nh / 2, cx = m00 ? m10 / m00 : nw / 2;
  const y0 = Math.round(SIZE / 2 - cy), x0 = Math.round(SIZE / 2 - cx);
  const ys0 = Math.max(0, y0), xs0 = Math.max(0, x0);
  const ye = Math.min(SIZE, y0 + nh), xe = Math.min(SIZE, x0 + nw);
  if (ye <= ys0 || xe <= xs0) return out;
  for (let y = ys0; y < ye; y++) {
    for (let x = xs0; x < xe; x++) {
      const v = small[(y - y0) * nw + (x - x0)];
      if (v > out[y * SIZE + x]) out[y * SIZE + x] = v;
    }
  }
  return out;
}

/* --------------------------------------------------------------- ink modes */
export function pageInkMode(rgba, w, h, mode) {
  const gray = grayFromRGBA(rgba, w, h);
  let ink;
  if (mode === 'thin') {
    ink = thinInk(rgba, w, h);
  } else if (mode === 'sat') {
    const d = blueMinusRed(rgba, w, h);
    const t = otsu(d);
    ink = new Uint8Array(w * h);
    for (let i = 0; i < d.length; i++) ink[i] = d[i] > t ? 255 : 0;
    ink = close(ink, w, h, 2, 2);
  } else if (mode === 'grey') {
    const blur = gauss3(gray, w, h);
    const t = otsu(blur);
    const cut = clamp(t, 140, 190);
    ink = new Uint8Array(w * h);
    for (let i = 0; i < gray.length; i++) ink[i] = gray[i] < cut ? 255 : 0;
  } else {                                            // 'flat' (and the harvest2 default)
    const k = Math.max(15, (Math.min(w, h) / 12) | 1);
    const scale = Math.max(1, Math.round(k / 9));
    const bw = Math.max(1, Math.round(w / scale)), bh = Math.max(1, Math.round(h / scale));
    const small = resizeArea(gray, w, h, bw, bh);
    const bk = Math.max(3, (k / scale) | 1);
    const bgSmall = close(small, bw, bh, bk, bk);
    const bg = resizeBilinear(bgSmall, bw, bh, w, h);
    const flat = new Float32Array(w * h);
    let lo = 255, hi = 0;
    for (let i = 0; i < gray.length; i++) {
      const v = (gray[i] / Math.max(bg[i], 1)) * 255;
      flat[i] = v;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const span = hi - lo || 1;
    const norm = new Uint8Array(w * h);
    for (let i = 0; i < flat.length; i++) norm[i] = clamp(Math.round(((flat[i] - lo) / span) * 255), 0, 255);
    const blur = gauss3(norm, w, h);
    const t = otsu(blur);
    ink = new Uint8Array(w * h);
    for (let i = 0; i < blur.length; i++) ink[i] = blur[i] > t ? 0 : 255;   // THRESH_BINARY_INV
    for (let i = 0; i < gray.length; i++) if (gray[i] > 150) ink[i] = 0;
    ink = medianBlur(ink, w, h, 3);
  }
  ink = open(ink, w, h, 2, 2);
  return dropBorder(ink, w, h);
}

export function dropBorder(ink, w, h) {              // harvest2._drop_border
  const { comps, labels } = components(ink, w, h);
  for (const c of comps) {
    const clipped = c.x <= 1 || c.y <= 1 || c.x + c.w >= w - 1 || c.y + c.h >= h - 1;
    if (clipped || c.w > 0.6 * w || c.h > 0.5 * h) {
      for (let i = 0; i < labels.length; i++) if (labels[i] === c.label) ink[i] = 0;
    }
  }
  return ink;
}

export function flattenInk(gray, w, h) {             // read_line.flatten_ink (ratio < 0.80)
  const bg = medianBlur(gray, w, h, 31);
  const ink = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) ink[i] = gray[i] / Math.max(bg[i], 1) < 0.8 ? 255 : 0;
  return ink;
}

function dropSpecksMask(mask, w, h, minArea = 8) {   // read_line.drop_specks
  const { comps, labels } = components(mask, w, h);
  const out = new Uint8Array(w * h);
  for (const c of comps) {
    if (c.area < minArea) continue;
    for (let i = 0; i < labels.length; i++) if (labels[i] === c.label) out[i] = 255;
  }
  return out;
}

/* ---------------------------------------------------------------- glyphs */
export function glyphs(ink, w, h, scale) {           // read_line.glyphs
  const { comps } = components(ink, w, h);
  let list = comps.filter((c) => c.area >= 60 && c.h >= 8 && c.w <= 0.6 * w && c.h <= 0.6 * h);
  list.sort((a, b) => a.x - b.x);
  const inkPx = ink.reduce((s, v) => s + (v ? 1 : 0), 0);
  const inkFrac = inkPx / (w * h);
  if (!list.length) return { crops: [], boxes: [], inkFrac };
  const med = (arr) => { const s = arr.slice().sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  let ref = med(list.map((c) => c.h));
  for (let it = 0; it < 2; it++) {
    list = list.filter((c) => c.h <= 2.2 * ref);
    if (!list.length) return { crops: [], boxes: [], inkFrac };
    ref = med(list.map((c) => c.h));
  }
  const crops = [], boxes = [];
  for (const c of list) {
    const x0 = Math.max(0, c.x - 2), y0 = Math.max(0, c.y - 2);
    const x1 = Math.min(w, c.x + c.w + 2), y1 = Math.min(h, c.y + c.h + 2);
    const sw = x1 - x0, sh = y1 - y0;
    const sub = new Uint8Array(sw * sh);
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) sub[y * sw + x] = ink[(y0 + y) * w + (x0 + x)];
    // crop to ink inside the padded box
    let bx0 = sw, by0 = sh, bx1 = -1, by1 = -1, nz = 0;
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      if (sub[y * sw + x]) { nz++; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
    }
    if (nz < 20) continue;
    const cw = bx1 - bx0 + 1, ch = by1 - by0 + 1;
    const cut = new Uint8Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) cut[y * cw + x] = sub[(by0 + y) * sw + (bx0 + x)];
    const clean = dropSpecksMask(cut, cw, ch, 8);
    crops.push(normalizeRef(clean, cw, ch, ref));
    boxes.push({ x: c.x / scale, y: c.y / scale, w: c.w / scale, h: c.h / scale, hFrac: +(c.h / ref).toFixed(2) });
  }
  return { crops, boxes, inkFrac };
}

/* ---------------------------------------------------- light pen on ruled paper */
/* Local paper background: separable box mean, O(n). */
export function boxBlur(src, w, h, r) {
  const win = 2 * r + 1;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let x = -r; x <= r; x++) acc += src[row + clamp(x, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc / win;
      acc += src[row + clamp(x + r + 1, 0, w - 1)] - src[row + clamp(x - r, 0, w - 1)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -r; y <= r; y++) acc += tmp[clamp(y, 0, h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / win;
      acc += tmp[clamp(y + r + 1, 0, h - 1) * w + x] - tmp[clamp(y - r, 0, h - 1) * w + x];
    }
  }
  return out;
}

/* Pixels that sit inside a horizontal run at least minRun long - ruled lines, not strokes. */
export function runMaskH(src, w, h, minRun) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let x = 0;
    while (x < w) {
      if (!src[row + x]) { x++; continue; }
      let e = x;
      while (e < w && src[row + e]) e++;
      if (e - x >= minRun) out.fill(255, row + x, row + e);
      x = e;
    }
  }
  return out;
}

/* Ink for thin, light pen strokes on ruled paper: local-contrast ink, then the ruled
 * lines are found and removed as thin tilted bands, and the strokes are bridged back
 * across each band. Ruled lines are why a plain threshold turns a line of digits into
 * one blob (or drops the light strokes completely). */
export function thinInk(rgba, w, h, opt = {}) {
  const gray = grayFromRGBA(rgba, w, h);
  const bgRad = Math.max(6, Math.round(Math.min(w, h) / 30));
  const bg = boxBlur(gray, w, h, bgRad);
  let ink = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) {
    const g = gray[i], b = bg[i];
    ink[i] = (g < b * 0.90 && b - g >= 8) ? 255 : 0;   // darker than its own paper by >= 8 levels
  }
  // a ruled line is a thin, almost horizontal row of ink spanning the page; find the
  // tilt that makes it land on one row, then cut that row out
  const CUT = opt.cut ?? 2;
  const TANS = [-0.052, -0.035, -0.017, 0, 0.017, 0.035, 0.052];
  let best = null;
  for (const t of TANS) {
    const off = new Int32Array(w);
    for (let x = 0; x < w; x++) off[x] = Math.round(x * t);
    const sums = new Float64Array(h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        if (!ink[row + x]) continue;
        const yy = y + off[x];
        if (yy >= 0 && yy < h) sums[yy]++;
      }
    }
    let peak = 0, py = 0;
    for (let y = 0; y < h; y++) if (sums[y] > peak) { peak = sums[y]; py = y; }
    if (!best || peak > best.peak) best = { t, peak, sums, py, off };
  }
  const { t, sums, off } = best;
  const rows = [];
  for (let y = 0; y < h; y++) {
    if (sums[y] < 0.25 * w) continue;
    let around = 0;
    for (let d = -4; d <= 4; d++) { if (Math.abs(d) < 2) continue; const yy = y + d; if (yy >= 0 && yy < h && sums[yy] > around) around = sums[yy]; }
    if (sums[y] - around > Math.max(0.12 * w, 40)) rows.push(y);   // a row that stands out from its neighbours
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (!ink[row + x]) continue;
      const yy = y + off[x];
      for (const r of rows) if (Math.abs(yy - r) <= CUT) { ink[row + x] = 0; break; }
    }
  }
  const bridge = opt.bridge ?? 3;
  ink = close(ink, w, h, 1, 2 * bridge + 1);           // put a stroke back together across the cut
  return ink;
}

/* Column-projection segmentation for the thin mode. A ruled line crossing the digits
 * cuts them in two, which connected components then read as separate glyphs; the column
 * profile does not care, because a digit still owns its own columns. */
export function glyphsProj(ink, w, h, scale) {
  const inkPx = ink.reduce((s, v) => s + (v ? 1 : 0), 0);
  const inkFrac = inkPx / (w * h);
  // the band that holds the digits: the tallest pile of stroke-sized components
  const { comps } = components(ink, w, h);
  const cand = comps.filter((c) => c.h >= 8 && c.area >= 15 && c.w <= 0.8 * w && c.h <= 0.9 * h);
  if (!cand.length) return { crops: [], boxes: [], inkFrac };
  cand.sort((a, b) => a.y - b.y);
  const medH = (() => { const s2 = cand.map((c) => c.h).sort((a, b) => a - b); return s2[s2.length >> 1]; })();
  const gapTol = Math.max(6, Math.round(0.4 * medH));
  const clusters = [];
  let cur = null;
  for (const c of cand) {
    if (!cur || c.y > cur.y1 + gapTol) { cur = { y0: c.y, y1: c.y + c.h - 1, area: c.area, n: 1, items: [c] }; clusters.push(cur); }
    else { cur.y1 = Math.max(cur.y1, c.y + c.h - 1); cur.area += c.area; cur.n++; cur.items.push(c); }
  }
  clusters.sort((a, b) => b.area - a.area);
  // more than one line of writing of comparable size: leave it to the other modes, which
  // report that as overflow instead of silently reading just one line
  const medOf = (g) => { const s3 = g.items.map((c) => c.h).sort((a, b) => a - b); return s3[s3.length >> 1]; };
  const mainH = medOf(clusters[0]);
  const textLines = clusters.filter((g) => g.items.length >= 3 && medOf(g) >= 0.6 * mainH);
  if (textLines.length > 1) return { crops: [], boxes: [], inkFrac };
  const band = clusters[0];
  const y0 = band.y0, y1 = band.y1;
  const colCount = new Int32Array(w);
  for (let y = y0; y <= y1; y++) { const row = y * w; for (let x = 0; x < w; x++) if (ink[row + x]) colCount[x]++; }
  const minCol = Math.max(1, Math.round(0.06 * (y1 - y0 + 1)));
  const on = new Uint8Array(w);
  for (let x = 0; x < w; x++) on[x] = colCount[x] >= minCol ? 1 : 0;
  const groups = [];
  let x = 0;
  while (x < w) {
    if (!on[x]) { x++; continue; }
    let e = x;
    while (e + 1 < w && (on[e + 1] || (e + 2 < w && (on[e + 2] || (e + 3 < w && on[e + 3]))))) e++;
    groups.push([x, e]);
    x = e + 1;
  }
  const items = [];
  for (const [gx0, gx1] of groups) {
    let bx0 = w, bx1 = -1, by0 = h, by1 = -1, area = 0;
    for (let y = y0; y <= y1; y++) {
      const row = y * w;
      for (let xx = gx0; xx <= gx1; xx++) {
        if (!ink[row + xx]) continue;
        area++;
        if (xx < bx0) bx0 = xx; if (xx > bx1) bx1 = xx;
        if (y < by0) by0 = y; if (y > by1) by1 = y;
      }
    }
    if (area < 25 || bx1 < 0) continue;
    const cw = bx1 - bx0 + 1, ch = by1 - by0 + 1;
    if (cw < 2 || ch < 6 || cw > 0.5 * w) continue;
    items.push({ x: bx0, y: by0, w: cw, h: ch, area });
  }
  if (!items.length) return { crops: [], boxes: [], inkFrac };
  const med = (arr) => { const s2 = arr.slice().sort((a, b) => a - b); const m = s2.length >> 1; return s2.length % 2 ? s2[m] : (s2[m - 1] + s2[m]) / 2; };
  const ref = med(items.map((c) => c.h));
  const crops = [], boxes = [];
  for (const c of items) {
    const cut = new Uint8Array(c.w * c.h);
    for (let y = 0; y < c.h; y++) for (let x2 = 0; x2 < c.w; x2++) cut[y * c.w + x2] = ink[(c.y + y) * w + (c.x + x2)];
    crops.push(normalizeRef(cut, c.w, c.h, ref));
    boxes.push({ x: c.x / scale, y: c.y / scale, w: c.w / scale, h: c.h / scale, hFrac: +(c.h / ref).toFixed(2) });
  }
  return { crops, boxes, inkFrac };
}

/* ------------------------------------------------------------- TTA variants */
export function ttaCrop(img, angle, scale) {         // cv2 getRotationMatrix2D + warpAffine
  if (!angle && scale === 1) return img;
  const out = new Uint8Array(SIZE * SIZE);
  const cx = SIZE / 2, cy = SIZE / 2;
  const a = (-angle * Math.PI) / 180;                // cv2 rotates counter-clockwise for +angle
  const cos = Math.cos(a) / scale, sin = Math.sin(a) / scale;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const dx = x - cx, dy = y - cy;
      const sx = cos * dx + sin * dy + cx;
      const sy = -sin * dx + cos * dy + cy;
      let v = 0;
      if (sx >= -1 && sy >= -1 && sx <= SIZE && sy <= SIZE) {
        const x0 = Math.floor(sx), y0 = Math.floor(sy);
        const fx = sx - x0, fy = sy - y0;
        const at = (xx, yy) => (xx < 0 || yy < 0 || xx >= SIZE || yy >= SIZE) ? 0 : img[yy * SIZE + xx];
        v = (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
            (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
      }
      out[y * SIZE + x] = clamp(Math.round(v), 0, 255);
    }
  }
  return out;
}


/* ---------------------------------------------------- dark-ink mask (black hat)
 * For photos that are dark, blurry or unevenly lit: a box blur background fails on a
 * shadow gradient, because the paper itself drops under the threshold. A grey closing
 * estimates the paper level around every pixel, so anything smaller than the window
 * (a pen stroke) is measured against its own surroundings, whatever the lighting. */
export function darkInk(rgba, w, h) {
  const gray = grayFromRGBA(rgba, w, h);
  const k = Math.max(5, (Math.round(Math.min(w, h) / 80) | 1));
  const bg = close(gray, w, h, k, k);
  const bh = new Uint8Array(w * h);
  for (let i = 0; i < gray.length; i++) {
    const d = bg[i] - gray[i];
    bh[i] = d > 0 ? Math.min(255, d * 3) : 0;
  }
  const t = Math.max(40, otsu(bh));
  const ink = new Uint8Array(w * h);
  for (let i = 0; i < bh.length; i++) ink[i] = bh[i] > t ? 255 : 0;
  return close(ink, w, h, 1, 3);
}


/* Glyphs from a dark-ink mask. The strokes in a dim, blurry photo break into pieces, so
 * components are merged when they overlap horizontally, and pieces too small or too thin
 * to be a stroke are dropped before that. */
export function glyphsDark(ink, w, h, scale) {
  const inkPx = ink.reduce((s, v) => s + (v ? 1 : 0), 0);
  const inkFrac = inkPx / (w * h);
  const { comps } = components(ink, w, h);
  const minA = Math.max(24, Math.round(0.00004 * w * h));
  const cand = comps.filter((c) => c.area >= minA && c.w >= 6 && c.h >= 10 && c.h <= 0.85 * h && c.w <= 0.6 * w && c.h / c.w <= 10);
  if (!cand.length) return { crops: [], boxes: [], inkFrac };
  cand.sort((a, b) => a.x - b.x);
  const groups = [];
  for (const c of cand) {
    const g = groups[groups.length - 1];
    if (g && c.x <= g.x1 + 7 && c.y <= g.y1 + 8 && c.y + c.h - 1 >= g.y0 - 8) {
      g.x1 = Math.max(g.x1, c.x + c.w - 1);
      g.y0 = Math.min(g.y0, c.y);
      g.y1 = Math.max(g.y1, c.y + c.h - 1);
      g.area += c.area;
      g.items.push(c);
    } else {
      groups.push({ x0: c.x, x1: c.x + c.w - 1, y0: c.y, y1: c.y + c.h - 1, area: c.area, items: [c] });
    }
  }
  // one line of writing: keep the groups that sit in the band holding most of the ink
  const rows = new Int32Array(h);
  for (let y = 0; y < h; y++) { const row = y * w; for (let x = 0; x < w; x++) if (ink[row + x]) rows[y]++; }
  let tot = 0;
  for (let y = 0; y < h; y++) tot += rows[y];
  let acc = 0, band0 = 0, band1 = h - 1;
  for (let y = 0; y < h; y++) { acc += rows[y]; if (acc >= 0.08 * tot) { band0 = y; break; } }
  acc = 0;
  for (let y = h - 1; y >= 0; y--) { acc += rows[y]; if (acc >= 0.08 * tot) { band1 = y; break; } }
  const med = (arr) => { const s2 = arr.slice().sort((a, b) => a - b); const m = s2.length >> 1; return s2.length % 2 ? s2[m] : (s2[m - 1] + s2[m]) / 2; };
  const band = groups.filter((g) => {
    const cy = (g.y0 + g.y1) / 2;
    return cy >= band0 && cy <= band1 && g.area >= minA;
  });
  if (!band.length) return { crops: [], boxes: [], inkFrac };
  // a stray speck is far smaller than the glyphs around it
  const medA = med(band.map((g) => g.area));
  const inBand = band.filter((g) => g.area >= 0.15 * medA);
  if (!inBand.length) return { crops: [], boxes: [], inkFrac };
  const ref = med(inBand.map((g) => g.y1 - g.y0 + 1));
  const crops = [], boxes = [];
  for (const g of inBand) {
    const cw = g.x1 - g.x0 + 1, ch = g.y1 - g.y0 + 1;
    if (cw < 4 || ch < 10 || ch > 2.2 * ref) continue;
    const cut = new Uint8Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) cut[y * cw + x] = ink[(g.y0 + y) * w + (g.x0 + x)];
    crops.push(normalizeRef(cut, cw, ch, ref));
    boxes.push({ x: g.x0 / scale, y: g.y0 / scale, w: cw / scale, h: ch / scale, hFrac: +(ch / ref).toFixed(2) });
  }
  return { crops, boxes, inkFrac };
}

/* ------------------------------------------------------------ orientation
 * Which way was the line written? Measured from the ink itself: a line of digits is one
 * wide, short pile of strokes; a column is one tall, narrow pile. */
export function textOrientation(rgba, w, h) {
  const s = Math.min(1, 600 / Math.max(w, h));
  const ww = Math.max(8, Math.trunc(w * s)), hh = Math.max(8, Math.trunc(h * s));
  const data = s < 1 ? downsampleRGBA(rgba, w, h, ww, hh) : rgba;
  const ink = darkInk(data, ww, hh);
  const { comps } = components(ink, ww, hh);
  const cand = comps.filter((c) => c.area >= 12 && c.w <= 0.9 * ww && c.h <= 0.9 * hh);
  if (cand.length < 3) return 'h';
  let maxA = 0;
  for (const c of cand) if (c.area > maxA) maxA = c.area;
  const big = cand.filter((c) => c.area >= Math.max(12, 0.15 * maxA));
  let x0 = ww, x1 = -1, y0 = hh, y1 = -1;
  for (const c of big) {
    if (c.x < x0) x0 = c.x;
    if (c.x + c.w - 1 > x1) x1 = c.x + c.w - 1;
    if (c.y < y0) y0 = c.y;
    if (c.y + c.h - 1 > y1) y1 = c.y + c.h - 1;
  }
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  return (bh > 1.3 * bw && bh > 0.30 * hh) ? 'v' : 'h';
}

/* Rotate an RGBA buffer by 90 degrees. dir = 1 clockwise, -1 counter-clockwise. */
export function rotateRGBA(src, w, h, dir) {
  const nw = h, nh = w;
  const out = new Uint8Array(nw * nh * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const p = (y * w + x) * 4;
      const nx = dir > 0 ? h - 1 - y : y;
      const ny = dir > 0 ? x : w - 1 - x;
      const q = (ny * nw + nx) * 4;
      out[q] = src[p]; out[q + 1] = src[p + 1]; out[q + 2] = src[p + 2]; out[q + 3] = 255;
    }
  }
  return { data: out, w: nw, h: nh };
}

/* One pass over the ink modes, exactly as read_line.main() tries them. */
export function extractModes(rgba, w, h, modes = MODES) {
  const out = [];
  for (const mode of modes) {
    let iw = w, ih = h, scale = 1, ink;
    if (mode === 'flatten') {
      const gray = grayFromRGBA(rgba, w, h);
      ink = flattenInk(gray, w, h);
    } else if (mode === 'dark') {
      let data = rgba, ww = w, hh = h;
      if (Math.max(w, h) > 1600) {
        scale = 1600 / Math.max(w, h);
        ww = Math.trunc(w * scale); hh = Math.trunc(h * scale);
        data = downsampleRGBA(rgba, w, h, ww, hh);
      }
      iw = ww; ih = hh;
      ink = darkInk(data, ww, hh);
    } else {
      let data = rgba, ww = w, hh = h;
      if (Math.max(w, h) > 1600) {
        scale = 1600 / Math.max(w, h);
        ww = Math.trunc(w * scale); hh = Math.trunc(h * scale);
        data = downsampleRGBA(rgba, w, h, ww, hh);
      }
      iw = ww; ih = hh;
      ink = pageInkMode(data, ww, hh, mode);
    }
    const g = mode === 'thin' ? glyphsProj(ink, iw, ih, scale)
      : mode === 'dark' ? glyphsDark(ink, iw, ih, scale)
      : glyphs(ink, iw, ih, scale);
    out.push({ mode, crops: g.crops, boxes: g.boxes, inkFrac: g.inkFrac });
  }
  return out;
}

function downsampleRGBA(src, w, h, nw, nh) {
  const out = new Uint8Array(nw * nh * 4);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const y0 = Math.floor(y * sy), y1 = Math.min(h, Math.ceil((y + 1) * sy));
    for (let x = 0; x < nw; x++) {
      const x0 = Math.floor(x * sx), x1 = Math.min(w, Math.ceil((x + 1) * sx));
      let r = 0, g = 0, b = 0, n = 0;
      for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
        const p = (yy * w + xx) * 4;
        r += src[p]; g += src[p + 1]; b += src[p + 2]; n++;
      }
      const q = (y * nw + x) * 4;
      out[q] = (r / n) | 0; out[q + 1] = (g / n) | 0; out[q + 2] = (b / n) | 0; out[q + 3] = 255;
    }
  }
  return out;
}
