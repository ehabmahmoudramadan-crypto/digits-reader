/* Arabic-Indic handwritten digit reader — browser port of the Python pipeline.
 * Every step below mirrors src/read_line.py, src/harvest2.py and src/realdata2.py line for line,
 * using OpenCV.js so the operations are the same C++ implementations the Python code called.
 */
export const MODES = ['flatten', 'flat', 'sat', 'grey'];
export const SIZE = 28, BOX = 20;

let cvReady = null;
/* Loads OpenCV.js in either context: a page (script tag) or a worker (fetch + eval).
 * The 10.9MB build is why this lives in a worker - see js/worker.js. */
export function loadOpenCV(onProgress) {
  if (cvReady) return cvReady;
  cvReady = new Promise((resolve, reject) => {
    const started = Date.now();
    const poll = () => {
      const c = (typeof self !== 'undefined' ? self : globalThis).cv;
      if (c && c.Mat) { resolve(c); return true; }
      if (Date.now() - started > 240000) { reject(new Error('opencv timeout')); return true; }
      return false;
    };
    if (typeof document === 'undefined') {
      // worker: no script tags, no importScripts in a module worker -> fetch + eval
      fetch(new URL('../assets/opencv.js', import.meta.url).href)
        .then((r) => r.text())
        .then((src) => { onProgress && onProgress('opencv-downloaded'); (0, eval)(src); })
        .catch((e) => reject(e));
    } else {
      const s = document.createElement('script');
      s.src = 'assets/opencv.js';
      s.async = true;
      s.onerror = () => reject(new Error('opencv load failed'));
      document.head.appendChild(s);
    }
    let beat = 0;
    const iv = setInterval(() => {
      if (poll()) { clearInterval(iv); return; }
      beat += 1;
      if (onProgress && beat % 15 === 0) {
        const c = (typeof self !== 'undefined' ? self : globalThis).cv;
        onProgress('beat ' + Math.round((Date.now() - started) / 1000) + 's cv=' + (c ? 'yes' : 'no') + ' mat=' + (c && c.Mat ? 'yes' : 'no'));
      }
    }, 120);
  });
  return cvReady;
}

function maxMat(mat, floor) {          // np.maximum(mat, floor) for 8U / 32F
  const out = new cv.Mat(mat.rows, mat.cols, mat.type(), new cv.Scalar(floor, floor, floor, floor));
  cv.max(mat, out, out);
  return out;
}

function keepMask(ink, keep) {         // ink[~keep] = 0
  const out = new cv.Mat();
  cv.bitwise_and(ink, keep, out);
  return out;
}

// ---------------------------------------------------------------- ink extraction
function flattenInk(gray) {
  // read_line.flatten_ink: ink darker than its own local paper, ratio < 0.80
  const bg = new cv.Mat();
  cv.medianBlur(gray, bg, 31);
  const g32 = new cv.Mat(), b32 = new cv.Mat();
  gray.convertTo(g32, cv.CV_32F);
  bg.convertTo(b32, cv.CV_32F);
  const bmax = maxMat(b32, 1);
  const ratio = new cv.Mat();
  cv.divide(g32, bmax, ratio);
  const ink32 = new cv.Mat();
  cv.threshold(ratio, ink32, 0.80, 255, cv.THRESH_BINARY_INV);
  const ink = new cv.Mat();
  ink32.convertTo(ink, cv.CV_8U);
  [bg, g32, b32, bmax, ratio, ink32].forEach((m) => m.delete());
  return ink;
}

function otsuValue(grayLike) {
  const tmp = new cv.Mat();
  const r = cv.threshold(grayLike, tmp, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
  tmp.delete();
  return typeof r === 'number' ? r : (Array.isArray(r) ? r[0] : 0);
}

function binarize(gray) {              // harvest2._binarize(clahe=False)
  const k = Math.max(15, Math.floor(Math.min(gray.rows, gray.cols) / 12) | 1);
  const bg = new cv.Mat();
  cv.morphologyEx(gray, bg, cv.MORPH_CLOSE,
    cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(k, k)));
  const bmax = maxMat(bg, 1);
  const flat = new cv.Mat();
  cv.divide(gray, bmax, flat, 255.0);
  cv.normalize(flat, flat, 0, 255, cv.NORM_MINMAX);
  cv.GaussianBlur(flat, flat, new cv.Size(3, 3), 0);
  const ink = new cv.Mat();
  cv.threshold(flat, ink, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU);
  const ceiling = new cv.Mat(gray.rows, gray.cols, cv.CV_8U, new cv.Scalar(150));
  const bright = new cv.Mat();
  cv.compare(gray, ceiling, bright, cv.CMP_GT);
  const mask = new cv.Mat();
  cv.bitwise_not(bright, mask);
  cv.bitwise_and(ink, mask, ink);
  cv.medianBlur(ink, ink, 3);
  [bg, bmax, flat, ceiling, bright, mask].forEach((m) => m.delete());
  return ink;
}

function dropBorder(ink) {             // harvest2._drop_border
  const bin = new cv.Mat();
  cv.threshold(ink, bin, 0, 255, cv.THRESH_BINARY);
  const labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
  const n = cv.connectedComponentsWithStats(bin, labels, stats, cents, 8, cv.CV_32S);
  const h = ink.rows, w = ink.cols;
  for (let i = 1; i < n; i++) {
    const x = stats.intAt(i, 0), y = stats.intAt(i, 1);
    const ww = stats.intAt(i, 2), hh = stats.intAt(i, 3);
    const clipped = x <= 1 || y <= 1 || x + ww >= w - 1 || y + hh >= h - 1;
    if (clipped || ww > 0.6 * w || hh > 0.5 * h) {
      const sel = new cv.Mat();
      cv.compare(labels, new cv.Mat(labels.rows, labels.cols, cv.CV_32S, new cv.Scalar(i)), sel, cv.CMP_EQ);
      cv.bitwise_and(ink, sel, ink, new cv.Mat());
      sel.delete();
    }
  }
  [bin, labels, stats, cents].forEach((m) => m.delete());
  return ink;
}

function speckClean(ink, minArea = 14, minH = 4) {   // harvest2.speck_clean
  const bin = new cv.Mat();
  cv.threshold(ink, bin, 0, 255, cv.THRESH_BINARY);
  const labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
  const n = cv.connectedComponentsWithStats(bin, labels, stats, cents, 8, cv.CV_32S);
  for (let i = 1; i < n; i++) {
    if (stats.intAt(i, 4) < minArea || stats.intAt(i, 3) < minH) {
      const sel = new cv.Mat();
      cv.compare(labels, new cv.Mat(labels.rows, labels.cols, cv.CV_32S, new cv.Scalar(i)), sel, cv.CMP_EQ);
      cv.bitwise_and(ink, sel, ink, new cv.Mat());
      sel.delete();
    }
  }
  [bin, labels, stats, cents].forEach((m) => m.delete());
  return ink;
}

export function pageInkMode(bgr, mode) {   // harvest2.page_ink_mode
  const gray = new cv.Mat();
  cv.cvtColor(bgr, gray, cv.COLOR_BGR2GRAY);
  let ink;
  if (mode === 'sat') {
    const ch = new cv.MatVector();
    cv.split(bgr, ch);
    const b = ch.get(0), r = ch.get(2);
    const d = new cv.Mat();
    cv.subtract(b, r, d);                       // 8U saturates at 0, same as np.clip(b-r, 0, 255)
    const m = new cv.Mat();
    cv.threshold(d, m, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
    ink = new cv.Mat();
    cv.morphologyEx(m, ink, cv.MORPH_CLOSE, cv.Mat.ones(2, 2, cv.CV_8U));
    [d, m].forEach((x) => x.delete());
    ch.delete(); b.delete(); r.delete();
  } else if (mode === 'grey') {
    const blur = new cv.Mat();
    cv.GaussianBlur(gray, blur, new cv.Size(3, 3), 0);
    const t = otsuValue(blur);
    const cut = Math.min(Math.max(t, 140), 190);
    ink = new cv.Mat();
    cv.threshold(gray, ink, cut, 255, cv.THRESH_BINARY_INV);
    blur.delete();
  } else {
    ink = binarize(gray);
  }
  gray.delete();
  const opened = new cv.Mat();
  cv.morphologyEx(ink, opened, cv.MORPH_OPEN, cv.Mat.ones(2, 2, cv.CV_8U));
  ink.delete();
  return dropBorder(opened);
}

// ---------------------------------------------------------------- glyph normalisation
export function normalizeRef(crop, refH, size = SIZE, box = BOX) {   // realdata2.normalize_ref
  const out = new cv.Mat.zeros(size, size, cv.CV_8U);
  const h = crop.rows, w = crop.cols;
  if (!h || !w || !(refH > 0)) return out;
  const s = box / refH;
  let nh = Math.max(1, Math.round(h * s)), nw = Math.max(1, Math.round(w * s));
  if (Math.max(nh, nw) > size) {
    const k = size / Math.max(nh, nw);
    nh = Math.max(1, Math.round(nh * k)); nw = Math.max(1, Math.round(nw * k));
  }
  const small = new cv.Mat();
  cv.resize(crop, small, new cv.Size(nw, nh), 0, 0,
    s < 1.0 ? cv.INTER_AREA : cv.INTER_LINEAR);
  const bin = new cv.Mat();
  cv.threshold(small, bin, 127, 255, cv.THRESH_BINARY);
  small.delete();
  const m = cv.moments(bin, true);
  const cy = m.m00 ? m.m01 / m.m00 : nh / 2.0;
  const cx = m.m00 ? m.m10 / m.m00 : nw / 2.0;
  const y0 = Math.round(size / 2.0 - cy), x0 = Math.round(size / 2.0 - cx);
  const ys0 = Math.max(0, y0), xs0 = Math.max(0, x0);
  const ye = Math.min(size, y0 + nh), xe = Math.min(size, x0 + nw);
  if (ye > ys0 && xe > xs0) {
    const src = bin.roi(new cv.Rect(xs0 - y0, xs0 - x0, xe - xs0, ye - ys0));
    const dst = out.roi(new cv.Rect(xs0, ys0, xe - xs0, ye - ys0));
    src.copyTo(dst);
    src.delete(); dst.delete();
  }
  bin.delete();
  return out;
}

function dropSpecks(mask, minArea = 8) {     // read_line.drop_specks
  const out = new cv.Mat.zeros(mask.rows, mask.cols, cv.CV_8U);
  const bin = new cv.Mat();
  cv.threshold(mask, bin, 0, 255, cv.THRESH_BINARY);
  const labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
  const n = cv.connectedComponentsWithStats(bin, labels, stats, cents, 8, cv.CV_32S);
  for (let i = 1; i < n; i++) {
    if (stats.intAt(i, 4) >= minArea) {
      const sel = new cv.Mat();
      cv.compare(labels, new cv.Mat(labels.rows, labels.cols, cv.CV_32S, new cv.Scalar(i)), sel, cv.CMP_EQ);
      cv.bitwise_or(out, sel, out);
      sel.delete();
    }
  }
  [bin, labels, stats, cents].forEach((m) => m.delete());
  return out;
}

function bboxOfInk(mat) {
  const pts = cv.findNonZero(mat);
  if (!pts) return null;
  const r = cv.boundingRect(pts);
  pts.delete();
  return r;
}

export function glyphs(ink, scale) {          // read_line.glyphs
  const H = ink.rows, W = ink.cols;
  const bin = new cv.Mat();
  cv.threshold(ink, bin, 0, 255, cv.THRESH_BINARY);
  const labels = new cv.Mat(), stats = new cv.Mat(), cents = new cv.Mat();
  const n = cv.connectedComponentsWithStats(bin, labels, stats, cents, 8, cv.CV_32S);
  bin.delete();
  let comps = [];
  for (let i = 1; i < n; i++) {
    const x = stats.intAt(i, 0), y = stats.intAt(i, 1);
    const w = stats.intAt(i, 2), h = stats.intAt(i, 3), a = stats.intAt(i, 4);
    if (a < 60 || h < 8) continue;
    if (w > 0.6 * W || h > 0.6 * H) continue;
    comps.push({ x, y, w, h, a });
  }
  labels.delete(); stats.delete(); cents.delete();
  comps.sort((p, q) => p.x - q.x);
  if (!comps.length) return { crops: [], boxes: [], inkFrac: (cv.countNonZero(ink) / (W * H)) };
  const median = (arr) => {
    const s = arr.slice().sort((a, b) => a - b), m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  let ref = median(comps.map((c) => c.h));
  for (let it = 0; it < 2; it++) {
    comps = comps.filter((c) => c.h <= 2.2 * ref);
    if (!comps.length) return { crops: [], boxes: [], inkFrac: cv.countNonZero(ink) / (W * H) };
    ref = median(comps.map((c) => c.h));
  }
  const crops = [], boxes = [];
  for (const c of comps) {
    const x0 = Math.max(0, c.x - 2), y0 = Math.max(0, c.y - 2);
    const x1 = Math.min(W, c.x + c.w + 2), y1 = Math.min(H, c.y + c.h + 2);
    const sub = ink.roi(new cv.Rect(x0, y0, x1 - x0, y1 - y0)).clone();
    const bb = bboxOfInk(sub);
    if (!bb || cv.countNonZero(sub) < 20) { sub.delete(); continue; }
    const cut = sub.roi(bb).clone();
    sub.delete();
    const clean = dropSpecks(cut);
    cut.delete();
    crops.push(normalizeRef(clean, ref));
    boxes.push({ x: c.x / scale, y: c.y / scale, w: c.w / scale, h: c.h / scale, hFrac: +(c.h / ref).toFixed(2) });
    clean.delete();
  }
  const inkFrac = cv.countNonZero(ink) / (W * H);
  return { crops, boxes, inkFrac };
}

/* One full pass over the four ink modes, exactly as read_line.main() tries them.
 * flatten runs at full resolution; the other three are capped at 1600 px like page_ink_mode. */
export function extractModes(bgrFull) {
  const out = [];
  for (const mode of MODES) {
    let ink, scale = 1;
    if (mode === 'flatten') {
      const gray = new cv.Mat();
      cv.cvtColor(bgrFull, gray, cv.COLOR_BGR2GRAY);
      ink = flattenInk(gray);
      gray.delete();
    } else {
      const h = bgrFull.rows, w = bgrFull.cols;
      let src = bgrFull;
      if (Math.max(h, w) > 1600) {
        scale = 1600 / Math.max(h, w);
        src = new cv.Mat();
        cv.resize(bgrFull, src, new cv.Size(Math.trunc(w * scale), Math.trunc(h * scale)), 0, 0, cv.INTER_AREA);
      }
      ink = pageInkMode(src, mode);
      if (src !== bgrFull) src.delete();
    }
    const g = glyphs(ink, scale);
    ink.delete();
    out.push({ mode, crops: g.crops, boxes: g.boxes, inkFrac: g.inkFrac });
  }
  return out;
}

/* 28x28 crops -> the nine TTA variants the Python reader averages over. */
export const TTA = [[0, 1], [-8, 1], [8, 1], [-4, 1], [4, 1], [-12, 1], [12, 1], [0, 0.9], [0, 1.1]];

export function ttaBatch(crops, angle, scale) {
  const n = crops.length;
  const data = new Float32Array(n * 784);
  for (let i = 0; i < n; i++) {
    let img = crops[i];
    let rotated = null;
    if (angle !== 0 || scale !== 1) {
      const m = cv.getRotationMatrix2D(new cv.Point(SIZE / 2, SIZE / 2), angle, scale);
      rotated = new cv.Mat();
      cv.warpAffine(img, rotated, m, new cv.Size(SIZE, SIZE), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0));
      m.delete();
      img = rotated;
    }
    for (let p = 0; p < 784; p++) data[i * 784 + p] = ((img.data[p] / 255.0) - 0.1307) / 0.3081;
    if (rotated) rotated.delete();
  }
  return data;
}
