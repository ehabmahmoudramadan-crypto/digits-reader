/* Runs the reader off the main thread. Pure JS: no OpenCV download, no ONNX runtime -
 * the preprocessing is ported in pipeline2.js and the CNN runs in net.js. */
import { extractModes, ttaCrop, textOrientation, rotateRGBA } from './pipeline2.js';
import { Net, softmax } from './net.js';

const TTA = [[0, 1], [-8, 1], [8, 1], [-4, 1], [4, 1], [-12, 1], [12, 1], [0, 0.9], [0, 1.1]];
const post = (m) => self.postMessage(m);
const base = new URL('../', import.meta.url).href;
let nets = null;

async function boot() {
  if (nets) return nets;
  post({ type: 'progress', stage: 'model', text: 'بنحمّل الموديل…' });
  const [a, b] = await Promise.all([Net.load(base, 'writer_a'), Net.load(base, 'writer_b')]);
  nets = { a, b };
  post({ type: 'progress', stage: 'ready', text: 'القارئ جاهز' });
  return nets;
}

function predict(net, crops) {
  const n = crops.length, acc = new Float32Array(n * 10);
  for (const [angle, scale] of TTA) {
    for (let i = 0; i < n; i++) {
      const p = softmax(net.forward(ttaCrop(crops[i], angle, scale)));
      for (let c = 0; c < 10; c++) acc[i * 10 + c] += p[c] / TTA.length;
    }
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let c = 0; c < 10; c++) row.push({ c, p: acc[i * 10 + c] });
    row.sort((x, y) => y.p - x.p);
    out.push({ digit: row[0].c, p: row[0].p, runner: row[1].c, pRunner: row[1].p, margin: row[0].p - row[1].p });
  }
  return out;
}

/* A quicker read used only to compare orientations: same net, three tilt variants. */
const TTA_FAST = [[0, 1], [-8, 1], [8, 1]];
function predictFast(net, crops) {
  const n = crops.length, acc = new Float32Array(n * 10);
  for (const [angle, scale] of TTA_FAST) {
    for (let i = 0; i < n; i++) {
      const p = softmax(net.forward(ttaCrop(crops[i], angle, scale)));
      for (let c = 0; c < 10; c++) acc[i * 10 + c] += p[c] / TTA_FAST.length;
    }
  }
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = [];
    for (let c = 0; c < 10; c++) row.push({ c, p: acc[i * 10 + c] });
    row.sort((x, y) => y.p - x.p);
    out.push({ digit: row[0].c, p: row[0].p, runner: row[1].c, pRunner: row[1].p, margin: row[0].p - row[1].p });
  }
  return out;
}

/* One pass over a set of ink modes, with the same candidate rules as read_line.main(). */
function readModes(rgba, w, h, a, modes, quick) {
  const cands = [];
  for (const m of extractModes(rgba, w, h, modes)) {
    if (m.crops.length < 2 || m.inkFrac > 0.06) { cands.push({ ...m, skipped: true }); continue; }
    if (m.crops.length > 20) { cands.push({ ...m, skipped: false, digits: null, conf: 0, outliers: 0 }); continue; }
    const digits = quick ? predictFast(a, m.crops) : predict(a, m.crops);
    const conf = digits.reduce((s, d) => s + d.p, 0) / digits.length;
    const outliers = digits.filter((d, i) => m.boxes[i].hFrac > 1.9).length;
    cands.push({ ...m, digits, conf, outliers, skipped: false });
  }
  const live = cands.filter((c) => !c.skipped && c.digits);
  if (!live.length) return { cands, best: null };
  const clean = live.filter((c) => c.outliers === 0 && c.digits.length <= 20);
  const pool = clean.length ? clean : live;
  const best = pool.slice().sort((x, y) => (y.conf - x.conf) || (x.outliers - y.outliers))[0];
  best.clean = clean.length > 0 && best.outliers === 0 && best.digits.length <= 20;
  return { cands, best };
}

/* How plausible a reading is. Confidence alone is not enough: a digit lying on its side is
 * still confidently wrong, so a box that is wider than it is tall counts against a reading. */
function score(best) {
  const hw = best.boxes.map((b) => b.h / Math.max(1, b.w)).sort((x, y) => x - y);
  const medHW = hw[hw.length >> 1] || 0;
  const sideways = medHW < 0.95 ? -70 : medHW >= 1.15 ? 60 : 0;
  const margin = best.digits.reduce((s, d) => s + d.margin, 0) / best.digits.length;
  return (best.clean ? 150 : 0) + best.conf * 100 + Math.min(best.digits.length, 20) * 4 + sideways + margin * 10;
}

/* Read one image (already the right way up) with the full mode set. */
function readImage(rgba, w, h, dir, orient, a, b) {
  let out = readModes(rgba, w, h, a);
  if (!out.best) {
    // nothing readable with the usual modes: a dark, blurry or shadowed photo needs the
    // local-paper mask instead of a plain blur
    const extra = readModes(rgba, w, h, a, ['dark']);
    out = { cands: out.cands.concat(extra.cands), best: extra.best };
  }
  if (!out.best) {
    const cands = out.cands.map(plain);
    const many = out.cands.some((c) => !c.skipped && c.crops && c.crops.length > 20);
    if (many) return { empty: false, overflow: true, rot: dir, orient, cands };
    return { empty: true, rot: dir, orient, cands };
  }
  const best = out.best;
  const second = predict(b, best.crops);
  return {
    empty: false,
    rot: dir,
    orient,
    best: {
      mode: best.mode, inkFrac: best.inkFrac, clean: best.clean, conf: best.conf, boxes: best.boxes,
      digits: best.digits.map((d, i) => ({ ...d, hFrac: best.boxes[i].hFrac })),
    },
    second: second.map((d) => d.digit),
    cands: out.cands.map(plain),
  };
}

async function analyze({ width, height, buffer }) {
  const { a, b } = await boot();
  const rgba = new Uint8Array(buffer);
  post({ type: 'progress', stage: 'read', text: 'بنقرا الصورة…' });

  // Which way is the line written? A line of digits is a wide, short band of ink, a column
  // is a tall, narrow one. Only a column gets turned, and only the turn that reads better
  // is kept, so a photo that was already upright is never rotated on a guess.
  const orient = textOrientation(rgba, width, height);
  if (orient !== 'v') return readImage(rgba, width, height, 0, orient, a, b);

  post({ type: 'progress', stage: 'read', text: 'الأرقام مكتوبة بالطول — بنجرّب الاتجاهات…' });
  const cw = rotateRGBA(rgba, width, height, 1);
  const ccw = rotateRGBA(rgba, width, height, -1);
  const tries = [
    { dir: 0, data: rgba, w: width, h: height },
    { dir: 1, data: cw.data, w: cw.w, h: cw.h },
    { dir: -1, data: ccw.data, w: ccw.w, h: ccw.h },
  ];
  // a cheap pass first: one mask per turn, to pick the turn, then read only that one in full
  let pick = null;
  for (const t of tries) {
    const r = readModes(t.data, t.w, t.h, a, ['dark'], true);
    if (!r.best) continue;
    const s = score(r.best);
    if (!pick || s > pick.s) pick = { s, t };
  }
  if (!pick) return readImage(rgba, width, height, 0, orient, a, b);
  return readImage(pick.t.data, pick.t.w, pick.t.h, pick.t.dir, orient, a, b);
}

const plain = (c) => ({
  mode: c.mode, skipped: !!c.skipped, inkFrac: c.inkFrac,
  n: c.digits ? c.digits.length : (c.crops ? c.crops.length : 0),
  conf: c.conf ?? null, outliers: c.outliers ?? null, clean: !!c.clean,
});

self.onmessage = async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === 'warm') { await boot(); post({ type: 'warm-done' }); return; }
    if (msg.type === 'analyze') post({ type: 'result', res: await analyze(msg) });
  } catch (err) {
    post({ type: 'error', message: String((err && (err.stack || err.message)) || err) });
  }
};
