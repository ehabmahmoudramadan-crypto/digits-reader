/* UI for the Arabic-Indic digit reader. All heavy work (OpenCV + ONNX + TTA) runs in
 * js/worker.js so this thread only draws and stays interactive. */
const AR = '٠١٢٣٤٥٦٧٨٩';
const toAr = (s) => String(s).replace(/[0-9]/g, (d) => AR[+d]);
const $ = (id) => document.getElementById(id);

const state = { worker: null, busy: false, last: null };

function logErr(msg) {
  const el = $('errlog');
  if (el) el.textContent = (el.textContent ? el.textContent + ' | ' : '') + msg;
}
window.addEventListener('error', (e) => logErr('err: ' + (e.message || '') + ' @' + (e.filename || '').split('/').pop() + ':' + (e.lineno || '')));
window.addEventListener('unhandledrejection', (e) => logErr('rej: ' + ((e.reason && (e.reason.stack || e.reason.message)) || String(e.reason))));

function setStatus(kind, text) {
  const st = $('status');
  if (st) st.dataset.state = kind;
  const tx = $('statusText');
  if (tx) tx.textContent = text;
  const bt = $('busyText');
  if (bt) bt.textContent = text;
}

function worker() {
  if (state.worker) return state.worker;
  const w = new Worker('js/worker.js?v=18', { type: 'module' });
  w.onmessage = (e) => {
    const msg = e.data || {};
    if (msg.type === 'progress') {
      setStatus(msg.stage === 'ready' ? 'ready' : 'loading', msg.text);
    } else if (msg.type === 'result') {
      finish(msg.res);
    } else if (msg.type === 'error') {
      logErr(msg.message);
      fail();
    }
  };
  w.onerror = (e) => { logErr('worker: ' + (e.message || 'error')); fail(); };
  state.worker = w;
  w.postMessage({ type: 'warm' });
  return w;
}

function fail() {
  const warn = $('warn');
  $('result').hidden = false;
  warn.hidden = false;
  warn.className = 'warn';
  warn.textContent = 'حصلت مشكلة وأنا بقرا الصورة. جرّب تحدّث الصفحة وتاني، أو صورة أصغر.';
  $('busy').hidden = true;
  state.busy = false;
}

/* ---------------------------------------------------------------- rendering */
function drawStage(canvas, best) {
  const out = $('preview');
  const maxW = Math.min(out.parentElement.clientWidth, 900);
  const scale = maxW / canvas.width;
  out.width = Math.round(canvas.width * scale);
  out.height = Math.round(canvas.height * scale);
  const g = out.getContext('2d');
  g.clearRect(0, 0, out.width, out.height);
  g.drawImage(canvas, 0, 0, out.width, out.height);
  if (!best) return;
  g.lineWidth = Math.max(2, out.width / 320);
  g.font = `${Math.round(Math.max(11, out.width / 34))}px "IBM Plex Sans Arabic", system-ui, sans-serif`;
  g.textAlign = 'center';
  best.boxes.forEach((b, i) => {
    const d = best.digits[i];
    if (!d) return;
    const low = d.p < 0.7 || d.margin < 0.35;
    const x = b.x * scale, y = b.y * scale, w = b.w * scale, h = b.h * scale;
    g.strokeStyle = low ? 'rgba(226,75,43,0.95)' : 'rgba(27,77,255,0.85)';
    g.strokeRect(x, y, w, h);
    const label = toAr(d.digit);
    const tw = g.measureText(label).width + 10;
    g.fillStyle = low ? 'rgba(226,75,43,0.95)' : 'rgba(27,77,255,0.92)';
    g.fillRect(x + w / 2 - tw / 2, Math.max(0, y - g.lineWidth * 9), tw, g.lineWidth * 8);
    g.fillStyle = '#fff';
    g.fillText(label, x + w / 2, Math.max(g.lineWidth * 6.4, y - g.lineWidth * 3));
  });
}

function chips(digits) {
  const host = $('chips');
  host.innerHTML = '';
  digits.forEach((d, i) => {
    const low = d.p < 0.7 || d.margin < 0.35;
    const el = document.createElement('div');
    el.className = 'chip' + (low ? ' chip-low' : '');
    el.style.setProperty('--i', i);
    el.innerHTML = `
      <div class="chip-digit">${toAr(d.digit)}</div>
      <div class="chip-p">${(d.p * 100).toFixed(0)}%</div>
      <div class="chip-bar"><span style="width:${(d.p * 100).toFixed(0)}%"></span></div>
      <div class="chip-alt">${low ? 'أقرب بديل' : 'البديل'} ${toAr(d.runner)} · ${(d.pRunner * 100).toFixed(0)}%</div>`;
    host.appendChild(el);
  });
}

function candTable(cands) {
  const rows = cands.map((c) => {
    if (c.skipped) return `<tr><td>${c.mode}</td><td>—</td><td>—</td><td>${(c.inkFrac * 100).toFixed(2)}%</td><td>اتشال</td></tr>`;
    return `<tr><td>${c.mode}</td><td>${toAr(c.n)}</td><td>${c.outliers}</td><td>${(c.conf * 100).toFixed(0)}%</td><td>${c.clean ? 'نضيف' : 'مش نضيف'}</td></tr>`;
  }).join('');
  $('cands').innerHTML = `<table><thead><tr><th>mode</th><th>glyphs</th><th>outliers</th><th>mean p</th><th>الحالة</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/* The reader may turn the photo a quarter turn before segmenting it; the boxes then live in
 * the turned frame, so the preview has to be turned the same way or the labels land wrong. */
function rotatedCanvas(src, dir) {
  const c = document.createElement('canvas');
  c.width = src.height;
  c.height = src.width;
  const g = c.getContext('2d');
  g.translate(c.width / 2, c.height / 2);
  g.rotate((dir * Math.PI) / 2);
  g.drawImage(src, -src.width / 2, -src.height / 2);
  return c;
}

function orientNote(res) {
  const el = $('orient');
  if (!el) return;
  if (res.orient !== 'v') { el.textContent = ''; el.hidden = true; return; }
  el.hidden = false;
  el.textContent = res.rot
    ? `اتجاه الكتابة: بالطول — القارئ لفّ الصورة ٩٠° ${res.rot > 0 ? 'مع' : 'عكس'} عقارب الساعة وقراها.`
    : 'اتجاه الكتابة: بالطول — القارئ جرّب يلفّها، والقراءة الأفقية كانت أوضح.';
}

function render(res, canvas) {
  const view = res.rot ? rotatedCanvas(canvas, res.rot) : canvas;
  canvas = view;
  orientNote(res);
  $('result').hidden = false;
  $('result').classList.remove('in');
  const warn = $('warn');
  warn.hidden = true;
  if (res.overflow) {
    drawStage(canvas, null);
    $('readAr').textContent = '—';
    $('readEn').textContent = '';
    $('chips').innerHTML = '';
    $('second').textContent = '';
    warn.hidden = false;
    warn.className = 'warn';
    warn.textContent = 'الصورة فيها أكتر من سطر أرقام. القارئ بيقرا سطر واحد بس — صوّر سطر واحد من الأرقام.';
    candTable(res.cands);
    requestAnimationFrame(() => $('result').classList.add('in'));
    window.__result = { string: '', overflow: true, rot: res.rot || 0, orient: res.orient };
    return;
  }
  if (res.empty) {
    drawStage(canvas, null);
    $('readAr').textContent = '—';
    $('readEn').textContent = '';
    $('chips').innerHTML = '';
    $('second').textContent = '';
    warn.hidden = false;
    warn.className = 'warn';
    warn.textContent = 'مفيش حبر واضح في الصورة. جرّب صورة أقرب، بإضاءة أحسن، والحبر غامق على ورق فاتح.';
    candTable(res.cands);
    requestAnimationFrame(() => $('result').classList.add('in'));
    window.__result = { string: '', empty: true, rot: res.rot || 0, orient: res.orient };
    return;
  }
  const best = res.best;
  drawStage(canvas, best);
  const str = best.digits.map((d) => d.digit).join('');
  $('readAr').textContent = toAr(str);
  $('readEn').textContent = str;
  chips(best.digits);

  const notes = [];
  if (!best.clean) notes.push('القراءة مش نضيفة: يبان إن الصورة فيها أكتر من سطر، أو إن الأرقام متلاصقة. صوّر سطر واحد بس.');
  if (best.inkFrac < 0.0015) notes.push('الحبر خفيف جدًا في الصورة، ده بيقلل الدقة.');
  const lowN = best.digits.filter((d) => d.p < 0.7 || d.margin < 0.35).length;
  if (lowN) notes.push(`في ${toAr(lowN)} رقم بثقة قليلة (معلّمين بالأحمر). راجعهم قبل ما تعتمد القراءة.`);
  const diff = res.second ? best.digits.map((d, i) => (d.digit === res.second[i] ? null : i + 1)).filter(Boolean) : [];
  if (diff.length) notes.push(`الموديل التاني مختلف في الموضع ${toAr(diff.join('، '))}.`);
  warn.hidden = notes.length === 0;
  warn.className = 'warn';
  warn.innerHTML = notes.map((n) => `<p>${n}</p>`).join('');

  $('second').textContent = res.second ? `الرأي التاني: ${toAr(res.second.join(''))}` : '';
  candTable(res.cands);
  requestAnimationFrame(() => $('result').classList.add('in'));
  state.last = { str, canvas, best };
  window.__result = {
    string: str, mode: best.mode, n: best.digits.length, clean: best.clean,
    rot: res.rot, orient: res.orient,
    digits: best.digits.map((d) => ({ digit: d.digit, p: +d.p.toFixed(3), runner: d.runner, margin: +d.margin.toFixed(3), hFrac: d.hFrac })),
    second: res.second ? res.second.join('') : null,
    cands: res.cands.map((c) => ({ mode: c.mode, skipped: c.skipped, n: c.n, conf: c.conf, outliers: c.outliers, inkFrac: +c.inkFrac.toFixed(5) })),
  };
}

/* ---------------------------------------------------------------- intake */
const MAX_SIDE = 2400;
function canvasFrom(source, w, h) {
  const c = document.createElement('canvas');
  let scale = 1;
  if (Math.max(w, h) > MAX_SIDE) scale = MAX_SIDE / Math.max(w, h);
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  c.getContext('2d').drawImage(source, 0, 0, c.width, c.height);
  return c;
}

async function handleFile(file) {
  if (!file || state.busy) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = url; });
  URL.revokeObjectURL(url);
  run(canvasFrom(img, img.naturalWidth, img.naturalHeight));
}

async function handleUrl(src) {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise((res, rej) => { img.onload = res; img.onerror = rej; img.src = src; });
  run(canvasFrom(img, img.naturalWidth, img.naturalHeight));
}

function finish(res) {
  render(res, state.pendingCanvas);
  $('busy').hidden = true;
  state.busy = false;
  setStatus('ready', 'القارئ جاهز');
}

function run(canvas) {
  state.busy = true;
  state.pendingCanvas = canvas;
  $('stage').hidden = false;
  $('result').hidden = true;
  const preview = $('preview');
  preview.width = canvas.width; preview.height = canvas.height;
  preview.getContext('2d').drawImage(canvas, 0, 0);
  $('busy').hidden = false;
  setStatus('loading', 'بنقرا الصورة…');
  const ctx = canvas.getContext('2d');
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const w = worker();
  w.postMessage({ type: 'analyze', width: canvas.width, height: canvas.height, buffer: img.data.buffer }, [img.data.buffer]);
}

/* ---------------------------------------------------------------- wiring */
function wire() {
  const file = $('file');
  $('pick').addEventListener('click', () => file.click());
  $('drop').addEventListener('click', (e) => { if (e.target === $('drop')) file.click(); });
  file.addEventListener('change', () => { if (file.files[0]) handleFile(file.files[0]); });
  ['dragenter', 'dragover'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => $('drop').addEventListener(ev, (e) => { e.preventDefault(); $('drop').classList.remove('over'); }));
  $('drop').addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) handleFile(f); });

  let stream = null;
  $('cam').addEventListener('click', async () => {
    $('camPanel').hidden = false;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 } } });
      $('video').srcObject = stream;
      await $('video').play();
    } catch (e) {
      $('camPanel').hidden = true;
      const warn = $('warn');
      $('result').hidden = false;
      warn.hidden = false;
      warn.className = 'warn';
      warn.textContent = 'المتصفح مش سامح بالكاميرا. اسمح بالوصول للكاميرا من إعدادات الموقع، أو ارفع صورة بدالها.';
    }
  });
  $('shoot').addEventListener('click', () => {
    const v = $('video');
    if (!v.videoWidth) return;
    const c = canvasFrom(v, v.videoWidth, v.videoHeight);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    $('camPanel').hidden = true;
    run(c);
  });
  $('camCancel').addEventListener('click', () => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    $('camPanel').hidden = true;
  });

  document.querySelectorAll('[data-sample]').forEach((b) => {
    b.addEventListener('click', () => handleUrl(b.dataset.sample));
  });

  window.addEventListener('resize', () => {
    if (state.last && state.last.canvas && !$('stage').hidden) drawStage(state.last.canvas, state.last.best);
  });
}

document.addEventListener('DOMContentLoaded', () => {
  wire();
  const q = new URLSearchParams(location.search).get('sample');
  if (q) handleUrl(q.startsWith('http') ? q : q.replace(/^\//, '')).catch(() => {});
});
