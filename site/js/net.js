/* The trained CustomCNN, forward pass in plain JS. Weights come from models/writer_*.bin,
 * exported from the PyTorch checkpoints with every BatchNorm folded into the conv/linear
 * above it, so this is the same arithmetic the Python model does. */
export class Net {
  constructor(manifest, buf) {
    this.L = {};
    for (const l of manifest.layers) {
      this.L[l.name] = { data: new Float32Array(buf, l.offset, l.shape.reduce((a, b) => a * b, 1)), shape: l.shape };
    }
  }

  static async load(base, name) {
    const [man, bin] = await Promise.all([
      fetch(`${base}models/${name}.json`).then((r) => r.json()),
      fetch(`${base}models/${name}.bin`).then((r) => r.arrayBuffer()),
    ]);
    return new Net(man, bin);
  }

  conv(src, cin, win, hin, w, b, cout) {           // 3x3, pad 1, stride 1, then ReLU
    const out = new Float32Array(cout * win * hin);
    const wd = w.data, bd = b.data;
    for (let o = 0; o < cout; o++) {
      const wo = o * cin * 9, bo = bd[o];
      for (let y = 0; y < hin; y++) {
        for (let x = 0; x < win; x++) {
          let acc = bo;
          for (let c = 0; c < cin; c++) {
            const sc = c * win * hin, wc = wo + c * 9;
            for (let ky = -1; ky <= 1; ky++) {
              const yy = y + ky;
              if (yy < 0 || yy >= hin) continue;
              const row = yy * win;
              for (let kx = -1; kx <= 1; kx++) {
                const xx = x + kx;
                if (xx < 0 || xx >= win) continue;
                acc += src[sc + row + xx] * wd[wc + (ky + 1) * 3 + (kx + 1)];
              }
            }
          }
          out[o * win * hin + y * win + x] = acc > 0 ? acc : 0;
        }
      }
    }
    return out;
  }

  maxpool2(src, c, win, hin) {
    const ow = win >> 1, oh = hin >> 1;
    const out = new Float32Array(c * ow * oh);
    for (let ch = 0; ch < c; ch++) {
      const s = ch * win * hin, o = ch * ow * oh;
      for (let y = 0; y < oh; y++) {
        for (let x = 0; x < ow; x++) {
          const i0 = s + (y * 2) * win + x * 2;
          const a = src[i0], b = src[i0 + 1], cc = src[i0 + win], d = src[i0 + win + 1];
          out[o + y * ow + x] = Math.max(a, b, cc, d);
        }
      }
    }
    return out;
  }

  forward(img) {                                    // img: Float32Array(784), 0..255 -> logits(10)
    const L = this.L;
    let x = new Float32Array(784);
    for (let i = 0; i < 784; i++) x[i] = ((img[i] / 255) - 0.1307) / 0.3081;
    x = this.conv(x, 1, 28, 28, L['c0.w'], L['c0.b'], 16);
    x = this.conv(x, 16, 28, 28, L['c1.w'], L['c1.b'], 16);
    x = this.maxpool2(x, 16, 28, 28);               // 14
    x = this.conv(x, 16, 14, 14, L['c2.w'], L['c2.b'], 32);
    x = this.conv(x, 32, 14, 14, L['c3.w'], L['c3.b'], 32);
    x = this.maxpool2(x, 32, 14, 14);               // 7
    x = this.conv(x, 32, 7, 7, L['c4.w'], L['c4.b'], 64);
    x = this.conv(x, 64, 7, 7, L['c5.w'], L['c5.b'], 64);
    x = this.maxpool2(x, 64, 7, 7);                 // 3
    const fw = L['fc0.w'], fb = L['fc0.b'], gw = L['fc1.w'], gb = L['fc1.b'];
    const h = new Float32Array(128);
    for (let o = 0; o < 128; o++) {
      let acc = fb.data[o];
      const base = o * 576;
      for (let i = 0; i < 576; i++) acc += x[i] * fw.data[base + i];
      h[o] = acc > 0 ? acc : 0;
    }
    const out = new Float32Array(10);
    for (let o = 0; o < 10; o++) {
      let acc = gb.data[o];
      const base = o * 128;
      for (let i = 0; i < 128; i++) acc += h[i] * gw.data[base + i];
      out[o] = acc;
    }
    return out;
  }
}

export function softmax(logits) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const e = new Float32Array(logits.length);
  let s = 0;
  for (let i = 0; i < logits.length; i++) { e[i] = Math.exp(logits[i] - mx); s += e[i]; }
  for (let i = 0; i < e.length; i++) e[i] /= s;
  return e;
}
