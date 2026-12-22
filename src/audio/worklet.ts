// Audio-thread DSP, kept as source text and loaded from a Blob so that no bundler has to know about worklets.
//
// sky-wind   Noise of air tearing past two ears. Aeroacoustic pressure grows with about v^2.75 (intensity ~ v^5.5) and the high
//            band faster still, so the spectrum brightens as well as rises. Every ear has its own turbulence: the lee ear sits in
//            the wake of the head (slow, heavy buffeting), the windward ear in stagnant air (quieter). `lines` adds the aeolian
//            tones of suspension lines, f = 0.2·v/d.
// sky-prop   Blade passages as a phase-locked pulse train exp(s·(cos φ − 1)): one cosine gives the whole harmonic series, `power`
//            sharpens it. Fixed wing: one or two engines beating against each other. Rotor: main slap plus tail rotor and gear whine.
// sky-limit  Bass gathered toward the centre (as every film mix does), then a stereo-linked look-ahead limiter, −1.2 dBFS.
export const WORKLET = /* js */ `
const K = (name, d, lo, hi) => ({ name, defaultValue: d, minValue: lo, maxValue: hi, automationRate: 'k-rate' });
let seed = 0x2545f491; const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed * 4.656612873e-10; };
const TAU = Math.PI * 2;
class Ear {
  constructor() { this.p0 = this.p1 = this.p2 = 0; this.r1 = this.r2 = 0; this.b1 = this.b2 = 0; this.h1 = this.h2 = 0; this.f1 = this.f2 = 0; this.w = new Float64Array(6); this.q = new Float64Array(3); this.bu = 0; this.bt = 0; this.bc = 0; this.fl = Math.random(); this.fa = 1; this.mu = 0; this.mv = 0; this.dc = 0; this.d2 = 0; this.k1 = this.k2 = 0; }
}
class Wind extends AudioWorkletProcessor {
  static get parameterDescriptors() { return [K('v', 0, 0, 120), K('ear', 0, -1, 1), K('buffet', 0.3, 0, 2), K('muffle', 0, 0, 1), K('lines', 0, 0, 5), K('slow', 1, 0.2, 1), K('gain', 1, 0, 4), K('tone', 1, 0.3, 3), K('rumble', 1, 0, 3), K('hiss', 1, 0, 3), K('flap', 1, 0, 3), K('cavity', 0, 0, 5000), K('ring', 0, 0, 3), K('lined', 1, 0.4, 3)]; }
  constructor() { super(); this.e = [new Ear(), new Ear()]; this.v = 0; this.g = 0; this.gust = 0; this.gt = 0; this.wob = 0; this.wt = 0; }
  process(_, outs, P) {
    const O = outs[0], n = O[0].length, dt = n / sampleRate, a = 1 - Math.exp(-dt / 0.05); this.v += (P.v[0] - this.v) * a; this.g += (P.gain[0] - this.g) * a;
    const v = this.v, slow = P.slow[0], mf = P.muffle[0]; if (v < 0.2 || this.g < 1e-4) { for (const c of O) c.fill(0); return true; }
    if ((this.gt -= dt) < 0) { this.gt = 0.4 + Math.random() * 1.6; this.gq = (Math.random() * 2 - 1) * 0.2; } this.gust += ((this.gq || 0) - this.gust) * (1 - Math.exp(-dt / 0.5));
    if ((this.wt -= dt) < 0) { this.wt = 0.2 + Math.random() * 0.8; this.wq = Math.random() * 2 - 1; } this.wob += ((this.wq || 0) - this.wob) * (1 - Math.exp(-dt / 0.35));
    const u = v / 55, L = Math.pow(u, 2.75) * (1 + this.gust) * this.g, bright = Math.pow(u, 0.75), W = (f) => Math.min(1.2, TAU * f * slow / sampleRate);
    const tn = P.tone[0], cr = W((48 + 1.9 * v) * (0.6 + 0.4 * tn)), cb = W((170 + 8.2 * v) * tn), ch = W((620 + 5.5 * v) * (0.5 + 0.5 * tn)), cav = P.cavity[0], ck = W(Math.max(40, cav)), ring = cav > 0 ? P.ring[0] : 0, c0 = 1 - Math.exp(-TAU * 42 / sampleRate), cl = 1 - Math.exp(-TAU * Math.min(12000, 1300 + 66 * v) * slow / sampleRate), cm = 1 - Math.exp(-TAU * (mf > 0.001 ? 15000 * Math.pow(0.03, mf) : 19000) / sampleRate), lines = P.lines[0] * Math.pow(v / 13, 2.2) * this.g;
    for (let c = 0; c < 2; c++) {
      const o = O[c] || O[0], e = this.e[c], face = P.ear[0] * (c ? 1 : -1), wind = Math.max(0, face), lee = Math.max(0, -face), bf = P.buffet[0] * (1 + 1.3 * lee);
      const gR = P.rumble[0] * L * 1.55 * (1 - 0.35 * wind) * (1 + 0.8 * lee), gB = L * 1.2 * (1 - 0.4 * wind) * (1 - 0.1 * lee), gH = P.hiss[0] * L * 0.66 * bright * (1 - 0.3 * wind) * (1 - 0.5 * lee), fr = (9 + 0.42 * v) * slow, gF = P.flap[0] * L * 0.55 * Math.min(1, bf);
      const q = e.q; const ld = P.lined[0]; q[0] = 0.2 * v / (0.0016 * ld); q[1] = 0.2 * v / (0.0022 * ld); q[2] = 0.2 * v / (0.0031 * ld); for (let k = 0; k < 3; k++) q[k] = Math.min(0.9, TAU * q[k] * (1 + 0.05 * this.wob + (c ? 0.004 : -0.004)) * slow / sampleRate);
      for (let i = 0; i < n; i++) {
        const w = rnd(); e.p0 = 0.99765 * e.p0 + w * 0.099046; e.p1 = 0.963 * e.p1 + w * 0.2965164; e.p2 = 0.57 * e.p2 + w * 1.0526913; const pk = (e.p0 + e.p1 + e.p2 + w * 0.1848) * 0.18;
        if ((e.bc -= 1) < 0) { e.bc = sampleRate * (0.03 + 0.16 * Math.random()) / slow; const r = Math.random(); e.bt = r * r * 2.2; } e.bu += (e.bt - e.bu) * 0.0011;
        e.r1 += cr * e.r2; let hp = pk - e.r1 - 1.1 * e.r2; e.r2 += cr * hp; const rum = e.r1;                          // low rumble
        e.b1 += cb * e.b2; hp = pk - e.b1 - 1.6 * e.b2; e.b2 += cb * hp; const body = e.b2;                              // body
        e.h1 += ch * e.h2; hp = w * 0.5 - e.h1 - 1.3 * e.h2; e.h2 += ch * hp; e.f1 += cl * (hp - e.f1); e.f2 += cl * (e.f1 - e.f2); const his = e.f2; // hiss
        e.fl += fr / sampleRate; if (e.fl >= 1) { e.fl -= 1 + (Math.random() - 0.5) * 0.35; e.fa = 0.4 + 0.9 * Math.random(); } const fx = e.fl < 0 ? 0 : e.fl, flap = Math.exp(-fx * 5.5) * e.fa; // cloth cracking behind the head
        let y = gR * rum * (1 + bf * (e.bu - 0.7)) + gB * body * (1 + 0.35 * bf * (e.bu - 0.7)) + gH * his * (0.8 + 0.25 * e.bu) + gF * body * flap;
        if (lines > 0.0005) { const x = w * 0.06; let s = 0; for (let k = 0; k < 3; k++) { const z = e.w, j = k * 2; z[j] += q[k] * z[j + 1]; const h = x - z[j] - 0.035 * z[j + 1]; z[j + 1] += q[k] * h; s += z[j + 1] * (k === 1 ? 1 : 0.6); } y += lines * s * 0.055 * (0.55 + 0.5 * e.bu); }
        if (ring > 0) { e.k1 += ck * e.k2; const h = y * 0.4 - e.k1 - 0.16 * e.k2; e.k2 += ck * h; y += ring * 0.45 * e.k2; } e.dc += c0 * (y - e.dc); y -= e.dc; e.d2 += c0 * (y - e.d2); y -= e.d2; e.mu += cm * (y - e.mu); e.mv += cm * (e.mu - e.mv); o[i] = e.mv;
      }
    }
    return true;
  }
}
class Prop extends AudioWorkletProcessor {
  static get parameterDescriptors() { return [K('f', 80, 1, 400), K('power', 0.5, 0, 1.2), K('rotor', 0, 0, 1), K('twin', 0, 0, 1), K('quad', 0, 0, 1), K('edge', 1, 0.3, 3), K('whine', 1, 0.3, 3), K('whineGain', 1, 0, 5), K('rasp', 1, 0, 4), K('gain', 0, 0, 4)]; }
  constructor() { super(); this.c = this.e = 0; this.a = this.b = this.t = this.w1 = this.w2 = 0; this.f = 80; this.g = 0; this.p = 0.5; this.n1 = this.n2 = this.m1 = this.m2 = this.dc = 0; this.drift = 0; this.dt = 0; }
  process(_, outs, P) {
    const o = outs[0][0], n = o.length, h = n / sampleRate, a = 1 - Math.exp(-h / 0.04); this.g += (P.gain[0] - this.g) * a; this.p += (P.power[0] - this.p) * (1 - Math.exp(-h / 0.25)); this.f += (P.f[0] - this.f) * a; if (this.g < 1e-4) { o.fill(0); return true; }
    if ((this.dt -= h) < 0) { this.dt = 0.8 + Math.random() * 2; this.dq = (Math.random() - 0.5) * 0.012; } this.drift += ((this.dq || 0) - this.drift) * h;
    const f = this.f, p = this.p, R = P.rotor[0] > 0.5, tw = P.twin[0], qd = P.quad[0], s = (R ? 11 + 9 * p : 2.2 + 6.5 * p) * P.edge[0], wr = P.whine[0], wg = P.whineGain[0], rs = P.rasp[0], m = 1 / Math.sqrt(TAU * s), da = TAU * f / sampleRate, db = da * (1.006 + this.drift), dt = da * 3.53, c1 = Math.min(1, TAU * (R ? 420 : 950) / sampleRate), dw1 = da * wr * (R ? 96.3 : 52), dw2 = da * wr * (R ? 157.1 : 89);
    for (let i = 0; i < n; i++) {
      this.a += da; if (this.a > TAU) this.a -= TAU; this.b += db; if (this.b > TAU) this.b -= TAU; const A = Math.exp(s * (Math.cos(this.a) - 1)); let y, k; const w = rnd(); this.n1 += c1 * this.n2; const hp = w - this.n1 - 1.4 * this.n2; this.n2 += c1 * hp;
      if (R) { this.t += dt; if (this.t > TAU) this.t -= TAU; y = 1.5 * (A - m) + 0.22 * Math.sin(this.t) + 0.12 * Math.sin(2 * this.t + 1); k = 0.12 + 1.3 * A; }
      else { const B = tw > 0 ? Math.exp(s * (Math.cos(this.b) - 1)) : 0; y = (A - m) + tw * (B - m); k = 0.25 + 0.7 * (A + tw * B); if (qd > 0) { this.c += da * 0.9955; if (this.c > TAU) this.c -= TAU; this.e += da * (1.0025 - this.drift); if (this.e > TAU) this.e -= TAU; const E = qd * (Math.exp(s * (Math.cos(this.c) - 1)) + Math.exp(s * (Math.cos(this.e) - 1)) - 2 * m); y += E; k += 0.4 * E; } }
      this.w1 += dw1; if (this.w1 > TAU) this.w1 -= TAU; this.w2 += dw2; if (this.w2 > TAU) this.w2 -= TAU; const wh = (Math.sin(this.w1) + 0.5 * Math.sin(this.w2)) * wg * (R ? 0.02 : 0.006) * (0.4 + p);
      const z = y * 0.5 + rs * this.n2 * k * (0.3 + 0.5 * p) + wh; this.dc += 0.0008 * (z - this.dc); o[i] = (z - this.dc) * this.g * (0.45 + 0.55 * p);
    }
    return true;
  }
}
class Limit extends AudioWorkletProcessor {
  constructor() { super(); this.N = Math.round(sampleRate * 0.004); this.d = [new Float32Array(this.N), new Float32Array(this.N)]; this.i = 0; this.g = 1; this.t = 1; this.hold = 0; this.sl = 0; this.cs = 1 - Math.exp(-TAU * 150 / sampleRate); this.r = 1 - Math.exp(-1 / (sampleRate * 0.14)); this.at = 1 - Math.exp(-1 / (this.N * 0.22)); }
  process(ins, outs) {
    const I = ins[0], O = outs[0], n = O[0].length, N = this.N; if (!I.length) { for (const c of O) c.fill(0); }
    const l = I[0], r = I[1] || I[0], x = this.d[0], y = this.d[1], C = 0.84;
    for (let i = 0; i < n; i++) {
      let a = l ? l[i] : 0, b = r ? r[i] : 0; const sd = (a - b) * 0.5; this.sl += this.cs * (sd - this.sl); const q = 0.72 * this.sl + 0.1 * sd; a -= q; b += q; const p = Math.max(Math.abs(a), Math.abs(b)), want = p > C ? C / p : 1;
      if (want < this.t) { this.t = want; this.hold = N; } else if (this.hold > 0) this.hold--; else this.t += (want - this.t) * this.r;
      this.g += (this.t - this.g) * (this.t < this.g ? this.at : this.r * 4); const u = x[this.i] * this.g, w = y[this.i] * this.g; x[this.i] = a; y[this.i] = b; if (++this.i === N) this.i = 0;
      O[0][i] = u > 0.89 ? 0.89 : u < -0.89 ? -0.89 : u; if (O[1]) O[1][i] = w > 0.89 ? 0.89 : w < -0.89 ? -0.89 : w;
    }
    return true;
  }
}
registerProcessor('sky-wind', Wind); registerProcessor('sky-prop', Prop); registerProcessor('sky-limit', Limit);
`;
