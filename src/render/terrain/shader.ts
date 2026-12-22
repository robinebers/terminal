export const TERRAIN_VS = /* wgsl */ `
struct Patch { o: vec2f, size: f32, lod: f32 }; // camera-relative corner
@group(2) @binding(0) var<storage, read> patches: array<Patch>;
@group(2) @binding(1) var<uniform> TU: TerrainU;
/** Clipmap level that contains a point, with a smooth hand-over near each level's edge. */
fn contLevel(w: vec2f) -> f32 {
  let m = max(abs(w.x), abs(w.y)) / F.terrainInfo.y; let k = max(ceil(log2(max(m / 0.96, 1e-6))), 0.0);
  return min(k + smoothstep(0.80, 0.955, m / exp2(k)), F.terrainInfo.x - 1.0);
}
fn heightLod(w: vec2f, lod: f32) -> f32 {
  let l = clamp(max(contLevel(w), lod), 0.0, F.terrainInfo.x - 1.0); let a = floor(l); let f = l - a; let h = heightAtLevel(w, a);
  if (f < 0.001) { return h; } return mix(h, heightAtLevel(w, min(a + 1.0, F.terrainInfo.x - 1.0)), f);
}
struct PV { rel: vec3f, morph: f32 };
fn patchVertex(vi: u32, ii: u32, morphing: bool) -> PV {
  let P = patches[ii]; var g = vec2f(f32(vi % 65u), f32(vi / 65u)); let cell = P.size / 64.0; var xz = P.o + g * cell; var m = 0.0;
  if (morphing) {
    let y0 = max(heightLod(xz + F.camPos.xz, P.lod), TU.sea) - F.camPos.y; let r = TU.range * P.size; let d = length(vec3f(xz.x, y0, xz.y));
    m = clamp((d - 0.8 * r) / (0.2 * r), 0.0, 1.0); g -= fract(g * 0.5) * 2.0 * m; xz = P.o + g * cell;
  }
  let y = max(heightLod(xz + F.camPos.xz, P.lod + m), TU.sea) - F.camPos.y; return PV(vec3f(xz.x, y, xz.y), m);
}
//MAIN
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) cur: vec4f, @location(2) prev: vec4f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let p = patchVertex(vi, ii, true); var o: V; o.pos = relToClip(p.rel); o.rel = p.rel; o.cur = relToClipNJ(p.rel); o.prev = prevRelToClip(p.rel + F.camDelta); return o;
}
`;

/** Plant shade, one clipmap level: C = level, plant height, contrast of a dot that starts to count / counts fully. */
export const COVER_FS = /* wgsl */ `
@group(1) @binding(0) var<uniform> C: vec4f;
fn plant(w: vec2f) -> f32 {
  let ext = 2.0 * F.terrainInfo.y * exp2(C.x); let uv = w / ext + 0.5; let t = ext / F.terrainInfo.w; let c = luma(textureSampleLevel(colorTex, sLinear, uv, i32(C.x), max(log2(ext / 2048.0 / t), 0.0)).rgb); let b = luma(textureSampleLevel(colorTex, sLinear, uv, i32(C.x), log2(5.0 / t)).rgb);
  return smoothstep(C.z, C.w, (b - c) / max(b, 0.01));
}
@fragment fn fs(i: FsOut) -> @location(0) vec4f {
  let ext = 2.0 * F.terrainInfo.y * exp2(C.x); let w = (i.uv - 0.5) * ext; let n = terrainNormal(w, max(C.x + 1.0, 3.0)); let level = smoothstep(0.72, 0.88, n.y); if (level <= 0.0) { return vec4f(0.0); }
  let h = length(F.sunDir.xz); let s = F.sunDir.xz / h; let climb = max(F.sunDir.y / h + dot(n.xz, s) / n.y, 0.05); /* of the ray above the ground, which may rise toward the sun */ let reach = min(C.y / climb, 30.0); var sh = 0.0;
  for (var j = 0; j < 16; j++) { let d = reach * (f32(j) + 0.7) / 16.0; sh = max(sh, smoothstep(0.0, 0.35 * C.y, plant(w + s * d) * C.y - d * climb)); }
  return vec4f(sh * level, plant(w) * level, 0.0, 0.0);
}`;

export const TERRAIN_FS = /* wgsl */ `
@group(3) @binding(0) var detA: texture_2d_array<f32>; // albedo, height
@group(3) @binding(1) var detN: texture_2d_array<f32>; // normal xy, roughness, ao
@group(3) @binding(2) var waveT: texture_2d<f32>;
@group(3) @binding(4) var coverT: texture_2d_array<f32>; // r = shadow thrown by low plants, g = the plants
@group(3) @binding(3) var noiseT: texture_2d<f32>; // tiling fractal noise, 8 (rg) / 32 (b) cells per tile; mipmaps filter it for free
/** Fractal noise, about -1 … 1, base feature size 1 unit of p. Two rotated lookups hide the tiling. */
fn nz(p: vec2f) -> f32 { return (textureSample(noiseT, sRepeat, p * 0.125).r + textureSample(noiseT, sRepeat, mat2x2f(0.8, 0.6, -0.6, 0.8) * p * 0.0473 + 0.31).g - 1.0) * 1.45; }
fn nz1(p: vec2f) -> f32 { return (textureSample(noiseT, sRepeat, p * 0.125).r * 2.0 - 1.0) * 1.1; }
fn nzHi(p: vec2f) -> f32 { return (textureSample(noiseT, sRepeat, p * 0.03125).b * 2.0 - 1.0) * 1.1; }
const D_GRASS = 0; const D_DRY = 1; const D_SAND = 2; const D_STONES = 3; const D_DIRT = 4; const D_STRATA = 5; const D_ROCK = 6; const D_SNOW = 7; const D_ASPHALT = 8; const D_FOREST = 9;

fn nrmAt(w: vec2f, l: f32) -> vec3f {
  let e = 2.0 * F.terrainInfo.y * exp2(l) / F.terrainInfo.z;
  let hx = heightAtLevel(w + vec2f(e, 0.0), l) - heightAtLevel(w - vec2f(e, 0.0), l); let hz = heightAtLevel(w + vec2f(0.0, e), l) - heightAtLevel(w - vec2f(0.0, e), l);
  return normalize(vec3f(-hx, 2.0 * e, -hz));
}

// ------------------------------------------------------------ water
fn waveLayer(p: vec2f, tile: f32, ang: f32, speed: f32) -> vec4f {
  let c = cos(ang); let s = sin(ang); let q = mat2x2f(c, -s, s, c) * p / tile; let t = F.time * speed / tile;
  let a = textureSample(waveT, sRepeat, q - vec2f(t, 0.0)); let b = textureSample(waveT, sRepeat, q * 1.31 + vec2f(-t * 1.1, 0.37 + t * 0.21)); let v = (a.xy + b.xy - 1.0) * 2.5;
  return vec4f(mat2x2f(c, s, -s, c) * v, a.z, b.z);
}
fn waterSurface(w: vec2f, dist: f32, foot: f32, sdf: f32, texel: f32, img: vec3f, V: vec3f) -> Surface {
  var s = surfaceDefault(); s.model = SM_WATER; let shoreM = max(sdf, 0.0) * 32.0 * texel; // metres from the shore, up to 16 texels
  let bed = heightAtLevel(w, max(terrainLevel(w), 0.0)); let open_ = TU.sea > -1e4 && bed < TU.sea + 0.7; var depth = shoreM * 0.3 + 0.25; if (open_) { let soft = heightAtLevel(w, max(terrainLevel(w), 4.0)); depth = max(TU.sea - mix(bed, soft, 0.8), min(shoreM * 0.08, 0.6) + 0.04); }
  // wind: gust patches, slicks and streaks roughen the sea at every scale seen from altitude
  let wd = vec2f(cos(TU.waveDir), sin(TU.waveDir)); let al = dot(w, wd); let ac = dot(w, vec2f(-wd.y, wd.x));
  let g = nz(vec2f(al * 0.0011 - F.time * 0.004, ac * 0.0021)) * 0.9 * clamp(1.3 - foot / 90.0, 0.0, 1.0) + nz(vec2f(al, ac * 1.7) * 0.011) * 0.45 * clamp(1.3 - foot / 14.0, 0.0, 1.0); let calm = smoothstep(2.0, 30.0, depth * 6.0) * 0.75 + 0.25;
  let u = clamp(0.7 + g * 0.8, 0.2, 1.6) * calm * TU.waveAmp;
  var slope = vec2f(0.0); var lost = 0.0; var hh = 0.0;
  let tiles = array<vec3f, 4>(vec3f(61.0, 0.028, 5.4), vec3f(17.0, 0.050, 3.2), vec3f(4.7, 0.075, 1.9), vec3f(1.35, 0.085, 1.0));
  for (var i = 0; i < 4; i++) { let T = tiles[i]; let lam = T.x / 14.0; let k = clamp(1.25 - foot / lam, 0.0, 1.0) * smoothstep(T.x * 260.0, T.x * 90.0, dist); let a = T.y * u;
    if (k > 0.0) { let v = waveLayer(w, T.x, TU.waveDir * -1.0 + f32(i) * 0.7 - 0.8, T.z); slope += v.xy * a * k; hh += v.z * a * k; } lost += a * a * (1.0 - k * k); }
  s.normal = normalize(vec3f(-slope.x, 1.0, -slope.y)); s.custom.y = clamp((lost + 0.0006) * 8.0, 0.0, 1.0);
  // body colour: sand seen through absorbing water, over the in-scattering of the water itself
  let absorb = vec3f(0.42, 0.075, 0.055) * (1.0 + TU.turbidity); let sand = vec3f(0.52, 0.46, 0.34) * (0.8 + 0.25 * nz(w * 0.021) * clamp(1.3 - foot / 12.0, 0.0, 1.0)); let T2 = exp(-absorb * depth * 2.3);
  let scat = TU.deep * (1.0 + 0.35 * g) + vec3f(0.0, 0.055, 0.052) * exp(-depth * 0.16) * (1.0 - exp(-depth * 1.4));
  if (open_) { s.albedo = mix(scat, sand, T2); } else if (TU.sea > -1e4) { s.albedo = mix(vec3f(0.018, 0.055, 0.05), clamp(img, vec3f(0.01), vec3f(0.2)), 0.35); } else { s.albedo = mix(TU.deep, clamp(img, vec3f(0.01), vec3f(0.5)), 0.55); }
  // shore break
  let sh = shoreM + nz(w * 0.09 + F.time * 0.05) * 2.2; let run = smoothstep(4.5, 0.3, abs(sh - 2.4 - 1.7 * sin(F.time * 0.55 + nz(w * 0.018) * 5.0))); let fo = run * smoothstep(0.05, 0.6, 0.5 + 0.9 * nz(w * 0.8)) * smoothstep(0.9, 0.05, foot);
  s.custom.x = clamp(fo * 0.5 * smoothstep(9.0, 3.0, shoreM), 0.0, 1.0) * select(0.0, 1.0, open_); s.roughness = 0.05; return s;
}

// ------------------------------------------------------------ ground detail
struct Det { a: vec3f, h: f32, n: vec2f, r: f32, ao: f32 };
fn detail(p: vec2f, l: i32, tile: f32) -> Det {
  // no visible tiling: slow noise picks one of many shifted copies of the texture and blends over to the next (after Quilez)
  let k = nz1(p / (tile * 5.0)) * 5.0 + 20.0; let ia = floor(k); let oa = sin(vec2f(3.0, 7.0) * ia) * 3.17; let ob = sin(vec2f(3.0, 7.0) * (ia + 1.0)) * 3.17; let q = p / tile;
  let ca = textureSampleBias(detA, sRepeat, q + oa, l, -0.7); let cb = textureSampleBias(detA, sRepeat, q + ob, l, -0.7); let f = smoothstep(0.2, 0.8, fract(k) - 0.35 * (ca.a - cb.a)); let c = mix(ca, cb, f);
  let n = mix(textureSampleBias(detN, sRepeat, q + oa, l, -0.7), textureSampleBias(detN, sRepeat, q + ob, l, -0.7), f); let avg = textureSampleLevel(detA, sLinear, vec2f(0.5), l, 8.0).rgb;
  let big = 1.0 + 0.22 * nz1(p / (tile * 1.9) + 3.3); // clumps larger than the texture itself
  return Det(c.rgb / avg * big, c.a, (n.xy - 0.5) * 2.4, n.z, n.w);
}
struct Tri { a: vec3f, n: vec3f, r: f32, ao: f32 };
/** Rock on steep faces, projected from the sides at three scales so cliffs have structure from 5 m to 5 km. */
fn cliff(w: vec3f, n: vec3f, l: i32, foot: f32) -> Tri {
  var bw = pow(abs(n), vec3f(5.0)); bw /= (bw.x + bw.y + bw.z); let avg = textureSampleLevel(detA, sLinear, vec2f(0.5), l, 8.0).rgb; var a = vec3f(1.0); var nn = vec3f(0.0); var r = 0.8; var ao = 1.0;
  let sc = array<vec2f, 3>(vec2f(5.5, 0.9), vec2f(38.0, 0.75), vec2f(240.0, 0.6));
  for (var i = 0; i < 3; i++) {
    let k = 1.0 / sc[i].x; let fade = clamp(1.4 - foot * k * 22.0, 0.0, 1.0); if (fade <= 0.0) { continue; }
    let px = w.zy * vec2f(1.0, -1.0) * k; let pz = w.xy * vec2f(1.0, -1.0) * k; let py = w.xz * k;
    let cx = textureSampleBias(detA, sRepeat, px, l, -0.7); let cz = textureSampleBias(detA, sRepeat, pz, l, -0.7); let cy = textureSampleBias(detA, sRepeat, py, l, -0.7); let c = (cx.rgb * bw.x + cz.rgb * bw.z + cy.rgb * bw.y) / avg;
    a *= mix(vec3f(1.0), c, sc[i].y * fade); let nx = textureSampleBias(detN, sRepeat, px, l, -0.7); let nz = textureSampleBias(detN, sRepeat, pz, l, -0.7); let ny = textureSampleBias(detN, sRepeat, py, l, -0.7);
    let tx = (nx.xy - 0.5) * 2.0; let tz = (nz.xy - 0.5) * 2.0; let ty = (ny.xy - 0.5) * 2.0;
    nn += (vec3f(0.0, tx.y, tx.x) * bw.x + vec3f(tz.x, tz.y, 0.0) * bw.z + vec3f(ty.x, 0.0, -ty.y) * bw.y) * fade * sc[i].y; ao *= mix(1.0, nx.w * bw.x + nz.w * bw.z + ny.w * bw.y, fade * 0.8); r = mix(r, nx.z * bw.x + nz.z * bw.z + ny.z * bw.y, fade * 0.5);
  }
  return Tri(a, nn, r, ao);
}

@fragment fn fs(i: V) -> GBufOut {
  let w = F.camPos.xz + i.rel.xz; let crel = curve(i.rel); let dist = length(crel); let Vv = -crel / dist; let bn = ign(i.pos.xy); let bn2 = blueNoise(i.pos.xy);
  let dx = dpdx(i.rel.xz); let dy = dpdy(i.rel.xz); let foot = sqrt(max(dot(dx, dx), dot(dy, dy))); let footMin = sqrt(min(dot(dx, dx), dot(dy, dy)));
  // stochastic hand-over between clipmap levels: one sample per texture, TAA resolves the blend
  let cont = contLevel(w); let L = min(floor(cont + bn * 0.999), F.terrainInfo.x - 1.0); let li = i32(L); let ext = 2.0 * F.terrainInfo.y * exp2(L); let uv = w / ext + 0.5;
  let sharp = 0.6 / ext; /* 0.75 render scale plus temporal accumulation: pick mips about 0.7 level finer */ var img0 = textureSampleGrad(colorTex, sRepeat, uv, li, dx * sharp, dy * sharp).rgb; var texC = ext / 4096.0;
  for (var q = 0; q < 4; q++) { let I = TU.inset[q]; if (I.w < 0.5) { break; } let p = (w - I.xy) / (2.0 * I.z); let m = max(abs(p.x), abs(p.y)); if (m < 0.5 && ext > 2.0 * I.z) { let g = 0.3 / I.z; img0 = mix(img0, textureSampleGrad(colorTex, sLinear, p + 0.5, i32(F.terrainInfo.x) + q, dx * g, dy * g).rgb, smoothstep(0.5, 0.487, m)); texC = 2.0 * I.z / 4096.0; break; } }
   let aux = textureSampleGrad(auxTex, sLinear, uv, li, dx / ext, dy / ext); let texA = ext / 2048.0;
  let baked = 1.0 - aux.a; var img = img0 * mix(vec3f(1.0), TU.shadowTint * TU.shadowLift, smoothstep(0.1, 0.9, baked) * (1.0 - smoothstep(0.12, 0.4, luma(img0))));
  if (TU.sandMix > 0.0) { img = mix(img, luma(img) * TU.sand, TU.sandMix * smoothstep(0.97, 1.12, img.r / max(img.g, 1e-3)) * (1.0 - 0.7 * aux.g)); }
  let sdf = aux.r - 128.0 / 255.0 - select(0.0, 0.020, TU.sea < -1e4 && L >= 3.0); /* streams thinner than about a texel are drawn by the photograph */ let sdW = clamp(foot / (32.0 * texA), 0.004, 0.3); let water = smoothstep(-sdW, sdW, sdf);
  // inland water needs a bed: streams mapped straight down a mountainside stay rock
  if (water > bn2.y && (TU.sea > -1e4 || nrmAt(w, max(floor(cont), 3.0)).y > 0.9)) { var s = waterSurface(w, dist, foot, sdf, texA, img, Vv); s.velocity = velocityUV(i.cur, i.prev); return packGBuffer(s); }

  var s = surfaceDefault(); let lodN = clamp(max(cont, log2(max(footMin * 1.2, 0.01) / 0.25)), 0.0, F.terrainInfo.x - 1.0); let ln = min(floor(lodN + bn2.x), F.terrainInfo.x - 1.0); var n = nrmAt(w, ln);
  // Far away the triangles of the mesh cut the corners of a cliff: the surface drawn is a wall where the height map still says meadow, and the meadow's colour would be dragged down it. There the drawn surface decides.
  var gn = normalize(cross(dpdy(i.rel), dpdx(i.rel))); gn *= sign(gn.y); let cutK = smoothstep(0.10, 0.30, n.y - gn.y + 0.05 * nz1(w * 0.11 + (F.camPos.y + i.rel.y) * 0.07)) * smoothstep(0.78, 0.6, gn.y) * smoothstep(30.0, 90.0, dist); n = normalize(mix(n, gn, cutK));
  s.albedo = img; s.roughness = 0.88; s.normal = n; let wy = F.camPos.y + i.rel.y; let lum = luma(img); let mx = max(img.r, max(img.g, img.b)); let mn = min(img.r, min(img.g, img.b)); let sat = (mx - mn) / max(mx, 1e-3);
  let green = smoothstep(0.02, 0.22, (img.g - max(img.r, img.b)) / max(mx, 1e-3) + 0.03); let steep = smoothstep(0.80, 0.56, n.y); let beach = 1.0 - smoothstep(0.0, 0.10, abs(sdf + 0.02));

  // cliffs and rock
  if (steep > 0.01) {
    let blur = textureSampleLevel(colorTex, sLinear, uv, li, max(clamp(log2(28.0 * 4096.0 / ext), 0.0, 8.0), log2(max(foot * 4096.0 / ext, 1.0)) + 1.0)).rgb; let t = cliff(vec3f(w.x, wy, w.y), n, i32(TU.cliffLayer), foot); var rock = mix(img, blur, 0.95 * steep) * TU.rockTint * t.a;
    if (TU.strata > 0.0) { let b = wy + 6.0 * nz1(w * 0.004) + 1.2 * nz1(w * 0.05); let f1 = nz1(vec2f(b * 0.16, 3.0)); let f2 = nz1(vec2f(b * 0.71, 9.0)); let k = clamp(1.3 - foot * 0.35, 0.0, 1.0); rock *= 1.0 + TU.strata * (0.16 * f1 + 0.12 * f2 * k); }
    let wall = smoothstep(0.62, 0.36, n.y) * TU.wallMix;
    if (wall > 0.01) { // seen from above a cliff is a few smeared pixels: rebuild it as bare rock with water stains, lichen and iron
      let q = select(w.y, w.x, abs(n.z) > abs(n.x)); let run = nz(vec2f(q * 0.11, wy * 0.0065)); let fine = nz1(vec2f(q * 0.55, wy * 0.021)); let patchy = nz(vec2f(q, wy) * 0.017 + 3.7);
      var bare = TU.wall * clamp(luma(blur) / 0.17, 0.75, 1.25) * mix(vec3f(1.0), vec3f(1.14, 1.0, 0.80), smoothstep(-0.1, 0.8, patchy)) * (1.0 + 0.16 * patchy);
      bare *= mix(1.0, 0.42, smoothstep(0.12, 0.75, run + 0.3 * fine)); let ledge = smoothstep(0.42, 0.62, n.y + 0.12 * fine); bare = mix(bare, blur * 0.9, ledge * 0.7); rock = mix(rock, bare * t.a, wall);
    }
    s.albedo = mix(s.albedo, clamp(rock, vec3f(0.0), vec3f(0.85)), steep); // a height field has only a few texels across a cliff, which reads as organ pipes: take the big shape from a coarser level, the rest from the rock
    let big = nrmAt(w, min(ln + 2.0, F.terrainInfo.x - 1.0)); s.normal = normalize(mix(n, big, wall * 0.62 * (1.0 - cutK)) + t.n * steep * (0.9 + 0.5 * wall)); s.ao *= mix(1.0, t.ao, steep); s.roughness = mix(s.roughness, clamp(t.r, 0.55, 1.0), steep);
  }

  // Distance-scaled relief: the photograph runs out of detail beyond a few hundred metres on open slopes. Rock structure is fractal, so the
  // same scanned rock at a tile size that follows the pixel footprint keeps slopes crisp at every range.
  let macro_ = TU.macroK * smoothstep(0.985, 0.90, n.y) * smoothstep(120.0, 420.0, dist) * smoothstep(16000.0, 6000.0, dist);
  if (macro_ > 0.02) {
    let tile = 6.0 * exp2(floor(clamp(log2(max(footMin, 0.02) * 62.0), 0.0, 7.0) + bn2.w)); let k = 1.0 / tile; let ax = abs(n.x) > abs(n.z); let pv = vec2f(select(w.x, w.y, ax), -wy * 1.15); let q = mix(w, pv, step(n.y, 0.78 + 0.12 * (bn2.x - 0.5))) * k;
    let c = textureSampleLevel(detA, sRepeat, q, D_ROCK, 1.6 + 0.5 * bn); let m = textureSampleLevel(detN, sRepeat, q, D_ROCK, 1.6 + 0.5 * bn); let av = textureSampleLevel(detA, sLinear, vec2f(0.5), D_ROCK, 8.0).rgb;
    let soft = 1.0 - 0.55 * smoothstep(0.35, 0.6, lum); /* snow stays smoother than rock */ let g = clamp(luma(c.rgb) / luma(av), 0.3, 2.2); s.albedo *= pow(g, macro_ * 1.35 * soft); s.ao *= mix(1.0, m.w, macro_ * 0.7);
    let t = (m.xy - 0.5) * 2.0; s.normal = normalize(s.normal + vec3f(t.x, 0.0, -t.y) * macro_ * 1.7 * soft);
  }

  // close-range ground
  let near = smoothstep(260.0, 30.0, dist) * (1.0 - steep) * TU.detail;
  if (near > 0.003) {
    let p = w; let nz = nz(w * 0.23); let paved = aux.g; var wt = array<f32, 5>(green * (1.0 - paved), (1.0 - green) * (1.0 - paved) * smoothstep(0.34, 0.16, lum), (1.0 - green) * (1.0 - paved) * smoothstep(0.16, 0.36, lum) , paved, beach * 0.0); let layers = array<i32, 5>(D_GRASS, D_DIRT, D_SAND, i32(TU.pavedLayer), D_STONES); let tiles = array<f32, 5>(1.7, 2.3, 2.6, 3.1, 2.0);
    var a = 0; var b = 1; if (wt[1] > wt[0]) { a = 1; b = 0; } for (var k = 2; k < 5; k++) { if (wt[k] > wt[a]) { b = a; a = k; } else if (wt[k] > wt[b]) { b = k; } }
    let A = detail(p, layers[a], tiles[a]); var a1 = A.a; var n1 = A.n; var r1 = A.r; var o1 = A.ao;
    if (wt[b] > 0.06) { let B = detail(p, layers[b], tiles[b]); let ha = A.h + wt[a] + nz * 0.1; let hb = B.h + wt[b]; let m = max(ha, hb) - 0.18; let ka = max(ha - m, 0.0); let kb = max(hb - m, 0.0); let f = kb / max(ka + kb, 1e-4); a1 = mix(a1, B.a, f); n1 = mix(n1, B.n, f); r1 = mix(r1, B.r, f); o1 = mix(o1, B.ao, f); }
    s.albedo *= mix(vec3f(1.0), clamp(a1, vec3f(0.25), vec3f(2.6)), near * 0.85); s.normal = normalize(s.normal + vec3f(n1.x, 0.0, -n1.y) * near * 0.75); s.roughness = mix(s.roughness, clamp(r1, 0.45, 1.0), near); s.ao *= mix(1.0, o1, near * 0.8);
  }
  // mid-range break-up below the imagery's resolution
  let under = clamp(texC / max(footMin, 1e-3) - 0.8, 0.0, 1.0) * (1.0 - near); if (under > 0.02) { let q = nz1(w / texC * 0.9) * 0.5 + nz1(w / texC * 2.3) * 0.35; s.albedo *= 1.0 + q * under * 0.22; }
  // wet sand along the water
  let wet = smoothstep(-0.10, -0.012, sdf) * step(-1e4, TU.sea) * (1.0 - green) * (1.0 - aux.g); s.albedo *= mix(1.0, 0.62, wet); s.roughness = mix(s.roughness, 0.35, wet * 0.8);

  // low plants beyond the reach of the 3D ones: each dark dot of the photograph gets a sunlit side, a dark side and a shadow. Only the normal turns, so ground that lies in shade anyway stays as it is
  let far = TU.cover * smoothstep(150.0, 360.0, dist) * (1.0 - smoothstep(3.0, 3.8, cont));
  if (far > 0.01) {
    let g = 0.8 / ext; let cv = textureSampleGrad(coverT, sLinear, uv, li, dx * g, dy * g).rg; let mean = textureSampleLevel(coverT, sLinear, uv, li, log2(40.0 * 2048.0 / ext)).rg; let S = F.sunDir; let lit = clamp(0.5 + 0.65 * dot(Vv.xz, normalize(S.xz)), 0.0, 1.0);
    var nn = s.normal - S * max(dot(s.normal, S), 0.0) * cv.x * 0.95 * far; nn = mix(nn, normalize(S + vec3f(0.0, 0.45, 0.0)), cv.y * lit * 0.75 * far); nn -= S * max(dot(nn, S), 0.0) * cv.y * (1.0 - lit) * 0.9 * far; s.normal = normalize(nn);
    s.albedo *= mix(vec3f(1.0), mix(vec3f(1.0), vec3f(0.55, 0.72, 0.66), cv.y) / (1.0 - 0.6 * mean.x), far); s.ao *= 1.0 - 0.3 * cv.y * far;
  }

  // Town beyond the last house that is drawn. Seen at a grazing angle it consists of walls more than of roofs and streets, and under a low sun the walls that face it are several times
  // brighter than the flat ground of the photograph. The normal leans toward the viewer by the visible share of walls (frontal area index 0.24), each block of houses in its own direction.
  let town = TU.town * smoothstep(0.5 * TU.townFrom, TU.townFrom, dist) * smoothstep(5.0, 6.0, cont) * smoothstep(0.40, 0.72, aux.g) * smoothstep(0.90, 0.97, n.y); // from level 6 on the mask means houses, further in it means paved
  if (town > 0.01) {
    let hz = normalize(Vv.xz + vec2f(1e-5, 0.0)); let walls = 1.0 - exp(-0.24 * length(Vv.xz) / max(Vv.y, 0.02)); let cell = floor(w / 90.0); let grain = nz1(w / max(footMin * 2.2, 26.0));
    let turn = (nz1(cell * 7.31 + 0.37) * 0.8) + grain * 0.5; let face = vec2f(hz.x * cos(turn) - hz.y * sin(turn), hz.x * sin(turn) + hz.y * cos(turn)); let k = town * walls * clamp(0.62 + 0.45 * grain, 0.1, 1.0);
    s.normal = normalize(mix(s.normal, vec3f(face.x, 0.18, face.y), k)); s.albedo *= mix(1.0, 0.86 + 0.22 * grain, k); s.ao *= 1.0 - 0.25 * k;
  }

  // seasonal snow
  if (F.snow.z > 0.0) {
    let north = -n.z * 0.5 + n.x * -0.12; let nse = nz(w * 0.0016) * 0.8 + nz(w * 0.021) * 0.35; let line = smoothstep(-1.0, 1.0, (wy - F.snow.x + north * 420.0 + nse * F.snow.y) / F.snow.y); let hold = smoothstep(0.42, 0.68, n.y + nse * 0.16 + 0.10 * (line - 0.5)); let cov = line * hold * F.snow.z * (1.0 - 0.75 * aux.b * (1.0 - line));
    if (cov > 0.02) { let k = smoothstep(0.25, 0.75, cov + (bn2.z - 0.5) * 0.3); var sn = vec3f(0.86, 0.88, 0.91); let d = smoothstep(500.0, 40.0, dist); let sd = detail(w, D_SNOW, 7.0); let dr = nz(vec2f(w.x * 0.05 + w.y * 0.02, w.y * 0.16)); s.albedo = mix(s.albedo, sn * mix(1.0, clamp(sd.a.g, 0.85, 1.1), d) * (0.96 + 0.05 * dr), k); s.normal = normalize(mix(s.normal, n + vec3f(sd.n.x, 0.0, -sd.n.y) * d * 0.25 + vec3f(dr * 0.05, 0.0, dr * 0.05), k)); s.roughness = mix(s.roughness, 0.62, k); s.ao = mix(s.ao, 1.0, k); if (k > 0.5) { s.model = SM_SNOW; s.custom = vec3f(1.0, 0.0, 0.0); } }
  }
  if (s.model == SM_STANDARD) { let shine = max(aux.g * select(0.1, 0.75, TU.pavedLayer > 7.5), max(wet, steep * 0.45)); s.custom.x = mix(0.10, 0.45, shine); s.roughness = max(s.roughness, mix(0.92, 0.5, shine)); }
  s.roughness = specularAA(s.normal, s.roughness); s.velocity = velocityUV(i.cur, i.prev); return packGBuffer(s);
}
`;
