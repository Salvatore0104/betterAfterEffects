// GPU compute block compressor for QuickTime HAP output (Hap1 / Hap5 / HapY / HapM).
//
// Reads a rendered RGBA8 texture (`t_in`) and writes tightly packed 4x4 compressed
// blocks into `out_blocks` so only the compact compressed payload is read back to CPU:
//   mode 0 (Hap1): DXT1 / BC1 RGB             (8 bytes/block)
//   mode 1 (Hap5): DXT5 / BC3 RGBA            (16 bytes/block)
//   mode 2 (HapY): Scaled YCoCg-DXT5          (16 bytes/block)
//   mode 3 (HapM): YCoCg-DXT5 + BC4 Alpha     (16 B plane 0 + 8 B plane 1)

struct HapParams {
    // x: width, y: height, z: blocks_x, w: blocks_y
    dims: vec4<u32>,
    // x: mode (0..3), y: plane1 offset in u32 words (mode 3 only)
    cfg: vec4<u32>,
}

@group(0) @binding(0) var t_in: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: HapParams;
@group(0) @binding(2) var<storage, read_write> out_blocks: array<u32>;

fn encode_bc4(vals: array<f32, 16>) -> vec2<u32> {
    var lo_v = vals[0];
    var hi_v = vals[0];
    for (var i = 1u; i < 16u; i++) {
        lo_v = min(lo_v, vals[i]);
        hi_v = max(hi_v, vals[i]);
    }
    let a0 = u32(clamp(floor(hi_v + 0.5), 0.0, 255.0));
    let a1 = u32(clamp(floor(lo_v + 0.5), 0.0, 255.0));
    var w0 = a0 | (a1 << 8u);
    var w1 = 0u;
    if a0 == a1 {
        return vec2<u32>(w0, w1);
    }

    let f0 = f32(a0);
    let f1 = f32(a1);
    var pal: array<f32, 8>;
    pal[0] = f0;
    pal[1] = f1;
    pal[2] = (6.0 * f0 + 1.0 * f1) / 7.0;
    pal[3] = (5.0 * f0 + 2.0 * f1) / 7.0;
    pal[4] = (4.0 * f0 + 3.0 * f1) / 7.0;
    pal[5] = (3.0 * f0 + 4.0 * f1) / 7.0;
    pal[6] = (2.0 * f0 + 5.0 * f1) / 7.0;
    pal[7] = (1.0 * f0 + 6.0 * f1) / 7.0;

    for (var i = 0u; i < 16u; i++) {
        let v = vals[i];
        var best = 0u;
        var best_err = 1e20;
        for (var j = 0u; j < 8u; j++) {
            let d = v - pal[j];
            let err = d * d;
            if err < best_err {
                best_err = err;
                best = j;
            }
        }
        let bit = i * 3u;
        if bit < 16u {
            w0 |= best << (16u + bit);
            if bit == 15u {
                w1 |= best >> 1u;
            }
        } else {
            w1 |= best << (bit - 16u);
        }
    }
    return vec2<u32>(w0, w1);
}

fn to_565(c: vec3<f32>) -> u32 {
    let r = u32(clamp(floor(c.x * (31.0 / 255.0) + 0.5), 0.0, 31.0));
    let g = u32(clamp(floor(c.y * (63.0 / 255.0) + 0.5), 0.0, 63.0));
    let b = u32(clamp(floor(c.z * (31.0 / 255.0) + 0.5), 0.0, 31.0));
    return (r << 11u) | (g << 5u) | b;
}

fn expand_565(v: u32) -> vec3<f32> {
    let r5 = (v >> 11u) & 0x1Fu;
    let g6 = (v >> 5u) & 0x3Fu;
    let b5 = v & 0x1Fu;
    return vec3<f32>(
        f32((r5 << 3u) | (r5 >> 2u)),
        f32((g6 << 2u) | (g6 >> 4u)),
        f32((b5 << 3u) | (b5 >> 2u)),
    );
}

fn encode_dxt1(rgb: array<vec3<f32>, 16>) -> vec2<u32> {
    var min_c = rgb[0];
    var max_c = rgb[0];
    for (var i = 1u; i < 16u; i++) {
        min_c = min(min_c, rgb[i]);
        max_c = max(max_c, rgb[i]);
    }
    let inset = (max_c - min_c) * (1.0 / 16.0);
    min_c = clamp(min_c + inset, vec3<f32>(0.0), vec3<f32>(255.0));
    max_c = clamp(max_c - inset, vec3<f32>(0.0), vec3<f32>(255.0));

    let mid = (min_c + max_c) * 0.5;
    var cov_rg = 0.0;
    var cov_bg = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let d = rgb[i] - mid;
        cov_rg += d.x * d.y;
        cov_bg += d.z * d.y;
    }
    if cov_rg < 0.0 {
        let tmp = min_c.x;
        min_c.x = max_c.x;
        max_c.x = tmp;
    }
    if cov_bg < 0.0 {
        let tmp = min_c.z;
        min_c.z = max_c.z;
        max_c.z = tmp;
    }

    var c0 = to_565(max_c);
    var c1 = to_565(min_c);
    if c0 < c1 {
        let tmp = c0;
        c0 = c1;
        c1 = tmp;
    }
    let endpoints = c0 | (c1 << 16u);
    if c0 == c1 {
        return vec2<u32>(endpoints, 0u);
    }

    let p0 = expand_565(c0);
    let p1 = expand_565(c1);
    var pal: array<vec3<f32>, 4>;
    pal[0] = p0;
    pal[1] = p1;
    pal[2] = (2.0 * p0 + p1) * (1.0 / 3.0);
    pal[3] = (p0 + 2.0 * p1) * (1.0 / 3.0);

    var indices = 0u;
    for (var i = 0u; i < 16u; i++) {
        let p = rgb[i];
        var best = 0u;
        var best_err = 1e20;
        for (var j = 0u; j < 4u; j++) {
            let d = p - pal[j];
            let err = dot(d, d);
            if err < best_err {
                best_err = err;
                best = j;
            }
        }
        indices |= best << (i * 2u);
    }
    return vec2<u32>(endpoints, indices);
}

fn encode_ycocg_dxt5(rgb: array<vec3<f32>, 16>) -> vec4<u32> {
    var y_vals: array<f32, 16>;
    var co_vals: array<f32, 16>;
    var cg_vals: array<f32, 16>;
    var max_chroma = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let p = rgb[i];
        y_vals[i] = clamp(0.25 * p.x + 0.5 * p.y + 0.25 * p.z, 0.0, 255.0);
        let co = 0.5 * p.x - 0.5 * p.z;
        let cg = -0.25 * p.x + 0.5 * p.y - 0.25 * p.z;
        co_vals[i] = co;
        cg_vals[i] = cg;
        max_chroma = max(max_chroma, max(abs(co), abs(cg)));
    }

    var scale = 1.0;
    var b5 = 0u;
    if max_chroma < 31.5 {
        scale = 4.0;
        b5 = 3u;
    } else if max_chroma < 63.5 {
        scale = 2.0;
        b5 = 1u;
    }

    var co_s: array<f32, 16>;
    var cg_s: array<f32, 16>;
    var min_c = vec2<f32>(255.0, 255.0);
    var max_c = vec2<f32>(0.0, 0.0);
    for (var i = 0u; i < 16u; i++) {
        let v = clamp(vec2<f32>(co_vals[i], cg_vals[i]) * scale + vec2<f32>(128.0), vec2<f32>(0.0), vec2<f32>(255.0));
        co_s[i] = v.x;
        cg_s[i] = v.y;
        min_c = min(min_c, v);
        max_c = max(max_c, v);
    }

    let inset = (max_c - min_c) * (1.0 / 16.0);
    min_c = clamp(min_c + inset, vec2<f32>(0.0), vec2<f32>(255.0));
    max_c = clamp(max_c - inset, vec2<f32>(0.0), vec2<f32>(255.0));

    let mid = (min_c + max_c) * 0.5;
    var cov = 0.0;
    for (var i = 0u; i < 16u; i++) {
        cov += (co_s[i] - mid.x) * (cg_s[i] - mid.y);
    }
    if cov < 0.0 {
        let tmp = min_c.x;
        min_c.x = max_c.x;
        max_c.x = tmp;
    }

    let r5_max = u32(clamp(floor(max_c.x * (31.0 / 255.0) + 0.5), 0.0, 31.0));
    let g6_max = u32(clamp(floor(max_c.y * (63.0 / 255.0) + 0.5), 0.0, 63.0));
    let r5_min = u32(clamp(floor(min_c.x * (31.0 / 255.0) + 0.5), 0.0, 31.0));
    let g6_min = u32(clamp(floor(min_c.y * (63.0 / 255.0) + 0.5), 0.0, 63.0));
    var c0 = (r5_max << 11u) | (g6_max << 5u) | b5;
    var c1 = (r5_min << 11u) | (g6_min << 5u) | b5;
    if c0 < c1 {
        let tmp = c0;
        c0 = c1;
        c1 = tmp;
    }

    let y_blk = encode_bc4(y_vals);
    let endpoints = c0 | (c1 << 16u);
    if c0 == c1 {
        return vec4<u32>(y_blk.x, y_blk.y, endpoints, 0u);
    }

    let e0 = expand_565(c0).xy;
    let e1 = expand_565(c1).xy;
    var pal: array<vec2<f32>, 4>;
    pal[0] = e0;
    pal[1] = e1;
    pal[2] = (2.0 * e0 + e1) * (1.0 / 3.0);
    pal[3] = (e0 + 2.0 * e1) * (1.0 / 3.0);

    var indices = 0u;
    for (var i = 0u; i < 16u; i++) {
        let p = vec2<f32>(co_s[i], cg_s[i]);
        var best = 0u;
        var best_err = 1e20;
        for (var j = 0u; j < 4u; j++) {
            let d = p - pal[j];
            let err = dot(d, d);
            if err < best_err {
                best_err = err;
                best = j;
            }
        }
        indices |= best << (i * 2u);
    }
    return vec4<u32>(y_blk.x, y_blk.y, endpoints, indices);
}

@compute @workgroup_size(8, 8, 1)
fn cs_hap_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dims.z || gid.y >= params.dims.w {
        return;
    }
    let max_coord = vec2<i32>(i32(params.dims.x) - 1, i32(params.dims.y) - 1);
    let base = vec2<i32>(i32(gid.x * 4u), i32(gid.y * 4u));
    var rgb: array<vec3<f32>, 16>;
    var alpha: array<f32, 16>;
    for (var ly = 0u; ly < 4u; ly++) {
        for (var lx = 0u; lx < 4u; lx++) {
            let coord = clamp(base + vec2<i32>(i32(lx), i32(ly)), vec2<i32>(0), max_coord);
            let px = textureLoad(t_in, coord, 0) * 255.0;
            let k = ly * 4u + lx;
            rgb[k] = px.rgb;
            alpha[k] = px.a;
        }
    }

    let block_idx = gid.y * params.dims.z + gid.x;
    let mode = params.cfg.x;
    if mode == 0u {
        let dxt1 = encode_dxt1(rgb);
        let o = block_idx * 2u;
        out_blocks[o] = dxt1.x;
        out_blocks[o + 1u] = dxt1.y;
    } else if mode == 1u {
        let a_blk = encode_bc4(alpha);
        let c_blk = encode_dxt1(rgb);
        let o = block_idx * 4u;
        out_blocks[o] = a_blk.x;
        out_blocks[o + 1u] = a_blk.y;
        out_blocks[o + 2u] = c_blk.x;
        out_blocks[o + 3u] = c_blk.y;
    } else if mode == 2u {
        let ycocg = encode_ycocg_dxt5(rgb);
        let o = block_idx * 4u;
        out_blocks[o] = ycocg.x;
        out_blocks[o + 1u] = ycocg.y;
        out_blocks[o + 2u] = ycocg.z;
        out_blocks[o + 3u] = ycocg.w;
    } else {
        let ycocg = encode_ycocg_dxt5(rgb);
        let o0 = block_idx * 4u;
        out_blocks[o0] = ycocg.x;
        out_blocks[o0 + 1u] = ycocg.y;
        out_blocks[o0 + 2u] = ycocg.z;
        out_blocks[o0 + 3u] = ycocg.w;
        let a_blk = encode_bc4(alpha);
        let o1 = params.cfg.y + block_idx * 2u;
        out_blocks[o1] = a_blk.x;
        out_blocks[o1 + 1u] = a_blk.y;
    }
}
