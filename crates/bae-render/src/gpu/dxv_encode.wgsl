// GPU compute block compressor for QuickTime DXV3 output (DXT1 / DXT5 / YCG6 / YG10).
//
// Reads a rendered RGBA8 texture (`t_in`) and writes tightly packed coded-size
// compressed blocks into `out_blocks` so only the compact payload is read back:
//   mode 0 (DXT1): Normal Quality, no alpha              (coded 16x16, 8 B/block)
//   mode 1 (DXT5): Normal Quality, premultiplied alpha   (coded 16x16, 16 B/block)
//   mode 2 (YCG6): High Quality, Y BC4 + 4:2:0 CoCg BC5  (coded 16x8, 8 B + 4 B equiv)
//   mode 3 (YG10): High Quality, YA BC5 + 4:2:0 CoCg BC5 (coded 16x8, 16 B + 4 B equiv)

struct DxvParams {
    // x: width, y: height, z: coded_blocks_x, w: coded_blocks_y
    dims: vec4<u32>,
    // x: mode (0..3), y: plane1 offset in u32 words (modes 2 & 3 only)
    cfg: vec4<u32>,
}

@group(0) @binding(0) var t_in: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: DxvParams;
@group(0) @binding(2) var<storage, read_write> out_blocks: array<u32>;

fn load_px(x: u32, y: u32) -> vec4<f32> {
    if x >= params.dims.x || y >= params.dims.y {
        return vec4<f32>(0.0);
    }
    return textureLoad(t_in, vec2<i32>(i32(x), i32(y)), 0) * 255.0;
}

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

fn to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let y = clamp(0.25 * rgb.x + 0.5 * rgb.y + 0.25 * rgb.z, 0.0, 255.0);
    let co = clamp(0.5 * rgb.x - 0.5 * rgb.z + 128.0, 0.0, 255.0);
    let cg = clamp(-0.25 * rgb.x + 0.5 * rgb.y - 0.25 * rgb.z + 128.0, 0.0, 255.0);
    return vec3<f32>(y, co, cg);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dxv_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dims.z || gid.y >= params.dims.w {
        return;
    }
    let base_x = gid.x * 4u;
    let base_y = gid.y * 4u;
    var rgb: array<vec3<f32>, 16>;
    var alpha: array<f32, 16>;
    for (var ly = 0u; ly < 4u; ly++) {
        for (var lx = 0u; lx < 4u; lx++) {
            let px = load_px(base_x + lx, base_y + ly);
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
    } else {
        var y_vals: array<f32, 16>;
        for (var i = 0u; i < 16u; i++) {
            y_vals[i] = to_ycocg(rgb[i]).x;
        }
        let y_blk = encode_bc4(y_vals);
        if mode == 2u {
            let o = block_idx * 2u;
            out_blocks[o] = y_blk.x;
            out_blocks[o + 1u] = y_blk.y;
        } else {
            let a_blk = encode_bc4(alpha);
            let o = block_idx * 4u;
            out_blocks[o] = y_blk.x;
            out_blocks[o + 1u] = y_blk.y;
            out_blocks[o + 2u] = a_blk.x;
            out_blocks[o + 3u] = a_blk.y;
        }

        // One 4x4 chroma BC5 block per 8x8 pixel region (2x2 luma blocks).
        if (gid.x & 1u) == 0u && (gid.y & 1u) == 0u {
            var co_vals: array<f32, 16>;
            var cg_vals: array<f32, 16>;
            for (var ly = 0u; ly < 4u; ly++) {
                for (var lx = 0u; lx < 4u; lx++) {
                    let x0 = base_x + lx * 2u;
                    let y0 = base_y + ly * 2u;
                    var co_sum = 0.0;
                    var cg_sum = 0.0;
                    for (var dy = 0u; dy < 2u; dy++) {
                        for (var dx = 0u; dx < 2u; dx++) {
                            let ycc = to_ycocg(load_px(x0 + dx, y0 + dy).rgb);
                            co_sum += ycc.y;
                            cg_sum += ycc.z;
                        }
                    }
                    let k = ly * 4u + lx;
                    co_vals[k] = co_sum * 0.25;
                    cg_vals[k] = cg_sum * 0.25;
                }
            }
            let co_blk = encode_bc4(co_vals);
            let cg_blk = encode_bc4(cg_vals);
            let cbx = params.dims.z / 2u;
            let cblock_idx = (gid.y / 2u) * cbx + (gid.x / 2u);
            let oc = params.cfg.y + cblock_idx * 4u;
            out_blocks[oc] = co_blk.x;
            out_blocks[oc + 1u] = co_blk.y;
            out_blocks[oc + 2u] = cg_blk.x;
            out_blocks[oc + 3u] = cg_blk.y;
        }
    }
}
