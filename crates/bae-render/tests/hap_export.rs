//! End-to-end GPU HAP export tests: renders a composition on the GPU, compresses
//! 4x4 blocks via `hap_encode.wgsl`, frames with Snappy / None, writes a QuickTime
//! `.mov`, and decodes the sample back to verify FourCC, bit depth, RGB accuracy,
//! and alpha preservation across non-multiple-of-4 dimensions.

#![cfg(feature = "media")]

use bae_model::{FrameRate, Time};
use bae_render::export::{ExportAlpha, ExportFormat, ExportJob, ExportSettings, export_frames};
use bae_render::fixture::SceneBuilder;
use bae_render::{AnimEvaluator, RenderPurpose, RenderRequest, Renderer};

const COMP_COMPRESS_NONE: u8 = 0x0A;
const COMP_COMPRESS_SNAPPY: u8 = 0x0B;
const COMP_COMPRESS_COMPLEX: u8 = 0x0C;
const SEC_DECODE_INSTRUCTIONS: u8 = 0x01;
const SEC_COMPRESSOR_TABLE: u8 = 0x02;
const SEC_CHUNK_SIZE_TABLE: u8 = 0x03;
const SEC_MULTIPLE_IMAGES: u8 = 0x0D;
const FMT_RGTC1: u8 = 0x01;
const FMT_RGB_DXT1: u8 = 0x0B;
const FMT_RGBA_DXT5: u8 = 0x0E;
const FMT_YCOCG_DXT5: u8 = 0x0F;

fn snappy_decompress(input: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    let mut shift = 0u32;
    let mut expected = 0usize;
    loop {
        let b = input[pos];
        pos += 1;
        expected |= usize::from(b & 0x7F) << shift;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    let mut out = Vec::with_capacity(expected);
    while pos < input.len() {
        let tag = input[pos];
        pos += 1;
        match tag & 0b11 {
            0b00 => {
                let short = (tag >> 2) as usize;
                let len = if short < 60 {
                    short + 1
                } else {
                    let extra = short - 59;
                    let mut v = 0usize;
                    for i in 0..extra {
                        v |= usize::from(input[pos + i]) << (i * 8);
                    }
                    pos += extra;
                    v + 1
                };
                out.extend_from_slice(&input[pos..pos + len]);
                pos += len;
            }
            0b01 => {
                let len = ((tag >> 2) & 0x07) as usize + 4;
                let offset = (usize::from(tag >> 5) << 8) | usize::from(input[pos]);
                pos += 1;
                for _ in 0..len {
                    let b = out[out.len() - offset];
                    out.push(b);
                }
            }
            0b10 => {
                let len = ((tag >> 2) as usize) + 1;
                let offset = usize::from(u16::from_le_bytes([input[pos], input[pos + 1]]));
                pos += 2;
                for _ in 0..len {
                    let b = out[out.len() - offset];
                    out.push(b);
                }
            }
            0b11 => {
                let len = ((tag >> 2) as usize) + 1;
                let offset = u32::from_le_bytes([
                    input[pos],
                    input[pos + 1],
                    input[pos + 2],
                    input[pos + 3],
                ]) as usize;
                pos += 4;
                for _ in 0..len {
                    let b = out[out.len() - offset];
                    out.push(b);
                }
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(out.len(), expected);
    out
}

fn read_section(data: &[u8]) -> (u8, &[u8], &[u8]) {
    let len24 = usize::from(data[0]) | (usize::from(data[1]) << 8) | (usize::from(data[2]) << 16);
    let stype = data[3];
    let (len, hdr) = if len24 != 0 {
        (len24, 4)
    } else {
        (
            u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize,
            8,
        )
    };
    (stype, &data[hdr..hdr + len], &data[hdr + len..])
}

fn decode_texture_section(data: &[u8], expected_fmt: u8) -> Vec<u8> {
    let (stype, payload, rest) = read_section(data);
    assert!(rest.is_empty());
    assert_eq!(stype & 0x0F, expected_fmt);
    match stype >> 4 {
        COMP_COMPRESS_NONE => payload.to_vec(),
        COMP_COMPRESS_SNAPPY => snappy_decompress(payload),
        COMP_COMPRESS_COMPLEX => {
            let (itype, ipayload, mut chunks) = read_section(payload);
            assert_eq!(itype, SEC_DECODE_INSTRUCTIONS);
            let mut comps = None;
            let mut sizes = None;
            let mut cur = ipayload;
            while !cur.is_empty() {
                let (t, p, next) = read_section(cur);
                match t {
                    SEC_COMPRESSOR_TABLE => comps = Some(p),
                    SEC_CHUNK_SIZE_TABLE => sizes = Some(p),
                    _ => panic!("unexpected instruction {t:#x}"),
                }
                cur = next;
            }
            let comps = comps.unwrap();
            let sizes = sizes.unwrap();
            let mut out = Vec::new();
            for (i, &c) in comps.iter().enumerate() {
                let sz = u32::from_le_bytes(sizes[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                let chunk = &chunks[..sz];
                chunks = &chunks[sz..];
                match c {
                    COMP_COMPRESS_NONE => out.extend_from_slice(chunk),
                    COMP_COMPRESS_SNAPPY => out.extend_from_slice(&snappy_decompress(chunk)),
                    _ => panic!("unexpected chunk compressor {c:#x}"),
                }
            }
            assert!(chunks.is_empty());
            out
        }
        other => panic!("unexpected compressor {other:#x}"),
    }
}

fn decode_bc4(block: &[u8]) -> [u8; 16] {
    let (a0, a1) = (block[0], block[1]);
    let mut pal = [0u8; 8];
    pal[0] = a0;
    pal[1] = a1;
    if a0 > a1 {
        for k in 1..7u32 {
            pal[k as usize + 1] = (((7 - k) * u32::from(a0) + k * u32::from(a1) + 3) / 7) as u8;
        }
    } else {
        for k in 1..5u32 {
            pal[k as usize + 1] = (((5 - k) * u32::from(a0) + k * u32::from(a1) + 2) / 5) as u8;
        }
        pal[6] = 0;
        pal[7] = 255;
    }
    let mut bits = 0u64;
    for i in 0..6 {
        bits |= u64::from(block[2 + i]) << (i * 8);
    }
    let mut out = [0u8; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((bits >> (i * 3)) & 0x7) as usize];
    }
    out
}

fn decode_dxt1(block: &[u8]) -> [[u8; 3]; 16] {
    let c0 = u16::from_le_bytes([block[0], block[1]]);
    let c1 = u16::from_le_bytes([block[2], block[3]]);
    let exp = |v: u16| {
        let r5 = (v >> 11) & 0x1F;
        let g6 = (v >> 5) & 0x3F;
        let b5 = v & 0x1F;
        [
            ((r5 << 3) | (r5 >> 2)) as u8,
            ((g6 << 2) | (g6 >> 4)) as u8,
            ((b5 << 3) | (b5 >> 2)) as u8,
        ]
    };
    let p0 = exp(c0);
    let p1 = exp(c1);
    assert!(c0 >= c1, "expected 4-color opaque mode");
    let pal = [
        p0,
        p1,
        [
            ((2 * u16::from(p0[0]) + u16::from(p1[0]) + 1) / 3) as u8,
            ((2 * u16::from(p0[1]) + u16::from(p1[1]) + 1) / 3) as u8,
            ((2 * u16::from(p0[2]) + u16::from(p1[2]) + 1) / 3) as u8,
        ],
        [
            ((u16::from(p0[0]) + 2 * u16::from(p1[0]) + 1) / 3) as u8,
            ((u16::from(p0[1]) + 2 * u16::from(p1[1]) + 1) / 3) as u8,
            ((u16::from(p0[2]) + 2 * u16::from(p1[2]) + 1) / 3) as u8,
        ],
    ];
    let idx = u32::from_le_bytes(block[4..8].try_into().unwrap());
    let mut out = [[0u8; 3]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((idx >> (i * 2)) & 0x3) as usize];
    }
    out
}

fn decode_ycocg_dxt5(block: &[u8]) -> [[u8; 3]; 16] {
    let ys = decode_bc4(&block[0..8]);
    let cocg = decode_dxt1(&block[8..16]);
    let mut out = [[0u8; 3]; 16];
    for i in 0..16 {
        let scale = f32::from((cocg[i][2] >> 3) + 1);
        let co = (f32::from(cocg[i][0]) - 128.0) / scale;
        let cg = (f32::from(cocg[i][1]) - 128.0) / scale;
        let y = f32::from(ys[i]);
        out[i] = [
            (y + co - cg).round().clamp(0.0, 255.0) as u8,
            (y + cg).round().clamp(0.0, 255.0) as u8,
            (y - co - cg).round().clamp(0.0, 255.0) as u8,
        ];
    }
    out
}

fn atom_children(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = data[pos + 4..pos + 8].try_into().unwrap();
        let (size, hdr) = match size32 {
            0 => (data.len() - pos, 8),
            1 => {
                if pos + 16 > data.len() {
                    break;
                }
                (
                    u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize,
                    16,
                )
            }
            n => (n, 8),
        };
        if size < hdr || pos + size > data.len() {
            break;
        }
        out.push((kind, &data[pos + hdr..pos + size]));
        pos += size;
    }
    out
}

fn find_atom_path<'a>(root: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    let mut cur = root;
    for want in path {
        cur = atom_children(cur)
            .into_iter()
            .find_map(|(k, v)| (&k == *want).then_some(v))?;
    }
    Some(cur)
}

fn read_moov(bytes: &[u8]) -> Option<&[u8]> {
    find_atom_path(bytes, &[b"moov"])
}

fn decode_sample(format: ExportFormat, sample: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bx_count = w.div_ceil(4) as usize;
    let by_count = h.div_ceil(4) as usize;
    let (p0, p1) = match format {
        ExportFormat::QuickTimeHap => (decode_texture_section(sample, FMT_RGB_DXT1), None),
        ExportFormat::QuickTimeHapAlpha => (decode_texture_section(sample, FMT_RGBA_DXT5), None),
        ExportFormat::QuickTimeHapQ => (decode_texture_section(sample, FMT_YCOCG_DXT5), None),
        ExportFormat::QuickTimeHapQAlpha => {
            let (stype, payload, rest) = read_section(sample);
            assert_eq!(stype, SEC_MULTIPLE_IMAGES);
            assert!(rest.is_empty());
            let (t0, d0, r0) = read_section(payload);
            let (t1, d1, r1) = read_section(r0);
            assert!(r1.is_empty());
            let mut s0 = vec![
                (d0.len() & 0xFF) as u8,
                ((d0.len() >> 8) & 0xFF) as u8,
                ((d0.len() >> 16) & 0xFF) as u8,
                t0,
            ];
            s0.extend_from_slice(d0);
            let mut s1 = vec![
                (d1.len() & 0xFF) as u8,
                ((d1.len() >> 8) & 0xFF) as u8,
                ((d1.len() >> 16) & 0xFF) as u8,
                t1,
            ];
            s1.extend_from_slice(d1);
            (
                decode_texture_section(&s0, FMT_YCOCG_DXT5),
                Some(decode_texture_section(&s1, FMT_RGTC1)),
            )
        }
        _ => unreachable!(),
    };
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for by in 0..by_count {
        for bx in 0..bx_count {
            let idx = by * bx_count + bx;
            let (rgb, a) = match format {
                ExportFormat::QuickTimeHap => (decode_dxt1(&p0[idx * 8..idx * 8 + 8]), [255u8; 16]),
                ExportFormat::QuickTimeHapAlpha => (
                    decode_dxt1(&p0[idx * 16 + 8..idx * 16 + 16]),
                    decode_bc4(&p0[idx * 16..idx * 16 + 8]),
                ),
                ExportFormat::QuickTimeHapQ => {
                    (decode_ycocg_dxt5(&p0[idx * 16..idx * 16 + 16]), [255u8; 16])
                }
                ExportFormat::QuickTimeHapQAlpha => (
                    decode_ycocg_dxt5(&p0[idx * 16..idx * 16 + 16]),
                    decode_bc4(&p1.as_ref().unwrap()[idx * 8..idx * 8 + 8]),
                ),
                _ => unreachable!(),
            };
            for ly in 0..4 {
                let y = by * 4 + ly;
                if y >= h as usize {
                    continue;
                }
                for lx in 0..4 {
                    let x = bx * 4 + lx;
                    if x >= w as usize {
                        continue;
                    }
                    let off = (y * w as usize + x) * 4;
                    let k = ly * 4 + lx;
                    rgba[off] = rgb[k][0];
                    rgba[off + 1] = rgb[k][1];
                    rgba[off + 2] = rgb[k][2];
                    rgba[off + 3] = a[k];
                }
            }
        }
    }
    rgba
}

#[test]
fn gpu_hap_export_all_profiles() {
    let Some(gpu) = bae_gpu::testing::shared_context() else {
        return;
    };
    let [w, h] = [67u32, 53u32];
    let rate = FrameRate::FPS_24;
    let mut scene = SceneBuilder::new();
    let comp = scene
        .comp("HapTest", w, h, rate, Time::from_seconds(1.0))
        .unwrap();
    // Red square in the upper-left, transparent elsewhere (tests RGB and Alpha).
    scene
        .solid_layer(&comp, "red", [1.0, 0.2, 0.1, 1.0], [32, 24], [0.0, 0.0])
        .unwrap();
    // Semi-transparent green bar in the lower-right.
    scene
        .solid_layer(
            &comp,
            "green",
            [0.1, 0.85, 0.25, 0.5],
            [28, 20],
            [36.0, 28.0],
        )
        .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let times: Vec<_> = (0..3).map(|f| (Some(f), rate.frame_to_time(f))).collect();
    let mut renderer = Renderer::new(gpu);

    for (format, fourcc, has_alpha) in [
        (ExportFormat::QuickTimeHap, b"Hap1", false),
        (ExportFormat::QuickTimeHapAlpha, b"Hap5", true),
        (ExportFormat::QuickTimeHapQ, b"HapY", false),
        (ExportFormat::QuickTimeHapQAlpha, b"HapM", true),
    ] {
        for compression in [None, Some("none"), Some("snappy-4")] {
            let tag = compression.unwrap_or("default");
            let path = dir.path().join(format!("{}_{tag}.mov", format.name()));
            let mut settings = ExportSettings::new(format, &path);
            settings.compression = compression.map(str::to_owned);
            settings.alpha = if has_alpha {
                ExportAlpha::Straight
            } else {
                ExportAlpha::Background
            };
            let report = export_frames(
                &mut renderer,
                &mut AnimEvaluator::new(None),
                &ExportJob {
                    stage: scene.stage(),
                    comp: &comp,
                    times: &times,
                    rate,
                    request: &RenderRequest {
                        purpose: RenderPurpose::Final,
                        ..Default::default()
                    },
                    settings: &settings,
                    encoders: None,
                    preview: None,
                },
                None,
                &mut |_| {},
            )
            .unwrap_or_else(|e| panic!("{} ({tag}): {e}", format.name()));
            assert_eq!(report.frames.len(), 3);

            let bytes = std::fs::read(&path).unwrap();
            let moov = read_moov(&bytes).expect("moov atom");
            let trak = atom_children(moov)
                .into_iter()
                .find_map(|(k, t)| (&k == b"trak").then_some(t))
                .expect("video track");
            let stsd = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stsd"]).unwrap();
            let entry = &stsd[8..];
            assert_eq!(&entry[4..8], fourcc, "{} ({tag})", format.name());
            let depth = u16::from_be_bytes([entry[82], entry[83]]);
            assert_eq!(depth, if has_alpha { 32 } else { 24 });

            let stsz = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stsz"]).unwrap();
            let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap());
            assert_eq!(count, 3);
            let stco = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stco"]).unwrap();
            let sz = u32::from_be_bytes(stsz[12..16].try_into().unwrap()) as usize;
            let off = u32::from_be_bytes(stco[8..12].try_into().unwrap()) as usize;
            let decoded = decode_sample(format, &bytes[off..off + sz], w, h);

            // Check inside red solid (8, 8).
            let p_red = ((8 * w + 8) * 4) as usize;
            let r_err = (i32::from(decoded[p_red]) - 255).abs();
            let g_err = (i32::from(decoded[p_red + 1]) - 51).abs();
            let b_err = (i32::from(decoded[p_red + 2]) - 26).abs();
            assert!(
                r_err <= 12 && g_err <= 12 && b_err <= 12,
                "{} ({tag}) red pixel: {:?} (err {r_err},{g_err},{b_err})",
                format.name(),
                &decoded[p_red..p_red + 4]
            );
            assert_eq!(decoded[p_red + 3], 255);

            // Check inside semi-transparent green bar (44, 36).
            if has_alpha {
                let p_green = ((36 * w + 44) * 4) as usize;
                let a_err = (i32::from(decoded[p_green + 3]) - 128).abs();
                assert!(
                    a_err <= 12,
                    "{} ({tag}) semi-transparent green alpha={} (expected ~128)",
                    format.name(),
                    decoded[p_green + 3]
                );
            }

            // Check empty corner (60, 4).
            let p_bg = ((4 * w + 60) * 4) as usize;
            if has_alpha {
                assert!(
                    decoded[p_bg + 3] <= 2,
                    "{} ({tag}) transparent corner alpha={}",
                    format.name(),
                    decoded[p_bg + 3]
                );
            } else {
                assert_eq!(decoded[p_bg + 3], 255);
            }

            // Verify BAE's own native MediaFormats::builtin() opens and decodes it
            // without requiring optional FFmpeg.
            let mut source = bae_media::MediaFormats::builtin()
                .open(&path, &bae_media::OpenOptions::default())
                .unwrap_or_else(|e| panic!("open {} ({tag}): {e}", format.name()));
            assert_eq!(source.info().format, "quicktime-hap");
            let video = source.info().video.as_ref().unwrap();
            assert_eq!((video.width, video.height), (w, h));
            assert_eq!(video.frame_count, Some(3));
            assert_eq!(video.alpha.has_alpha(), has_alpha);
            let native = source
                .decode_cpu(&bae_media::FrameRequest::new(2))
                .unwrap_or_else(|e| panic!("decode_cpu {} ({tag}): {e}", format.name()));
            assert_eq!(native.data, decoded);
        }
    }
}
