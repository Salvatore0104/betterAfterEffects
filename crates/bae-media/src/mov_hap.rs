//! QuickTime HAP movies (`Hap1`, `Hap5`, `HapY`, `HapM`): GPU-friendly
//! block-compressed textures (DXT1 / DXT5 / Scaled YCoCg-DXT5 / BC4) framed
//! with optional multi-chunk Snappy compression in a QuickTime `.mov`.
//!
//! When fed by the GPU export pipeline (`bae-render`), pre-compressed blocks
//! arrive through [`Encoder::push_compressed_frame`]; worker threads perform
//! chunked Snappy compression and HAP section framing in parallel. When fed
//! uncompressed [`CpuFrame`]s directly, the same worker threads fall back to
//! the built-in pure-Rust CPU block compressor before framing.
//!
//! Sound is interleaved little-endian PCM (`lpcm`), and a `wide` atom before
//! `mdat` lets movies grow past 4 GiB without rewriting samples.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::time::{Duration, Instant};

use crate::export::{
    EncodeOutput, EncodeSettings, EncodeStats, Encoder, EncoderFormat, HapCompression, HapProfile,
    VideoCodec, check_frame_size, convert_frame_cow, sequence_threads,
};
use crate::gpu::HapGpuCodec;
use crate::pcm::Pcm;
use crate::quicktime::{
    SoundTrack, TimecodeTrack, atom, chunk_offsets, data_header, file_type, mac_time, matrix,
    media_header, media_info, put16, put32, sat32, sound_track, track_header,
};
use crate::share::Turn;
use crate::source::{check_index, sniff_iso_bmff};
use crate::staging::Pixels;
use crate::time::timecode_base;
use crate::timing::{self, Stage, Steps};
use crate::{
    AlphaMode, AudioBuffer, ColorInfo, CpuFrame, FrameRate, FrameRequest, MediaError, MediaFormat,
    MediaInfo, MediaKind, MediaSource, PixelAspect, PixelFormat, SampleType, VideoInfo, mp4,
};

/// HAP texture format nibbles per the Vidvox HAP specification.
const FMT_RGTC1: u8 = 0x01;
const FMT_RGB_DXT1: u8 = 0x0B;
const FMT_RGBA_DXT5: u8 = 0x0E;
const FMT_YCOCG_DXT5: u8 = 0x0F;

/// HAP section types per the Vidvox HAP specification and FFmpeg `libavcodec/hap.h`.
const SEC_DECODE_INSTRUCTIONS: u8 = 0x01;
const SEC_COMPRESSOR_TABLE: u8 = 0x02;
const SEC_CHUNK_SIZE_TABLE: u8 = 0x03;
const SEC_CHUNK_OFFSET_TABLE: u8 = 0x04;
const SEC_MULTIPLE_IMAGES: u8 = 0x0D;
const COMP_NONE: u8 = 0x0A;
const COMP_SNAPPY: u8 = 0x0B;
const COMP_COMPLEX: u8 = 0x0C;

/// The timecode track's id, after the picture's and the sound's.
const TIMECODE_ID: u32 = 3;

/// The HAP movie writer ([`VideoCodec::Hap`]).
#[derive(Debug, Default, Clone, Copy)]
pub struct HapFormat;

impl EncoderFormat for HapFormat {
    fn id(&self) -> &str {
        "quicktime-hap"
    }

    fn supports(&self, settings: &EncodeSettings) -> bool {
        matches!(settings.codec, VideoCodec::Hap(_))
    }

    fn create(&self, settings: &EncodeSettings) -> Result<Box<dyn Encoder>, MediaError> {
        Ok(Box::new(HapEncoder::new(settings)?))
    }
}

// ---- HAP section framing ---------------------------------------------------

fn push_section_header(out: &mut Vec<u8>, payload_len: usize, section_type: u8) {
    if payload_len <= 0x00FF_FFFF {
        out.push((payload_len & 0xFF) as u8);
        out.push(((payload_len >> 8) & 0xFF) as u8);
        out.push(((payload_len >> 16) & 0xFF) as u8);
        out.push(section_type);
    } else {
        out.extend_from_slice(&[0, 0, 0, section_type]);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    }
}

fn push_section(out: &mut Vec<u8>, section_type: u8, payload: &[u8]) {
    push_section_header(out, payload.len(), section_type);
    out.extend_from_slice(payload);
}

fn encode_texture_section(
    raw_blocks: &[u8],
    block_size: usize,
    format_nibble: u8,
    compression: HapCompression,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw_blocks.len() + 64);
    let total_blocks = raw_blocks.len() / block_size;
    match compression {
        HapCompression::None => {
            push_section(&mut out, (COMP_NONE << 4) | format_nibble, raw_blocks);
        }
        HapCompression::Snappy { chunks } => {
            let effective = (chunks as usize).clamp(1, total_blocks.max(1));
            if effective == 1 {
                let compressed = snappy_compress(raw_blocks);
                if compressed.len() < raw_blocks.len() {
                    push_section(&mut out, (COMP_SNAPPY << 4) | format_nibble, &compressed);
                } else {
                    push_section(&mut out, (COMP_NONE << 4) | format_nibble, raw_blocks);
                }
            } else {
                let mut compressors = Vec::with_capacity(effective);
                let mut sizes = Vec::with_capacity(effective);
                let mut payload = Vec::with_capacity(raw_blocks.len());
                let base = total_blocks / effective;
                let rem = total_blocks % effective;
                let mut block_cursor = 0;
                for i in 0..effective {
                    let count = base + usize::from(i < rem);
                    let start = block_cursor * block_size;
                    let end = (block_cursor + count) * block_size;
                    block_cursor += count;
                    let slice = &raw_blocks[start..end];
                    let compressed = snappy_compress(slice);
                    if compressed.len() < slice.len() {
                        compressors.push(COMP_SNAPPY);
                        sizes.push(compressed.len() as u32);
                        payload.extend_from_slice(&compressed);
                    } else {
                        compressors.push(COMP_NONE);
                        sizes.push(slice.len() as u32);
                        payload.extend_from_slice(slice);
                    }
                }
                let mut size_table = Vec::with_capacity(effective * 4);
                for s in &sizes {
                    size_table.extend_from_slice(&s.to_le_bytes());
                }
                let mut instructions = Vec::with_capacity(8 + compressors.len() + size_table.len());
                push_section(&mut instructions, SEC_COMPRESSOR_TABLE, &compressors);
                push_section(&mut instructions, SEC_CHUNK_SIZE_TABLE, &size_table);

                let mut container = Vec::with_capacity(8 + instructions.len() + payload.len());
                push_section(&mut container, SEC_DECODE_INSTRUCTIONS, &instructions);
                container.extend_from_slice(&payload);
                push_section(&mut out, (COMP_COMPLEX << 4) | format_nibble, &container);
            }
        }
    }
    out
}

/// Frames raw block-compressed texture data according to the HAP specification.
pub fn frame_hap_blocks(
    profile: HapProfile,
    compression: HapCompression,
    width: u32,
    height: u32,
    blocks: &[u8],
) -> Vec<u8> {
    let total_blocks = width.div_ceil(4) as usize * height.div_ceil(4) as usize;
    match profile {
        HapProfile::Hap => encode_texture_section(blocks, 8, FMT_RGB_DXT1, compression),
        HapProfile::HapAlpha => encode_texture_section(blocks, 16, FMT_RGBA_DXT5, compression),
        HapProfile::HapQ => encode_texture_section(blocks, 16, FMT_YCOCG_DXT5, compression),
        HapProfile::HapQAlpha => {
            let plane0_len = total_blocks * 16;
            let (plane0, plane1) = blocks.split_at(plane0_len);
            let s0 = encode_texture_section(plane0, 16, FMT_YCOCG_DXT5, compression);
            let s1 = encode_texture_section(plane1, 8, FMT_RGTC1, compression);
            let mut out = Vec::with_capacity(8 + s0.len() + s1.len());
            push_section_header(&mut out, s0.len() + s1.len(), SEC_MULTIPLE_IMAGES);
            out.extend_from_slice(&s0);
            out.extend_from_slice(&s1);
            out
        }
    }
}

// ---- Pure-Rust Snappy block compressor -------------------------------------

/// Compresses `input` into a valid Snappy stream (no external crates).
pub fn snappy_compress(input: &[u8]) -> Vec<u8> {
    let max_len = 10 + input.len() + input.len() / 6 + 32;
    let mut out = Vec::with_capacity(max_len);
    write_varint(&mut out, input.len() as u64);

    const BLOCK_SIZE: usize = 65_536;
    const TABLE_BITS: u32 = 12;
    const TABLE_SIZE: usize = 1 << TABLE_BITS;

    let mut table = [0u16; TABLE_SIZE];
    for block in input.chunks(BLOCK_SIZE) {
        table.fill(0);
        let len = block.len();
        if len < 15 {
            emit_literal(&mut out, block);
            continue;
        }
        let limit = len - 15;
        let mut ip = 0usize;
        let mut next_emit = 0usize;

        while ip <= limit {
            let cur = read_u32_le(block, ip);
            let h = hash4(cur, TABLE_BITS);
            let candidate = table[h] as usize;
            table[h] = ip as u16;

            if ip > 0 && candidate < ip && read_u32_le(block, candidate) == cur {
                emit_literal(&mut out, &block[next_emit..ip]);
                let mut match_len = 4usize;
                while ip + match_len < len && block[candidate + match_len] == block[ip + match_len]
                {
                    match_len += 1;
                }
                let offset = ip - candidate;
                emit_copy(&mut out, offset, match_len);
                ip += match_len;
                next_emit = ip;
                if ip <= limit {
                    let prev = read_u32_le(block, ip - 1);
                    table[hash4(prev, TABLE_BITS)] = (ip - 1) as u16;
                }
            } else {
                ip += 1;
            }
        }
        if next_emit < len {
            emit_literal(&mut out, &block[next_emit..len]);
        }
    }
    out
}

#[inline]
fn read_u32_le(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

#[inline]
fn hash4(bytes: u32, bits: u32) -> usize {
    (bytes.wrapping_mul(0x1e35_a7bd) >> (32 - bits)) as usize
}

fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn emit_literal(out: &mut Vec<u8>, literal: &[u8]) {
    let n = literal.len();
    if n == 0 {
        return;
    }
    let n1 = n - 1;
    if n <= 60 {
        out.push((n1 as u8) << 2);
    } else if n <= 256 {
        out.push(60 << 2);
        out.push(n1 as u8);
    } else if n <= 65_536 {
        out.push(61 << 2);
        out.extend_from_slice(&(n1 as u16).to_le_bytes());
    } else if n <= 16_777_216 {
        out.push(62 << 2);
        let b = (n1 as u32).to_le_bytes();
        out.extend_from_slice(&b[..3]);
    } else {
        out.push(63 << 2);
        out.extend_from_slice(&(n1 as u32).to_le_bytes());
    }
    out.extend_from_slice(literal);
}

fn emit_copy(out: &mut Vec<u8>, offset: usize, mut len: usize) {
    debug_assert!((1..=65_535).contains(&offset));
    while len >= 68 {
        emit_copy_at_most_64(out, offset, 64);
        len -= 64;
    }
    if len > 64 {
        emit_copy_at_most_64(out, offset, 60);
        len -= 60;
    }
    if len > 0 {
        emit_copy_at_most_64(out, offset, len);
    }
}

fn emit_copy_at_most_64(out: &mut Vec<u8>, offset: usize, len: usize) {
    if (4..=11).contains(&len) && offset < 2048 {
        let len_bits = ((len - 4) as u8) << 2;
        let off_hi = ((offset >> 8) as u8) << 5;
        out.push(off_hi | len_bits | 0b01);
        out.push((offset & 0xFF) as u8);
    } else {
        out.push((((len - 1) as u8) << 2) | 0b10);
        out.extend_from_slice(&(offset as u16).to_le_bytes());
    }
}

// ---- CPU fallback block compressor -----------------------------------------

fn load_block(rgba: &[u8], width: usize, height: usize, bx: usize, by: usize) -> [[f32; 4]; 16] {
    let mut block = [[0.0f32; 4]; 16];
    let x0 = bx * 4;
    let y0 = by * 4;
    for ly in 0..4 {
        let y = (y0 + ly).min(height - 1);
        for lx in 0..4 {
            let x = (x0 + lx).min(width - 1);
            let at = (y * width + x) * 4;
            block[ly * 4 + lx] = [
                f32::from(rgba[at]),
                f32::from(rgba[at + 1]),
                f32::from(rgba[at + 2]),
                f32::from(rgba[at + 3]),
            ];
        }
    }
    block
}

fn encode_bc4_cpu(vals: &[f32; 16]) -> [u8; 8] {
    let mut lo_v = vals[0];
    let mut hi_v = vals[0];
    for &v in &vals[1..] {
        lo_v = lo_v.min(v);
        hi_v = hi_v.max(v);
    }
    let a0 = hi_v.round().clamp(0.0, 255.0) as u8;
    let a1 = lo_v.round().clamp(0.0, 255.0) as u8;
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    if a0 == a1 {
        return out;
    }
    let f0 = f32::from(a0);
    let f1 = f32::from(a1);
    let pal = [
        f0,
        f1,
        (6.0 * f0 + 1.0 * f1) / 7.0,
        (5.0 * f0 + 2.0 * f1) / 7.0,
        (4.0 * f0 + 3.0 * f1) / 7.0,
        (3.0 * f0 + 4.0 * f1) / 7.0,
        (2.0 * f0 + 5.0 * f1) / 7.0,
        (1.0 * f0 + 6.0 * f1) / 7.0,
    ];
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let mut best_idx = 0u64;
        let mut best_err = f32::MAX;
        for (j, &p) in pal.iter().enumerate() {
            let d = v - p;
            let err = d * d;
            if err < best_err {
                best_err = err;
                best_idx = j as u64;
            }
        }
        bits |= best_idx << (i * 3);
    }
    let b = bits.to_le_bytes();
    out[2..8].copy_from_slice(&b[..6]);
    out
}

#[inline]
fn to_565(c: [f32; 3]) -> u16 {
    let r = (c[0].clamp(0.0, 255.0) * (31.0 / 255.0) + 0.5).floor() as u16;
    let g = (c[1].clamp(0.0, 255.0) * (63.0 / 255.0) + 0.5).floor() as u16;
    let b = (c[2].clamp(0.0, 255.0) * (31.0 / 255.0) + 0.5).floor() as u16;
    (r << 11) | (g << 5) | b
}

#[inline]
fn expand_565(v: u16) -> [f32; 3] {
    let r5 = (v >> 11) & 0x1F;
    let g6 = (v >> 5) & 0x3F;
    let b5 = v & 0x1F;
    [
        f32::from((r5 << 3) | (r5 >> 2)),
        f32::from((g6 << 2) | (g6 >> 4)),
        f32::from((b5 << 3) | (b5 >> 2)),
    ]
}

fn encode_dxt1_cpu(block: &[[f32; 4]; 16]) -> [u8; 8] {
    let mut min_c = [block[0][0], block[0][1], block[0][2]];
    let mut max_c = min_c;
    for p in block {
        for ch in 0..3 {
            min_c[ch] = min_c[ch].min(p[ch]);
            max_c[ch] = max_c[ch].max(p[ch]);
        }
    }
    let inset = [
        (max_c[0] - min_c[0]) / 16.0,
        (max_c[1] - min_c[1]) / 16.0,
        (max_c[2] - min_c[2]) / 16.0,
    ];
    for ch in 0..3 {
        min_c[ch] = (min_c[ch] + inset[ch]).clamp(0.0, 255.0);
        max_c[ch] = (max_c[ch] - inset[ch]).clamp(0.0, 255.0);
    }

    // Pick diagonal via covariance against the box center.
    let mid = [
        0.5 * (min_c[0] + max_c[0]),
        0.5 * (min_c[1] + max_c[1]),
        0.5 * (min_c[2] + max_c[2]),
    ];
    let mut cov_rg = 0.0f32;
    let mut cov_bg = 0.0f32;
    for p in block {
        let dg = p[1] - mid[1];
        cov_rg += (p[0] - mid[0]) * dg;
        cov_bg += (p[2] - mid[2]) * dg;
    }
    if cov_rg < 0.0 {
        std::mem::swap(&mut min_c[0], &mut max_c[0]);
    }
    if cov_bg < 0.0 {
        std::mem::swap(&mut min_c[2], &mut max_c[2]);
    }

    let mut c0 = to_565(max_c);
    let mut c1 = to_565(min_c);
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    if c0 == c1 {
        return out;
    }
    let p0 = expand_565(c0);
    let p1 = expand_565(c1);
    let pal = [
        p0,
        p1,
        [
            (2.0 * p0[0] + p1[0]) / 3.0,
            (2.0 * p0[1] + p1[1]) / 3.0,
            (2.0 * p0[2] + p1[2]) / 3.0,
        ],
        [
            (p0[0] + 2.0 * p1[0]) / 3.0,
            (p0[1] + 2.0 * p1[1]) / 3.0,
            (p0[2] + 2.0 * p1[2]) / 3.0,
        ],
    ];
    let mut indices = 0u32;
    for (i, p) in block.iter().enumerate() {
        let mut best_idx = 0u32;
        let mut best_err = f32::MAX;
        for (j, q) in pal.iter().enumerate() {
            let dr = p[0] - q[0];
            let dg = p[1] - q[1];
            let db = p[2] - q[2];
            let err = dr * dr + dg * dg + db * db;
            if err < best_err {
                best_err = err;
                best_idx = j as u32;
            }
        }
        indices |= best_idx << (i * 2);
    }
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

fn encode_ycocg_dxt5_cpu(block: &[[f32; 4]; 16]) -> [u8; 16] {
    let mut y_vals = [0.0f32; 16];
    let mut co_vals = [0.0f32; 16];
    let mut cg_vals = [0.0f32; 16];
    let mut max_chroma = 0.0f32;
    for (i, p) in block.iter().enumerate() {
        let (r, g, b) = (p[0], p[1], p[2]);
        y_vals[i] = (0.25 * r + 0.5 * g + 0.25 * b).clamp(0.0, 255.0);
        let co = 0.5 * r - 0.5 * b;
        let cg = -0.25 * r + 0.5 * g - 0.25 * b;
        co_vals[i] = co;
        cg_vals[i] = cg;
        max_chroma = max_chroma.max(co.abs()).max(cg.abs());
    }
    let (scale, b5) = if max_chroma < 31.5 {
        (4.0f32, 3u16)
    } else if max_chroma < 63.5 {
        (2.0f32, 1u16)
    } else {
        (1.0f32, 0u16)
    };
    let mut min_co = (co_vals[0] * scale + 128.0).clamp(0.0, 255.0);
    let mut max_co = min_co;
    let mut min_cg = (cg_vals[0] * scale + 128.0).clamp(0.0, 255.0);
    let mut max_cg = min_cg;
    let mut co_s = [0.0f32; 16];
    let mut cg_s = [0.0f32; 16];
    for i in 0..16 {
        let co = (co_vals[i] * scale + 128.0).clamp(0.0, 255.0);
        let cg = (cg_vals[i] * scale + 128.0).clamp(0.0, 255.0);
        co_s[i] = co;
        cg_s[i] = cg;
        min_co = min_co.min(co);
        max_co = max_co.max(co);
        min_cg = min_cg.min(cg);
        max_cg = max_cg.max(cg);
    }
    let inset_co = (max_co - min_co) / 16.0;
    let inset_cg = (max_cg - min_cg) / 16.0;
    min_co = (min_co + inset_co).clamp(0.0, 255.0);
    max_co = (max_co - inset_co).clamp(0.0, 255.0);
    min_cg = (min_cg + inset_cg).clamp(0.0, 255.0);
    max_cg = (max_cg - inset_cg).clamp(0.0, 255.0);

    let mid_co = 0.5 * (min_co + max_co);
    let mid_cg = 0.5 * (min_cg + max_cg);
    let mut cov = 0.0f32;
    for i in 0..16 {
        cov += (co_s[i] - mid_co) * (cg_s[i] - mid_cg);
    }
    if cov < 0.0 {
        std::mem::swap(&mut min_co, &mut max_co);
    }

    let r5_max = (max_co * (31.0 / 255.0) + 0.5).floor().clamp(0.0, 31.0) as u16;
    let g6_max = (max_cg * (63.0 / 255.0) + 0.5).floor().clamp(0.0, 63.0) as u16;
    let r5_min = (min_co * (31.0 / 255.0) + 0.5).floor().clamp(0.0, 31.0) as u16;
    let g6_min = (min_cg * (63.0 / 255.0) + 0.5).floor().clamp(0.0, 63.0) as u16;
    let mut c0 = (r5_max << 11) | (g6_max << 5) | b5;
    let mut c1 = (r5_min << 11) | (g6_min << 5) | b5;
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }

    let mut out = [0u8; 16];
    let y_block = encode_bc4_cpu(&y_vals);
    out[0..8].copy_from_slice(&y_block);
    out[8..10].copy_from_slice(&c0.to_le_bytes());
    out[10..12].copy_from_slice(&c1.to_le_bytes());
    if c0 == c1 {
        return out;
    }
    let e0 = expand_565(c0);
    let e1 = expand_565(c1);
    let pal = [
        [e0[0], e0[1]],
        [e1[0], e1[1]],
        [(2.0 * e0[0] + e1[0]) / 3.0, (2.0 * e0[1] + e1[1]) / 3.0],
        [(e0[0] + 2.0 * e1[0]) / 3.0, (e0[1] + 2.0 * e1[1]) / 3.0],
    ];
    let mut indices = 0u32;
    for i in 0..16 {
        let mut best_idx = 0u32;
        let mut best_err = f32::MAX;
        for (j, q) in pal.iter().enumerate() {
            let dco = co_s[i] - q[0];
            let dcg = cg_s[i] - q[1];
            let err = dco * dco + dcg * dcg;
            if err < best_err {
                best_err = err;
                best_idx = j as u32;
            }
        }
        indices |= best_idx << (i * 2);
    }
    out[12..16].copy_from_slice(&indices.to_le_bytes());
    out
}

/// CPU fallback compressor for `frame` into raw HAP texture blocks.
pub fn compress_frame_cpu(
    profile: HapProfile,
    settings: &EncodeSettings,
    frame: &CpuFrame,
) -> Vec<u8> {
    let frame = convert_frame_cow(frame, PixelFormat::Rgba8, settings.alpha);
    let width = frame.width as usize;
    let height = frame.height as usize;
    let bx_count = width.div_ceil(4);
    let by_count = height.div_ceil(4);
    let total_blocks = bx_count * by_count;
    let mut out = vec![0u8; total_blocks * profile.bytes_per_block()];
    let rgba = &frame.data;

    match profile {
        HapProfile::Hap => {
            for by in 0..by_count {
                for bx in 0..bx_count {
                    let b = load_block(rgba, width, height, bx, by);
                    let enc = encode_dxt1_cpu(&b);
                    let off = (by * bx_count + bx) * 8;
                    out[off..off + 8].copy_from_slice(&enc);
                }
            }
        }
        HapProfile::HapAlpha => {
            for by in 0..by_count {
                for bx in 0..bx_count {
                    let b = load_block(rgba, width, height, bx, by);
                    let alphas = [
                        b[0][3], b[1][3], b[2][3], b[3][3], b[4][3], b[5][3], b[6][3], b[7][3],
                        b[8][3], b[9][3], b[10][3], b[11][3], b[12][3], b[13][3], b[14][3],
                        b[15][3],
                    ];
                    let a_enc = encode_bc4_cpu(&alphas);
                    let c_enc = encode_dxt1_cpu(&b);
                    let off = (by * bx_count + bx) * 16;
                    out[off..off + 8].copy_from_slice(&a_enc);
                    out[off + 8..off + 16].copy_from_slice(&c_enc);
                }
            }
        }
        HapProfile::HapQ => {
            for by in 0..by_count {
                for bx in 0..bx_count {
                    let b = load_block(rgba, width, height, bx, by);
                    let enc = encode_ycocg_dxt5_cpu(&b);
                    let off = (by * bx_count + bx) * 16;
                    out[off..off + 16].copy_from_slice(&enc);
                }
            }
        }
        HapProfile::HapQAlpha => {
            let plane1_base = total_blocks * 16;
            for by in 0..by_count {
                for bx in 0..bx_count {
                    let b = load_block(rgba, width, height, bx, by);
                    let idx = by * bx_count + bx;
                    let enc = encode_ycocg_dxt5_cpu(&b);
                    out[idx * 16..idx * 16 + 16].copy_from_slice(&enc);
                    let alphas = [
                        b[0][3], b[1][3], b[2][3], b[3][3], b[4][3], b[5][3], b[6][3], b[7][3],
                        b[8][3], b[9][3], b[10][3], b[11][3], b[12][3], b[13][3], b[14][3],
                        b[15][3],
                    ];
                    let a_enc = encode_bc4_cpu(&alphas);
                    let a_off = plane1_base + idx * 8;
                    out[a_off..a_off + 8].copy_from_slice(&a_enc);
                }
            }
        }
    }
    out
}

// ---- Worker pool & QuickTime writer ----------------------------------------

enum Job {
    Compressed { index: u64, blocks: Vec<u8> },
    Cpu { index: u64, frame: CpuFrame },
}

struct Done {
    index: u64,
    sample: Vec<u8>,
    encode: Duration,
}

struct Workers {
    jobs: Option<SyncSender<Job>>,
    done: Receiver<Done>,
    handles: Vec<std::thread::JoinHandle<()>>,
    threads: usize,
}

impl Workers {
    fn new(settings: &EncodeSettings, profile: HapProfile, threads: usize) -> Self {
        let (jobs, receiver) = sync_channel::<Job>(threads);
        let receiver = Arc::new(parking_lot::Mutex::new(receiver));
        let (sender, done) = channel::<Done>();
        let settings = Arc::new(settings.clone());
        let handles = (0..threads)
            .map(|i| {
                let (receiver, sender, settings): (_, Sender<Done>, _) =
                    (receiver.clone(), sender.clone(), settings.clone());
                std::thread::Builder::new()
                    .name(format!("bae-media.hap.{i}"))
                    .spawn(move || {
                        loop {
                            let Ok(job) = receiver.lock().recv() else {
                                break;
                            };
                            let started = Instant::now();
                            let (index, sample) = match job {
                                Job::Compressed { index, blocks } => (
                                    index,
                                    frame_hap_blocks(
                                        profile,
                                        settings.hap_compression,
                                        settings.width,
                                        settings.height,
                                        &blocks,
                                    ),
                                ),
                                Job::Cpu { index, frame } => {
                                    let blocks = compress_frame_cpu(profile, &settings, &frame);
                                    (
                                        index,
                                        frame_hap_blocks(
                                            profile,
                                            settings.hap_compression,
                                            settings.width,
                                            settings.height,
                                            &blocks,
                                        ),
                                    )
                                }
                            };
                            let done = Done {
                                index,
                                sample,
                                encode: started.elapsed(),
                            };
                            if sender.send(done).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("spawn HAP thread")
            })
            .collect();
        Workers {
            jobs: Some(jobs),
            done,
            handles,
            threads,
        }
    }

    fn join(&mut self) {
        self.jobs = None;
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

enum Pending {
    Video(u64),
    Audio(Vec<u8>, u32),
}

/// A QuickTime HAP movie being written.
pub struct HapEncoder {
    settings: EncodeSettings,
    profile: HapProfile,
    path: PathBuf,
    out: Option<BufWriter<File>>,
    pos: u64,
    wide_at: u64,
    video: Vec<(u64, u32)>,
    sound: Option<SoundTrack>,
    timecode: Option<TimecodeTrack>,
    workers: Workers,
    queue: VecDeque<Pending>,
    queued_frames: usize,
    ready: HashMap<u64, Vec<u8>>,
    next_index: u64,
    failed_at: Option<u64>,
    error: Option<MediaError>,
    stats: EncodeStats,
}

impl HapEncoder {
    /// Creates the file (and its parent directory) and starts the HAP framing threads.
    pub fn new(settings: &EncodeSettings) -> Result<Self, MediaError> {
        settings.validate()?;
        let VideoCodec::Hap(profile) = settings.codec else {
            return Err(MediaError::Unsupported(format!(
                "{:?} is not a HAP movie",
                settings.codec
            )));
        };
        let path = settings.path.clone();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| MediaError::write(dir, e))?;
        }
        let file = File::create(&path).map_err(|e| MediaError::write(&path, e))?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        let mut header = Vec::with_capacity(36);
        file_type(&mut header);
        let wide_at = header.len() as u64;
        data_header(&mut header, 0);
        out.write_all(&header)
            .map_err(|e| MediaError::write(&path, e))?;
        let frame_bytes = profile.compressed_frame_bytes(settings.width, settings.height) as u64;
        let threads = sequence_threads(settings.threads, frame_bytes.max(1));
        let sound = settings.audio.as_ref().map(|a| SoundTrack {
            rate: a.sample_rate,
            channels: a.channels,
            pcm: Pcm::from_codec(&a.codec).unwrap_or(Pcm::Int24),
            chunks: Vec::new(),
        });
        Ok(HapEncoder {
            settings: settings.clone(),
            profile,
            path,
            out: Some(out),
            pos: header.len() as u64,
            wide_at,
            video: Vec::new(),
            sound,
            timecode: None,
            workers: Workers::new(settings, profile, threads),
            queue: VecDeque::new(),
            queued_frames: 0,
            ready: HashMap::new(),
            next_index: 0,
            failed_at: None,
            error: None,
            stats: EncodeStats {
                threads,
                ..EncodeStats::default()
            },
        })
    }

    fn max_queued(&self) -> usize {
        2 * self.workers.threads + 2
    }

    fn fail(&mut self, index: u64, error: MediaError) {
        self.failed_at = Some(self.failed_at.map_or(index, |f| f.min(index)));
        self.error.get_or_insert(error);
    }

    fn take_done(&mut self, done: Done) {
        self.stats.encode += done.encode;
        self.ready.insert(done.index, done.sample);
    }

    fn write(&mut self, bytes: &[u8]) -> Result<u64, MediaError> {
        let at = self.pos;
        let started = Instant::now();
        let out = self.out.as_mut().expect("open until finish");
        out.write_all(bytes)
            .map_err(|e| MediaError::write(&self.path, e))?;
        self.stats.write += started.elapsed();
        self.stats.bytes += bytes.len() as u64;
        self.pos += bytes.len() as u64;
        Ok(at)
    }

    fn drain(&mut self, keep: usize) {
        loop {
            while let Ok(done) = self.workers.done.try_recv() {
                self.take_done(done);
            }
            while let Some(front) = self.queue.front() {
                match *front {
                    Pending::Video(index) => {
                        if self.failed_at.is_some_and(|f| index >= f) {
                            self.ready.remove(&index);
                        } else if let Some(sample) = self.ready.remove(&index) {
                            match u32::try_from(sample.len()) {
                                Ok(size) => match self.write(&sample) {
                                    Ok(at) => self.video.push((at, size)),
                                    Err(e) => self.fail(index, e),
                                },
                                Err(_) => self.fail(
                                    index,
                                    MediaError::Unsupported("HAP frame over 4 GiB".into()),
                                ),
                            }
                        } else {
                            break;
                        }
                        self.queued_frames -= 1;
                    }
                    Pending::Audio(..) => {
                        let Some(Pending::Audio(bytes, frames)) = self.queue.pop_front() else {
                            unreachable!()
                        };
                        if self.failed_at.is_none() {
                            match self.write(&bytes) {
                                Ok(at) => {
                                    if let Some(sound) = &mut self.sound {
                                        sound.chunks.push((at, frames));
                                    }
                                }
                                Err(e) => self.fail(self.next_index, e),
                            }
                        }
                        continue;
                    }
                }
                self.queue.pop_front();
            }
            if self.queued_frames <= keep {
                return;
            }
            match self.workers.done.recv() {
                Ok(done) => self.take_done(done),
                Err(_) => {
                    let index = self.video.len() as u64;
                    self.fail(index, MediaError::Unsupported("HAP threads stopped".into()));
                }
            }
        }
    }

    fn movie_atom(&self) -> Vec<u8> {
        let (timescale, delta) = video_timescale(self.settings.frame_rate);
        let frames = self.video.len() as u64;
        let video_duration = frames * u64::from(delta);
        let sound_duration = self.sound.as_ref().map_or(0, |s| {
            s.frames() * u64::from(timescale) / u64::from(s.rate.max(1))
        });
        let now = mac_time();
        let mut m = Vec::new();
        atom(&mut m, b"moov", |m| {
            atom(m, b"mvhd", |b| {
                put32(b, 0);
                put32(b, now);
                put32(b, now);
                put32(b, timescale);
                put32(b, sat32(video_duration.max(sound_duration)));
                put32(b, 0x0001_0000);
                put16(b, 0x0100);
                b.extend_from_slice(&[0; 10]);
                matrix(b);
                b.extend_from_slice(&[0; 24]);
                put32(b, 4);
            });
            self.video_track(m, timescale, delta, video_duration, now);
            if let Some(sound) = &self.sound {
                sound_track(m, sound, sound_duration, now);
            }
            if let Some(timecode) = &self.timecode {
                timecode.track(m, TIMECODE_ID, (timescale, delta), video_duration, now);
            }
        });
        m
    }

    fn video_track(&self, m: &mut Vec<u8>, timescale: u32, delta: u32, duration: u64, now: u32) {
        let s = &self.settings;
        let aspect = f64::from(s.pixel_aspect.num) / f64::from(s.pixel_aspect.den.max(1));
        let display_width = f64::from(s.width) * aspect;
        atom(m, b"trak", |t| {
            track_header(
                t,
                1,
                duration,
                now,
                false,
                display_width,
                f64::from(s.height),
            );
            if self.timecode.is_some() {
                atom(t, b"tref", |r| atom(r, b"tmcd", |b| put32(b, TIMECODE_ID)));
            }
            atom(t, b"mdia", |d| {
                media_header(d, timescale, duration, now);
                media_info(d, true, |b| {
                    atom(b, b"stsd", |d| {
                        put32(d, 0);
                        put32(d, 1);
                        self.hap_entry(d);
                    });
                    let count = self.video.len() as u64;
                    atom(b, b"stts", |d| {
                        put32(d, 0);
                        if count == 0 {
                            put32(d, 0);
                        } else {
                            put32(d, 1);
                            put32(d, sat32(count));
                            put32(d, delta);
                        }
                    });
                    atom(b, b"stsc", |d| {
                        put32(d, 0);
                        put32(d, 1);
                        put32(d, 1);
                        put32(d, 1);
                        put32(d, 1);
                    });
                    atom(b, b"stsz", |d| {
                        put32(d, 0);
                        put32(d, 0);
                        put32(d, sat32(count));
                        for &(_, size) in &self.video {
                            put32(d, size);
                        }
                    });
                    chunk_offsets(b, self.video.iter().map(|&(at, _)| at));
                });
            });
        });
    }

    fn hap_entry(&self, d: &mut Vec<u8>) {
        let s = &self.settings;
        let profile = self.profile;
        atom(d, profile.fourcc(), |e| {
            e.extend_from_slice(&[0; 6]);
            put16(e, 1); // data reference index
            put16(e, 0); // version
            put16(e, 0); // revision
            e.extend_from_slice(b"Vidv"); // vendor
            put32(e, 0); // temporal quality
            put32(e, 0x0000_0200); // spatial quality: normal
            put16(e, u16::try_from(s.width).unwrap_or(u16::MAX));
            put16(e, u16::try_from(s.height).unwrap_or(u16::MAX));
            put32(e, 72 << 16);
            put32(e, 72 << 16);
            put32(e, 0);
            put16(e, 1);
            let cname = profile.compressor_name().as_bytes();
            let mut name = [0u8; 32];
            let copy_len = cname.len().min(31);
            name[0] = copy_len as u8;
            name[1..1 + copy_len].copy_from_slice(&cname[..copy_len]);
            e.extend_from_slice(&name);
            put16(e, if profile.supports_alpha() { 32 } else { 24 });
            put16(e, 0xFFFF);
            if !s.pixel_aspect.is_square() {
                atom(e, b"pasp", |p| {
                    put32(p, s.pixel_aspect.num);
                    put32(p, s.pixel_aspect.den);
                });
            }
        });
    }

    fn enqueue(&mut self, job: Job, index: u64) -> Result<(), MediaError> {
        let sent = self
            .workers
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            return Err(MediaError::Unsupported("HAP threads stopped".into()));
        }
        self.queue.push_back(Pending::Video(index));
        self.queued_frames += 1;
        self.drain(self.max_queued());
        match self.error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

fn video_timescale(rate: FrameRate) -> (u32, u32) {
    let (num, den) = (rate.num.max(1), rate.den.max(1));
    let scale = if den == 1 { 1000 } else { 1 };
    match (num.checked_mul(scale), den.checked_mul(scale)) {
        (Some(n), Some(d)) => (n, d),
        _ => (num, den),
    }
}

impl Encoder for HapEncoder {
    fn settings(&self) -> &EncodeSettings {
        &self.settings
    }

    fn push_frame(&mut self, frame: &CpuFrame) -> Result<(), MediaError> {
        self.push_frame_owned(frame.clone())
    }

    fn push_frame_owned(&mut self, frame: CpuFrame) -> Result<(), MediaError> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        check_frame_size(&self.settings, &frame)?;
        let index = self.next_index;
        self.next_index += 1;
        self.enqueue(Job::Cpu { index, frame }, index)
    }

    fn push_compressed_frame(&mut self, blocks: Vec<u8>) -> Result<bool, MediaError> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        let expected = self
            .profile
            .compressed_frame_bytes(self.settings.width, self.settings.height);
        if blocks.len() != expected {
            return Err(MediaError::Unsupported(format!(
                "HAP compressed frame has {} bytes, expected {expected} for {}×{} {:?}",
                blocks.len(),
                self.settings.width,
                self.settings.height,
                self.profile
            )));
        }
        let index = self.next_index;
        self.next_index += 1;
        self.enqueue(Job::Compressed { index, blocks }, index)?;
        Ok(true)
    }

    fn push_audio(&mut self, audio: &AudioBuffer) -> Result<(), MediaError> {
        let Some(sound) = &self.sound else {
            return Err(MediaError::Unsupported(
                "this movie has no sound track".into(),
            ));
        };
        let (bytes, frames) = sound.encode(audio)?;
        if frames > 0 {
            self.queue.push_back(Pending::Audio(bytes, frames));
            self.drain(self.max_queued());
        }
        match self.error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn frames_written(&self) -> u64 {
        self.video.len() as u64
    }

    fn input_format(&self) -> Option<(PixelFormat, AlphaMode)> {
        Some((PixelFormat::Rgba8, self.settings.alpha))
    }

    fn finish(mut self: Box<Self>) -> Result<EncodeOutput, MediaError> {
        self.drain(0);
        self.workers.join();
        let rate = self.settings.frame_rate;
        let start = self.settings.start_timecode;
        if let Some(start) = start.filter(|_| timecode_base(rate) <= u32::from(u8::MAX)) {
            let mut track = TimecodeTrack { start, rate, at: 0 };
            if let Ok(at) = self.write(&track.sample()) {
                track.at = at;
                self.timecode = Some(track);
            }
        }
        let moov = self.movie_atom();
        let written = self.write(&moov).and_then(|_| {
            let path = self.path.clone();
            let io = |e| MediaError::write(&path, e);
            let out = self.out.take().expect("open until finish");
            let mut file = out.into_inner().map_err(|e| io(e.into_error()))?;
            let data = self.wide_at + 16;
            let mdat = self.pos - moov.len() as u64 - data;
            let mut header = Vec::with_capacity(16);
            data_header(&mut header, mdat);
            file.seek(SeekFrom::Start(self.wide_at)).map_err(io)?;
            file.write_all(&header).map_err(io)?;
            file.flush().map_err(io)
        });
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        written?;
        Ok(EncodeOutput {
            files: vec![self.path.clone()],
            frames: self.video.len() as u64,
            stats: self.stats,
        })
    }

    fn abort(mut self: Box<Self>) {
        self.workers.join();
        self.out = None;
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for HapEncoder {
    fn drop(&mut self) {
        self.workers.join();
    }
}

// ---- reading (native HAP decoder) ------------------------------------------

/// Supported QuickTime HAP FourCC variants for decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HapReadCodec {
    /// `Hap1`: DXT1 / BC1 RGB.
    Hap1,
    /// `Hap5`: DXT5 / BC3 RGBA.
    Hap5,
    /// `HapY`: Scaled YCoCg-DXT5 RGB.
    HapY,
    /// `HapM`: Scaled YCoCg-DXT5 + BC4 Alpha.
    HapM,
    /// `HapA`: BC4 / RGTC1 Alpha-only.
    HapA,
}

impl HapReadCodec {
    fn of(fourcc: &[u8]) -> Option<Self> {
        Some(match fourcc {
            b"Hap1" => Self::Hap1,
            b"Hap5" => Self::Hap5,
            b"HapY" => Self::HapY,
            b"HapM" => Self::HapM,
            b"HapA" => Self::HapA,
            _ => return None,
        })
    }

    fn has_alpha(self) -> bool {
        matches!(self, Self::Hap5 | Self::HapM | Self::HapA)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hap1 => "hap",
            Self::Hap5 => "hap_alpha",
            Self::HapY => "hap_q",
            Self::HapM => "hap_q_alpha",
            Self::HapA => "hap_alpha_only",
        }
    }

    fn gpu_codec(self) -> HapGpuCodec {
        match self {
            Self::Hap1 => HapGpuCodec::Hap1,
            Self::Hap5 => HapGpuCodec::Hap5,
            Self::HapY => HapGpuCodec::HapY,
            Self::HapM => HapGpuCodec::HapM,
            Self::HapA => HapGpuCodec::HapA,
        }
    }
}

fn has_sound_track(moov: &[u8]) -> bool {
    mp4::children(moov)
        .filter(|(k, _)| k == b"trak")
        .any(|(_, trak)| {
            mp4::find_path(trak, &[b"mdia", b"hdlr"])
                .is_some_and(|hdlr| hdlr.get(8..12) == Some(b"soun"))
        })
}

fn hap_track(moov: &[u8]) -> Option<(&[u8], &[u8], HapReadCodec)> {
    mp4::children(moov)
        .filter(|(k, _)| k == b"trak")
        .find_map(|(_, trak)| {
            let stsd = mp4::find_path(trak, &[b"mdia", b"minf", b"stbl", b"stsd"])?;
            let entry = stsd.get(8..)?;
            Some((trak, entry, HapReadCodec::of(entry.get(4..8)?)?))
        })
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl MediaFormat for HapFormat {
    fn id(&self) -> &str {
        "quicktime-hap"
    }

    fn extensions(&self) -> &[&str] {
        &["mov", "qt"]
    }

    fn sniff(&self, header: &[u8]) -> bool {
        sniff_iso_bmff(header)
    }

    fn accepts(&self, path: &Path) -> bool {
        mp4::read_moov(path).is_some_and(|moov| hap_track(&moov).is_some())
    }

    fn is_image(&self) -> bool {
        false
    }

    fn open(&self, path: &Path) -> Result<Box<dyn MediaSource>, MediaError> {
        Ok(Box::new(HapSource::open(path)?))
    }

    /// Before Media Foundation / AVFoundation / optional FFmpeg component.
    fn priority(&self) -> i32 {
        1
    }
}

/// Native QuickTime HAP movie reader (`Hap1`, `Hap5`, `HapY`, `HapM`, `HapA`).
pub struct HapSource {
    info: MediaInfo,
    display: crate::orientation::Display,
    file: File,
    file_len: u64,
    samples: Vec<(u64, u32)>,
    codec: HapReadCodec,
    sample: Vec<u8>,
    held: Option<usize>,
    blocks: Vec<u8>,
    coming: HapComing,
}

type HapRead = (File, Result<Vec<u8>, MediaError>);

/// Background reader for upcoming frames during sequential playback.
#[derive(Default)]
struct HapComing {
    reads: VecDeque<(usize, std::thread::JoinHandle<HapRead>)>,
    last: Option<usize>,
    spare: Vec<(File, Vec<u8>)>,
}

impl HapComing {
    const FRAMES: usize = 2;

    fn take(&mut self, index: usize) -> Option<Vec<u8>> {
        while let Some((frame, read)) = self.reads.pop_front() {
            if frame == index {
                let (file, bytes) = read.join().ok()?;
                self.spare.push((file, Vec::new()));
                return bytes.ok();
            }
        }
        None
    }

    fn go_on(
        &mut self,
        path: &Path,
        file_len: u64,
        samples: &[(u64, u32)],
        index: usize,
        buffer: Vec<u8>,
    ) {
        let plays = self
            .last
            .replace(index)
            .is_some_and(|last| last + 1 == index);
        if !buffer.is_empty()
            && let Some((_, spare)) = self.spare.iter_mut().find(|(_, s)| s.is_empty())
        {
            *spare = buffer;
        }
        if !plays {
            return;
        }
        let from = self.reads.back().map_or(index, |(frame, _)| *frame) + 1;
        let to = samples.len().min(index + 1 + Self::FRAMES);
        for (frame, &(at, size)) in samples.iter().enumerate().take(to).skip(from) {
            let (file, buffer) = match self.spare.pop() {
                Some((file, buffer)) => (Ok(file), buffer),
                None => (File::open(path), Vec::new()),
            };
            let (Ok(mut file), path) = (file, path.to_owned()) else {
                return;
            };
            let read = std::thread::Builder::new().name("bae-media-read".into());
            let read = read.spawn(move || {
                let bytes = read_hap_sample(&mut file, &path, file_len, at, size, buffer);
                (file, bytes)
            });
            let Ok(read) = read else { return };
            self.reads.push_back((frame, read));
        }
    }
}

fn read_hap_sample(
    file: &mut File,
    path: &Path,
    file_len: u64,
    at: u64,
    size: u32,
    mut buf: Vec<u8>,
) -> Result<Vec<u8>, MediaError> {
    if at.saturating_add(u64::from(size)) > file_len {
        return Err(MediaError::decode(path, "the frame is not in the file"));
    }
    buf.resize(size as usize, 0);
    file.seek(SeekFrom::Start(at))
        .and_then(|_| file.read_exact(&mut buf))
        .map_err(|e| MediaError::io(path, e))?;
    Ok(buf)
}

impl HapSource {
    pub fn open(path: &Path) -> Result<Self, MediaError> {
        let bad = |m: &str| MediaError::decode(path, m);
        let moov = mp4::read_moov(path).ok_or_else(|| bad("no movie atom"))?;
        let (trak, entry, codec) = hap_track(&moov).ok_or_else(|| bad("no HAP track"))?;
        let field = |at: usize| {
            entry
                .get(at..at + 2)
                .map(|b| u16::from_be_bytes([b[0], b[1]]))
        };
        let (Some(width), Some(height)) = (field(32), field(34)) else {
            return Err(bad("short image description"));
        };
        crate::still::check_dimensions(path, width.into(), height.into())?;
        let stbl = mp4::find_path(trak, &[b"mdia", b"minf", b"stbl"])
            .ok_or_else(|| bad("no sample table"))?;
        let table = |kind: &[u8; 4]| mp4::find(stbl, kind);
        let be32 = mp4::be_u32;
        let stsz = table(b"stsz").ok_or_else(|| bad("no sample sizes"))?;
        let fixed = be32(stsz, 4).ok_or_else(|| bad("short stsz"))?;
        let count = be32(stsz, 8).ok_or_else(|| bad("short stsz"))? as usize;
        let file = File::open(path).map_err(|e| MediaError::io(path, e))?;
        let length = file.metadata().map_err(|e| MediaError::io(path, e))?.len();
        if (count as u64).saturating_mul(u64::from(fixed.max(1))) > length {
            return Err(bad("more frames than the file holds"));
        }
        let offsets: Vec<u64> = if let Some(co) = table(b"stco") {
            (0..be32(co, 4).unwrap_or(0) as usize)
                .map_while(|i| be32(co, 8 + 4 * i).map(u64::from))
                .collect()
        } else {
            let co = table(b"co64").ok_or_else(|| bad("no chunk offsets"))?;
            (0..be32(co, 4).unwrap_or(0) as usize)
                .map_while(|i| mp4::be_u64(co, 8 + 8 * i))
                .collect()
        };
        let stsc = table(b"stsc").ok_or_else(|| bad("no sample-to-chunk table"))?;
        let runs: Vec<(usize, usize)> = (0..be32(stsc, 4).unwrap_or(0) as usize)
            .map_while(|i| {
                Some((
                    be32(stsc, 8 + 12 * i)? as usize,
                    be32(stsc, 12 + 12 * i)? as usize,
                ))
            })
            .collect();
        let mut samples = Vec::with_capacity(count.min(1 << 20));
        let mut run_idx = 0usize;
        'chunks: for (chunk, &offset) in offsets.iter().enumerate() {
            let chunk_1 = chunk + 1;
            while run_idx + 1 < runs.len() && runs[run_idx + 1].0 <= chunk_1 {
                run_idx += 1;
            }
            let per_chunk = runs
                .get(run_idx)
                .filter(|&&(first, _)| first <= chunk_1)
                .map_or(1, |&(_, n)| n);
            let mut at = offset;
            for _ in 0..per_chunk {
                if samples.len() == count {
                    break 'chunks;
                }
                let size = if fixed != 0 {
                    Some(fixed)
                } else {
                    be32(stsz, 12 + 4 * samples.len())
                };
                let size = size.ok_or_else(|| bad("short stsz"))?;
                if at.saturating_add(u64::from(size)) > length {
                    return Err(bad("the frame is not in the file"));
                }
                samples.push((at, size));
                at = at.saturating_add(size.into());
            }
        }
        if samples.len() < count {
            return Err(bad("sample tables do not cover every frame"));
        }
        let timescale = mp4::find_path(trak, &[b"mdia", b"mdhd"])
            .and_then(mp4::mvhd_timescale)
            .filter(|&t| t > 0)
            .ok_or_else(|| bad("no media time scale"))?;
        let stts = table(b"stts").ok_or_else(|| bad("no sample times"))?;
        let deltas: Vec<(u64, u64)> = (0..be32(stts, 4).unwrap_or(0) as usize)
            .map_while(|i| {
                Some((
                    u64::from(be32(stts, 8 + 8 * i)?),
                    u64::from(be32(stts, 12 + 8 * i)?),
                ))
            })
            .collect();
        let (frames, ticks) = deltas.iter().fold((0, 0_u64), |(n, t), &(c, d)| {
            (n + c, t.saturating_add(c.saturating_mul(d)))
        });
        let average = (ticks > 0)
            .then(|| {
                crate::time::frame_rate_from_f64(
                    frames as f64 * f64::from(timescale) / ticks as f64,
                )
            })
            .flatten();
        let exact = deltas.first().filter(|&&(_, d)| d > 0).and_then(|&(_, d)| {
            let g = gcd(u64::from(timescale), d);
            Some(FrameRate::new(
                u32::try_from(u64::from(timescale) / g).ok()?,
                u32::try_from(d / g).ok()?,
            ))
        });
        let rate = match (exact, average) {
            (Some(e), Some(a)) if (e.as_f64() - a.as_f64()).abs() > 0.01 => a,
            (e, a) => e.or(a).ok_or_else(|| bad("no frame rate"))?,
        };
        let pixel_aspect = entry
            .get(
                86..usize::try_from(be32(entry, 0).unwrap_or(0))
                    .unwrap_or(0)
                    .min(entry.len()),
            )
            .and_then(|ext| mp4::find(ext, b"pasp"))
            .and_then(|p| Some(PixelAspect::new(be32(p, 0)?, be32(p, 4)?)))
            .unwrap_or(PixelAspect::SQUARE);
        let has_alpha = codec.has_alpha();
        let (alpha, matte) = match mp4::adobe_alpha(&moov) {
            Some(label) if has_alpha => label,
            _ if has_alpha => (AlphaMode::Straight, [0; 3]),
            _ => (AlphaMode::Opaque, [0; 3]),
        };
        let video = VideoInfo {
            width: u32::from(width),
            height: u32::from(height),
            pixel_aspect,
            frame_rate: Some(rate),
            frame_count: Some(count as u64),
            bit_depth: 8,
            sample_type: SampleType::UInt,
            color: ColorInfo::srgb(),
            alpha,
            alpha_unlabeled: false,
            matte,
            codec: codec.name().into(),
        };
        let info = MediaInfo {
            path: path.to_owned(),
            kind: MediaKind::Movie,
            format: "quicktime-hap".into(),
            video: Some(video),
            audio: if has_sound_track(&moov) {
                crate::audio::probe(path)
            } else {
                Vec::new()
            },
            timecode: None,
            sequence: None,
        };
        Ok(HapSource {
            display: crate::orientation::Display::new(
                &info,
                mp4::orientation(&moov).unwrap_or_default(),
            ),
            info,
            file,
            file_len: length,
            samples,
            codec,
            sample: Vec::new(),
            held: None,
            blocks: Vec::new(),
            coming: HapComing::default(),
        })
    }

    fn read(&mut self, index: usize) -> Result<(), MediaError> {
        if self.held.take() != Some(index) {
            let (at, size) = self.samples[index];
            let buf = std::mem::take(&mut self.sample);
            let started = Instant::now();
            let (bytes, recycled) = match self.coming.take(index) {
                Some(bytes) => (bytes, buf),
                None => (
                    read_hap_sample(
                        &mut self.file,
                        &self.info.path,
                        self.file_len,
                        at,
                        size,
                        buf,
                    )?,
                    Vec::new(),
                ),
            };
            self.sample = bytes;
            Steps::note(|steps| steps.read += started.elapsed());
            self.coming.go_on(
                &self.info.path,
                self.file_len,
                &self.samples,
                index,
                recycled,
            );
        }
        self.held = Some(index);
        Ok(())
    }
}

impl MediaSource for HapSource {
    fn info(&self) -> &MediaInfo {
        self.display.info(&self.info)
    }

    fn decode_gpu(
        &mut self,
        request: &FrameRequest,
        gpu: &crate::MediaGpu,
    ) -> Result<crate::GpuFrame, MediaError> {
        check_index(&self.info, request.index)?;
        self.read(request.index as usize)?;
        let video = self
            .info
            .video
            .clone()
            .expect("HAP movies have a video track");
        let gpu_codec = self.codec.gpu_codec();
        let block_bytes = gpu_codec
            .block_bytes(video.width, video.height)
            .ok_or_else(|| MediaError::decode(&self.info.path, "HAP block count overflow"))?;
        let pixels = Pixels::new(gpu, block_bytes as u64)?;
        if let Some(raw) = direct_uncompressed_blocks(self.codec, &self.sample, block_bytes) {
            let mut out = pixels.bytes(block_bytes)?;
            out.slice(..block_bytes).copy_from_slice(raw);
        } else {
            timing::time(Stage::Decode, || {
                unpack_hap_blocks_into(
                    self.codec,
                    &self.sample,
                    video.width,
                    video.height,
                    &mut self.blocks,
                )
            })
            .map_err(|e| MediaError::decode(&self.info.path, e))?;
            let mut out = pixels.bytes(block_bytes)?;
            out.slice(..block_bytes)
                .copy_from_slice(&self.blocks[..block_bytes]);
        }
        gpu.upload_hap(
            pixels,
            block_bytes,
            gpu_codec,
            &video,
            self.display.orientation,
            request,
        )
    }

    fn decode_cpu(&mut self, request: &FrameRequest) -> Result<CpuFrame, MediaError> {
        check_index(&self.info, request.index)?;
        self.read(request.index as usize)?;
        let video = self
            .info
            .video
            .clone()
            .expect("HAP movies have a video track");
        timing::time(Stage::Decode, || {
            unpack_hap_blocks_into(
                self.codec,
                &self.sample,
                video.width,
                video.height,
                &mut self.blocks,
            )
        })
        .map_err(|e| MediaError::decode(&self.info.path, e))?;
        let data = decode_blocks_cpu(self.codec, &self.blocks, video.width, video.height);
        Ok(self.display.orientation.frame(CpuFrame {
            width: video.width,
            height: video.height,
            format: PixelFormat::Rgba8,
            data,
            pixel_aspect: video.pixel_aspect,
            alpha: video.alpha,
            color: video.color,
        }))
    }

    fn sync_frames(&mut self) -> Option<Vec<i64>> {
        Some((0..self.samples.len() as i64).collect())
    }
}

/// Upper bound on a single decompressed Snappy payload (256 MiB).
const MAX_SNAPPY_BYTES: usize = 256 << 20;

fn snappy_uncompressed_len(input: &[u8]) -> Result<(usize, usize), String> {
    let mut pos = 0usize;
    let mut shift = 0u32;
    let mut expected = 0usize;
    loop {
        let b = *input
            .get(pos)
            .ok_or_else(|| "truncated Snappy length".to_owned())?;
        pos += 1;
        if shift >= 64 || (shift == 63 && b > 1) {
            return Err("Snappy length overflow".into());
        }
        let chunk = usize::from(b & 0x7F)
            .checked_shl(shift)
            .ok_or_else(|| "Snappy length overflow".to_owned())?;
        expected = expected
            .checked_add(chunk)
            .ok_or_else(|| "Snappy length overflow".to_owned())?;
        if b & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    Ok((expected, pos))
}

#[inline]
fn snappy_copy(out: &mut [u8], dst: &mut usize, offset: usize, len: usize) -> Result<(), String> {
    let cur = *dst;
    if offset == 0 || offset > cur {
        return Err("invalid Snappy copy offset".into());
    }
    let end = cur
        .checked_add(len)
        .filter(|&end| end <= out.len())
        .ok_or_else(|| "Snappy copy exceeds declared length".to_owned())?;
    let src = cur - offset;
    if offset == 1 {
        let byte = out[src];
        out[cur..end].fill(byte);
    } else if offset >= len {
        out.copy_within(src..src + len, cur);
    } else {
        // Overlapping copy: double the copied span each iteration.
        let mut written = 0usize;
        while written < len {
            let chunk = (offset + written).min(len - written);
            out.copy_within(src..src + chunk, cur + written);
            written += chunk;
        }
    }
    *dst = end;
    Ok(())
}

fn snappy_decompress_into(input: &[u8], out: &mut [u8]) -> Result<(), String> {
    let (expected, mut pos) = snappy_uncompressed_len(input)?;
    if expected != out.len() {
        return Err(format!(
            "Snappy payload length {expected} does not match buffer {}",
            out.len()
        ));
    }
    let mut dst = 0usize;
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
                    let end = pos
                        .checked_add(extra)
                        .ok_or_else(|| "truncated Snappy literal length".to_owned())?;
                    let bytes = input
                        .get(pos..end)
                        .ok_or_else(|| "truncated Snappy literal length".to_owned())?;
                    pos = end;
                    let mut v = 0usize;
                    for (i, &byte) in bytes.iter().enumerate() {
                        v |= usize::from(byte) << (i * 8);
                    }
                    v.checked_add(1)
                        .ok_or_else(|| "Snappy literal length overflow".to_owned())?
                };
                let end = pos
                    .checked_add(len)
                    .ok_or_else(|| "truncated Snappy literal".to_owned())?;
                let slice = input
                    .get(pos..end)
                    .ok_or_else(|| "truncated Snappy literal".to_owned())?;
                let dst_end = dst
                    .checked_add(len)
                    .filter(|&e| e <= out.len())
                    .ok_or_else(|| "Snappy literal exceeds declared length".to_owned())?;
                out[dst..dst_end].copy_from_slice(slice);
                dst = dst_end;
                pos = end;
            }
            0b01 => {
                let b = *input
                    .get(pos)
                    .ok_or_else(|| "truncated Snappy copy".to_owned())?;
                pos += 1;
                let len = ((tag >> 2) & 0x07) as usize + 4;
                let offset = (usize::from(tag >> 5) << 8) | usize::from(b);
                snappy_copy(out, &mut dst, offset, len)?;
            }
            0b10 => {
                let bytes = input
                    .get(pos..pos + 2)
                    .ok_or_else(|| "truncated Snappy copy".to_owned())?;
                pos += 2;
                let len = ((tag >> 2) as usize) + 1;
                let offset = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
                snappy_copy(out, &mut dst, offset, len)?;
            }
            0b11 => {
                let bytes = input
                    .get(pos..pos + 4)
                    .ok_or_else(|| "truncated Snappy copy".to_owned())?;
                pos += 4;
                let len = ((tag >> 2) as usize) + 1;
                let offset = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
                snappy_copy(out, &mut dst, offset, len)?;
            }
            _ => unreachable!(),
        }
    }
    if dst != expected {
        return Err(format!(
            "Snappy output length {dst} does not match declared {expected}"
        ));
    }
    Ok(())
}

#[cfg(test)]
fn snappy_decompress(input: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    let (expected, _) = snappy_uncompressed_len(input)?;
    if expected > max_output {
        return Err(format!(
            "Snappy payload length {expected} exceeds limit {max_output}"
        ));
    }
    let mut out = vec![0u8; expected];
    snappy_decompress_into(input, &mut out)?;
    Ok(out)
}

fn read_section(data: &[u8]) -> Result<(u8, &[u8], &[u8]), String> {
    if data.len() < 4 {
        return Err("truncated HAP section header".into());
    }
    let len24 = usize::from(data[0]) | (usize::from(data[1]) << 8) | (usize::from(data[2]) << 16);
    let section_type = data[3];
    let (len, hdr): (usize, usize) = if len24 != 0 {
        (len24, 4)
    } else {
        if data.len() < 8 {
            return Err("truncated HAP extended section header".into());
        }
        (
            u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize,
            8,
        )
    };
    let end = hdr
        .checked_add(len)
        .ok_or_else(|| "HAP section length overflow".to_owned())?;
    let payload = data
        .get(hdr..end)
        .ok_or_else(|| "truncated HAP section payload".to_owned())?;
    Ok((section_type, payload, &data[end..]))
}

fn direct_uncompressed_blocks(
    codec: HapReadCodec,
    sample: &[u8],
    expected_bytes: usize,
) -> Option<&[u8]> {
    let expected_fmt = match codec {
        HapReadCodec::Hap1 => FMT_RGB_DXT1,
        HapReadCodec::Hap5 => FMT_RGBA_DXT5,
        HapReadCodec::HapY => FMT_YCOCG_DXT5,
        HapReadCodec::HapA => FMT_RGTC1,
        HapReadCodec::HapM => return None,
    };
    let (stype, payload, rest) = read_section(sample).ok()?;
    if !rest.is_empty() || (stype & 0x0F) != expected_fmt || (stype >> 4) != COMP_NONE {
        return None;
    }
    payload.get(..expected_bytes)
}

fn decode_texture_payload_into(
    stype: u8,
    payload: &[u8],
    expected_fmt: u8,
    out: &mut [u8],
) -> Result<(), String> {
    if (stype & 0x0F) != expected_fmt {
        return Err(format!(
            "unexpected HAP texture format {:#x} (expected {expected_fmt:#x})",
            stype & 0x0F
        ));
    }
    match stype >> 4 {
        COMP_NONE => {
            let src = payload
                .get(..out.len())
                .ok_or_else(|| "HAP uncompressed section shorter than expected".to_owned())?;
            out.copy_from_slice(src);
            Ok(())
        }
        COMP_SNAPPY => {
            if out.len() > MAX_SNAPPY_BYTES {
                return Err(format!(
                    "Snappy payload length {} exceeds limit {MAX_SNAPPY_BYTES}",
                    out.len()
                ));
            }
            snappy_decompress_into(payload, out)
        }
        COMP_COMPLEX => {
            let (itype, ipayload, mut chunks_data) = read_section(payload)?;
            if itype != SEC_DECODE_INSTRUCTIONS {
                return Err(format!(
                    "expected HAP decode instructions ({SEC_DECODE_INSTRUCTIONS:#x}), got {itype:#x}"
                ));
            }
            let mut comps = None;
            let mut sizes = None;
            let mut cur = ipayload;
            while !cur.is_empty() {
                let (t, p, next) = read_section(cur)?;
                match t {
                    SEC_COMPRESSOR_TABLE => comps = Some(p),
                    SEC_CHUNK_SIZE_TABLE => sizes = Some(p),
                    SEC_CHUNK_OFFSET_TABLE => {}
                    _ => {
                        return Err(format!("unexpected HAP decode instruction {t:#x}"));
                    }
                }
                cur = next;
            }
            let comps = comps.ok_or_else(|| "missing HAP compressor table".to_owned())?;
            let sizes = sizes.ok_or_else(|| "missing HAP chunk size table".to_owned())?;
            if sizes.len() != comps.len().saturating_mul(4) {
                return Err("HAP chunk size table length mismatch".into());
            }
            let mut meta = Vec::with_capacity(comps.len());
            let mut total = 0usize;
            for (i, &c) in comps.iter().enumerate() {
                let sz = u32::from_le_bytes(
                    sizes[i * 4..i * 4 + 4]
                        .try_into()
                        .map_err(|_| "short HAP chunk size entry".to_owned())?,
                ) as usize;
                let chunk = chunks_data
                    .get(..sz)
                    .ok_or_else(|| "truncated HAP chunk payload".to_owned())?;
                chunks_data = &chunks_data[sz..];
                let decoded_len = match c {
                    COMP_NONE | 0xA0 => chunk.len(),
                    COMP_SNAPPY | 0xB0 => {
                        let (len, _) = snappy_uncompressed_len(chunk)?;
                        if len > MAX_SNAPPY_BYTES {
                            return Err(format!(
                                "Snappy payload length {len} exceeds limit {MAX_SNAPPY_BYTES}"
                            ));
                        }
                        len
                    }
                    _ => return Err(format!("unexpected HAP chunk compressor {c:#x}")),
                };
                total = total
                    .checked_add(decoded_len)
                    .ok_or_else(|| "HAP chunk decoded size overflow".to_owned())?;
                if total > out.len() {
                    return Err("HAP chunk exceeds expected texture size".into());
                }
                meta.push((chunk, c, decoded_len));
            }
            if !chunks_data.is_empty() {
                return Err("trailing bytes after HAP chunks".into());
            }
            if total != out.len() {
                return Err(format!(
                    "HAP texture section has {total} bytes, expected {}",
                    out.len()
                ));
            }
            let mut rem = out;
            let mut jobs = Vec::with_capacity(meta.len());
            for (chunk, comp, decoded_len) in meta {
                let (dst, next) = rem.split_at_mut(decoded_len);
                rem = next;
                jobs.push((chunk, comp, dst));
            }
            let decode_one = |(chunk, comp, dst): (&[u8], u8, &mut [u8])| match comp {
                COMP_NONE | 0xA0 => {
                    dst.copy_from_slice(chunk);
                    Ok(())
                }
                COMP_SNAPPY | 0xB0 => snappy_decompress_into(chunk, dst),
                _ => unreachable!(),
            };
            if jobs.len() > 1 && total >= 65_536 {
                let cores = std::thread::available_parallelism().map_or(1, usize::from);
                let max_workers = total.div_ceil(256 * 1024).min(cores.min(8)).min(jobs.len());
                let turn = Turn::new(max_workers.saturating_sub(1), cores);
                let work = parking_lot::Mutex::new(jobs.into_iter());
                let failed = parking_lot::Mutex::new(None);
                let run = |helps: bool, more: &dyn Fn(usize)| {
                    loop {
                        if helps && turn.leaves() {
                            return;
                        }
                        let (next, left) = {
                            let mut w = work.lock();
                            (w.next(), w.len())
                        };
                        let Some(job) = next else { break };
                        more(left);
                        if let Err(e) = decode_one(job) {
                            failed.lock().get_or_insert(e);
                            break;
                        }
                    }
                    if helps {
                        turn.ended();
                    }
                };
                let help = || run(true, &|_| ());
                std::thread::scope(|scope| {
                    run(false, &|left| {
                        while turn.joins(left) {
                            let thread = std::thread::Builder::new().name("bae-hap".into());
                            if thread.spawn_scoped(scope, help).is_err() {
                                turn.ended();
                                break;
                            }
                        }
                    });
                });
                if let Some(err) = failed.into_inner() {
                    return Err(err);
                }
            } else {
                for job in jobs {
                    decode_one(job)?;
                }
            }
            Ok(())
        }
        other => Err(format!("unexpected HAP compressor {other:#x}")),
    }
}

fn unpack_hap_blocks_into(
    codec: HapReadCodec,
    sample: &[u8],
    w: u32,
    h: u32,
    blocks: &mut Vec<u8>,
) -> Result<(), String> {
    let total_bytes = codec
        .gpu_codec()
        .block_bytes(w, h)
        .ok_or_else(|| "HAP block count overflow".to_owned())?;
    blocks.resize(total_bytes, 0);
    match codec {
        HapReadCodec::Hap1 | HapReadCodec::Hap5 | HapReadCodec::HapY | HapReadCodec::HapA => {
            let expected_fmt = match codec {
                HapReadCodec::Hap1 => FMT_RGB_DXT1,
                HapReadCodec::Hap5 => FMT_RGBA_DXT5,
                HapReadCodec::HapY => FMT_YCOCG_DXT5,
                HapReadCodec::HapA => FMT_RGTC1,
                HapReadCodec::HapM => unreachable!(),
            };
            let (stype, payload, rest) = read_section(sample)?;
            if !rest.is_empty() {
                return Err("trailing bytes in HAP texture section".into());
            }
            decode_texture_payload_into(stype, payload, expected_fmt, &mut blocks[..total_bytes])
        }
        HapReadCodec::HapM => {
            let (stype, payload, rest) = read_section(sample)?;
            if stype != SEC_MULTIPLE_IMAGES {
                return Err(format!(
                    "expected HAP multiple-images section ({SEC_MULTIPLE_IMAGES:#x}), got {stype:#x}"
                ));
            }
            if !rest.is_empty() {
                return Err("trailing bytes after HAP multiple-images section".into());
            }
            let (t0, d0, r0) = read_section(payload)?;
            let (t1, d1, r1) = read_section(r0)?;
            if !r1.is_empty() {
                return Err("trailing bytes in HAP multiple-images container".into());
            }
            let p0_bytes = (w.div_ceil(4) as usize) * (h.div_ceil(4) as usize) * 16;
            let (out0, out1) = blocks[..total_bytes].split_at_mut(p0_bytes);
            decode_texture_payload_into(t0, d0, FMT_YCOCG_DXT5, out0)?;
            decode_texture_payload_into(t1, d1, FMT_RGTC1, out1)
        }
    }
}

fn decode_bc4(block: &[u8]) -> [u8; 16] {
    let a0 = block[0];
    let a1 = block[1];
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

fn decode_dxt1_color(block: &[u8]) -> [[u8; 3]; 16] {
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
    let pal = if c0 > c1 {
        [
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
        ]
    } else {
        [
            p0,
            p1,
            [
                ((u16::from(p0[0]) + u16::from(p1[0])) / 2) as u8,
                ((u16::from(p0[1]) + u16::from(p1[1])) / 2) as u8,
                ((u16::from(p0[2]) + u16::from(p1[2])) / 2) as u8,
            ],
            [0, 0, 0],
        ]
    };
    let idx = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let mut out = [[0u8; 3]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((idx >> (i * 2)) & 0x3) as usize];
    }
    out
}

fn decode_ycocg_dxt5(block: &[u8]) -> [[u8; 3]; 16] {
    let ys = decode_bc4(&block[0..8]);
    let cocg = decode_dxt1_color(&block[8..16]);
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

fn decode_blocks_cpu(codec: HapReadCodec, blocks: &[u8], w: u32, h: u32) -> Vec<u8> {
    let bx_count = w.div_ceil(4) as usize;
    let by_count = h.div_ceil(4) as usize;
    let plane1_base = bx_count * by_count * 16;
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    for by in 0..by_count {
        for bx in 0..bx_count {
            let idx = by * bx_count + bx;
            let (rgb, a) = match codec {
                HapReadCodec::Hap1 => (
                    decode_dxt1_color(&blocks[idx * 8..idx * 8 + 8]),
                    [255u8; 16],
                ),
                HapReadCodec::Hap5 => (
                    decode_dxt1_color(&blocks[idx * 16 + 8..idx * 16 + 16]),
                    decode_bc4(&blocks[idx * 16..idx * 16 + 8]),
                ),
                HapReadCodec::HapY => (
                    decode_ycocg_dxt5(&blocks[idx * 16..idx * 16 + 16]),
                    [255u8; 16],
                ),
                HapReadCodec::HapA => ([[255u8; 3]; 16], decode_bc4(&blocks[idx * 8..idx * 8 + 8])),
                HapReadCodec::HapM => (
                    decode_ycocg_dxt5(&blocks[idx * 16..idx * 16 + 16]),
                    decode_bc4(&blocks[plane1_base + idx * 8..plane1_base + idx * 8 + 8]),
                ),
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

#[cfg(test)]
fn decode_hap_sample(
    codec: HapReadCodec,
    sample: &[u8],
    w: u32,
    h: u32,
) -> Result<Vec<u8>, String> {
    let mut blocks = Vec::new();
    unpack_hap_blocks_into(codec, sample, w, h, &mut blocks)?;
    Ok(decode_blocks_cpu(codec, &blocks, w, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::AudioEncodeSettings;
    use crate::time::Timecode;
    use crate::{ColorInfo, MediaFormats, OpenOptions, PixelAspect, mp4};

    fn decode_hap_frame(profile: HapProfile, sample: &[u8], w: u32, h: u32) -> Vec<u8> {
        let codec = match profile {
            HapProfile::Hap => HapReadCodec::Hap1,
            HapProfile::HapAlpha => HapReadCodec::Hap5,
            HapProfile::HapQ => HapReadCodec::HapY,
            HapProfile::HapQAlpha => HapReadCodec::HapM,
        };
        decode_hap_sample(codec, sample, w, h).expect("decode HAP sample")
    }

    #[test]
    fn multi_chunk_section_types_match_spec() {
        let raw = vec![0xAAu8; 16 * 64];
        let framed = frame_hap_blocks(
            HapProfile::Hap,
            HapCompression::Snappy { chunks: 4 },
            16,
            16,
            &raw,
        );
        let (top_type, top_payload, rest) = read_section(&framed).unwrap();
        assert!(rest.is_empty());
        assert_eq!(top_type, (COMP_COMPLEX << 4) | FMT_RGB_DXT1);
        let (inst_type, inst_payload, _) = read_section(top_payload).unwrap();
        assert_eq!(inst_type, 0x01, "HAP_ST_DECODE_INSTRUCTIONS must be 0x01");
        let (comp_type, comp_payload, rem) = read_section(inst_payload).unwrap();
        assert_eq!(comp_type, 0x02, "HAP_ST_COMPRESSOR_TABLE must be 0x02");
        assert_eq!(comp_payload.len(), 4);
        assert!(
            comp_payload
                .iter()
                .all(|&b| b == COMP_NONE || b == COMP_SNAPPY)
        );
        let (size_type, size_payload, rem2) = read_section(rem).unwrap();
        assert_eq!(size_type, 0x03, "HAP_ST_SIZE_TABLE must be 0x03");
        assert_eq!(size_payload.len(), 16);
        assert!(rem2.is_empty());
    }

    #[test]
    fn snappy_round_trip() {
        let mut cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![42],
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![0xAB; 5000],
        ];
        // Pseudo-random data > 128 KiB (multiple 64 KiB blocks).
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut big = Vec::with_capacity(140_000);
        for _ in 0..140_000 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            big.push((rng >> 33) as u8);
        }
        cases.push(big);
        // Mixed repetitive + literal data.
        let mut mixed = Vec::new();
        for i in 0..2000u32 {
            mixed.extend_from_slice(&[0, 1, 2, 3, (i & 0xFF) as u8, 0, 1, 2, 3]);
        }
        cases.push(mixed);

        for case in &cases {
            let compressed = snappy_compress(case);
            let round = snappy_decompress(&compressed, MAX_SNAPPY_BYTES).unwrap();
            assert_eq!(&round, case);
        }
    }

    #[test]
    fn hap_profiles_and_framing_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (13u32, 11u32);
        let mut data = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let t = x + y;
                let r = (t * 10).min(255) as u8;
                let g = 255u8.saturating_sub((t * 8) as u8);
                let b = (t * 6).min(255) as u8;
                let a = if y < 4 { 255 } else { 96 };
                data.extend_from_slice(&[r, g, b, a]);
            }
        }
        let frame = CpuFrame {
            width: w,
            height: h,
            format: PixelFormat::Rgba8,
            data: data.clone(),
            alpha: AlphaMode::Straight,
            color: ColorInfo::srgb(),
            pixel_aspect: PixelAspect::SQUARE,
        };

        for profile in [
            HapProfile::Hap,
            HapProfile::HapAlpha,
            HapProfile::HapQ,
            HapProfile::HapQAlpha,
        ] {
            for compression in [
                HapCompression::None,
                HapCompression::Snappy { chunks: 1 },
                HapCompression::Snappy { chunks: 16 },
            ] {
                let path = dir.path().join(format!(
                    "{}_{compression:?}.mov",
                    std::str::from_utf8(profile.fourcc()).unwrap()
                ));
                let mut settings =
                    EncodeSettings::new(&path, VideoCodec::Hap(profile), w, h, FrameRate::FPS_24);
                settings.hap_compression = compression;
                settings.alpha = if profile.supports_alpha() {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                };
                settings.start_timecode = Some(Timecode {
                    hours: 1,
                    minutes: 0,
                    seconds: 0,
                    frames: 0,
                    drop_frame: false,
                });
                settings.audio = Some(AudioEncodeSettings {
                    sample_rate: 48_000,
                    channels: 2,
                    codec: "pcm_s16le".into(),
                });
                let mut enc = Box::new(HapEncoder::new(&settings).unwrap());
                enc.push_frame(&frame).unwrap();
                let blocks = compress_frame_cpu(profile, &settings, &frame);
                assert!(enc.push_compressed_frame(blocks).unwrap());
                enc.push_audio(&AudioBuffer {
                    sample_rate: 48_000,
                    channels: 2,
                    samples: vec![0.0; 2000 * 2],
                })
                .unwrap();
                let out = enc.finish().unwrap();
                assert_eq!(out.frames, 2);

                let moov = mp4::read_moov(&path).expect("moov atom");
                let traks: Vec<_> = mp4::children(&moov)
                    .filter(|(k, _)| k == b"trak")
                    .map(|(_, t)| t)
                    .collect();
                assert_eq!(traks.len(), 3, "video + audio + timecode");
                let stsd = mp4::find_path(traks[0], &[b"mdia", b"minf", b"stbl", b"stsd"]).unwrap();
                let entry = &stsd[8..];
                assert_eq!(&entry[4..8], profile.fourcc());
                let depth = u16::from_be_bytes([entry[82], entry[83]]);
                assert_eq!(depth, if profile.supports_alpha() { 32 } else { 24 });

                let stsz = mp4::find_path(traks[0], &[b"mdia", b"minf", b"stbl", b"stsz"]).unwrap();
                let stco = mp4::find_path(traks[0], &[b"mdia", b"minf", b"stbl", b"stco"]).unwrap();
                let file_bytes = std::fs::read(&path).unwrap();
                let sample_count = u32::from_be_bytes(stsz[8..12].try_into().unwrap());
                assert_eq!(sample_count, 2);

                // Verify both CPU-encoded frame 0 and push_compressed_frame frame 1.
                for s_idx in 0..2usize {
                    let sz = u32::from_be_bytes(
                        stsz[12 + s_idx * 4..16 + s_idx * 4].try_into().unwrap(),
                    ) as usize;
                    let off =
                        u32::from_be_bytes(stco[8 + s_idx * 4..12 + s_idx * 4].try_into().unwrap())
                            as usize;
                    let decoded = decode_hap_frame(profile, &file_bytes[off..off + sz], w, h);

                    let mut max_rgb_err = 0i32;
                    let mut sum_rgb_err = 0u64;
                    let mut max_a_err = 0i32;
                    for i in 0..(w * h) as usize {
                        let src_a = f32::from(data[i * 4 + 3]) / 255.0;
                        for ch in 0..3 {
                            let expected = if profile.supports_alpha() {
                                i32::from(data[i * 4 + ch])
                            } else {
                                // Opaque outputs premultiply straight alpha over black.
                                (f32::from(data[i * 4 + ch]) * src_a).round() as i32
                            };
                            let e = (i32::from(decoded[i * 4 + ch]) - expected).abs();
                            max_rgb_err = max_rgb_err.max(e);
                            sum_rgb_err += e as u64;
                        }
                        if profile.supports_alpha() {
                            let e =
                                (i32::from(decoded[i * 4 + 3]) - i32::from(data[i * 4 + 3])).abs();
                            max_a_err = max_a_err.max(e);
                        } else {
                            assert_eq!(decoded[i * 4 + 3], 255);
                        }
                    }
                    let mean_rgb_err = sum_rgb_err as f64 / f64::from(w * h * 3);
                    assert!(
                        max_rgb_err <= 24 && mean_rgb_err <= 5.0,
                        "{profile:?} {compression:?} sample {s_idx}: max_rgb_err={max_rgb_err}, mean_rgb_err={mean_rgb_err:.2}"
                    );
                    assert!(
                        max_a_err <= 8,
                        "{profile:?} {compression:?} sample {s_idx}: max_a_err={max_a_err}"
                    );
                }

                // Verify BAE's MediaFormats opens and decodes it natively without FFmpeg.
                let mut source = MediaFormats::builtin()
                    .open(&path, &OpenOptions::default())
                    .unwrap_or_else(|e| panic!("open {profile:?} {compression:?}: {e}"));
                assert_eq!(source.info().format, "quicktime-hap");
                let video = source.info().video.as_ref().unwrap();
                assert_eq!((video.width, video.height), (w, h));
                assert_eq!(video.frame_count, Some(2));
                assert_eq!(video.alpha.has_alpha(), profile.supports_alpha());
                let decoded_via_reader = source.decode_cpu(&FrameRequest::new(1)).unwrap();
                assert_eq!(
                    (decoded_via_reader.width, decoded_via_reader.height),
                    (w, h)
                );
            }
        }
    }

    #[test]
    fn snappy_decompress_handles_overlapping_and_rle_copies() {
        // Construct raw Snappy stream:
        // 1) Uncompressed length = 1 + 16 + 3 + 20 + 6 = 46
        // 2) Literal len=1: 0xAA
        // 3) Copy offset=1, len=16 (tag 0b10 with len-1=15) -> 16 more 0xAA bytes (RLE)
        // 4) Literal len=3: [1, 2, 3]
        // 5) Copy offset=3, len=20 (tag 0b10 with len-1=19) -> overlapping period-3 copy
        // 6) Copy offset=10, len=6 (tag 0b01 with len-4=2) -> non-overlapping copy
        let mut expected = vec![0xAA; 17];
        expected.extend_from_slice(&[1, 2, 3]);
        for _ in 0..20 {
            let b = expected[expected.len() - 3];
            expected.push(b);
        }
        for _ in 0..6 {
            let b = expected[expected.len() - 10];
            expected.push(b);
        }
        assert_eq!(expected.len(), 46);

        let mut encoded = vec![46u8];
        // Literal len=1: tag = (0 << 2) | 0b00 = 0x00
        encoded.extend_from_slice(&[0x00, 0xAA]);
        // Copy-2 offset=1, len=16: tag = (15 << 2) | 0b10 = 0x3E
        encoded.extend_from_slice(&[0x3E, 1, 0]);
        // Literal len=3: tag = (2 << 2) | 0b00 = 0x08
        encoded.extend_from_slice(&[0x08, 1, 2, 3]);
        // Copy-2 offset=3, len=20: tag = (19 << 2) | 0b10 = 0x4E
        encoded.extend_from_slice(&[0x4E, 3, 0]);
        // Copy-1 offset=10, len=6: tag = ((10 >> 8) << 5) | ((6 - 4) << 2) | 0b01 = 0x09
        encoded.extend_from_slice(&[0x09, 10]);

        let decoded = snappy_decompress(&encoded, 1024).unwrap();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn gpu_decode_matches_cpu_across_hap_profiles_and_options() {
        let Some(ctx) = bae_gpu::testing::shared_context() else {
            return;
        };
        let gpu = crate::MediaGpu::new(ctx);
        let dir = tempfile::tempdir().unwrap();

        let make_frame = |w: u32, h: u32| {
            let mut data = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    let t = (x * 7 + y * 13) % 256;
                    let r = t as u8;
                    let g = ((x * 11 + y * 5) % 256) as u8;
                    let b = ((x * 3 + y * 17) % 256) as u8;
                    let a = ((x * 19 + y * 23) % 256) as u8;
                    data.extend_from_slice(&[r, g, b, a]);
                }
            }
            CpuFrame {
                width: w,
                height: h,
                format: PixelFormat::Rgba8,
                data,
                alpha: AlphaMode::Straight,
                color: ColorInfo::srgb(),
                pixel_aspect: PixelAspect::SQUARE,
            }
        };

        let cases = [
            (
                HapProfile::Hap,
                13u32,
                11u32,
                HapCompression::Snappy { chunks: 4 },
            ),
            (HapProfile::HapAlpha, 13, 11, HapCompression::None),
            (
                HapProfile::HapAlpha,
                13,
                11,
                HapCompression::Snappy { chunks: 4 },
            ),
            (
                HapProfile::HapQ,
                13,
                11,
                HapCompression::Snappy { chunks: 4 },
            ),
            (
                HapProfile::HapQAlpha,
                13,
                11,
                HapCompression::Snappy { chunks: 4 },
            ),
            // Large enough to exercise the parallel multi-chunk Snappy path (>= 64 KiB).
            (
                HapProfile::HapAlpha,
                512,
                256,
                HapCompression::Snappy { chunks: 16 },
            ),
        ];

        for (ci, (profile, w, h, compression)) in cases.into_iter().enumerate() {
            let path = dir.path().join(format!("gpu_{ci}.mov"));
            let mut settings =
                EncodeSettings::new(&path, VideoCodec::Hap(profile), w, h, FrameRate::FPS_24);
            settings.hap_compression = compression;
            settings.alpha = if profile.supports_alpha() {
                AlphaMode::Straight
            } else {
                AlphaMode::Opaque
            };
            let mut enc = Box::new(HapEncoder::new(&settings).unwrap());
            enc.push_frame(&make_frame(w, h)).unwrap();
            enc.finish().unwrap();

            let mut source = HapSource::open(&path).unwrap();
            let requests = if ci == 5 {
                vec![
                    FrameRequest::new(0),
                    FrameRequest {
                        downscale: 2,
                        ..FrameRequest::new(0)
                    },
                ]
            } else {
                vec![
                    FrameRequest::new(0),
                    FrameRequest {
                        downscale: 2,
                        ..FrameRequest::new(0)
                    },
                    FrameRequest::new(0).straight(),
                    FrameRequest {
                        invert_alpha: true,
                        ..FrameRequest::new(0)
                    },
                    FrameRequest {
                        alpha_override: Some(AlphaMode::Premultiplied),
                        matte: Some([65535; 3]),
                        ..FrameRequest::new(0)
                    },
                ]
            };

            let cpu_frame = source.decode_cpu(&FrameRequest::new(0)).unwrap();
            for req in requests {
                let gpu_out = gpu
                    .read_back(&source.decode_gpu(&req, &gpu).unwrap())
                    .unwrap();
                let ref_out = gpu
                    .read_back(&gpu.upload(&cpu_frame, &req).unwrap())
                    .unwrap();
                assert_eq!(
                    (gpu_out.width, gpu_out.height),
                    (ref_out.width, ref_out.height)
                );
                assert_eq!(gpu_out.alpha, ref_out.alpha);
                let mut max_diff = 0.0f32;
                for y in 0..gpu_out.height {
                    for x in 0..gpu_out.width {
                        let g = gpu_out.pixel_f32(x, y);
                        let r = ref_out.pixel_f32(x, y);
                        for ch in 0..4 {
                            max_diff = max_diff.max((g[ch] - r[ch]).abs());
                        }
                    }
                }
                assert!(
                    max_diff <= 0.005,
                    "{profile:?} {w}x{h} {compression:?} req={req:?}: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    #[ignore = "measurement"]
    fn hap_gpu_speed() {
        let Some(ctx) = bae_gpu::testing::shared_context() else {
            println!("no GPU context available");
            return;
        };
        let gpu = crate::MediaGpu::new(ctx.clone());
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (1920u32, 1080u32);
        let frames = 10usize;
        let block_bytes = HapProfile::HapAlpha.compressed_frame_bytes(w, h);
        // Synthetic textured DXT5 blocks (non-trivial for Snappy).
        let mut blocks = vec![0u8; block_bytes];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for b in blocks.as_chunks_mut::<16>().0 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            b[0] = (rng >> 56) as u8;
            b[1] = (rng >> 48) as u8;
            b[2..8].fill(((rng >> 40) & 0xFF) as u8);
            b[8..12].copy_from_slice(&0xF800_001Fu32.to_le_bytes());
            b[12..16].copy_from_slice(&((rng as u32) & 0x5555_AAAA).to_le_bytes());
        }

        for (label, compression) in [
            (
                "HapAlpha-1080p-Snappy16",
                HapCompression::Snappy { chunks: 16 },
            ),
            ("HapAlpha-1080p-None", HapCompression::None),
        ] {
            let path = dir.path().join(format!("{label}.mov"));
            let mut settings = EncodeSettings::new(
                &path,
                VideoCodec::Hap(HapProfile::HapAlpha),
                w,
                h,
                FrameRate::FPS_60,
            );
            settings.hap_compression = compression;
            settings.alpha = AlphaMode::Straight;
            let mut enc = Box::new(HapEncoder::new(&settings).unwrap());
            for _ in 0..frames {
                enc.push_compressed_frame(blocks.clone()).unwrap();
            }
            enc.finish().unwrap();

            let mut source = HapSource::open(&path).unwrap();
            // Warm up pipeline once.
            drop(source.decode_gpu(&FrameRequest::new(0), &gpu).unwrap());
            ctx.device()
                .poll(bae_gpu::wgpu::PollType::wait_indefinitely())
                .unwrap();

            for downscale in [1u8, 2u8] {
                let start = Instant::now();
                for i in 0..frames {
                    let req = FrameRequest {
                        downscale,
                        ..FrameRequest::new(i as i64)
                    };
                    drop(source.decode_gpu(&req, &gpu).unwrap());
                }
                ctx.device()
                    .poll(bae_gpu::wgpu::PollType::wait_indefinitely())
                    .unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3 / frames as f64;
                println!(
                    "{label} GPU 1/{downscale}: {ms:.2} ms/frame ({:.1} fps)",
                    1000.0 / ms
                );
            }

            // CPU decode + upload baseline (3 frames).
            let cpu_n = 3usize;
            let start = Instant::now();
            for i in 0..cpu_n {
                let req = FrameRequest::new(i as i64);
                let cpu = source.decode_cpu(&req).unwrap();
                drop(gpu.upload(&cpu, &req).unwrap());
            }
            ctx.device()
                .poll(bae_gpu::wgpu::PollType::wait_indefinitely())
                .unwrap();
            let ms = start.elapsed().as_secs_f64() * 1e3 / cpu_n as f64;
            println!(
                "{label} CPU+upload 1/1: {ms:.2} ms/frame ({:.1} fps)",
                1000.0 / ms
            );
        }
    }
}
