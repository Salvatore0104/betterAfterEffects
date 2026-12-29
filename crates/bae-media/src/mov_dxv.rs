//! QuickTime DXV3 movies (`DXD3` / `DXDI`): Resolume's GPU-friendly
//! block-compressed texture codec (`DXT1`, `DXT5` premultiplied, `YCG6`, `YG10`)
//! framed in a QuickTime `.mov` with PCM sound (`lpcm`) and a `wide` atom.
//!
//! When fed by the GPU export pipeline (`bae-render`), pre-compressed texture
//! blocks arrive through [`Encoder::push_compressed_frame`]; worker threads
//! run DXV3 LZ / opcode compression in parallel. When fed uncompressed
//! [`CpuFrame`]s directly, the same worker threads compress the blocks on CPU
//! before framing.
//!
//! Decoding supports `DXT1`, `DXT5` (premultiplied alpha), `YCG6` (4:2:0 YCoCg),
//! and `YG10` (4:2:0 YCoCg + alpha), including raw blocks, LZ back-references,
//! and tANS-compressed opcode tables (flags 0/1/2/3, `cgo` opcodes 0..=17).

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::time::Instant;

use crate::export::{
    DxvCompression, DxvProfile, EncodeOutput, EncodeSettings, EncodeStats, Encoder, EncoderFormat,
    VideoCodec, check_frame_size, convert_frame_cow, sequence_threads,
};
use crate::pcm::Pcm;
use crate::quicktime::{
    SoundTrack, TimecodeTrack, atom, chunk_offsets, data_header, file_type, mac_time, matrix,
    media_header, media_info, put16, put32, sat32, sound_track, track_header,
};
use crate::source::{check_index, sniff_iso_bmff};
use crate::staging::Pixels;
use crate::time::timecode_base;
use crate::timing::{self, Stage, Steps};
use crate::{
    AlphaMode, AudioBuffer, ColorInfo, CpuFrame, FrameRate, FrameRequest, MediaError, MediaFormat,
    MediaInfo, MediaKind, MediaSource, PixelAspect, PixelFormat, SampleType, VideoInfo, mp4,
};

const DXV_HEADER_LEN: usize = 12;
const DXV3_VERSION_MAJOR_BYTE: u8 = 4; // version_major + 1 (major version 3)
const MAX_LOOKBACK_BLOCKS: usize = 65_536;
const MAX_DXV_SAMPLE_BYTES: usize = 512 << 20;
const TIMECODE_ID: u32 = 3;

/// QuickTime DXV3 movie format (`DXD3` / `DXDI`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DxvFormat;

impl EncoderFormat for DxvFormat {
    fn id(&self) -> &str {
        "quicktime-dxv"
    }

    fn supports(&self, settings: &EncodeSettings) -> bool {
        matches!(settings.codec, VideoCodec::Dxv(_))
    }

    fn create(&self, settings: &EncodeSettings) -> Result<Box<dyn Encoder>, MediaError> {
        Ok(Box::new(DxvEncoder::new(settings)?))
    }
}

impl MediaFormat for DxvFormat {
    fn id(&self) -> &str {
        "quicktime-dxv"
    }

    fn extensions(&self) -> &[&str] {
        &["mov", "qt"]
    }

    fn sniff(&self, header: &[u8]) -> bool {
        sniff_iso_bmff(header)
    }

    fn accepts(&self, path: &Path) -> bool {
        mp4::read_moov(path).is_some_and(|moov| dxv_track(&moov).is_some())
    }

    fn is_image(&self) -> bool {
        false
    }

    fn open(&self, path: &Path) -> Result<Box<dyn MediaSource>, MediaError> {
        Ok(Box::new(DxvSource::open(path)?))
    }

    /// Before Media Foundation / AVFoundation / optional FFmpeg component.
    fn priority(&self) -> i32 {
        1
    }
}

// ---- DXV3 bitstream helpers ------------------------------------------------

#[inline]
fn read_u16_le(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

#[inline]
fn read_u32_le(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

#[inline]
fn read_u64_le(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        data[at],
        data[at + 1],
        data[at + 2],
        data[at + 3],
        data[at + 4],
        data[at + 5],
        data[at + 6],
        data[at + 7],
    ])
}

#[inline]
fn write_varint(out: &mut Vec<u8>, mut v: usize) {
    if v < 255 {
        out.push(v as u8);
        return;
    }
    out.push(255);
    v -= 255;
    while v >= 0xFFFF {
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        v -= 0xFFFF;
    }
    out.extend_from_slice(&(v as u16).to_le_bytes());
}

struct OpWriter<'a> {
    out: &'a mut Vec<u8>,
    word_pos: usize,
    word: u32,
    state: u32,
}

impl<'a> OpWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            word_pos: 0,
            word: 0,
            state: 16,
        }
    }

    #[inline]
    fn ensure_slot(&mut self) {
        if self.state == 16 {
            self.word_pos = self.out.len();
            self.out.extend_from_slice(&0u32.to_le_bytes());
            self.word = 0;
            self.state = 0;
        }
    }

    #[inline]
    fn push_raw_op(&mut self, op: u32) {
        self.ensure_slot();
        self.word |= (op & 3) << (self.state * 2);
        let bytes = self.word.to_le_bytes();
        self.out[self.word_pos..self.word_pos + 4].copy_from_slice(&bytes);
        self.state += 1;
    }

    #[inline]
    fn push_lookback(&mut self, idx: usize, x: usize) {
        if idx == x {
            self.push_raw_op(1);
        } else if idx >= 2 * x && idx < 0x102 * x {
            self.push_raw_op(2);
            self.out.push(((idx / x) - 2) as u8);
        } else if idx >= 0x102 * x && idx < (0x10000 + 0x102) * x {
            self.push_raw_op(3);
            let enc = ((idx / x) - 0x102) as u16;
            self.out.extend_from_slice(&enc.to_le_bytes());
        } else {
            self.push_raw_op(0);
        }
    }
}

/// Simple direct-mapped hash table for fast LZ lookbacks without heap churn.
struct LookbackTable<const N: usize> {
    keys: Vec<u64>,
    vals: Vec<u32>,
}

impl<const N: usize> LookbackTable<N> {
    fn new() -> Self {
        Self {
            keys: vec![0; N],
            vals: vec![u32::MAX; N],
        }
    }

    #[inline]
    fn slot(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 46) as usize & (N - 1)
    }

    #[inline]
    fn get(&self, key: u64) -> Option<usize> {
        let i = Self::slot(key);
        let pos = self.vals[i];
        if pos != u32::MAX && self.keys[i] == key {
            Some(pos as usize)
        } else {
            None
        }
    }

    #[inline]
    fn set(&mut self, key: u64, pos: usize) {
        let i = Self::slot(key);
        self.keys[i] = key;
        self.vals[i] = pos as u32;
    }
}

const HT_SIZE: usize = 1 << 18; // 262,144 slots

fn compress_dxt1_payload(tex: &[u8]) -> Vec<u8> {
    let words = tex.len() / 4;
    if words < 2 {
        return tex.to_vec();
    }
    let mut out = Vec::with_capacity(tex.len());
    out.extend_from_slice(&tex[0..8]);

    let mut color_ht = LookbackTable::<HT_SIZE>::new();
    let mut lut_ht = LookbackTable::<HT_SIZE>::new();
    let mut combo_ht = LookbackTable::<HT_SIZE>::new();

    combo_ht.set(read_u64_le(tex, 0), 0);
    color_ht.set(u64::from(read_u32_le(tex, 0)), 0);
    lut_ht.set(u64::from(read_u32_le(tex, 4)), 1);

    let max_idx = (0xFFFF + 0x102) * 2;
    let mut ops = OpWriter::new(&mut out);
    let mut pos = 2usize;
    while pos + 2 <= words {
        let c_key = u64::from(read_u32_le(tex, pos * 4));
        let l_key = u64::from(read_u32_le(tex, (pos + 1) * 4));
        let combo_key = read_u64_le(tex, pos * 4);

        let combo_idx = combo_ht
            .get(combo_key)
            .map(|prev| pos - prev)
            .filter(|&d| d >= 2 && d <= max_idx && d.is_multiple_of(2))
            .unwrap_or(0);
        if combo_idx != 0 {
            ops.push_lookback(combo_idx, 2);
        } else {
            ops.push_raw_op(0);
            let c_idx = color_ht
                .get(c_key)
                .map(|prev| pos - prev)
                .filter(|&d| d >= 2 && d <= max_idx && d.is_multiple_of(2))
                .unwrap_or(0);
            if c_idx != 0 {
                ops.push_lookback(c_idx, 2);
            } else {
                ops.push_raw_op(0);
                ops.out.extend_from_slice(&tex[pos * 4..pos * 4 + 4]);
            }
            let l_idx = lut_ht
                .get(l_key)
                .map(|prev| (pos + 1) - prev)
                .filter(|&d| d >= 2 && d <= max_idx && d.is_multiple_of(2))
                .unwrap_or(0);
            if l_idx != 0 {
                ops.push_lookback(l_idx, 2);
            } else {
                ops.push_raw_op(0);
                ops.out
                    .extend_from_slice(&tex[(pos + 1) * 4..(pos + 2) * 4]);
            }
        }
        combo_ht.set(combo_key, pos);
        color_ht.set(c_key, pos);
        lut_ht.set(l_key, pos + 1);
        pos += 2;
    }
    out
}

fn compress_dxt5_payload(tex: &[u8]) -> Vec<u8> {
    let words = tex.len() / 4;
    if words < 4 {
        return tex.to_vec();
    }
    let mut out = Vec::with_capacity(tex.len());
    out.extend_from_slice(&tex[0..16]);

    let mut alpha_ht = LookbackTable::<HT_SIZE>::new();
    let mut color_ht = LookbackTable::<HT_SIZE>::new();
    let mut lut_ht = LookbackTable::<HT_SIZE>::new();
    let mut combo_ht = LookbackTable::<HT_SIZE>::new();

    alpha_ht.set(read_u64_le(tex, 0), 0);
    combo_ht.set(read_u64_le(tex, 8), 2);
    color_ht.set(u64::from(read_u32_le(tex, 8)), 2);
    lut_ht.set(u64::from(read_u32_le(tex, 12)), 3);

    let max_alpha_idx = 8 + 4 * 0xFFFF;
    let max_color_idx = (0xFFFF + 0x102) * 4;
    let mut ops = OpWriter::new(&mut out);
    let mut pos = 4usize;

    while pos + 4 <= words {
        let cur_block = &tex[pos * 4..(pos + 4) * 4];
        let prev_block = &tex[(pos - 4) * 4..pos * 4];
        if cur_block == prev_block {
            let mut k = 1usize;
            while pos + (k + 1) * 4 <= words
                && &tex[(pos + k * 4) * 4..(pos + (k + 1) * 4) * 4] == prev_block
            {
                k += 1;
            }
            ops.push_raw_op(0);
            write_varint(ops.out, k - 1);
            pos += k * 4;
            continue;
        }

        let a_key = read_u64_le(tex, pos * 4);
        let a_idx = alpha_ht
            .get(a_key)
            .map(|prev| pos - prev)
            .filter(|&d| d >= 8 && d <= max_alpha_idx && (d - 8).is_multiple_of(4))
            .unwrap_or(0);
        if a_idx != 0 {
            ops.push_raw_op(2);
            let enc = ((a_idx - 8) / 4) as u16;
            ops.out.extend_from_slice(&enc.to_le_bytes());
        } else {
            ops.push_raw_op(3);
            ops.out.extend_from_slice(&tex[pos * 4..(pos + 2) * 4]);
        }
        alpha_ht.set(a_key, pos);
        pos += 2;

        // Color half uses CHECKPOINT(4).
        let c_key = u64::from(read_u32_le(tex, pos * 4));
        let l_key = u64::from(read_u32_le(tex, (pos + 1) * 4));
        let combo_key = read_u64_le(tex, pos * 4);

        let combo_idx = combo_ht
            .get(combo_key)
            .map(|prev| pos - prev)
            .filter(|&d| d >= 4 && d <= max_color_idx && d.is_multiple_of(4))
            .unwrap_or(0);
        if combo_idx != 0 {
            ops.push_lookback(combo_idx, 4);
        } else {
            ops.push_raw_op(0);
            let c_idx = color_ht
                .get(c_key)
                .map(|prev| pos - prev)
                .filter(|&d| d >= 4 && d <= max_color_idx && d.is_multiple_of(4))
                .unwrap_or(0);
            if c_idx != 0 {
                ops.push_lookback(c_idx, 4);
            } else {
                ops.push_raw_op(0);
                ops.out.extend_from_slice(&tex[pos * 4..pos * 4 + 4]);
            }
            let l_idx = lut_ht
                .get(l_key)
                .map(|prev| (pos + 1) - prev)
                .filter(|&d| d >= 4 && d <= max_color_idx && d.is_multiple_of(4))
                .unwrap_or(0);
            if l_idx != 0 {
                ops.push_lookback(l_idx, 4);
            } else {
                ops.push_raw_op(0);
                ops.out
                    .extend_from_slice(&tex[(pos + 1) * 4..(pos + 2) * 4]);
            }
        }
        combo_ht.set(combo_key, pos);
        color_ht.set(c_key, pos);
        lut_ht.set(l_key, pos + 1);
        pos += 2;
    }
    out
}

fn encode_opcodes(ops: &[u8]) -> Vec<u8> {
    if ops.is_empty() {
        return vec![0x00];
    }
    let first = ops[0];
    if ops.iter().all(|&b| b == first) {
        vec![0x01, first]
    } else {
        let mut out = Vec::with_capacity(1 + ops.len());
        out.push(0x00);
        out.extend_from_slice(ops);
        out
    }
}

fn encode_yo_plane(plane: &[u8], compression: DxvCompression) -> Vec<u8> {
    let blocks = plane.len() / 8;
    let mut data = Vec::with_capacity(plane.len());
    let mut ops = Vec::with_capacity(blocks);
    if blocks == 0 {
        let mut out = Vec::with_capacity(9);
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(0x00);
        return out;
    }

    data.extend_from_slice(&plane[0..8]);
    if compression == DxvCompression::None {
        data.extend_from_slice(&plane[8..]);
        ops.resize(blocks - 1, 3);
    } else {
        let mut ht = LookbackTable::<HT_SIZE>::new();
        ht.set(read_u64_le(plane, 0), 0);
        let mut i = 1usize;
        while i < blocks {
            let cur = read_u64_le(plane, i * 8);
            let prev = read_u64_le(plane, (i - 1) * 8);
            if cur == prev {
                let mut run = 1usize;
                while i + run < blocks && read_u64_le(plane, (i + run) * 8) == prev {
                    run += 1;
                }
                if run >= 4 {
                    ops.push(0);
                    write_varint(&mut data, run - 4);
                    i += run;
                } else {
                    ops.push(1);
                    i += 1;
                }
                continue;
            }
            if let Some(p) = ht.get(cur)
                && i > p
                && i - p <= MAX_LOOKBACK_BLOCKS
            {
                ops.push(2);
                let enc = (i - p - 1) as u16;
                data.extend_from_slice(&enc.to_le_bytes());
            } else {
                ops.push(3);
                data.extend_from_slice(&plane[i * 8..i * 8 + 8]);
            }
            ht.set(cur, i);
            i += 1;
        }
    }

    let op_bytes = encode_opcodes(&ops);
    let op_offset = (8 + data.len()) as u32;
    let mut out = Vec::with_capacity(8 + data.len() + op_bytes.len());
    out.extend_from_slice(&op_offset.to_le_bytes());
    out.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out.extend_from_slice(&op_bytes);
    out
}

fn encode_cocg_plane(plane: &[u8], compression: DxvCompression) -> Vec<u8> {
    let blocks = plane.len() / 16;
    let mut data = Vec::with_capacity(plane.len());
    let mut ops0 = Vec::with_capacity(blocks);
    let mut ops1 = Vec::with_capacity(blocks);
    if blocks == 0 {
        let mut out = Vec::with_capacity(14);
        out.extend_from_slice(&12u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(0x00);
        out.push(0x00);
        return out;
    }

    data.extend_from_slice(&plane[0..16]);
    if compression == DxvCompression::None {
        data.extend_from_slice(&plane[16..]);
        ops0.resize(blocks - 1, 3);
        ops1.resize(blocks - 1, 3);
    } else {
        let mut ht0 = LookbackTable::<HT_SIZE>::new();
        let mut ht1 = LookbackTable::<HT_SIZE>::new();
        ht0.set(read_u64_le(plane, 0), 0);
        ht1.set(read_u64_le(plane, 8), 0);
        let mut state0 = 0usize;
        let mut state1 = 0usize;

        for i in 1..blocks {
            // Channel 0 (offset 0 within each 16-byte block)
            if state0 > 0 {
                state0 -= 1;
            } else {
                let cur = read_u64_le(plane, i * 16);
                let prev = read_u64_le(plane, (i - 1) * 16);
                if cur == prev {
                    let mut run = 1usize;
                    while i + run < blocks && read_u64_le(plane, (i + run) * 16) == prev {
                        run += 1;
                    }
                    if run >= 4 {
                        ops0.push(0);
                        write_varint(&mut data, run - 4);
                        state0 = run - 1;
                    } else {
                        ops0.push(1);
                    }
                } else {
                    if let Some(p) = ht0.get(cur)
                        && i > p
                        && i - p <= MAX_LOOKBACK_BLOCKS
                    {
                        ops0.push(2);
                        let enc = (i - p - 1) as u16;
                        data.extend_from_slice(&enc.to_le_bytes());
                    } else {
                        ops0.push(3);
                        data.extend_from_slice(&plane[i * 16..i * 16 + 8]);
                    }
                    ht0.set(cur, i);
                }
            }

            // Channel 1 (offset 8 within each 16-byte block)
            if state1 > 0 {
                state1 -= 1;
            } else {
                let cur = read_u64_le(plane, i * 16 + 8);
                let prev = read_u64_le(plane, (i - 1) * 16 + 8);
                if cur == prev {
                    let mut run = 1usize;
                    while i + run < blocks && read_u64_le(plane, (i + run) * 16 + 8) == prev {
                        run += 1;
                    }
                    if run >= 4 {
                        ops1.push(0);
                        write_varint(&mut data, run - 4);
                        state1 = run - 1;
                    } else {
                        ops1.push(1);
                    }
                } else {
                    if let Some(p) = ht1.get(cur)
                        && i > p
                        && i - p <= MAX_LOOKBACK_BLOCKS
                    {
                        ops1.push(2);
                        let enc = (i - p - 1) as u16;
                        data.extend_from_slice(&enc.to_le_bytes());
                    } else {
                        ops1.push(3);
                        data.extend_from_slice(&plane[i * 16 + 8..i * 16 + 16]);
                    }
                    ht1.set(cur, i);
                }
            }
        }
    }

    let op0_bytes = encode_opcodes(&ops0);
    let op1_bytes = encode_opcodes(&ops1);
    let op_offset = (12 + data.len()) as u32;
    let mut out = Vec::with_capacity(12 + data.len() + op0_bytes.len() + op1_bytes.len());
    out.extend_from_slice(&op_offset.to_le_bytes());
    out.extend_from_slice(&(ops0.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ops1.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out.extend_from_slice(&op0_bytes);
    out.extend_from_slice(&op1_bytes);
    out
}

/// Wraps raw coded DXV3 texture blocks in a 12-byte DXV3 frame header and payload.
pub fn frame_dxv_blocks(
    profile: DxvProfile,
    compression: DxvCompression,
    width: u32,
    height: u32,
    blocks: &[u8],
) -> Vec<u8> {
    let (raw_flag, payload) = match profile {
        DxvProfile::Normal => match compression {
            DxvCompression::None => (1u8, blocks.to_vec()),
            DxvCompression::Compressed => {
                let comp = compress_dxt1_payload(blocks);
                if comp.len() < blocks.len() {
                    (0u8, comp)
                } else {
                    (1u8, blocks.to_vec())
                }
            }
        },
        DxvProfile::NormalAlpha => match compression {
            DxvCompression::None => (1u8, blocks.to_vec()),
            DxvCompression::Compressed => {
                let comp = compress_dxt5_payload(blocks);
                if comp.len() < blocks.len() {
                    (0u8, comp)
                } else {
                    (1u8, blocks.to_vec())
                }
            }
        },
        DxvProfile::High => {
            // FFmpeg's dxv_decompress_raw only copies plane 0, so always frame both planes.
            let p0_len = profile.plane0_bytes(width, height);
            let (p0, p1) = blocks.split_at(p0_len);
            let y = encode_yo_plane(p0, compression);
            let cocg = encode_cocg_plane(p1, compression);
            let mut payload = Vec::with_capacity(y.len() + cocg.len());
            payload.extend_from_slice(&y);
            payload.extend_from_slice(&cocg);
            (0u8, payload)
        }
        DxvProfile::HighAlpha => {
            let p0_len = profile.plane0_bytes(width, height);
            let (p0, p1) = blocks.split_at(p0_len);
            let ya = encode_cocg_plane(p0, compression);
            let cocg = encode_cocg_plane(p1, compression);
            let mut payload = Vec::with_capacity(ya.len() + cocg.len());
            payload.extend_from_slice(&ya);
            payload.extend_from_slice(&cocg);
            (0u8, payload)
        }
    };

    let mut out = Vec::with_capacity(DXV_HEADER_LEN + payload.len());
    out.extend_from_slice(&profile.frame_tag());
    out.push(DXV3_VERSION_MAJOR_BYTE);
    out.push(0); // version_minor
    out.push(raw_flag);
    out.push(0);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

// ---- Pure-Rust CPU block encoder (fallback when fed CpuFrame directly) ----

fn encode_bc4_cpu(vals: &[f32; 16]) -> [u8; 8] {
    let mut lo = vals[0];
    let mut hi = vals[0];
    for &v in &vals[1..] {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let a0 = hi.round().clamp(0.0, 255.0) as u8;
    let a1 = lo.round().clamp(0.0, 255.0) as u8;
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    if a0 == a1 {
        return out;
    }
    let (f0, f1) = (f32::from(a0), f32::from(a1));
    let mut pal = [0.0f32; 8];
    pal[0] = f0;
    pal[1] = f1;
    for k in 1..7 {
        pal[k + 1] = ((7 - k) as f32 * f0 + k as f32 * f1) / 7.0;
    }
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let mut best = 0u64;
        let mut best_err = f32::INFINITY;
        for (j, &p) in pal.iter().enumerate() {
            let d = v - p;
            let err = d * d;
            if err < best_err {
                best_err = err;
                best = j as u64;
            }
        }
        bits |= best << (i * 3);
    }
    out[2..8].copy_from_slice(&bits.to_le_bytes()[..6]);
    out
}

#[inline]
fn to_565(c: [f32; 3]) -> u16 {
    let r = (c[0] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as u16;
    let g = (c[1] * (63.0 / 255.0)).round().clamp(0.0, 63.0) as u16;
    let b = (c[2] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as u16;
    (r << 11) | (g << 5) | b
}

#[inline]
fn expand_565_f32(v: u16) -> [f32; 3] {
    let r5 = (v >> 11) & 0x1F;
    let g6 = (v >> 5) & 0x3F;
    let b5 = v & 0x1F;
    [
        f32::from((r5 << 3) | (r5 >> 2)),
        f32::from((g6 << 2) | (g6 >> 4)),
        f32::from((b5 << 3) | (b5 >> 2)),
    ]
}

fn encode_dxt1_cpu(rgb: &[[f32; 3]; 16]) -> [u8; 8] {
    let mut min_c = rgb[0];
    let mut max_c = rgb[0];
    for p in &rgb[1..] {
        for c in 0..3 {
            min_c[c] = min_c[c].min(p[c]);
            max_c[c] = max_c[c].max(p[c]);
        }
    }
    for c in 0..3 {
        let inset = (max_c[c] - min_c[c]) * (1.0 / 16.0);
        min_c[c] = (min_c[c] + inset).clamp(0.0, 255.0);
        max_c[c] = (max_c[c] - inset).clamp(0.0, 255.0);
    }
    let mid = [
        (min_c[0] + max_c[0]) * 0.5,
        (min_c[1] + max_c[1]) * 0.5,
        (min_c[2] + max_c[2]) * 0.5,
    ];
    let (mut cov_rg, mut cov_bg) = (0.0f32, 0.0f32);
    for p in rgb {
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
    let p0 = expand_565_f32(c0);
    let p1 = expand_565_f32(c1);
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
    for (i, p) in rgb.iter().enumerate() {
        let mut best = 0u32;
        let mut best_err = f32::INFINITY;
        for (j, q) in pal.iter().enumerate() {
            let dr = p[0] - q[0];
            let dg = p[1] - q[1];
            let db = p[2] - q[2];
            let err = dr * dr + dg * dg + db * db;
            if err < best_err {
                best_err = err;
                best = j as u32;
            }
        }
        indices |= best << (i * 2);
    }
    out[4..8].copy_from_slice(&indices.to_le_bytes());
    out
}

#[inline]
fn rgb_to_ycocg(rgb: [f32; 3]) -> (f32, f32, f32) {
    let y = (0.25 * rgb[0] + 0.5 * rgb[1] + 0.25 * rgb[2]).clamp(0.0, 255.0);
    let co = (0.5 * rgb[0] - 0.5 * rgb[2] + 128.0).clamp(0.0, 255.0);
    let cg = (-0.25 * rgb[0] + 0.5 * rgb[1] - 0.25 * rgb[2] + 128.0).clamp(0.0, 255.0);
    (y, co, cg)
}

#[inline]
fn sample_padded_rgba(rgba: &[u8], w: u32, h: u32, x: u32, y: u32, premultiply: bool) -> [f32; 4] {
    if x >= w || y >= h {
        return [0.0; 4];
    }
    let at = (y as usize * w as usize + x as usize) * 4;
    let r = f32::from(rgba[at]);
    let g = f32::from(rgba[at + 1]);
    let b = f32::from(rgba[at + 2]);
    let a = f32::from(rgba[at + 3]);
    if premultiply {
        let s = a / 255.0;
        [r * s, g * s, b * s, a]
    } else {
        [r, g, b, a]
    }
}

fn compress_frame_cpu(profile: DxvProfile, settings: &EncodeSettings, frame: &CpuFrame) -> Vec<u8> {
    let converted = convert_frame_cow(frame, PixelFormat::Rgba8, settings.alpha);
    let rgba = converted.data.as_slice();
    let (w, h) = (settings.width, settings.height);
    let (cw, ch) = profile.coded_size(w, h);
    let bx = (cw / 4) as usize;
    let by = (ch / 4) as usize;
    let p0_len = profile.plane0_bytes(w, h);
    let total_len = profile.compressed_frame_bytes(w, h);
    let mut blocks = vec![0u8; total_len];
    let premultiply = profile == DxvProfile::NormalAlpha && settings.alpha == AlphaMode::Straight;

    match profile {
        DxvProfile::Normal => {
            for gy in 0..by {
                for gx in 0..bx {
                    let mut rgb = [[0.0f32; 3]; 16];
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let p = sample_padded_rgba(
                                rgba,
                                w,
                                h,
                                (gx * 4 + lx) as u32,
                                (gy * 4 + ly) as u32,
                                false,
                            );
                            rgb[ly * 4 + lx] = [p[0], p[1], p[2]];
                        }
                    }
                    let o = (gy * bx + gx) * 8;
                    blocks[o..o + 8].copy_from_slice(&encode_dxt1_cpu(&rgb));
                }
            }
        }
        DxvProfile::NormalAlpha => {
            for gy in 0..by {
                for gx in 0..bx {
                    let mut rgb = [[0.0f32; 3]; 16];
                    let mut alpha = [0.0f32; 16];
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let p = sample_padded_rgba(
                                rgba,
                                w,
                                h,
                                (gx * 4 + lx) as u32,
                                (gy * 4 + ly) as u32,
                                premultiply,
                            );
                            let k = ly * 4 + lx;
                            rgb[k] = [p[0], p[1], p[2]];
                            alpha[k] = p[3];
                        }
                    }
                    let o = (gy * bx + gx) * 16;
                    blocks[o..o + 8].copy_from_slice(&encode_bc4_cpu(&alpha));
                    blocks[o + 8..o + 16].copy_from_slice(&encode_dxt1_cpu(&rgb));
                }
            }
        }
        DxvProfile::High | DxvProfile::HighAlpha => {
            let has_alpha = profile == DxvProfile::HighAlpha;
            let stride0 = if has_alpha { 16 } else { 8 };
            for gy in 0..by {
                for gx in 0..bx {
                    let mut y_vals = [0.0f32; 16];
                    let mut a_vals = [0.0f32; 16];
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let p = sample_padded_rgba(
                                rgba,
                                w,
                                h,
                                (gx * 4 + lx) as u32,
                                (gy * 4 + ly) as u32,
                                false,
                            );
                            let (y, _, _) = rgb_to_ycocg([p[0], p[1], p[2]]);
                            let k = ly * 4 + lx;
                            y_vals[k] = y;
                            a_vals[k] = p[3];
                        }
                    }
                    let o = (gy * bx + gx) * stride0;
                    blocks[o..o + 8].copy_from_slice(&encode_bc4_cpu(&y_vals));
                    if has_alpha {
                        blocks[o + 8..o + 16].copy_from_slice(&encode_bc4_cpu(&a_vals));
                    }
                }
            }
            let cbx = (cw / 8) as usize;
            let cby = (ch / 8) as usize;
            for cgy in 0..cby {
                for cgx in 0..cbx {
                    let mut co_vals = [0.0f32; 16];
                    let mut cg_vals = [0.0f32; 16];
                    for ly in 0..4 {
                        for lx in 0..4 {
                            let x0 = (cgx * 8 + lx * 2) as u32;
                            let y0 = (cgy * 8 + ly * 2) as u32;
                            let mut co_sum = 0.0f32;
                            let mut cg_sum = 0.0f32;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    let p = sample_padded_rgba(rgba, w, h, x0 + dx, y0 + dy, false);
                                    let (_, co, cg) = rgb_to_ycocg([p[0], p[1], p[2]]);
                                    co_sum += co;
                                    cg_sum += cg;
                                }
                            }
                            let k = ly * 4 + lx;
                            co_vals[k] = co_sum * 0.25;
                            cg_vals[k] = cg_sum * 0.25;
                        }
                    }
                    let o = p0_len + (cgy * cbx + cgx) * 16;
                    blocks[o..o + 8].copy_from_slice(&encode_bc4_cpu(&co_vals));
                    blocks[o + 8..o + 16].copy_from_slice(&encode_bc4_cpu(&cg_vals));
                }
            }
        }
    }
    blocks
}

// ---- Parallel encoder worker pool -----------------------------------------

enum Job {
    Compressed { index: u64, blocks: Vec<u8> },
    Cpu { index: u64, frame: CpuFrame },
}

struct Done {
    index: u64,
    sample: Vec<u8>,
    encode: std::time::Duration,
}

struct Workers {
    jobs: Option<SyncSender<Job>>,
    done: Receiver<Done>,
    handles: Vec<std::thread::JoinHandle<()>>,
    threads: usize,
}

impl Workers {
    fn new(settings: &EncodeSettings, profile: DxvProfile, threads: usize) -> Self {
        let (jobs, receiver) = sync_channel::<Job>(threads);
        let receiver = Arc::new(parking_lot::Mutex::new(receiver));
        let (sender, done) = channel::<Done>();
        let settings = Arc::new(settings.clone());
        let handles = (0..threads)
            .map(|i| {
                let (receiver, sender, settings): (_, Sender<Done>, _) =
                    (receiver.clone(), sender.clone(), settings.clone());
                std::thread::Builder::new()
                    .name(format!("bae-media.dxv.{i}"))
                    .spawn(move || {
                        loop {
                            let Ok(job) = receiver.lock().recv() else {
                                break;
                            };
                            let started = Instant::now();
                            let (index, sample) = match job {
                                Job::Compressed { index, blocks } => (
                                    index,
                                    frame_dxv_blocks(
                                        profile,
                                        settings.dxv_compression,
                                        settings.width,
                                        settings.height,
                                        &blocks,
                                    ),
                                ),
                                Job::Cpu { index, frame } => {
                                    let blocks = compress_frame_cpu(profile, &settings, &frame);
                                    (
                                        index,
                                        frame_dxv_blocks(
                                            profile,
                                            settings.dxv_compression,
                                            settings.width,
                                            settings.height,
                                            &blocks,
                                        ),
                                    )
                                }
                            };
                            if sender
                                .send(Done {
                                    index,
                                    sample,
                                    encode: started.elapsed(),
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    })
                    .expect("spawn DXV3 thread")
            })
            .collect();
        Self {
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

/// A QuickTime DXV3 movie being written.
pub struct DxvEncoder {
    settings: EncodeSettings,
    profile: DxvProfile,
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

impl DxvEncoder {
    /// Creates the file and starts DXV3 compression worker threads.
    pub fn new(settings: &EncodeSettings) -> Result<Self, MediaError> {
        settings.validate()?;
        let VideoCodec::Dxv(profile) = settings.codec else {
            return Err(MediaError::Unsupported(format!(
                "{:?} is not a DXV3 movie",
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
        Ok(Self {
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
                                    MediaError::Unsupported("DXV3 frame over 4 GiB".into()),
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
                    self.fail(
                        index,
                        MediaError::Unsupported("DXV3 threads stopped".into()),
                    );
                }
            }
        }
    }

    fn enqueue(&mut self, job: Job, index: u64) -> Result<(), MediaError> {
        let sent = self
            .workers
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send(job).is_ok());
        if !sent {
            return Err(MediaError::Unsupported("DXV3 threads stopped".into()));
        }
        self.queue.push_back(Pending::Video(index));
        self.queued_frames += 1;
        self.drain(self.max_queued());
        match self.error.take() {
            Some(error) => Err(error),
            None => Ok(()),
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
                        self.dxv_entry(d);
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

    fn dxv_entry(&self, d: &mut Vec<u8>) {
        let s = &self.settings;
        let profile = self.profile;
        atom(d, profile.fourcc(), |e| {
            e.extend_from_slice(&[0; 6]);
            put16(e, 1); // data reference index
            put16(e, 0); // version
            put16(e, 0); // revision
            e.extend_from_slice(b"Reso"); // vendor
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
}

fn video_timescale(rate: FrameRate) -> (u32, u32) {
    let (num, den) = (rate.num.max(1), rate.den.max(1));
    let scale = if den == 1 { 1000 } else { 1 };
    match (num.checked_mul(scale), den.checked_mul(scale)) {
        (Some(n), Some(d)) => (n, d),
        _ => (num, den),
    }
}

impl Encoder for DxvEncoder {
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
                "DXV3 compressed frame has {} bytes, expected {expected} for {}×{} {:?}",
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

impl Drop for DxvEncoder {
    fn drop(&mut self) {
        self.workers.join();
    }
}

// ---- DXV3 decoding & demuxing ---------------------------------------------

fn dxv_track(moov: &[u8]) -> Option<(&[u8], &[u8])> {
    mp4::children(moov)
        .filter(|(k, _)| k == b"trak")
        .find_map(|(_, trak)| {
            let stsd = mp4::find_path(trak, &[b"mdia", b"minf", b"stbl", b"stsd"])?;
            let entry = stsd.get(8..)?;
            let fourcc = entry.get(4..8)?;
            (fourcc == b"DXD3" || fourcc == b"DXDI").then_some((trak, entry))
        })
}

fn has_sound_track(moov: &[u8]) -> bool {
    mp4::children(moov)
        .filter(|(k, _)| k == b"trak")
        .any(|(_, trak)| {
            mp4::find_path(trak, &[b"mdia", b"hdlr"])
                .is_some_and(|hdlr| hdlr.get(8..12) == Some(b"soun"))
        })
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn u8(&mut self) -> Result<u8, String> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| "truncated DXV3 stream".to_owned())?;
        self.pos += 1;
        Ok(b)
    }

    fn peek_u8(&self) -> Result<u8, String> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or_else(|| "truncated DXV3 stream".to_owned())
    }

    fn u16_le(&mut self) -> Result<u16, String> {
        let s = self
            .data
            .get(self.pos..self.pos + 2)
            .ok_or_else(|| "truncated DXV3 stream".to_owned())?;
        self.pos += 2;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn u32_le(&mut self) -> Result<u32, String> {
        let s = self
            .data
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated DXV3 stream".to_owned())?;
        self.pos += 4;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "DXV3 offset overflow".to_owned())?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| "truncated DXV3 stream".to_owned())?;
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| "DXV3 skip out of bounds".to_owned())?;
        self.pos = end;
        Ok(())
    }
}

struct Checkpoint {
    value: u32,
    state: u32,
    idx: usize,
}

impl Checkpoint {
    fn new() -> Self {
        Self {
            value: 0,
            state: 0,
            idx: 0,
        }
    }

    fn next(&mut self, r: &mut Reader<'_>, x: usize, pos: usize) -> Result<u32, String> {
        if self.state == 0 {
            self.value = r.u32_le()?;
            self.state = 16;
        }
        let op = self.value & 3;
        self.value >>= 2;
        self.state -= 1;
        match op {
            1 => self.idx = x,
            2 => {
                self.idx = (usize::from(r.u8()?) + 2) * x;
                if self.idx > pos {
                    return Err(format!("DXV3 lookback {} > {pos}", self.idx));
                }
            }
            3 => {
                self.idx = (usize::from(r.u16_le()?) + 0x102) * x;
                if self.idx > pos {
                    return Err(format!("DXV3 lookback {} > {pos}", self.idx));
                }
            }
            _ => {}
        }
        Ok(op)
    }
}

fn decompress_dxt1(r: &mut Reader<'_>, out: &mut [u8]) -> Result<(), String> {
    let words = out.len() / 4;
    if words < 2 {
        return Err("DXT1 buffer too small".into());
    }
    out[0..8].copy_from_slice(r.bytes(8)?);
    let mut cp = Checkpoint::new();
    let mut pos = 2usize;
    while pos + 2 <= words {
        let op = cp.next(r, 2, pos)?;
        if op != 0 {
            let src = (pos - cp.idx) * 4;
            let dst = pos * 4;
            out.copy_within(src..src + 8, dst);
            pos += 2;
        } else {
            for _ in 0..2 {
                let op2 = cp.next(r, 2, pos)?;
                let dst = pos * 4;
                if op2 != 0 {
                    let src = (pos - cp.idx) * 4;
                    out.copy_within(src..src + 4, dst);
                } else {
                    out[dst..dst + 4].copy_from_slice(r.bytes(4)?);
                }
                pos += 1;
            }
        }
    }
    Ok(())
}

fn decompress_dxt5(r: &mut Reader<'_>, out: &mut [u8]) -> Result<(), String> {
    let words = out.len() / 4;
    if words < 4 {
        return Err("DXT5 buffer too small".into());
    }
    out[0..16].copy_from_slice(r.bytes(16)?);
    let mut cp = Checkpoint::new();
    let mut pos = 4usize;
    let mut run = 0usize;
    while pos + 2 <= words {
        if run > 0 {
            run -= 1;
            let src = (pos - 4) * 4;
            let dst = pos * 4;
            out.copy_within(src..src + 8, dst);
            pos += 2;
        } else {
            if cp.state == 0 {
                cp.value = r.u32_le()?;
                cp.state = 16;
            }
            let op = cp.value & 3;
            cp.value >>= 2;
            cp.state -= 1;
            match op {
                0 => {
                    let mut check = usize::from(r.u8()?) + 1;
                    if check == 256 {
                        loop {
                            let probe = usize::from(r.u16_le()?);
                            check = check
                                .checked_add(probe)
                                .ok_or_else(|| "DXT5 run overflow".to_owned())?;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    while check > 0 && pos + 4 <= words {
                        let src = (pos - 4) * 4;
                        let dst = pos * 4;
                        out.copy_within(src..src + 16, dst);
                        pos += 4;
                        check -= 1;
                    }
                    continue;
                }
                1 => {
                    run = usize::from(r.u8()?);
                    if run == 255 {
                        loop {
                            let probe = usize::from(r.u16_le()?);
                            run = run
                                .checked_add(probe)
                                .ok_or_else(|| "DXT5 run overflow".to_owned())?;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    let src = (pos - 4) * 4;
                    let dst = pos * 4;
                    out.copy_within(src..src + 8, dst);
                    pos += 2;
                }
                2 => {
                    let idx = 8 + 4 * usize::from(r.u16_le()?);
                    if idx > pos || (pos - idx) + 2 > words {
                        return Err(format!("DXT5 lookback {idx} > {pos}"));
                    }
                    let src = (pos - idx) * 4;
                    let dst = pos * 4;
                    out.copy_within(src..src + 8, dst);
                    pos += 2;
                }
                _ => {
                    let dst = pos * 4;
                    out[dst..dst + 8].copy_from_slice(r.bytes(8)?);
                    pos += 2;
                }
            }
        }
        let op = cp.next(r, 4, pos)?;
        if pos + 2 > words {
            return Err("DXT5 color half overflow".into());
        }
        if op != 0 {
            if cp.idx > pos || (pos - cp.idx) + 2 > words {
                return Err("DXT5 color lookback out of bounds".into());
            }
            let src = (pos - cp.idx) * 4;
            let dst = pos * 4;
            out.copy_within(src..src + 8, dst);
            pos += 2;
        } else {
            for _ in 0..2 {
                let op2 = cp.next(r, 4, pos)?;
                let dst = pos * 4;
                if op2 != 0 {
                    if cp.idx > pos {
                        return Err("DXT5 color lookback out of bounds".into());
                    }
                    let src = (pos - cp.idx) * 4;
                    out.copy_within(src..src + 4, dst);
                } else {
                    out[dst..dst + 4].copy_from_slice(r.bytes(4)?);
                }
                pos += 1;
            }
        }
    }
    Ok(())
}

// ---- tANS opcode table decoder (FFmpeg dxv.c flags 2 / 3) -----------------

#[derive(Clone, Copy, Default)]
struct OpEntry {
    next: i16,
    val1: u8,
    val2: u8,
}

fn fill_ltable(r: &mut Reader<'_>, table: &mut [u32; 256]) -> Result<usize, String> {
    let mut half = 512u32;
    let mut bits = 1023u32;
    let mut left = 1024u32;
    let mut rshift = 10u32;
    let mut lshift = 30i32;
    let mut counter = 0usize;
    let mut mask = r.u32_le()? >> 2;
    while left > 0 {
        if counter >= 256 {
            return Err("DXV3 ltable overflow".into());
        }
        let value = bits & mask;
        if value > left {
            return Err("DXV3 ltable underflow".into());
        }
        left -= value;
        mask >>= rshift;
        lshift -= rshift as i32;
        table[counter] = value;
        counter += 1;
        if lshift < 16 {
            if r.left() < 2 {
                return Err("DXV3 ltable truncated".into());
            }
            let input = u32::from(r.u16_le()?);
            mask |= input.wrapping_shl(lshift as u32);
            lshift += 16;
        }
        if left < half {
            half >>= 1;
            bits >>= 1;
            rshift = rshift.saturating_sub(1);
        }
    }
    while counter > 0 && table[counter - 1] == 0 {
        counter -= 1;
    }
    if counter == 0 {
        return Err("DXV3 empty ltable".into());
    }
    if counter < 256 {
        table[counter..].fill(0);
    }
    if lshift >= 16 {
        r.pos -= 2;
    }
    Ok(counter)
}

fn fill_optable(
    table0: &[u32; 256],
    table1: &mut [OpEntry; 1024],
    nb: usize,
) -> Result<(), String> {
    let mut table2 = [0u32; 256];
    table2[0] = table0[0];
    for i in 0..nb - 1 {
        table2[i + 1] = table0[i + 1].wrapping_add(table2[i]);
    }
    let mut k = 0usize;
    while k < 256 && table2[k] == 0 {
        k += 1;
    }
    let mut x = 0usize;
    for j in 2u32..1026 {
        while k < 256 && j > table2[k] {
            k += 1;
        }
        table1[x].val1 = k as u8;
        x = x.wrapping_sub(383) & 0x3FF;
    }
    table2[..nb].copy_from_slice(&table0[..nb]);
    for entry in table1.iter_mut() {
        let val0 = usize::from(entry.val1);
        let val1 = table2[val0];
        table2[val0] = table2[val0].wrapping_add(1);
        if val1 == 0 {
            return Err("DXV3 invalid optable entry".into());
        }
        let lz = val1.leading_zeros();
        let msb = 31 - lz;
        if msb > 10 {
            return Err("DXV3 optable overflow".into());
        }
        entry.val2 = (10 - msb) as u8;
        entry.next = ((val1 << entry.val2) as i32 - 1024) as i16;
    }
    Ok(())
}

fn read_tans_opcodes(
    r: &mut Reader<'_>,
    table: &[u32; 256],
    dst: &mut [u8],
    nb: usize,
) -> Result<(), String> {
    let mut optable = [OpEntry::default(); 1024];
    fill_optable(table, &mut optable, nb)?;
    let src = &r.data[r.pos..];
    let size_in_bits = r.u32_le()? as i64;
    let endoffset = ((size_in_bits + 7) >> 3) - 4;
    if endoffset <= 0 || (endoffset as usize) > r.left() {
        return Err("DXV3 tANS opcode stream truncated".into());
    }
    let endoffset = endoffset as usize;
    let mut offset = endoffset;
    let read_next = |off: usize| -> Result<u32, String> {
        if off + 4 <= src.len() {
            Ok(read_u32_le(src, off))
        } else {
            let mut buf = [0u8; 4];
            let avail = src.len().saturating_sub(off).min(4);
            buf[..avail].copy_from_slice(&src[off..off + avail]);
            Ok(u32::from_le_bytes(buf))
        }
    };
    let mut next = read_next(offset)?;
    let mut rshift = (((size_in_bits & 0xFF) - 1) & 7) as u32 + 15;
    let mut lshift = 32 - rshift;
    let mut idx = ((next >> rshift) & 0x3FF) as usize;
    for slot in dst.iter_mut() {
        let e = optable[idx];
        *slot = e.val1;
        let val = u32::from(e.val2);
        let sum = val + lshift;
        let x = if val == 0 {
            0
        } else {
            ((next.wrapping_shl(lshift)) >> 1) >> (31 - val)
        };
        let new_idx = x as i32 + i32::from(e.next);
        if !(0..1024).contains(&new_idx) {
            return Err("DXV3 tANS state out of bounds".into());
        }
        idx = new_idx as usize;
        let step = (sum >> 3) as usize;
        if step > offset {
            return Err("DXV3 tANS offset underflow".into());
        }
        offset -= step;
        lshift = sum & 7;
        next = read_next(offset)?;
        let _ = &mut rshift;
    }
    r.skip(endoffset)?;
    Ok(())
}

fn decompress_opcodes(r: &mut Reader<'_>, dst: &mut [u8]) -> Result<usize, String> {
    let start = r.pos;
    let flag = r.peek_u8()?;
    match flag & 3 {
        0 => {
            r.skip(1)?;
            let bytes = r.bytes(dst.len())?;
            dst.copy_from_slice(bytes);
        }
        1 => {
            r.skip(1)?;
            let fill = r.u8()?;
            dst.fill(fill);
        }
        _ => {
            let mut table = [0u32; 256];
            let nb = fill_ltable(r, &mut table)?;
            read_tans_opcodes(r, &table, dst, nb)?;
        }
    }
    Ok(r.pos - start)
}

#[inline]
fn h2(v: u16) -> usize {
    (0x9E37_79B1u32.wrapping_mul(u32::from(v)) >> 24) as usize
}

#[inline]
fn h3(b: &[u8]) -> usize {
    let v = u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16);
    (0x9E37_79B1u32.wrapping_mul(v) >> 24) as usize
}

#[allow(clippy::too_many_arguments)]
fn decompress_cgo(
    r: &mut Reader<'_>,
    tex: &mut [u8],
    op_data: &[u8],
    oi: &mut usize,
    dst: &mut usize,
    state: &mut i32,
    tab0: &mut [usize; 256],
    tab1: &mut [usize; 256],
    offset: usize,
) -> Result<(), String> {
    let stride = 8 + offset;
    if *dst < stride || *dst + 8 > tex.len() {
        return Err("DXV3 cgo dst out of bounds".into());
    }
    let copy_prev = |tex: &mut [u8], dst: usize| {
        tex.copy_within(dst - stride..dst - stride + 8, dst);
    };
    let copy_t1 = |tex: &mut [u8],
                   r: &mut Reader<'_>,
                   tab1: &[usize; 256],
                   to: usize|
     -> Result<(), String> {
        let p = tab1[usize::from(r.u8()?)];
        if p == usize::MAX {
            return Err("DXV3 empty tab1 entry".into());
        }
        tex.copy_within(p..p + 3, to);
        Ok(())
    };
    let copy_t0 = |tex: &mut [u8],
                   r: &mut Reader<'_>,
                   tab0: &[usize; 256],
                   to: usize|
     -> Result<(), String> {
        let p = tab0[usize::from(r.u8()?)];
        if p == usize::MAX {
            return Err("DXV3 empty tab0 entry".into());
        }
        tex.copy_within(p..p + 2, to);
        Ok(())
    };
    if *state <= 0 {
        let op = *op_data
            .get(*oi)
            .ok_or_else(|| "DXV3 opcode index out of bounds".to_owned())?;
        *oi += 1;
        let d = *dst;
        match op {
            0 => {
                let mut v = i32::from(r.u8()?);
                if v == 255 {
                    loop {
                        let extra = r.u16_le()?;
                        v = v
                            .checked_add(i32::from(extra))
                            .ok_or_else(|| "DXV3 run overflow".to_owned())?;
                        if extra != 0xFFFF {
                            break;
                        }
                    }
                }
                copy_prev(tex, d);
                *state = v + 3;
            }
            1 => copy_prev(tex, d),
            2 => {
                let dist = stride
                    .checked_mul(usize::from(r.u16_le()?) + 1)
                    .filter(|&v| v <= d)
                    .ok_or_else(|| "DXV3 cgo op2 out of bounds".to_owned())?;
                tex.copy_within(d - dist..d - dist + 8, d);
                tab0[h2(read_u16_le(tex, d))] = d;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            3 => {
                tex[d..d + 8].copy_from_slice(r.bytes(8)?);
                tab0[h2(read_u16_le(tex, d))] = d;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            4 => {
                let p = tab1[usize::from(r.u8()?)];
                if p == usize::MAX {
                    return Err("DXV3 empty tab1 entry".into());
                }
                tex[d..d + 2].copy_from_slice(r.bytes(2)?);
                tex.copy_within(p..p + 3, d + 2);
                tex[d + 5..d + 8].copy_from_slice(r.bytes(3)?);
                tab0[h2(read_u16_le(tex, d))] = d;
            }
            5 => {
                let p = tab1[usize::from(r.u8()?)];
                if p == usize::MAX {
                    return Err("DXV3 empty tab1 entry".into());
                }
                tex[d..d + 5].copy_from_slice(r.bytes(5)?);
                tex.copy_within(p..p + 3, d + 5);
                tab0[h2(read_u16_le(tex, d))] = d;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            6 => {
                let p0 = tab1[usize::from(r.u8()?)];
                let p1 = tab1[usize::from(r.u8()?)];
                if p0 == usize::MAX || p1 == usize::MAX {
                    return Err("DXV3 empty tab1 entry".into());
                }
                tex[d..d + 2].copy_from_slice(r.bytes(2)?);
                tex.copy_within(p0..p0 + 3, d + 2);
                tex.copy_within(p1..p1 + 3, d + 5);
                tab0[h2(read_u16_le(tex, d))] = d;
            }
            7 => {
                let dist = stride
                    .checked_mul(usize::from(r.u16_le()?) + 1)
                    .filter(|&v| v <= d)
                    .ok_or_else(|| "DXV3 cgo op7 out of bounds".to_owned())?;
                tex[d..d + 2].copy_from_slice(r.bytes(2)?);
                tex.copy_within(d - dist + 2..d - dist + 8, d + 2);
                tab0[h2(read_u16_le(tex, d))] = d;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            8 => {
                copy_t0(tex, r, tab0, d)?;
                tex[d + 2..d + 8].copy_from_slice(r.bytes(6)?);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            9 => {
                copy_t0(tex, r, tab0, d)?;
                copy_t1(tex, r, tab1, d + 2)?;
                tex[d + 5..d + 8].copy_from_slice(r.bytes(3)?);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            10 => {
                copy_t0(tex, r, tab0, d)?;
                tex[d + 2..d + 5].copy_from_slice(r.bytes(3)?);
                copy_t1(tex, r, tab1, d + 5)?;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            11 => {
                copy_t0(tex, r, tab0, d)?;
                copy_t1(tex, r, tab1, d + 2)?;
                copy_t1(tex, r, tab1, d + 5)?;
            }
            12 => {
                copy_t0(tex, r, tab0, d)?;
                let dist = stride
                    .checked_mul(usize::from(r.u16_le()?) + 1)
                    .filter(|&v| v <= d)
                    .ok_or_else(|| "DXV3 cgo op12 out of bounds".to_owned())?;
                tex.copy_within(d - dist + 2..d - dist + 8, d + 2);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            13 => {
                tex.copy_within(d - stride..d - stride + 2, d);
                tex[d + 2..d + 8].copy_from_slice(r.bytes(6)?);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            14 => {
                tex.copy_within(d - stride..d - stride + 2, d);
                copy_t1(tex, r, tab1, d + 2)?;
                tex[d + 5..d + 8].copy_from_slice(r.bytes(3)?);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            15 => {
                tex.copy_within(d - stride..d - stride + 2, d);
                tex[d + 2..d + 5].copy_from_slice(r.bytes(3)?);
                copy_t1(tex, r, tab1, d + 5)?;
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            16 => {
                tex.copy_within(d - stride..d - stride + 2, d);
                copy_t1(tex, r, tab1, d + 2)?;
                copy_t1(tex, r, tab1, d + 5)?;
            }
            17 => {
                let dist = stride
                    .checked_mul(usize::from(r.u16_le()?) + 1)
                    .filter(|&v| v <= d)
                    .ok_or_else(|| "DXV3 cgo op17 out of bounds".to_owned())?;
                tex.copy_within(d - stride..d - stride + 2, d);
                tex.copy_within(d - dist + 2..d - dist + 8, d + 2);
                tab1[h3(&tex[d + 2..d + 5])] = d + 2;
            }
            _ => {}
        }
    } else {
        copy_prev(tex, *dst);
        *state -= 1;
    }
    *dst += 8;
    Ok(())
}

fn decompress_yo(r: &mut Reader<'_>, tex: &mut [u8], max_ops: usize) -> Result<(), String> {
    let op_offset = r.u32_le()? as usize;
    let op_size = r.u32_le()? as usize;
    let data_start = r.pos;
    if op_offset < 8 || op_offset - 8 > r.left() {
        return Err("DXV3 yo op_offset out of bounds".into());
    }
    if op_size > max_ops {
        return Err("DXV3 yo op_size exceeds limit".into());
    }
    r.skip(op_offset - 8)?;
    let mut op_data = vec![0u8; op_size];
    let skip = decompress_opcodes(r, &mut op_data)?;
    r.pos = data_start;

    let mut tab0 = [usize::MAX; 256];
    let mut tab1 = [usize::MAX; 256];
    tex[0..8].copy_from_slice(r.bytes(8)?);
    tab0[h2(read_u16_le(tex, 0))] = 0;
    tab1[h3(&tex[2..5])] = 2;

    let mut dst = 8usize;
    let mut oi = 0usize;
    let mut state = 0i32;
    while dst < tex.len() {
        decompress_cgo(
            r, tex, &op_data, &mut oi, &mut dst, &mut state, &mut tab0, &mut tab1, 0,
        )?;
    }
    r.pos = data_start
        .checked_add(op_offset)
        .and_then(|p| p.checked_add(skip))
        .and_then(|p| p.checked_sub(8))
        .filter(|&p| p <= r.data.len())
        .ok_or_else(|| "DXV3 yo end out of bounds".to_owned())?;
    Ok(())
}

fn decompress_cocg(
    r: &mut Reader<'_>,
    tex: &mut [u8],
    max_ops0: usize,
    max_ops1: usize,
) -> Result<(), String> {
    let op_offset = r.u32_le()? as usize;
    let op_size0 = r.u32_le()? as usize;
    let op_size1 = r.u32_le()? as usize;
    let data_start = r.pos;
    if op_offset < 12 || op_offset - 12 > r.left() {
        return Err("DXV3 cocg op_offset out of bounds".into());
    }
    if op_size0 > max_ops0 || op_size1 > max_ops1 {
        return Err("DXV3 cocg op_size exceeds limit".into());
    }
    r.skip(op_offset - 12)?;
    let mut op_data0 = vec![0u8; op_size0];
    let skip0 = decompress_opcodes(r, &mut op_data0)?;
    let mut op_data1 = vec![0u8; op_size1];
    let skip1 = decompress_opcodes(r, &mut op_data1)?;
    r.pos = data_start;

    let mut tab0 = [usize::MAX; 256];
    let mut tab1 = [usize::MAX; 256];
    let mut tab2 = [usize::MAX; 256];
    let mut tab3 = [usize::MAX; 256];
    tex[0..16].copy_from_slice(r.bytes(16)?);
    tab0[h2(read_u16_le(tex, 0))] = 0;
    tab1[h3(&tex[2..5])] = 2;
    tab2[h2(read_u16_le(tex, 8))] = 8;
    tab3[h3(&tex[10..13])] = 10;

    let mut dst = 16usize;
    let mut oi0 = 0usize;
    let mut oi1 = 0usize;
    let mut state0 = 0i32;
    let mut state1 = 0i32;
    while dst + 10 < tex.len() {
        decompress_cgo(
            r,
            tex,
            &op_data0,
            &mut oi0,
            &mut dst,
            &mut state0,
            &mut tab0,
            &mut tab1,
            8,
        )?;
        decompress_cgo(
            r,
            tex,
            &op_data1,
            &mut oi1,
            &mut dst,
            &mut state1,
            &mut tab2,
            &mut tab3,
            8,
        )?;
    }
    r.pos = data_start
        .checked_add(op_offset)
        .and_then(|p| p.checked_add(skip0))
        .and_then(|p| p.checked_add(skip1))
        .and_then(|p| p.checked_sub(12))
        .filter(|&p| p <= r.data.len())
        .ok_or_else(|| "DXV3 cocg end out of bounds".to_owned())?;
    Ok(())
}

/// Parses a DXV3 frame header, returning its profile and whether it is stored raw.
pub fn parse_dxv_header(sample: &[u8]) -> Result<(DxvProfile, bool, usize), String> {
    if sample.len() < DXV_HEADER_LEN {
        return Err("DXV3 sample shorter than 12-byte header".into());
    }
    let tag: [u8; 4] = sample[0..4].try_into().unwrap();
    let profile = match &tag {
        b"1TXD" => DxvProfile::Normal,
        b"5TXD" => DxvProfile::NormalAlpha,
        b"6GCY" => DxvProfile::High,
        b"01GY" => DxvProfile::HighAlpha,
        _ => return Err(format!("unsupported DXV3 frame tag {tag:?}")),
    };
    let raw = sample[6] != 0;
    let payload_len = read_u32_le(sample, 8) as usize;
    if payload_len != sample.len() - DXV_HEADER_LEN {
        return Err(format!(
            "DXV3 payload length mismatch: header {payload_len}, actual {}",
            sample.len() - DXV_HEADER_LEN
        ));
    }
    Ok((profile, raw, payload_len))
}

/// Unpacks a DXV3 sample into tightly packed raw GPU texture blocks.
pub fn unpack_dxv_blocks_into(
    sample: &[u8],
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) -> Result<DxvProfile, String> {
    let (profile, raw, _) = parse_dxv_header(sample)?;
    let (cw, ch) = profile.coded_size(width, height);
    let total = profile.compressed_frame_bytes(width, height);
    out.resize(total, 0);
    let mut r = Reader::new(&sample[DXV_HEADER_LEN..]);
    if raw {
        if profile.is_high() {
            if r.left() == total {
                out[..total].copy_from_slice(r.bytes(total)?);
                return Ok(profile);
            }
            return Err("DXV3 raw mode is unsupported for YCoCg profiles".into());
        }
        let p0_len = profile.plane0_bytes(width, height);
        out[..p0_len].copy_from_slice(r.bytes(p0_len)?);
        return Ok(profile);
    }
    match profile {
        DxvProfile::Normal => decompress_dxt1(&mut r, out)?,
        DxvProfile::NormalAlpha => decompress_dxt5(&mut r, out)?,
        DxvProfile::High => {
            let p0_len = profile.plane0_bytes(width, height);
            let max_op0 = (cw as usize * ch as usize) / 16;
            let max_op1 = (cw as usize * ch as usize) / 32;
            let (p0, p1) = out.split_at_mut(p0_len);
            decompress_yo(&mut r, p0, max_op0)?;
            decompress_cocg(&mut r, p1, max_op1, max_op1)?;
        }
        DxvProfile::HighAlpha => {
            let p0_len = profile.plane0_bytes(width, height);
            let max_op0 = (cw as usize * ch as usize) / 16;
            let max_op1 = (cw as usize * ch as usize) / 32;
            let (p0, p1) = out.split_at_mut(p0_len);
            decompress_cocg(&mut r, p0, max_op0, max_op0)?;
            decompress_cocg(&mut r, p1, max_op1, max_op1)?;
        }
    }
    Ok(profile)
}

// ---- CPU block decoder (fallback for decode_cpu) --------------------------

fn decode_bc4_cpu(block: &[u8]) -> [u8; 16] {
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
        *px = pal[((bits >> (i * 3)) & 7) as usize];
    }
    out
}

fn decode_dxt1_cpu(block: &[u8]) -> [[u8; 3]; 16] {
    let c0 = read_u16_le(block, 0);
    let c1 = read_u16_le(block, 2);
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
    let idx = read_u32_le(block, 4);
    let mut out = [[0u8; 3]; 16];
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((idx >> (i * 2)) & 3) as usize];
    }
    out
}

fn decode_blocks_cpu(profile: DxvProfile, blocks: &[u8], w: u32, h: u32) -> Vec<u8> {
    let (cw, ch) = profile.coded_size(w, h);
    let bx = (cw / 4) as usize;
    let cbx = (cw / 8) as usize;
    let p0_len = profile.plane0_bytes(w, h);
    let mut out = vec![0u8; w as usize * h as usize * 4];
    match profile {
        DxvProfile::Normal => {
            for by in 0..(ch / 4) as usize {
                for gx in 0..bx {
                    let o = (by * bx + gx) * 8;
                    let rgb = decode_dxt1_cpu(&blocks[o..o + 8]);
                    for ly in 0..4 {
                        let y = by * 4 + ly;
                        if y >= h as usize {
                            break;
                        }
                        for lx in 0..4 {
                            let x = gx * 4 + lx;
                            if x >= w as usize {
                                break;
                            }
                            let c = rgb[ly * 4 + lx];
                            let d = (y * w as usize + x) * 4;
                            out[d..d + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
                        }
                    }
                }
            }
        }
        DxvProfile::NormalAlpha => {
            for by in 0..(ch / 4) as usize {
                for gx in 0..bx {
                    let o = (by * bx + gx) * 16;
                    let alpha = decode_bc4_cpu(&blocks[o..o + 8]);
                    let rgb = decode_dxt1_cpu(&blocks[o + 8..o + 16]);
                    for ly in 0..4 {
                        let y = by * 4 + ly;
                        if y >= h as usize {
                            break;
                        }
                        for lx in 0..4 {
                            let x = gx * 4 + lx;
                            if x >= w as usize {
                                break;
                            }
                            let k = ly * 4 + lx;
                            let c = rgb[k];
                            let d = (y * w as usize + x) * 4;
                            out[d..d + 4].copy_from_slice(&[c[0], c[1], c[2], alpha[k]]);
                        }
                    }
                }
            }
        }
        DxvProfile::High | DxvProfile::HighAlpha => {
            let has_alpha = profile == DxvProfile::HighAlpha;
            let stride0 = if has_alpha { 16 } else { 8 };
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let b_idx = (y / 4) * bx + (x / 4);
                    let l_idx = (y & 3) * 4 + (x & 3);
                    let yv = f32::from(
                        decode_bc4_cpu(&blocks[b_idx * stride0..b_idx * stride0 + 8])[l_idx],
                    );
                    let a = if has_alpha {
                        decode_bc4_cpu(&blocks[b_idx * stride0 + 8..b_idx * stride0 + 16])[l_idx]
                    } else {
                        255
                    };
                    let cx = x / 2;
                    let cy = y / 2;
                    let cb_idx = (cy / 4) * cbx + (cx / 4);
                    let cl_idx = (cy & 3) * 4 + (cx & 3);
                    let bc = p0_len + cb_idx * 16;
                    let co = f32::from(decode_bc4_cpu(&blocks[bc..bc + 8])[cl_idx]) - 128.0;
                    let cg = f32::from(decode_bc4_cpu(&blocks[bc + 8..bc + 16])[cl_idx]) - 128.0;
                    let r = (yv + co - cg).round().clamp(0.0, 255.0) as u8;
                    let g = (yv + cg).round().clamp(0.0, 255.0) as u8;
                    let b = (yv - co - cg).round().clamp(0.0, 255.0) as u8;
                    let d = (y * w as usize + x) * 4;
                    out[d..d + 4].copy_from_slice(&[r, g, b, a]);
                }
            }
        }
    }
    out
}

fn read_dxv_sample(
    file: &mut File,
    path: &Path,
    file_len: u64,
    at: u64,
    size: u32,
    mut buf: Vec<u8>,
) -> Result<Vec<u8>, MediaError> {
    let size = usize::try_from(size)
        .ok()
        .filter(|&n| n <= MAX_DXV_SAMPLE_BYTES)
        .ok_or_else(|| MediaError::decode(path, "DXV3 frame exceeds size limit"))?;
    if at.saturating_add(size as u64) > file_len {
        return Err(MediaError::decode(path, "DXV3 frame is not in the file"));
    }
    buf.resize(size, 0);
    file.seek(SeekFrom::Start(at))
        .map_err(|e| MediaError::io(path, e))?;
    file.read_exact(&mut buf)
        .map_err(|e| MediaError::io(path, e))?;
    Ok(buf)
}

type DxvRead = (File, Result<Vec<u8>, MediaError>);

#[derive(Default)]
struct DxvComing {
    reads: VecDeque<(usize, std::thread::JoinHandle<DxvRead>)>,
    last: Option<usize>,
    spare: Vec<(File, Vec<u8>)>,
}

impl DxvComing {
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
            let read = std::thread::Builder::new().name("bae-media.dxv.read".into());
            let read = read.spawn(move || {
                let bytes = read_dxv_sample(&mut file, &path, file_len, at, size, buffer);
                (file, bytes)
            });
            let Ok(read) = read else { return };
            self.reads.push_back((frame, read));
        }
    }
}

/// Demuxer and decoder for QuickTime DXV3 movies.
pub struct DxvSource {
    info: MediaInfo,
    display: crate::orientation::Display,
    file: File,
    file_len: u64,
    samples: Vec<(u64, u32)>,
    sample: Vec<u8>,
    held: Option<usize>,
    blocks: Vec<u8>,
    coming: DxvComing,
}

impl DxvSource {
    /// Opens a QuickTime DXV3 file for playback and decoding.
    pub fn open(path: &Path) -> Result<Self, MediaError> {
        let bad = |m: &str| MediaError::decode(path, m);
        let moov = mp4::read_moov(path).ok_or_else(|| bad("no movie atom"))?;
        let (trak, entry) = dxv_track(&moov).ok_or_else(|| bad("no DXV3 track"))?;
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
        let mut file = File::open(path).map_err(|e| MediaError::io(path, e))?;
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
        let first_hdr = if let Some(&(at, size)) = samples.first() {
            let mut hdr = [0u8; DXV_HEADER_LEN];
            if (size as usize) >= DXV_HEADER_LEN {
                file.seek(SeekFrom::Start(at))
                    .map_err(|e| MediaError::io(path, e))?;
                file.read_exact(&mut hdr)
                    .map_err(|e| MediaError::io(path, e))?;
                match &hdr[0..4] {
                    b"1TXD" => DxvProfile::Normal,
                    b"5TXD" => DxvProfile::NormalAlpha,
                    b"6GCY" => DxvProfile::High,
                    b"01GY" => DxvProfile::HighAlpha,
                    _ => return Err(bad("unsupported DXV3 frame tag")),
                }
            } else {
                return Err(bad("short DXV3 frame"));
            }
        } else {
            DxvProfile::Normal
        };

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
        let alpha = match first_hdr {
            DxvProfile::NormalAlpha => AlphaMode::Premultiplied,
            DxvProfile::HighAlpha => AlphaMode::Straight,
            DxvProfile::Normal | DxvProfile::High => AlphaMode::Opaque,
        };
        let codec_name = match first_hdr {
            DxvProfile::Normal => "DXV 3 (Normal)",
            DxvProfile::NormalAlpha => "DXV 3 (Normal Alpha)",
            DxvProfile::High => "DXV 3 (High Quality)",
            DxvProfile::HighAlpha => "DXV 3 (High Quality Alpha)",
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
            matte: [0; 3],
            codec: codec_name.into(),
        };
        let info = MediaInfo {
            path: path.to_owned(),
            kind: MediaKind::Movie,
            format: "quicktime-dxv".into(),
            video: Some(video),
            audio: if has_sound_track(&moov) {
                crate::audio::probe(path)
            } else {
                Vec::new()
            },
            timecode: None,
            sequence: None,
        };
        Ok(Self {
            display: crate::orientation::Display::new(
                &info,
                mp4::orientation(&moov).unwrap_or_default(),
            ),
            info,
            file,
            file_len: length,
            samples,
            sample: Vec::new(),
            held: None,
            blocks: Vec::new(),
            coming: DxvComing::default(),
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
                    read_dxv_sample(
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

impl MediaSource for DxvSource {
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
            .expect("DXV3 movies have a video track");
        let profile = timing::time(Stage::Decode, || {
            unpack_dxv_blocks_into(&self.sample, video.width, video.height, &mut self.blocks)
        })
        .map_err(|e| MediaError::decode(&self.info.path, e))?;
        let block_bytes = profile.compressed_frame_bytes(video.width, video.height);
        let pixels = Pixels::new(gpu, block_bytes as u64)?;
        {
            let mut out = pixels.bytes(block_bytes)?;
            out.slice(..block_bytes)
                .copy_from_slice(&self.blocks[..block_bytes]);
        }
        gpu.upload_dxv(
            pixels,
            block_bytes,
            profile,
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
            .expect("DXV3 movies have a video track");
        let profile = timing::time(Stage::Decode, || {
            unpack_dxv_blocks_into(&self.sample, video.width, video.height, &mut self.blocks)
        })
        .map_err(|e| MediaError::decode(&self.info.path, e))?;
        let data = decode_blocks_cpu(profile, &self.blocks, video.width, video.height);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern(w: u32, h: u32, alpha: bool) -> CpuFrame {
        let mut data = vec![0u8; w as usize * h as usize * 4];
        for y in 0..h {
            for x in 0..w {
                let d = (y as usize * w as usize + x as usize) * 4;
                let (r, g, b, a) = if x < w / 2 && y < h / 2 {
                    (220, 40, 30, 255)
                } else if x >= w / 2 && y < h / 2 {
                    (30, 210, 60, if alpha { 128 } else { 255 })
                } else if x < w / 2 {
                    (40, 80, 230, if alpha { 64 } else { 255 })
                } else {
                    (
                        ((x * 255) / w.max(1)) as u8,
                        ((y * 255) / h.max(1)) as u8,
                        180,
                        255,
                    )
                };
                data[d..d + 4].copy_from_slice(&[r, g, b, a]);
            }
        }
        CpuFrame {
            width: w,
            height: h,
            format: PixelFormat::Rgba8,
            data,
            pixel_aspect: PixelAspect::SQUARE,
            alpha: if alpha {
                AlphaMode::Straight
            } else {
                AlphaMode::Opaque
            },
            color: ColorInfo::srgb(),
        }
    }

    #[test]
    fn coded_size_alignment_matches_spec() {
        assert_eq!(DxvProfile::Normal.coded_size(1920, 1080), (1920, 1088));
        assert_eq!(DxvProfile::NormalAlpha.coded_size(100, 60), (112, 64));
        assert_eq!(DxvProfile::High.coded_size(1920, 1080), (1920, 1080));
        assert_eq!(DxvProfile::HighAlpha.coded_size(192, 108), (192, 112));
    }

    #[test]
    fn bitstream_roundtrip_all_profiles_and_modes() {
        let dir = tempfile::tempdir().unwrap();
        let profiles = [
            (DxvProfile::Normal, false, b"1TXD", AlphaMode::Opaque),
            (
                DxvProfile::NormalAlpha,
                true,
                b"5TXD",
                AlphaMode::Premultiplied,
            ),
            (DxvProfile::High, false, b"6GCY", AlphaMode::Opaque),
            (DxvProfile::HighAlpha, true, b"01GY", AlphaMode::Straight),
        ];
        for (i, (profile, has_alpha, tag, expected_alpha)) in profiles.into_iter().enumerate() {
            for compression in [DxvCompression::Compressed, DxvCompression::None] {
                let (w, h) = if i % 2 == 0 { (100, 60) } else { (192, 108) };
                let path = dir.path().join(format!("{profile:?}_{compression:?}.mov"));
                let mut settings =
                    EncodeSettings::new(&path, VideoCodec::Dxv(profile), w, h, FrameRate::FPS_24);
                settings.dxv_compression = compression;
                settings.alpha = if profile == DxvProfile::NormalAlpha {
                    AlphaMode::Premultiplied
                } else if has_alpha {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                };
                let frame = test_pattern(w, h, has_alpha);
                let mut enc = Box::new(DxvEncoder::new(&settings).unwrap());
                enc.push_frame(&frame).unwrap();
                enc.push_frame(&frame).unwrap();
                let out = enc.finish().unwrap();
                assert_eq!(out.frames, 2);

                let mut src = DxvSource::open(&path).unwrap();
                let video = src.info().video.as_ref().unwrap();
                assert_eq!((video.width, video.height), (w, h));
                assert_eq!(video.alpha, expected_alpha);
                assert_eq!(video.frame_count, Some(2));
                assert!(src.read(0).is_ok());
                let (p, raw, _) = parse_dxv_header(&src.sample).unwrap();
                assert_eq!(p, profile);
                assert_eq!(&src.sample[0..4], tag);
                if profile.is_high() {
                    assert!(!raw);
                }

                let decoded = src.decode_cpu(&FrameRequest::new(1)).unwrap();
                assert_eq!((decoded.width, decoded.height), (w, h));
                // Check solid red quadrant (top-left).
                let idx = (8 * w as usize + 8) * 4;
                let px = &decoded.data[idx..idx + 4];
                assert!(
                    (i32::from(px[0]) - 220).abs() <= 12
                        && (i32::from(px[1]) - 40).abs() <= 12
                        && (i32::from(px[2]) - 30).abs() <= 12
                        && px[3] >= 250,
                    "{profile:?} {compression:?} red mismatch: {px:?}"
                );
                if has_alpha {
                    let a_idx = (8 * w as usize + (w - 8) as usize) * 4 + 3;
                    assert!(
                        (i32::from(decoded.data[a_idx]) - 128).abs() <= 6,
                        "{profile:?} {compression:?} alpha mismatch: {}",
                        decoded.data[a_idx]
                    );
                }
            }
        }
    }

    #[test]
    fn long_runs_and_lookbacks_roundtrip() {
        // 512x128 solid image guarantees >300 identical blocks (tests varint > 255).
        let (w, h) = (512u32, 128u32);
        let mut rgba = vec![0u8; w as usize * h as usize * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[80, 160, 240, 200]);
        }
        let frame = CpuFrame {
            width: w,
            height: h,
            format: PixelFormat::Rgba8,
            data: rgba,
            pixel_aspect: PixelAspect::SQUARE,
            alpha: AlphaMode::Premultiplied,
            color: ColorInfo::srgb(),
        };
        for profile in [
            DxvProfile::Normal,
            DxvProfile::NormalAlpha,
            DxvProfile::High,
            DxvProfile::HighAlpha,
        ] {
            let mut settings =
                EncodeSettings::new("out.mov", VideoCodec::Dxv(profile), w, h, FrameRate::FPS_24);
            settings.alpha = AlphaMode::Premultiplied;
            let raw = compress_frame_cpu(profile, &settings, &frame);
            let framed = frame_dxv_blocks(profile, DxvCompression::Compressed, w, h, &raw);
            let mut unpacked = Vec::new();
            let got = unpack_dxv_blocks_into(&framed, w, h, &mut unpacked).unwrap();
            assert_eq!(got, profile);
            assert_eq!(unpacked, raw, "mismatch for {profile:?}");
            assert!(
                framed.len() < raw.len() / 2,
                "expected strong compression for solid frame ({profile:?}): {} vs {}",
                framed.len(),
                raw.len()
            );
        }
    }

    #[test]
    fn cocg_and_yo_cgo_decode_literal_opcodes() {
        let plane = (0u8..128).collect::<Vec<_>>();
        let yo = encode_yo_plane(&plane, DxvCompression::None);
        let mut out = vec![0u8; plane.len()];
        let mut r = Reader::new(&yo);
        decompress_yo(&mut r, &mut out, 64).unwrap();
        assert_eq!(out, plane);

        let cocg = encode_cocg_plane(&plane, DxvCompression::None);
        let mut out2 = vec![0u8; plane.len()];
        let mut r2 = Reader::new(&cocg);
        decompress_cocg(&mut r2, &mut out2, 64, 64).unwrap();
        assert_eq!(out2, plane);
    }
}
