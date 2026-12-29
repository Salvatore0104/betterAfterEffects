//! End-to-end GPU DXV3 export tests: renders a composition on the GPU, compresses
//! coded texture blocks via `dxv_encode.wgsl`, frames with DXV3 LZ / opcode
//! compression (or uncompressed mode), writes a QuickTime `.mov` (`DXD3`), and
//! verifies container headers, frame tags, PCM audio, and both CPU & GPU decode
//! round-trip accuracy across all 4 DXV3 profiles and non-multiple-of-16 sizes.

#![cfg(feature = "media")]

use bae_media::mov_dxv::parse_dxv_header;
use bae_media::{AlphaMode, FrameRequest, MediaFormats, MediaGpu, OpenOptions};
use bae_model::{FrameRate, Time};
use bae_render::export::{
    AudioOutput, ExportAlpha, ExportAudioFormat, ExportFormat, ExportJob, ExportSettings,
    export_frames,
};
use bae_render::fixture::SceneBuilder;
use bae_render::{AnimEvaluator, RenderPurpose, RenderRequest, Renderer};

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

fn read_gpu_rgba8(gpu: &bae_gpu::GpuContext, frame: &bae_media::GpuFrame) -> Vec<u8> {
    let size = frame.texture.size();
    let (w, h) = (size.width, size.height);
    let bpp = 8u32; // Rgba16Float
    let padded = bae_gpu::transfer::padded_bytes_per_row(w * bpp);
    let staging = gpu
        .device()
        .create_buffer(&bae_gpu::wgpu::BufferDescriptor {
            label: Some("dxv-test-readback"),
            size: u64::from(padded) * u64::from(h),
            usage: bae_gpu::wgpu::BufferUsages::COPY_DST | bae_gpu::wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
    let mut encoder =
        gpu.device()
            .create_command_encoder(&bae_gpu::wgpu::CommandEncoderDescriptor {
                label: Some("dxv-test-readback"),
            });
    encoder.copy_texture_to_buffer(
        bae_gpu::wgpu::TexelCopyTextureInfo {
            texture: &frame.texture,
            mip_level: 0,
            origin: bae_gpu::wgpu::Origin3d::ZERO,
            aspect: bae_gpu::wgpu::TextureAspect::All,
        },
        bae_gpu::wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: bae_gpu::wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        size,
    );
    gpu.queue().submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(bae_gpu::wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = gpu
        .device()
        .poll(bae_gpu::wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let view = slice.get_mapped_range().unwrap();
    let mut out = vec![0u8; w as usize * h as usize * 4];
    for y in 0..h as usize {
        let row = &view[y * padded as usize..y * padded as usize + w as usize * 8];
        for x in 0..w as usize {
            for c in 0..4 {
                let bits = u16::from_le_bytes([row[x * 8 + c * 2], row[x * 8 + c * 2 + 1]]);
                let val = half::f16::from_bits(bits).to_f32();
                out[(y * w as usize + x) * 4 + c] = (val * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    drop(view);
    staging.unmap();
    out
}

#[test]
fn gpu_dxv3_export_all_profiles_and_roundtrip() {
    let Some(gpu) = bae_gpu::testing::shared_context() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let rate = FrameRate::FPS_24;
    let times: Vec<_> = (0..3).map(|f| (Some(f), rate.frame_to_time(f))).collect();
    let mut renderer = Renderer::new(gpu.clone());
    let media_gpu = MediaGpu::new(gpu.clone());

    for ([w, h], case_name) in [([100u32, 60u32], "100x60"), ([96u32, 54u32], "96x54")] {
        let mut scene = SceneBuilder::new();
        let comp = scene
            .comp("DxvTest", w, h, rate, Time::from_seconds(1.0))
            .unwrap();
        // Opaque red square top-left.
        scene
            .solid_layer(&comp, "red", [1.0, 0.2, 0.1, 1.0], [40, 24], [0.0, 0.0])
            .unwrap();
        // Semi-transparent green bar bottom-right.
        scene
            .solid_layer(
                &comp,
                "green",
                [0.1, 0.85, 0.25, 0.5],
                [40, 22],
                [48.0, 28.0],
            )
            .unwrap();

        for (format, frame_tag, expected_alpha) in [
            (ExportFormat::QuickTimeDxvNormal, b"1TXD", AlphaMode::Opaque),
            (
                ExportFormat::QuickTimeDxvNormalAlpha,
                b"5TXD",
                AlphaMode::Premultiplied,
            ),
            (ExportFormat::QuickTimeDxvHigh, b"6GCY", AlphaMode::Opaque),
            (
                ExportFormat::QuickTimeDxvHighAlpha,
                b"01GY",
                AlphaMode::Straight,
            ),
        ] {
            let has_alpha = expected_alpha.has_alpha();
            for compression in [None, Some("compressed"), Some("none")] {
                let ctag = compression.unwrap_or("default");
                let path = dir
                    .path()
                    .join(format!("{}_{case_name}_{ctag}.mov", format.name()));
                let mut settings = ExportSettings::new(format, &path);
                settings.compression = compression.map(str::to_owned);
                settings.alpha = if has_alpha {
                    ExportAlpha::Straight
                } else {
                    ExportAlpha::Background
                };
                if case_name == "100x60" && compression.is_none() {
                    settings.audio = ExportAudioFormat {
                        output: AudioOutput::On,
                        rate: 48_000,
                        bits: 16,
                        channels: 2,
                    };
                }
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
                .unwrap_or_else(|e| panic!("{} ({case_name} {ctag}): {e}", format.name()));
                assert_eq!(report.frames.len(), 3);

                let bytes = std::fs::read(&path).unwrap();
                let moov = find_atom_path(&bytes, &[b"moov"]).expect("moov atom");
                assert_eq!(&bytes[4..8], b"ftyp");
                let trak = atom_children(moov)
                    .into_iter()
                    .find_map(|(k, t)| (&k == b"trak").then_some(t))
                    .expect("video track");
                let stsd = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stsd"]).unwrap();
                let entry = &stsd[8..];
                assert_eq!(
                    &entry[4..8],
                    b"DXD3",
                    "{} ({case_name} {ctag})",
                    format.name()
                );
                let depth = u16::from_be_bytes([entry[82], entry[83]]);
                assert_eq!(depth, if has_alpha { 32 } else { 24 });

                let stsz = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stsz"]).unwrap();
                let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap());
                assert_eq!(count, 3);
                let stco = find_atom_path(trak, &[b"mdia", b"minf", b"stbl", b"stco"]).unwrap();
                let sz = u32::from_be_bytes(stsz[12..16].try_into().unwrap()) as usize;
                let off = u32::from_be_bytes(stco[8..12].try_into().unwrap()) as usize;
                let sample = &bytes[off..off + sz];
                assert_eq!(&sample[0..4], frame_tag);
                assert_eq!(sample[4], 4, "DXV3 version_major+1 byte must be 4");
                let (_, raw, payload_len) = parse_dxv_header(sample).unwrap();
                assert_eq!(payload_len, sample.len() - 12);
                if format == ExportFormat::QuickTimeDxvHigh
                    || format == ExportFormat::QuickTimeDxvHighAlpha
                {
                    assert!(!raw, "YCG6/YG10 must not set raw flag");
                }

                // Round-trip open & verify metadata + PCM audio.
                let mut source = MediaFormats::builtin()
                    .open(&path, &OpenOptions::default())
                    .unwrap_or_else(|e| panic!("open {} ({case_name} {ctag}): {e}", format.name()));
                assert_eq!(source.info().format, "quicktime-dxv");
                if case_name == "100x60" && compression.is_none() {
                    assert!(!source.info().audio.is_empty(), "expected PCM audio track");
                }
                let video = source.info().video.as_ref().unwrap();
                assert_eq!((video.width, video.height), (w, h));
                assert_eq!(video.frame_count, Some(3));
                assert_eq!(video.alpha, expected_alpha);

                // CPU decode check.
                let cpu = source
                    .decode_cpu(&FrameRequest::new(2))
                    .unwrap_or_else(|e| {
                        panic!("decode_cpu {} ({case_name} {ctag}): {e}", format.name())
                    });
                assert_eq!((cpu.width, cpu.height), (w, h));

                // GPU decode check.
                let gpu_frame = source
                    .decode_gpu(&FrameRequest::new(2), &media_gpu)
                    .unwrap_or_else(|e| {
                        panic!("decode_gpu {} ({case_name} {ctag}): {e}", format.name())
                    });
                let gpu_rgba = read_gpu_rgba8(&gpu, &gpu_frame);
                assert_eq!(gpu_rgba.len(), cpu.data.len());

                for (kind, decoded) in [("cpu", &cpu.data), ("gpu", &gpu_rgba)] {
                    // Red square interior (12, 10).
                    let p_red = ((10 * w + 12) * 4) as usize;
                    let r_err = (i32::from(decoded[p_red]) - 255).abs();
                    let g_err = (i32::from(decoded[p_red + 1]) - 51).abs();
                    let b_err = (i32::from(decoded[p_red + 2]) - 26).abs();
                    assert!(
                        r_err <= 14 && g_err <= 14 && b_err <= 14,
                        "{} ({case_name} {ctag} {kind}) red: {:?} (err {r_err},{g_err},{b_err})",
                        format.name(),
                        &decoded[p_red..p_red + 4]
                    );
                    assert!(decoded[p_red + 3] >= 250);

                    // Semi-transparent green interior (64, 38).
                    if has_alpha {
                        let p_green = ((38 * w + 64) * 4) as usize;
                        let a_err = (i32::from(decoded[p_green + 3]) - 128).abs();
                        assert!(
                            a_err <= 12,
                            "{} ({case_name} {ctag} {kind}) green alpha={} (expected ~128)",
                            format.name(),
                            decoded[p_green + 3]
                        );
                    }

                    // Empty corner (w - 4, 4).
                    let p_bg = ((4 * w + (w - 4)) * 4) as usize;
                    if has_alpha {
                        assert!(
                            decoded[p_bg + 3] <= 2,
                            "{} ({case_name} {ctag} {kind}) transparent corner alpha={}",
                            format.name(),
                            decoded[p_bg + 3]
                        );
                    } else {
                        assert!(decoded[p_bg + 3] >= 250);
                    }
                }
            }
        }
    }
}
