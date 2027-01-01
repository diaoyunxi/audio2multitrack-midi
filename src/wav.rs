//! 最小 PCM WAV 读写：纯 std，无第三方 crate。
//! 输入多声道先下混为单通道混合 x[n]（文档第 0 节的 x(t) = sum_i s_i(t)）。

use std::fs;
use std::io::Write;

pub struct Wav {
    /// 单声道混合，范围约 [-1, 1]
    pub samples: Vec<f64>,
    pub sample_rate: f64,
    pub channels: usize,
}

#[inline]
fn u16le(b: &[u8], p: usize) -> u16 {
    (b[p] as u16) | ((b[p + 1] as u16) << 8)
}
#[inline]
fn u32le(b: &[u8], p: usize) -> u32 {
    (b[p] as u32) | ((b[p + 1] as u32) << 8) | ((b[p + 2] as u32) << 16) | ((b[p + 3] as u32) << 24)
}

pub fn read_wav(path: &str) -> Result<Wav, String> {
    let data = fs::read(path).map_err(|e| format!("读取 {} 失败: {}", path, e))?;
    read_wav_bytes(&data)
}

pub fn read_wav_bytes(b: &[u8]) -> Result<Wav, String> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("不是 RIFF/WAVE 文件".to_string());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // (format, channels, rate, bits)
    let mut pcm: Option<&[u8]> = None;
    let mut p: usize = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let sz = u32le(b, p + 4) as usize;
        let body = p + 8;
        let end = (body + sz).min(b.len());
        if id == b"fmt " && end >= body + 16 {
            fmt = Some((u16le(b, body), u16le(b, body + 2), u32le(b, body + 4), u16le(b, body + 14)));
        } else if id == b"data" {
            pcm = Some(&b[body..end]);
        }
        p = body + sz + (sz & 1); // chunk 按偶字节对齐
    }
    let (format, channels, rate, bits) = fmt.ok_or("缺少 fmt 块")?;
    let raw = pcm.ok_or("缺少 data 块")?;
    let ch = channels as usize;
    if ch == 0 || rate == 0 {
        return Err("非法声道数或采样率".to_string());
    }
    let bytes_per_sample = (bits as usize + 7) / 8;
    if bytes_per_sample == 0 {
        return Err("非法位深".to_string());
    }
    let total = raw.len() / bytes_per_sample;
    let mut vals = Vec::with_capacity(total);
    for i in 0..total {
        let q = i * bytes_per_sample;
        if q + bytes_per_sample > raw.len() {
            break;
        }
        let v: f64 = match (format, bits) {
            (1, 8) => (raw[q] as f64 - 128.0) / 128.0,
            (1, 16) => (u16le(raw, q) as i16 as f64) / 32768.0,
            (1, 24) => {
                let mut v = (raw[q] as i32) | ((raw[q + 1] as i32) << 8) | ((raw[q + 2] as i32) << 16);
                if v & 0x800000 != 0 {
                    v |= !0xFFFFFF;
                }
                v as f64 / 8388608.0
            }
            (1, 32) => (u32le(raw, q) as i32 as f64) / 2147483648.0,
            (3, 32) => f32::from_bits(u32le(raw, q)) as f64,
            (3, 64) => f64::from_bits(
                (raw[q] as u64)
                    | ((raw[q + 1] as u64) << 8)
                    | ((raw[q + 2] as u64) << 16)
                    | ((raw[q + 3] as u64) << 24)
                    | ((raw[q + 4] as u64) << 32)
                    | ((raw[q + 5] as u64) << 40)
                    | ((raw[q + 6] as u64) << 48)
                    | ((raw[q + 7] as u64) << 56),
            ),
            _ => return Err(format!("不支持的 WAV 格式: format={}, bits={}", format, bits)),
        };
        vals.push(v);
    }
    // 多声道等功率下混为单通道混合
    let frames = vals.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    for t in 0..frames {
        let mut acc = 0.0_f64;
        for c in 0..ch {
            acc += vals[t * ch + c];
        }
        mono.push(acc / (ch as f64).sqrt().max(ch as f64));
    }
    Ok(Wav {
        samples: mono,
        sample_rate: rate as f64,
        channels: ch,
    })
}

/// 生成 16-bit PCM 单声道 WAV 字节（示例生成器 / 测试用）
pub fn write_wav_bytes(samples: &[f64], sample_rate: u32) -> Vec<u8> {
    let n = samples.len();
    let data_len = (n * 2) as u32;
    let mut b = Vec::with_capacity(44 + n * 2);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36u32 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&sample_rate.to_le_bytes());
    b.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.max(-1.0).min(1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

pub fn write_wav(path: &str, samples: &[f64], sample_rate: u32) -> Result<(), String> {
    let bytes = write_wav_bytes(samples, sample_rate);
    let mut f = fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(&bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip() {
        let fs = 22050u32;
        let x: Vec<f64> = (0..1000).map(|i| 0.5 * (i as f64 * 0.01).sin()).collect();
        let bytes = write_wav_bytes(&x, fs);
        let w = read_wav_bytes(&bytes).unwrap();
        assert_eq!(w.sample_rate, fs as f64);
        assert_eq!(w.channels, 1);
        assert_eq!(w.samples.len(), x.len());
        let err: f64 = w.samples.iter().zip(x.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>() / x.len() as f64;
        assert!(err < 1e-4, "mean abs err = {}", err);
    }

    #[test]
    fn rejects_non_wav() {
        assert!(read_wav_bytes(b"hello world").is_err());
    }
}
