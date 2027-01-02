//! MIDI -> PCM：纯数学的加法合成（零第三方 crate、无波表、无采样库）。
//!
//!   s(t) = Σ_i v_i · env_i(t) · Σ_{h=1..H} α(prog_i, h) · sin(2π h f_{m_i} t)
//!
//! f_m = 440·2^((m−69)/12)（文档第 1 节）；α(prog,h) 是 GM program 对应的
//! 谐波包络，取值与 examples/gen_demo.rs 合成示例时用的三种音色一致，
//! 于是「转录 -> 合成」形成可自证的闭环。
//! env 为 ADSR 型包络，力度线性缩放，最后做峰值归一化与软削波。

use crate::dsp::midi_to_freq;
use crate::smf::PlayNote;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct SynthConfig {
    pub sample_rate: u32,
    pub gain: f64,
    /// 末尾静音余量（让 release 播完）
    pub tail_sec: f64,
    pub harmonics: usize,
    pub attack_sec: f64,
    pub release_sec: f64,
    /// 归一化后目标峰值（0..1）
    pub peak: f64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        SynthConfig {
            sample_rate: 44100,
            gain: 0.85,
            tail_sec: 0.25,
            harmonics: 8,
            attack_sec: 0.012,
            release_sec: 0.18,
            peak: 0.92,
        }
    }
}

/// GM program -> 谐波权重函数 α(prog, h)
/// 0/41 基频主导 (h^-2)，73 奇次谐波柔和，81 明亮 (h^-0.5)
#[inline]
pub fn harmonic_weight(program: u8, h: usize) -> f64 {
    let x = h as f64;
    match program {
        81 => 1.0 / x.sqrt(),                                       // Lead 1 (square)，泛音衰减慢
        73 => { if h % 2 == 1 { 1.0 / x } else { 0.0 } }            // Flute，奇次谐波
        41 => 1.0 / (x * x),                                        // Viola，基频主导
        _ => 1.0 / x.powf(1.1),                                     // Piano，中等衰减
    }
}

/// ADSR 型包络：起音线性、衰减到 sustain、尾部线性 release
#[inline]
pub fn envelope(u: f64, dur: f64, a: f64, r: f64) -> f64 {
    if u < 0.0 || u > dur {
        return 0.0;
    }
    let a = a.max(1e-6);
    let r = r.max(1e-6).min(dur / 2.0);
    if u < a {
        u / a
    } else if u > dur - r {
        (dur - u) / r
    } else {
        0.75 + 0.25 * (-3.0 * (u - a)).exp()
    }
}

/// 把音符列表渲染为单声道 f64 PCM（约 [-1,1]）
pub fn render(notes: &[PlayNote], cfg: &SynthConfig) -> Vec<f64> {
    let fs = cfg.sample_rate.max(1) as f64;
    let duration = notes.iter().fold(0.0_f64, |a, n| a.max(n.end_sec)) + cfg.tail_sec.max(0.0);
    let total = (duration * fs).ceil().max(1.0) as usize;
    let mut x = vec![0.0_f64; total];
    let h_max = cfg.harmonics.max(1);

    for n in notes.iter() {
        let f_m = midi_to_freq(n.pitch as f64);
        let dur = (n.end_sec - n.start_sec).max(0.005);
        let amp = cfg.gain * (n.velocity.max(1) as f64 / 127.0);
        let i0 = (n.start_sec * fs).floor().max(0.0) as usize;
        let i1 = ((n.start_sec + dur) * fs).ceil().min(total as f64) as usize;
        if i1 <= i0 {
            continue;
        }
        // 谐波权重归一化，保证不同 program 的感知响度可比
        let mut w = Vec::with_capacity(h_max);
        let mut wsum = 0.0_f64;
        for h in 1..=h_max {
            let a = harmonic_weight(n.program, h);
            // 超出 Nyquist 的谐波直接丢弃，避免混叠
            let keep = if h as f64 * f_m < fs / 2.0 { a } else { 0.0 };
            w.push(keep);
            wsum += keep;
        }
        if wsum <= 0.0 {
            continue;
        }
        for a in w.iter_mut() {
            *a /= wsum;
        }
        for i in i0..i1 {
            let u = i as f64 / fs - n.start_sec;
            let e = envelope(u, dur, cfg.attack_sec, cfg.release_sec) * amp;
            if e <= 0.0 {
                continue;
            }
            let mut s = 0.0_f64;
            for (idx, &a) in w.iter().enumerate() {
                if a > 0.0 {
                    s += a * (2.0 * PI * (idx + 1) as f64 * f_m * u).sin();
                }
            }
            x[i] += s * e;
        }
    }

    // 峰值归一化 + tanh 软削波（纯代数，防叠加削波）
    let max = x.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    let peak = cfg.peak.max(0.01).min(1.0);
    if max > 0.0 {
        let g = peak / max;
        for v in x.iter_mut() {
            *v = (*v * g * 1.2).tanh() * peak / 1.2_f64.tanh();
        }
    }
    x
}

/// 直接由 SMF 字节渲染 PCM
pub fn render_smf(smf: &crate::smf::Smf, cfg: &SynthConfig) -> Vec<f64> {
    render(&crate::smf::to_play_notes(smf), cfg)
}

/// f64 PCM -> 16-bit 小端字节（WAV data / 外部编码器 stdin 共用）
pub fn to_s16le(samples: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.max(-1.0).min(1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

#[derive(Clone, Debug)]
pub struct SynthReport {
    pub notes: usize,
    pub sample_rate: u32,
    pub frames: usize,
    pub duration_sec: f64,
    pub peak: f64,
}

impl SynthReport {
    pub fn from_pcm(x: &[f64], notes: usize, fs: u32) -> Self {
        SynthReport {
            notes,
            sample_rate: fs,
            frames: x.len(),
            duration_sec: x.len() as f64 / fs.max(1) as f64,
            peak: x.iter().fold(0.0_f64, |a, &v| a.max(v.abs())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smf::PlayNote;

    fn note(pitch: u8, start: f64, end: f64, program: u8) -> PlayNote {
        PlayNote { pitch, velocity: 127, start_sec: start, end_sec: end, program, channel: 0, track: 0 }
    }

    #[test]
    fn render_length_matches_duration() {
        let mut c = SynthConfig::default();
        c.sample_rate = 8000;
        c.tail_sec = 0.0;
        let x = render(&[note(69, 0.0, 1.0, 0)], &c);
        assert_eq!(x.len(), 8000);
    }

    #[test]
    fn render_is_deterministic_and_nonzero() {
        let mut c = SynthConfig::default();
        c.sample_rate = 8000;
        let a = render(&[note(69, 0.0, 0.5, 0), note(76, 0.2, 0.8, 81)], &c);
        let b = render(&[note(69, 0.0, 0.5, 0), note(76, 0.2, 0.8, 81)], &c);
        assert_eq!(a, b);
        assert!(a.iter().any(|&v| v.abs() > 0.1));
        assert!(a.iter().all(|&v| v.abs() <= 1.0));
    }

    #[test]
    fn silence_before_first_note() {
        let mut c = SynthConfig::default();
        c.sample_rate = 8000;
        c.tail_sec = 0.0;
        let x = render(&[note(69, 0.5, 1.0, 0)], &c);
        assert!(x[..4000].iter().all(|&v| v == 0.0));
        assert!(x[4000..].iter().any(|&v| v != 0.0));
    }

    #[test]
    fn harmonic_weights_distinguish_timbres() {
        assert!(harmonic_weight(41, 2) < harmonic_weight(81, 2));
        assert_eq!(harmonic_weight(73, 2), 0.0);
        assert!(harmonic_weight(73, 3) > 0.0);
    }

    #[test]
    fn s16le_roundtrip_range() {
        let b = to_s16le(&[-1.0, 0.0, 1.0, 0.5]);
        assert_eq!(b.len(), 8);
        let v = i16::from_le_bytes([b[0], b[1]]);
        assert!(v <= -32767);
    }
}
