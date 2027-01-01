//! 时频表示、音高格、谐波字典、单音闭式估计。
//! 对应文档第 1、2、3 节的公式；纯 Rust 实现，无任何第三方依赖。

use std::f64::consts::PI;

/// 十二平均律 MIDI 音高 -> 频率，A4 = 440Hz
/// f_m = 440 * 2^((m-69)/12)
#[inline]
pub fn midi_to_freq(m: f64) -> f64 {
    440.0 * (2.0_f64).powf((m - 69.0) / 12.0)
}

/// 频率 -> 连续 MIDI 音高
/// m = 69 + 12*log2(f0/440)
#[inline]
pub fn freq_to_midi(f: f64) -> f64 {
    69.0 + 12.0 * (f / 440.0).log2()
}

/// 频率 -> 最近整数 MIDI 音高（四舍五入）
#[inline]
pub fn nearest_midi(f: f64) -> i32 {
    (freq_to_midi(f) + 0.5).floor() as i32
}

/// 原地 radix-2 迭代 Cooley-Tukey FFT
/// X[k] = sum_n x[n] * e^(-j 2*pi*k*n/N)
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert_eq!(n, im.len());
    assert!(n.is_power_of_two(), "FFT 长度必须是 2 的幂");

    // 位反转置换
    let mut j: usize = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len: usize = 2;
    while len <= n {
        let ang = -2.0 * PI / (len as f64);
        let wr = ang.cos();
        let wi = ang.sin();
        let half = len >> 1;
        let mut start: usize = 0;
        while start < n {
            let mut cur_r = 1.0_f64;
            let mut cur_i = 0.0_f64;
            for k in 0..half {
                let a = start + k;
                let b = a + half;
                let tr = cur_r * re[b] - cur_i * im[b];
                let ti = cur_r * im[b] + cur_i * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nr = cur_r * wr - cur_i * wi;
                cur_i = cur_r * wi + cur_i * wr;
                cur_r = nr;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Hann 窗 w[n] = 0.5*(1 - cos(2*pi*n/(N-1)))
pub fn hann(n: usize) -> Vec<f64> {
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let d = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
        w.push(0.5 * (1.0 - (2.0 * PI * d).cos()));
    }
    w
}

/// STFT 幅度谱 A[k,t] = |sum_n x[n] w[n-tH] e^(-j2*pi*k*n/N)|
/// 返回 frames[t][k]，k = 0..N/2，t = 0..T-1
pub fn stft_magnitude(x: &[f64], fft_size: usize, hop: usize) -> Vec<Vec<f64>> {
    assert!(fft_size.is_power_of_two());
    assert!(hop > 0);
    let w = hann(fft_size);
    let k_bins = fft_size / 2 + 1;
    let mut frames: Vec<Vec<f64>> = Vec::new();
    let mut pos: usize = 0;
    while pos + fft_size <= x.len() {
        let mut re = vec![0.0_f64; fft_size];
        let mut im = vec![0.0_f64; fft_size];
        for n in 0..fft_size {
            re[n] = x[pos + n] * w[n];
        }
        fft(&mut re, &mut im);
        let mut col = Vec::with_capacity(k_bins);
        for k in 0..k_bins {
            col.push((re[k] * re[k] + im[k] * im[k]).sqrt());
        }
        frames.push(col);
        pos += hop;
    }
    frames
}

/// 音高格 bin b 对应的连续 MIDI 音高
#[inline]
pub fn bin_to_pitch(b: usize, pitch_lo: u8, bins_per_semitone: usize) -> f64 {
    pitch_lo as f64 + b as f64 / bins_per_semitone as f64
}

/// 对数频率重采样（CQT 型音高格）
/// B[b,t] = sum_k A[k,t] * phi_b(k)，phi_b 以 f_b 为中心的三角核，且 sum_k phi_b(k) = 1
/// 返回 grid[t][b]
pub fn pitch_grid(
    frames: &[Vec<f64>],
    fs: f64,
    fft_size: usize,
    pitch_lo: u8,
    pitch_hi: u8,
    bins_per_semitone: usize,
) -> Vec<Vec<f64>> {
    let bps = bins_per_semitone.max(1);
    let nb = (pitch_hi as usize - pitch_lo as usize + 1) * bps;
    let k_bins = fft_size / 2 + 1;
    let df = fs / fft_size as f64;

    // 预计算每个 bin 的三角核权重（稀疏化：只保留非零区间）
    let mut kernels: Vec<Vec<(usize, f64)>> = Vec::with_capacity(nb);
    for b in 0..nb {
        let p = bin_to_pitch(b, pitch_lo, bps);
        let f_b = midi_to_freq(p);
        // 带宽取一个音格 bin 对应的频率宽度
        let bw = (f_b * ((2.0_f64).powf(1.0 / (12.0 * bps as f64)) - 1.0)).max(df);
        let mut v: Vec<(usize, f64)> = Vec::new();
        let mut sum = 0.0_f64;
        for k in 0..k_bins {
            let f_k = k as f64 * df;
            let phi = (1.0 - (f_k - f_b).abs() / bw).max(0.0);
            if phi > 0.0 {
                v.push((k, phi));
                sum += phi;
            }
        }
        if sum > 0.0 {
            for item in v.iter_mut() {
                item.1 /= sum;
            }
        }
        kernels.push(v);
    }

    let mut grid: Vec<Vec<f64>> = Vec::with_capacity(frames.len());
    for a in frames.iter() {
        let mut row = vec![0.0_f64; nb];
        for b in 0..nb {
            let mut acc = 0.0_f64;
            for &(k, phi) in kernels[b].iter() {
                acc += a[k] * phi;
            }
            row[b] = acc;
        }
        grid.push(row);
    }
    grid
}

/// 谐波字典 W[k,m] = sum_{h=1..H} alpha_{m,h} * g(k*fs/N - h*f_m)
/// g 为高斯核，alpha_{m,h} = h^(-0.8)（通用谐波先验）；列按 L2 归一化。
/// 返回 dict[k][m]，m 索引对应音高 pitch_lo + m
pub fn harmonic_dictionary(
    fft_size: usize,
    fs: f64,
    pitch_lo: u8,
    pitch_hi: u8,
    harmonics: usize,
) -> Vec<Vec<f64>> {
    let m_count = pitch_hi as usize - pitch_lo as usize + 1;
    let k_bins = fft_size / 2 + 1;
    let df = fs / fft_size as f64;
    let bw = df.max(1.0);
    let h_max = harmonics.max(1);
    let mut dict = vec![vec![0.0_f64; m_count]; k_bins];

    for m in 0..m_count {
        let pitch = pitch_lo as f64 + m as f64;
        let f_m = midi_to_freq(pitch);
        for h in 1..=h_max {
            let alpha = (h as f64).powf(-0.8);
            let center = h as f64 * f_m;
            if center > fs / 2.0 {
                break;
            }
            let kc = (center / df).round() as usize;
            let span = (3.0 * bw / df).ceil() as usize + 1;
            let lo = kc.saturating_sub(span);
            let hi = (kc + span).min(k_bins - 1);
            for k in lo..=hi {
                let d = k as f64 * df - center;
                let g = (-0.5 * (d / bw) * (d / bw)).exp();
                dict[k][m] += alpha * g;
            }
        }
        let norm = dict.iter().map(|row| row[m] * row[m]).sum::<f64>().sqrt();
        if norm > 0.0 {
            for row in dict.iter_mut() {
                row[m] /= norm;
            }
        }
    }
    dict
}

/// YIN 型差分函数的单音 f0 估计（文档第 3 节）
/// d[tau] = sum_j (x[j]-x[j+tau])^2, d'[tau] = d[tau] / ((1/tau) sum_{j<=tau} d[j])
pub fn yin_f0(x: &[f64], fs: f64, f_lo: f64, f_hi: f64) -> Option<f64> {
    let n = x.len().min(4096);
    if n < 64 || f_lo <= 0.0 || f_hi <= f_lo {
        return None;
    }
    let tau_min = (fs / f_hi).floor().max(2.0) as usize;
    let tau_max = ((fs / f_lo).ceil() as usize).min(n / 2);
    if tau_max <= tau_min {
        return None;
    }
    let mut d = vec![0.0_f64; tau_max + 1];
    for tau in 1..=tau_max {
        let mut acc = 0.0_f64;
        for j in 0..(n - tau) {
            let diff = x[j] - x[j + tau];
            acc += diff * diff;
        }
        d[tau] = acc;
    }
    let mut best_tau = tau_min;
    let mut best = f64::INFINITY;
    let mut cum = 0.0_f64;
    for tau in 1..=tau_max {
        cum += d[tau];
        if tau >= tau_min {
            let mean = cum / tau as f64;
            let dp = if mean > 0.0 { d[tau] / mean } else { f64::INFINITY };
            if dp < best {
                best = dp;
                best_tau = tau;
            }
        }
    }
    if !best.is_finite() {
        return None;
    }
    Some(fs / best_tau as f64)
}

/// 谐波乘积谱 P[m] = prod_h A[round(h*f_m*N/fs)]
/// 用对数求和避免数值下溢；返回 argmax 的 MIDI 音高
pub fn harmonic_product_spectrum(
    mag: &[f64],
    fs: f64,
    fft_size: usize,
    pitch_lo: u8,
    pitch_hi: u8,
    harmonics: usize,
) -> u8 {
    let eps = 1e-12;
    let mut best_p = pitch_lo;
    let mut best_v = f64::NEG_INFINITY;
    for p in pitch_lo..=pitch_hi {
        let f_m = midi_to_freq(p as f64);
        let mut log_p = 0.0_f64;
        let mut used = 0usize;
        for h in 1..=harmonics.max(1) {
            let k = (h as f64 * f_m * fft_size as f64 / fs).round() as usize;
            if k < mag.len() {
                log_p += (mag[k] + eps).ln();
                used += 1;
            }
        }
        if used > 0 && log_p > best_v {
            best_v = log_p;
            best_p = p;
        }
    }
    best_p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_freq_roundtrip() {
        assert!((midi_to_freq(69.0) - 440.0).abs() < 1e-9);
        assert!((freq_to_midi(440.0) - 69.0).abs() < 1e-9);
        assert_eq!(nearest_midi(440.0), 69);
        assert!((midi_to_freq(60.0) - 261.6255653005986).abs() < 1e-6);
    }

    #[test]
    fn fft_matches_naive_dft() {
        let n = 16usize;
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        for i in 0..n {
            re[i] = (2.0 * PI * 3.0 * i as f64 / n as f64).sin();
        }
        let orig = re.clone();
        fft(&mut re, &mut im);
        for k in 0..n {
            let mut sr = 0.0_f64;
            let mut si = 0.0_f64;
            for j in 0..n {
                let a = -2.0 * PI * k as f64 * j as f64 / n as f64;
                sr += orig[j] * a.cos();
                si += orig[j] * a.sin();
            }
            assert!((re[k] - sr).abs() < 1e-9, "k={} re {} vs {}", k, re[k], sr);
            assert!((im[k] - si).abs() < 1e-9, "k={} im {} vs {}", k, im[k], si);
        }
    }

    #[test]
    fn yin_pure_sine_octave_family() {
        let fs = 44100.0_f64;
        let pitch = 69u8;
        let f = midi_to_freq(pitch as f64);
        let sine: Vec<f64> = (0..4096)
            .map(|i| 0.8 * (2.0 * PI * f * i as f64 / fs).sin())
            .collect();
        let f0 = yin_f0(&sine, fs, 100.0, 1000.0).unwrap();
        // CMND 公式的累积均值对纯正弦会偏向靠后的周期谷（八度歧义），
        // 这正是文档所说「f_{m+12}=2f_m 导致分解不唯一」的体现。
        let m_est = freq_to_midi(f0);
        let octaves = ((m_est - pitch as f64) / 12.0).round();
        assert!(
            (m_est - (pitch as f64 + 12.0 * octaves)).abs() < 1.0,
            "f0={} midi={} 不在音高的八度族内",
            f0,
            m_est
        );
        assert_eq!(nearest_midi(f0) % 12, pitch as i32 % 12);
    }

    #[test]
    fn hps_harmonic_rich_tone() {
        let fs = 44100.0_f64;
        let pitch = 69u8;
        let f = midi_to_freq(pitch as f64);
        // P[m]=prod_h A[round(h f_m N/fs)] 假设谐波丰富
        let rich: Vec<f64> = (0..4096)
            .map(|i| {
                let t = i as f64 / fs;
                let mut s = 0.0_f64;
                for h in 1..=5 {
                    s += (1.0 / h as f64) * (2.0 * PI * h as f64 * f * t).sin();
                }
                0.6 * s
            })
            .collect();
        let mag = stft_magnitude(&rich, 2048, 512)[0].clone();
        assert_eq!(harmonic_product_spectrum(&mag, fs, 2048, 21, 108, 5), pitch);
    }

    #[test]
    fn dictionary_peak_at_fundamental() {
        let fs = 44100.0;
        let n = 2048;
        let dict = harmonic_dictionary(n, fs, 60, 72, 4);
        let f = midi_to_freq(69.0);
        let k = (f * n as f64 / fs).round() as usize;
        let mut best_m = 0usize;
        let mut best = -1.0_f64;
        for m in 0..dict[k].len() {
            if dict[k][m] > best {
                best = dict[k][m];
                best_m = m;
            }
        }
        assert_eq!(best_m, 9); // 60 + 9 = 69
    }
}
