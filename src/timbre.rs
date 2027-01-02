//! 按音色分轨：谱包络特征 + 确定性 k-means（纯数学，无模型、无训练数据）
//!
//! 文档只给到「音高/事件」层，没有音色模型。这里把音色定义为
//! 谐波能量分布 phi(e) 的 6 维数学特征，再对特征做无监督聚类；
//! 每个簇 = 一条 MIDI 轨道。这不等于乐器识别，只是谱包络分群。

use crate::dsp::midi_to_freq;
use crate::events::NoteEvent;

pub const DIM: usize = 6;

pub struct TimbreConfig {
    pub harmonics: usize,
    pub fft_size: usize,
    pub fs: f64,
    pub pitch_lo: u8,
    pub bins_per_semitone: usize,
    pub clusters: usize,
}

/// 6 维音色特征（全部由「该音自身的谐波峰集合」计算，不含绝对音高）：
/// 0 基频占比 r1            1 奇次谐波占比 r_odd   2 谐波衰减指数 beta
/// 3 谐波阶数重心 cen        4 谐波包络平坦度 flat   5 起音陡度
///
/// 旧版用整帧全谱算质心/平坦度，会被同时响的其他音污染，且质心带绝对
/// 音高信息，导致 k-means 实际按音区而非按音色分群。改用 alpha_h 后，
/// 特征完全由谐波包络形状决定，才是文档 phi(e) 的含义。
pub fn extract_features(
    events: &[NoteEvent],
    frames: &[Vec<f64>],
    grid: &[Vec<f64>],
    cfg: &TimbreConfig,
) -> Vec<[f64; DIM]> {
    let h_max = cfg.harmonics.max(2);
    let df = cfg.fs / cfg.fft_size as f64;
    let k_bins = cfg.fft_size / 2 + 1;
    let eps = 1e-12;
    let bps = cfg.bins_per_semitone.max(1);

    let mut out = Vec::with_capacity(events.len());
    for e in events.iter() {
        let f_m = midi_to_freq(e.pitch as f64);
        let mut alpha = vec![0.0_f64; h_max + 1];
        let mut frames_used = 0usize;

        let t0 = e.t_on.min(frames.len().saturating_sub(1));
        let t1 = e.t_off.min(frames.len());
        for t in t0..t1.max(t0 + 1).min(frames.len()) {
            let a = &frames[t];
            for h in 1..=h_max {
                let k = (h as f64 * f_m / df).round() as usize;
                if k < a.len().min(k_bins) {
                    // 谐波峰附近取最大值，抗频偏
                    let lo = k.saturating_sub(1);
                    let hi = (k + 2).min(a.len());
                    let mut peak = 0.0_f64;
                    for q in lo..hi {
                        peak = peak.max(a[q]);
                    }
                    alpha[h] += peak;
                }
            }
            frames_used += 1;
        }
        if frames_used > 0 {
            for h in 1..=h_max {
                alpha[h] /= frames_used as f64;
            }
        }
        let total: f64 = (1..=h_max).map(|h| alpha[h]).sum::<f64>() + eps;
        let odd: f64 = (1..=h_max).filter(|h| h % 2 == 1).map(|h| alpha[h]).sum();
        let upper: f64 = (2..=h_max).map(|h| alpha[h]).sum();
        let r1 = alpha[1] / total;
        let r_odd = odd / total;
        let beta = (-(upper / (alpha[1] + eps)).ln() / 2.0_f64.ln()).max(-4.0).min(8.0);
        // 谐波阶数重心：只依赖包络形状，与 f_m 无关
        let cen = (1..=h_max)
            .map(|h| h as f64 * alpha[h])
            .sum::<f64>()
            / (h_max as f64 * total);
        // 谐波包络平坦度：几何均值 / 算术均值
        let log_mean = (1..=h_max).map(|h| (alpha[h] + eps).ln()).sum::<f64>() / h_max as f64;
        let ari = total / h_max as f64 + eps;
        let flat = (log_mean.exp() / ari).max(0.0).min(1.0);
        // 起音陡度：音高格邻域在起音前后的变化
        let center = (e.pitch as usize).saturating_sub(cfg.pitch_lo as usize) * bps;
        let mut attack = 0.0_f64;
        if !grid.is_empty() && center < grid[0].len() {
            let after = (e.t_on + 1).min(grid.len() - 1);
            let before = e.t_on.saturating_sub(1);
            attack = grid[after][center] - grid[before][center];
        }
        out.push([r1, r_odd, beta, cen, flat, attack.max(-1.0).min(1.0)]);
    }
    out
}

/// z-score 标准化；标准差为 0 的维度置 0
pub fn standardize(feats: &mut Vec<[f64; DIM]>) {
    if feats.is_empty() {
        return;
    }
    let n = feats.len() as f64;
    let mut mean = [0.0_f64; DIM];
    let mut sd = [0.0_f64; DIM];
    let mut is_const = [false; DIM];
    for f in feats.iter() {
        for d in 0..DIM {
            mean[d] += f[d];
        }
    }
    for d in 0..DIM {
        mean[d] /= n;
    }
    for f in feats.iter() {
        for d in 0..DIM {
            sd[d] += (f[d] - mean[d]) * (f[d] - mean[d]);
        }
    }
    for d in 0..DIM {
        sd[d] = (sd[d] / n).sqrt();
        if sd[d] < 1e-9 {
            sd[d] = 1.0;
            is_const[d] = true;
        }
    }
    for f in feats.iter_mut() {
        for d in 0..DIM {
            f[d] = if is_const[d] { 0.0 } else { (f[d] - mean[d]) / sd[d] };
        }
    }
}

fn dist2(a: &[f64; DIM], b: &[f64; DIM]) -> f64 {
    let mut s = 0.0_f64;
    for d in 0..DIM {
        let q = a[d] - b[d];
        s += q * q;
    }
    s
}

/// 确定性 k-means：按第 0 维排序等距取初始中心，固定迭代；空簇保持原中心
pub fn kmeans(feats: &[[f64; DIM]], k: usize, iterations: usize) -> (Vec<usize>, Vec<[f64; DIM]>) {
    let k = k.max(1).min(feats.len().max(1));
    if feats.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..feats.len()).collect();
    order.sort_by(|&a, &b| feats[a][0].partial_cmp(&feats[b][0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut centers: Vec<[f64; DIM]> = Vec::with_capacity(k);
    for i in 0..k {
        let idx = ((i as f64 * (order.len() - 1) as f64) / (k.max(2) - 1).max(1) as f64).round() as usize;
        centers.push(feats[order[idx.min(order.len() - 1)]]);
    }
    let mut assign = vec![0usize; feats.len()];
    for _ in 0..iterations.max(1) {
        let mut changed = false;
        for (i, f) in feats.iter().enumerate() {
            let mut best = 0usize;
            let mut bd = f64::INFINITY;
            for (c, cc) in centers.iter().enumerate() {
                let d = dist2(f, cc);
                if d < bd {
                    bd = d;
                    best = c;
                }
            }
            if assign[i] != best {
                changed = true;
                assign[i] = best;
            }
        }
        let mut sums = vec![[0.0_f64; DIM]; k];
        let mut counts = vec![0usize; k];
        for (i, f) in feats.iter().enumerate() {
            let c = assign[i];
            counts[c] += 1;
            for d in 0..DIM {
                sums[c][d] += f[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for d in 0..DIM {
                    centers[c][d] = sums[c][d] / counts[c] as f64;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (assign, centers)
}

/// 由簇中心的标准化特征给出可读音色标签与 GM program（启发式，不是乐器识别）
/// 判断依据全部是「谐波包络形状」的 z 值：r1 / r_odd / beta / 阶数重心。
pub fn describe(center: &[f64; DIM]) -> (&'static str, u8) {
    let r1 = center[0];
    let odd = center[1];
    let beta = center[2];
    let cen = center[3];
    if odd > 0.45 {
        ("hollow / odd-harmonic", 73) // Flute
    } else if beta > 0.35 || cen > 0.45 {
        ("bright / harmonic-rich", 81) // Lead 1 (square)
    } else if r1 > 0.25 || beta < -0.35 {
        ("warm / fundamental-heavy", 41) // Viola
    } else {
        ("balanced", 0) // Acoustic Grand Piano
    }
}

/// 一步完成：特征提取 -> 标准化 -> 聚类
pub fn assign_tracks(
    events: &[NoteEvent],
    frames: &[Vec<f64>],
    grid: &[Vec<f64>],
    cfg: &TimbreConfig,
) -> (Vec<usize>, Vec<[f64; DIM]>) {
    let mut feats = extract_features(events, frames, grid, cfg);
    standardize(&mut feats);
    kmeans(&feats, cfg.clusters, 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmeans_separates_two_clusters() {
        let f = vec![
            [0.0; 6], [0.1; 6], [0.2; 6],
            [9.0; 6], [9.1; 6], [9.2; 6],
        ];
        let (a, c) = kmeans(&f, 2, 20);
        assert_eq!(c.len(), 2);
        assert_eq!(a[0], a[1]);
        assert_eq!(a[1], a[2]);
        assert_eq!(a[3], a[4]);
        assert_ne!(a[0], a[3]);
    }

    #[test]
    fn standardize_unit_variance() {
        let mut f = vec![[1.0, 10.0, 0.0, 0.0, 0.0, 0.0], [3.0, 20.0, 0.0, 0.0, 0.0, 0.0]];
        standardize(&mut f);
        assert!((f[0][0] + 1.0).abs() < 1e-9);
        assert!((f[1][0] - 1.0).abs() < 1e-9);
        assert_eq!(f[0][2], 0.0);
    }

    #[test]
    fn features_are_pitch_invariant() {
        // 相同谐波包络、不同音高，前 5 维（不含起音陡度）应一致
        let fs = 44100.0_f64;
        let n = 2048usize;
        let df = fs / n as f64;
        let amps = [1.0_f64, 0.5, 0.33, 0.25, 0.2, 0.17];
        let make = |pitch: u8| {
            let f = midi_to_freq(pitch as f64);
            let mut a = vec![0.0_f64; n / 2 + 1];
            for (i, &amp) in amps.iter().enumerate() {
                let k = ((i + 1) as f64 * f / df).round() as usize;
                if k < a.len() {
                    a[k] = amp;
                }
            }
            vec![a]
        };
        let ev = |pitch: u8| crate::events::NoteEvent {
            pitch,
            velocity: 100,
            t_on: 0,
            t_off: 1,
            tick_on: 0,
            tick_off: 1,
            level: 0.0,
        };
        let cfg = TimbreConfig {
            harmonics: 6,
            fft_size: n,
            fs,
            pitch_lo: 21,
            bins_per_semitone: 1,
            clusters: 3,
        };
        let a = extract_features(&[ev(60)], &make(60), &[], &cfg);
        let b = extract_features(&[ev(67)], &make(67), &[], &cfg);
        for d in 0..5 {
            assert!(
                (a[0][d] - b[0][d]).abs() < 0.08,
                "dim {} 不应随音高变化: {} vs {}",
                d,
                a[0][d],
                b[0][d]
            );
        }
    }
}
