//! 谐波字典 + 稀疏分解（文档第 2 节）
//! min_{H>=0} sum_{k,t} (A[k,t] - (W H)[k,t])^2 + lambda * sum_t ||h_t||_1
//! 两种数值解：ISTA 近端梯度（平方距离 + L1）与 KL-NMF 乘性更新。

/// W^T W，返回 gram[m][j]
fn gram(dict: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = dict.len();
    let m = if k > 0 { dict[0].len() } else { 0 };
    let mut g = vec![vec![0.0_f64; m]; m];
    for a in 0..m {
        for b in 0..m {
            let mut s = 0.0_f64;
            for row in dict.iter() {
                s += row[a] * row[b];
            }
            g[a][b] = s;
        }
    }
    g
}

/// C[t][m] = sum_k A[k,t] W[k,m]
fn projection(frames: &[Vec<f64>], dict: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = dict.len();
    let m = if k > 0 { dict[0].len() } else { 0 };
    let mut c = Vec::with_capacity(frames.len());
    for a in frames.iter() {
        let mut row = vec![0.0_f64; m];
        for j in 0..m {
            let mut s = 0.0_f64;
            for q in 0..k.min(a.len()) {
                s += a[q] * dict[q][j];
            }
            row[j] = s;
        }
        c.push(row);
    }
    c
}

/// ISTA：H <- soft(H - eta*(G H - C), eta*lambda)，并投影到 H>=0
pub fn ista(frames: &[Vec<f64>], dict: &[Vec<f64>], lambda: f64, iterations: usize) -> Vec<Vec<f64>> {
    let g = gram(dict);
    let c = projection(frames, dict);
    let m = g.len();
    let lipschitz = (0..m)
        .map(|j| (0..m).map(|q| g[j][q].abs()).sum::<f64>())
        .fold(1e-12_f64, f64::max);
    let eta = 1.0 / lipschitz;
    let thr = eta * lambda.max(0.0);
    let mut h = vec![vec![0.0_f64; m]; c.len()];
    let mut grad = vec![0.0_f64; m];
    for _ in 0..iterations.max(1) {
        for t in 0..h.len() {
            for j in 0..m {
                let mut s = 0.0_f64;
                for q in 0..m {
                    s += g[j][q] * h[t][q];
                }
                grad[j] = s - c[t][j];
            }
            for j in 0..m {
                let u = h[t][j] - eta * grad[j];
                h[t][j] = (u - thr).max(0.0);
            }
        }
    }
    h
}

/// KL-NMF 乘性更新（W 固定为谐波字典，只更新 H）
/// H <- H * (W^T (A/(WH))) / (W^T 1)
pub fn nmf_kl(frames: &[Vec<f64>], dict: &[Vec<f64>], iterations: usize) -> Vec<Vec<f64>> {
    let eps = 1e-9;
    let k = dict.len();
    let m = if k > 0 { dict[0].len() } else { 0 };
    let col_sum: Vec<f64> = (0..m)
        .map(|j| (0..k).map(|q| dict[q][j]).sum::<f64>().max(eps))
        .collect();
    let mut h: Vec<Vec<f64>> = vec![vec![0.1_f64; m]; frames.len()];
    for _ in 0..iterations.max(1) {
        for t in 0..h.len() {
            let mut recon = vec![eps; k.min(frames[t].len())];
            for q in 0..recon.len() {
                for j in 0..m {
                    recon[q] += dict[q][j] * h[t][j];
                }
            }
            for j in 0..m {
                let mut num = 0.0_f64;
                for q in 0..recon.len() {
                    num += dict[q][j] * frames[t][q] / recon[q];
                }
                h[t][j] = (h[t][j] * num / col_sum[j]).max(0.0);
            }
        }
    }
    h
}

/// 谐波一致性先验（文档「为什么只能到这一步」那一节的直接修补）
///
/// f_{m+12} = 2 f_m 使字典列不正交：低八度列 m 的二次谐波恰好是
/// 高八度列 m+12 的基频，只靠 ||A-WH||^2 会把能量误判给 m。
/// 这里给 R(E) 补一项「基频存在性」约束：
///   E_h(m,t) = A[round(h f_m N/fs), t] 附近峰值
///   rho_m[t] = E_1 / (sum_h E_h + eps)
///   h'_m,t   = h_m,t * clip(rho_m[t] / rho0, 0, 1)
/// rho0=0 关闭。纯逐帧代数运算，无优化、无模型。
pub fn harmonic_consistency_gate(
    h: &mut [Vec<f64>],
    frames: &[Vec<f64>],
    fs: f64,
    fft_size: usize,
    pitch_lo: u8,
    harmonics: usize,
    rho0: f64,
) {
    if rho0 <= 0.0 || h.is_empty() {
        return;
    }
    let df = fs / fft_size as f64;
    let h_max = harmonics.max(2);
    let m = h[0].len();
    let eps = 1e-12;
    for t in 0..h.len().min(frames.len()) {
        let a = &frames[t];
        for j in 0..m {
            if h[t][j] <= 0.0 {
                continue;
            }
            let f_m = crate::dsp::midi_to_freq(pitch_lo as f64 + j as f64);
            let mut sum = 0.0_f64;
            let mut e1 = 0.0_f64;
            for q in 1..=h_max {
                let k = (q as f64 * f_m / df).round() as usize;
                if k >= a.len() {
                    break;
                }
                let lo = k.saturating_sub(1);
                let hi = (k + 2).min(a.len());
                let mut peak = 0.0_f64;
                for kk in lo..hi {
                    peak = peak.max(a[kk]);
                }
                if q == 1 {
                    e1 = peak;
                }
                sum += peak;
            }
            let rho = e1 / (sum + eps);
            let g = (rho / rho0).max(0.0).min(1.0);
            h[t][j] *= g;
        }
    }
}

/// 每帧相对稀疏先验：只保留不低于「该帧最大激活 × kappa」的列。
/// 等价于对 h_t 加 L0 型约束，避免归一化后大量弱列同时越过低阈值。
pub fn frame_sparsity(h: &mut [Vec<f64>], kappa: f64) {
    if kappa <= 0.0 {
        return;
    }
    for row in h.iter_mut() {
        let mx = row.iter().fold(0.0_f64, |a, &v| a.max(v));
        if mx > 0.0 {
            let cut = kappa * mx;
            for v in row.iter_mut() {
                if *v < cut {
                    *v = 0.0;
                }
            }
        }
    }
}

/// L0 稀疏先验的欧氏投影：每帧只保留最大的 k 个激活，其余置 0。
/// 对应 R(E) 中「每时刻同时发声的音数有上界」，直接抑制字典列非正交时
/// 把一份能量摊薄到一串相邻半音上的解。
pub fn top_k_sparsity(h: &mut [Vec<f64>], k: usize) {
    if k == 0 {
        return;
    }
    for row in h.iter_mut() {
        let mut idx: Vec<usize> = (0..row.len()).filter(|&j| row[j] > 0.0).collect();
        if idx.len() <= k {
            continue;
        }
        idx.sort_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        for &j in &idx[k..] {
            row[j] = 0.0;
        }
    }
}

/// 半音轴非极大抑制（1D NMS），针对「字典列在频率上重叠」而非八度歧义。
///
/// 低音区半音间隔可小于 STFT 分辨率 df=fs/N，相邻半音的字典列高度相关，
/// ISTA 会把一份能量摊薄成一串连续半音。这里只保留半音轴上的局部极大：
///   h'_m,t = h_m,t * 1[ h_m,t = max_{|q-m|<=r} h_q,t ]
/// r=0 关闭。取值相同时保留较小索引，保证确定性。
pub fn semitone_nms(h: &mut [Vec<f64>], radius: usize) {
    if radius == 0 {
        return;
    }
    for row in h.iter_mut() {
        let mut keep = vec![true; row.len()];
        for j in 0..row.len() {
            if row[j] <= 0.0 {
                continue;
            }
            let lo = j.saturating_sub(radius);
            let hi = (j + radius + 1).min(row.len());
            for q in lo..hi {
                if q != j && (row[q] > row[j] || (row[q] == row[j] && q < j)) {
                    keep[j] = false;
                    break;
                }
            }
        }
        for j in 0..row.len() {
            if !keep[j] {
                row[j] = 0.0;
            }
        }
    }
}

/// 全局最大归一化到 [0,1]，供滞回阈值使用
pub fn normalize(h: &mut [Vec<f64>]) {
    let max = h
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |a, &v| a.max(v));
    if max > 0.0 {
        for row in h.iter_mut() {
            for v in row.iter_mut() {
                *v /= max;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_single_column() {
        // 单列字典 + 单帧：A = 3*W，应恢复 H ~ 3
        let dict = vec![vec![1.0], vec![0.0]];
        let frames = vec![vec![3.0, 0.0]];
        let h = ista(&frames, &dict, 0.0, 200);
        assert!((h[0][0] - 3.0).abs() < 1e-6, "got {}", h[0][0]);
    }

    #[test]
    fn l1_shrinks_small_activation() {
        let dict = vec![vec![1.0], vec![0.0]];
        let frames = vec![vec![0.2, 0.0]];
        let h = ista(&frames, &dict, 0.5, 200);
        assert_eq!(h[0][0], 0.0);
    }

    #[test]
    fn nmf_is_nonnegative() {
        let dict = vec![vec![0.8], vec![0.6]];
        let frames = vec![vec![0.8, 0.6]];
        let h = nmf_kl(&frames, &dict, 30);
        assert!(h[0][0] >= 0.0);
    }

    #[test]
    fn gate_kills_column_without_fundamental() {
        // 单帧谱：只在 2*f_60 处有能量，f_60 处为 0
        // 低八度列 (j=0, pitch 60) 的 rho≈0 应被压掉；
        // 高八度列 (j=12, pitch 72) 的基频恰在此处，rho≈1 应保留
        let fs = 44100.0;
        let n = 2048;
        let df = fs / n as f64;
        let f60 = crate::dsp::midi_to_freq(60.0);
        let mut a = vec![0.0_f64; n / 2 + 1];
        let k2 = (2.0 * f60 / df).round() as usize;
        a[k2] = 1.0;
        let frames = vec![a];
        let mut h = vec![vec![0.8; 13]];
        harmonic_consistency_gate(&mut h, &frames, fs, n, 60, 4, 0.15);
        assert!(h[0][0] < 0.01, "无基频证据的列应被抑制, got {}", h[0][0]);
        assert!(h[0][12] > 0.7, "有基频证据的列应保留, got {}", h[0][12]);
    }

    #[test]
    fn frame_sparsity_cuts_weak_columns() {
        let mut h = vec![vec![1.0, 0.05, 0.5], vec![0.0, 0.0, 0.0]];
        frame_sparsity(&mut h, 0.2);
        assert_eq!(h[0], vec![1.0, 0.0, 0.5]);
        assert_eq!(h[1], vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn nms_collapses_adjacent_semitones() {
        // 一串相邻半音的摊薄激活塌缩成两个相距 >1 半音的峰
        let mut h = vec![vec![0.2, 0.5, 0.9, 0.7, 0.1, 0.8, 0.3]];
        semitone_nms(&mut h, 1);
        assert_eq!(h[0], vec![0.0, 0.0, 0.9, 0.0, 0.0, 0.8, 0.0]);
    }

    #[test]
    fn top_k_keeps_strongest_only() {
        let mut h = vec![vec![0.9, 0.4, 0.6, 0.2, 0.1]];
        top_k_sparsity(&mut h, 2);
        assert_eq!(h[0], vec![0.9, 0.0, 0.6, 0.0, 0.0]);
        let mut short = vec![vec![0.5, 0.3]];
        top_k_sparsity(&mut short, 5);
        assert_eq!(short[0], vec![0.5, 0.3]);
    }
}
