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
}
