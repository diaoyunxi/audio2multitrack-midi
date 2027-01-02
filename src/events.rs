//! 事件化：谱通量起音、滞回二值化、力度、时值转 tick（文档第 4 节）

use crate::dsp::bin_to_pitch;

#[derive(Clone, Debug)]
pub struct NoteEvent {
    pub pitch: u8,
    pub velocity: u8,
    pub t_on: usize,
    pub t_off: usize,
    pub tick_on: u64,
    pub tick_off: u64,
    /// L_i，对数能量（dB），用于音色/调试
    pub level: f64,
}

pub struct EventParams {
    pub theta_hi: f64,
    pub theta_lo: f64,
    pub hop: usize,
    pub fs: f64,
    pub bpm: f64,
    pub ppq: u32,
    pub pitch_lo: u8,
    pub bins_per_semitone: usize,
    pub l_ref: f64,
    pub l_max: f64,
    pub min_frames: usize,
    pub require_onset: bool,
    /// --require-onset 时允许事件起点与起音峰相差的帧数
    pub onset_tolerance: usize,
    /// L_ref/L_max 改由事件能量分位数自动估计
    pub auto_level: bool,
    /// 力度下限（文档 clip 下界 1 的工程化可配版本）
    pub vel_floor: u8,
}

/// O[t] = sum_b max(0, log B[b,t] - log B[b,t-1])
pub fn spectral_flux(grid: &[Vec<f64>]) -> Vec<f64> {
    let eps = 1e-9;
    let mut o = vec![0.0_f64; grid.len()];
    for t in 1..grid.len() {
        let mut s = 0.0_f64;
        for b in 0..grid[t].len() {
            let d = (grid[t][b] + eps).ln() - (grid[t - 1][b] + eps).ln();
            if d > 0.0 {
                s += d;
            }
        }
        o[t] = s;
    }
    o
}

/// tau_i = { t : O[t] 局部极大 且 O[t] > gamma }
pub fn onsets(flux: &[f64], gamma: f64) -> Vec<usize> {
    local_peaks(flux, &vec![gamma; flux.len()], 0)
}

/// 平滑后的谱通量：先对 B 做时间维 3 点加权平滑，再套文档 O[t] 公式，
/// 并用相对下限 floor 代替固定 eps，避免 log 域把微小波动放大成伪起音。
///   B~[b,t] = (B[b,t-1] + 2 B[b,t] + B[b,t+1]) / 4
///   O[t]    = sum_b max(0, log(B~[b,t]+floor) - log(B~[b,t-1]+floor))
pub fn smoothed_flux(grid: &[Vec<f64>]) -> Vec<f64> {
    if grid.is_empty() {
        return Vec::new();
    }
    let nb = grid[0].len();
    let t_max = grid.len();
    let floor = 1e-4_f64;
    let mut sm: Vec<Vec<f64>> = Vec::with_capacity(t_max);
    for t in 0..t_max {
        let p = if t > 0 { &grid[t - 1] } else { &grid[t] };
        let q = if t + 1 < t_max { &grid[t + 1] } else { &grid[t] };
        let mut row = Vec::with_capacity(nb);
        for b in 0..nb {
            row.push((p[b] + 2.0 * grid[t][b] + q[b]) / 4.0);
        }
        sm.push(row);
    }
    let mut o = vec![0.0_f64; t_max];
    for t in 1..t_max {
        let mut s = 0.0_f64;
        for b in 0..nb {
            let d = (sm[t][b] + floor).ln() - (sm[t - 1][b] + floor).ln();
            if d > 0.0 {
                s += d;
            }
        }
        o[t] = s;
    }
    o
}

/// 自适应阈值 + 最小峰间距的起音检测。
///   mu_t, sigma_t = O 在长度 window 的局部窗口内的均值/标准差
///   thr_t         = max(gamma, mu_t + c * sigma_t)
/// 候选为局部极大且 O[t] > thr_t，再按 O 降序贪心选取、跳过间距 < min_gap 的峰。
pub fn adaptive_onsets(
    flux: &[f64],
    gamma: f64,
    c: f64,
    window: usize,
    min_gap: usize,
) -> Vec<usize> {
    let w = window.max(3);
    let half = w / 2;
    let mut thr = vec![gamma; flux.len()];
    for t in 0..flux.len() {
        let lo = t.saturating_sub(half);
        let hi = (t + half + 1).min(flux.len());
        let n = (hi - lo) as f64;
        if n <= 0.0 {
            continue;
        }
        let mu = flux[lo..hi].iter().sum::<f64>() / n;
        let var = flux[lo..hi].iter().map(|&v| (v - mu) * (v - mu)).sum::<f64>() / n;
        thr[t] = gamma.max(mu + c * var.sqrt());
    }
    local_peaks(flux, &thr, min_gap)
}

fn local_peaks(flux: &[f64], thr: &[f64], min_gap: usize) -> Vec<usize> {
    let mut cand: Vec<usize> = (1..flux.len().saturating_sub(1))
        .filter(|&t| {
            flux[t] > thr[t] && flux[t] >= flux[t - 1] && flux[t] > flux[t + 1]
        })
        .collect();
    // 同一次攻击只保留最强峰
    cand.sort_by(|&a, &b| flux[b].partial_cmp(&flux[a]).unwrap_or(std::cmp::Ordering::Equal)
        .then(a.cmp(&b)));
    let mut picked: Vec<usize> = Vec::new();
    for t in cand {
        if picked.iter().all(|&u| u.abs_diff(t) >= min_gap.max(1)) {
            picked.push(t);
        }
    }
    picked.sort_unstable();
    picked
}

/// 滞回二值化：a_m[t] = 1[h>theta_hi] or (a_m[t-1] and 1[h>theta_lo])
/// 返回 a[t][m]
pub fn hysteresis(h: &[Vec<f64>], theta_hi: f64, theta_lo: f64) -> Vec<Vec<bool>> {
    let mut a: Vec<Vec<bool>> = Vec::with_capacity(h.len());
    let mut prev: Vec<bool> = Vec::new();
    for row in h.iter() {
        if prev.is_empty() {
            prev = vec![false; row.len()];
        }
        let mut cur = vec![false; row.len()];
        for m in 0..row.len() {
            cur[m] = row[m] > theta_hi || (prev[m] && row[m] > theta_lo);
        }
        a.push(cur.clone());
        prev = cur;
    }
    a
}

/// L_i = 20 log10( sqrt( (1/|N|) sum_{b in N(m_i)} B[b,tau_i]^2 ) + eps )
pub fn velocity_level(grid: &[Vec<f64>], t: usize, pitch: u8, p: &EventParams) -> f64 {
    if grid.is_empty() {
        return p.l_ref;
    }
    let t = t.min(grid.len() - 1);
    let bps = p.bins_per_semitone.max(1);
    let center = (pitch as usize).saturating_sub(p.pitch_lo as usize) * bps;
    let lo = center.saturating_sub(bps);
    let hi = (center + 2 * bps).min(grid[t].len());
    let mut acc = 0.0_f64;
    let mut n = 0usize;
    for b in lo..hi {
        acc += grid[t][b] * grid[t][b];
        n += 1;
    }
    if n == 0 {
        return p.l_ref;
    }
    20.0 * ((acc / n as f64).sqrt() + 1e-9).log10()
}

#[inline]
pub fn frame_to_tick(t: usize, hop: usize, fs: f64, bpm: f64, ppq: u32) -> u64 {
    let secs = t as f64 * hop as f64 / fs;
    (secs * ppq as f64 * bpm / 60.0).round().max(0.0) as u64
}

struct RawNote {
    t_on: usize,
    t_off: usize,
    pitch: u8,
    level: f64,
}

/// 分位数（线性插值），输入会被内部排序
fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let x = q.max(0.0).min(1.0) * (sorted.len() - 1) as f64;
    let lo = x.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (x - lo as f64)
}

/// 由滞回激活生成音符事件（起止、力度、tick）
/// 力度映射仍为文档的线性式 v = clip(127*(L-L_ref)/(L_max-L_ref), floor, 127)，
/// 只是 L_ref/L_max 可选由本次事件能量的 5%/95% 分位数估计，避免全局常数把弱音压成 1。
pub fn build_events(
    h: &[Vec<f64>],
    grid: &[Vec<f64>],
    onset_set: &[usize],
    p: &EventParams,
) -> Vec<NoteEvent> {
    let a = hysteresis(h, p.theta_hi, p.theta_lo);
    let t_count = a.len();
    let m_count = if t_count > 0 { a[0].len() } else { 0 };
    let mut raws: Vec<RawNote> = Vec::new();

    for m in 0..m_count {
        // H 的列来自谐波字典，按半音排列（与音高格 bps 无关）
        let pitch = p.pitch_lo as f64 + m as f64;
        let pitch_u8 = pitch.round().max(0.0).min(127.0) as u8;
        let mut open: Option<usize> = None;
        for t in 0..t_count {
            let on = a[t][m];
            if on && open.is_none() {
                open = Some(t);
            } else if !on && open.is_some() {
                let t_on = open.unwrap();
                let t_off = t;
                if t_off - t_on >= p.min_frames.max(1) {
                    collect_note(&mut raws, t_on, t_off, pitch_u8, grid, onset_set, p);
                }
                open = None;
            }
        }
        if let Some(t_on) = open {
            let t_off = t_count;
            if t_off - t_on >= p.min_frames.max(1) {
                collect_note(&mut raws, t_on, t_off, pitch_u8, grid, onset_set, p);
            }
        }
    }

    let mut levels: Vec<f64> = raws.iter().map(|r| r.level).collect();
    levels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (l_ref, l_max) = if p.auto_level && !levels.is_empty() {
        let lo = quantile(&levels, 0.05);
        let hi = quantile(&levels, 0.95);
        (lo, (hi - lo).max(1e-6) + lo)
    } else {
        (p.l_ref, p.l_max)
    };
    let span = (l_max - l_ref).max(1e-9);
    let floor = (p.vel_floor.max(1) as f64).min(127.0);

    let mut events: Vec<NoteEvent> = Vec::with_capacity(raws.len());
    for r in raws {
        let v = (127.0 * (r.level - l_ref) / span).round().max(floor).min(127.0) as u8;
        let tick_on = frame_to_tick(r.t_on, p.hop, p.fs, p.bpm, p.ppq);
        events.push(NoteEvent {
            pitch: r.pitch,
            velocity: v,
            t_on: r.t_on,
            t_off: r.t_off,
            tick_on,
            tick_off: frame_to_tick(r.t_off, p.hop, p.fs, p.bpm, p.ppq).max(tick_on + 1),
            level: r.level,
        });
    }
    events.sort_by_key(|e| (e.tick_on, e.pitch));
    events
}

fn collect_note(
    raws: &mut Vec<RawNote>,
    t_on: usize,
    t_off: usize,
    pitch: u8,
    grid: &[Vec<f64>],
    onset_set: &[usize],
    p: &EventParams,
) {
    if p.require_onset {
        // 判定窗口取 [t_on - tol, t_on + tol]。自适应起音做了最小峰间距约束，
        // 真实起音峰可能比事件起点早若干帧，固定 ±2 会误杀事件。
        let near = onset_set
            .iter()
            .any(|&o| o.abs_diff(t_on) <= p.onset_tolerance);
        if !near {
            return;
        }
    }
    let level = velocity_level(grid, t_on.min(grid.len().saturating_sub(1)), pitch, p);
    raws.push(RawNote { t_on, t_off, pitch, level });
}

/// 事件级谐波一致性校验（文档第 0 节 lambda*R(E) 直接作用在事件集上）
///
/// 帧级 gate 是软衰减，经滞回二值化后弱帧仍可能串成事件。这里对每个
/// 候选事件在其整个持续期上重新估计基频占比：
///   rho(e) = mean_t E_1(m,t) / (sum_h mean_t E_h(m,t) + eps)
/// rho(e) < rho0 的事件直接剔除（无基频证据，属分解残差/误激活）。
/// 返回被剔除的事件数。
pub fn filter_by_harmonic_consistency(
    events: &mut Vec<NoteEvent>,
    frames: &[Vec<f64>],
    fs: f64,
    fft_size: usize,
    harmonics: usize,
    rho0: f64,
) -> usize {
    if rho0 <= 0.0 || events.is_empty() || frames.is_empty() {
        return 0;
    }
    let df = fs / fft_size as f64;
    let h_max = harmonics.max(2);
    let eps = 1e-12;
    let before = events.len();
    events.retain(|e| {
        let f_m = crate::dsp::midi_to_freq(e.pitch as f64);
        let t0 = e.t_on.min(frames.len() - 1);
        let t1 = e.t_off.min(frames.len()).max(t0 + 1);
        let mut e_h = vec![0.0_f64; h_max + 1];
        let mut used = 0usize;
        for t in t0..t1 {
            let a = &frames[t];
            for h in 1..=h_max {
                let k = (h as f64 * f_m / df).round() as usize;
                if k >= a.len() {
                    break;
                }
                let lo = k.saturating_sub(1);
                let hi = (k + 2).min(a.len());
                let mut peak = 0.0_f64;
                for kk in lo..hi {
                    peak = peak.max(a[kk]);
                }
                e_h[h] += peak;
            }
            used += 1;
        }
        if used == 0 {
            return false;
        }
        for h in 1..=h_max {
            e_h[h] /= used as f64;
        }
        let sum: f64 = (1..=h_max).map(|h| e_h[h]).sum();
        e_h[1] / (sum + eps) >= rho0
    });
    before - events.len()
}

/// 调试用：音高格 bin 的音高
#[allow(dead_code)]
pub fn grid_pitch(b: usize, pitch_lo: u8, bps: usize) -> f64 {
    bin_to_pitch(b, pitch_lo, bps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> EventParams {
        EventParams {
            theta_hi: 0.5,
            theta_lo: 0.3,
            hop: 256,
            fs: 44100.0,
            bpm: 120.0,
            ppq: 480,
            pitch_lo: 60,
            bins_per_semitone: 1,
            l_ref: -60.0,
            l_max: 0.0,
            min_frames: 2,
            require_onset: false,
            onset_tolerance: 6,
            auto_level: false,
            vel_floor: 1,
        }
    }

    #[test]
    fn flux_detects_attack() {
        let grid = vec![vec![0.01; 4], vec![0.01; 4], vec![1.0; 4], vec![1.0; 4]];
        let f = spectral_flux(&grid);
        assert!(f[2] > f[1]);
        assert_eq!(onsets(&f, 1.0), vec![2]);
    }

    #[test]
    fn hysteresis_avoids_flapping() {
        let h = vec![
            vec![0.9], vec![0.4], vec![0.45], vec![0.2], vec![0.9],
        ];
        let a = hysteresis(&h, 0.5, 0.3);
        assert_eq!(a.iter().map(|r| r[0]).collect::<Vec<_>>(), vec![true, true, true, false, true]);
    }

    #[test]
    fn tick_conversion() {
        // 120 BPM, PPQ 480: 1 秒 = 960 ticks
        let tick = frame_to_tick(44100 / 256, 256, 44100.0, 120.0, 480);
        assert!((tick as i64 - 960).abs() <= 2, "tick={}", tick);
    }

    #[test]
    fn velocity_clips() {
        let grid = vec![vec![0.0; 4], vec![0.0; 4]];
        let l = velocity_level(&grid, 0, 60, &params());
        assert!(l < -100.0);
    }

    #[test]
    fn adaptive_onsets_rejects_dense_noise_peaks() {
        // 缓慢起伏的噪声 + 一个真起音
        let mut f = vec![0.0_f64; 100];
        for t in 0..100 {
            f[t] = 1.0 + 0.05 * ((t as f64 * 1.7).sin() + (t as f64 * 0.9).cos());
        }
        f[50] = 6.0;
        // 低固定阈值会把每个噪声局部极大都当成起音
        let fixed = onsets(&f, 0.9);
        let adapt = adaptive_onsets(&f, 0.0, 1.6, 20, 6);
        assert!(adapt.len() < fixed.len(), "自适应应更少: {} vs {}", adapt.len(), fixed.len());
        assert!(adapt.iter().any(|&t| t.abs_diff(50) <= 2), "应检出真起音");
    }

    #[test]
    fn auto_level_spreads_velocity() {
        // 5 帧滞回激活，音高格能量差异大；auto_level 应让力度不再全挤到下界
        let h = vec![vec![0.9; 1]; 5];
        let mut grid = vec![vec![0.0_f64; 3]; 5];
        for t in 0..5 {
            grid[t][1] = 0.9;
        }
        let mut p = params();
        p.auto_level = true;
        p.vel_floor = 20;
        let e = build_events(&h, &grid, &[], &p);
        assert_eq!(e.len(), 1);
        assert!(e[0].velocity >= 20, "velocity={}", e[0].velocity);
    }

    #[test]
    fn event_filter_removes_no_fundamental_event() {
        let fs = 44100.0_f64;
        let n = 2048usize;
        let df = fs / n as f64;
        let f60 = crate::dsp::midi_to_freq(60.0);
        let mut a = vec![0.0_f64; n / 2 + 1];
        // 只在 2*f60 有能量：pitch 60 的事件无基频证据，pitch 72 的有
        let k2 = (2.0 * f60 / df).round() as usize;
        a[k2] = 1.0;
        let frames = vec![a; 5];
        let mk = |p: u8| NoteEvent {
            pitch: p, velocity: 100, t_on: 0, t_off: 5,
            tick_on: 0, tick_off: 10, level: 0.0,
        };
        let mut evs = vec![mk(60), mk(72)];
        let dropped = filter_by_harmonic_consistency(&mut evs, &frames, fs, n, 4, 0.15);
        assert_eq!(dropped, 1);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].pitch, 72);
    }

    #[test]
    fn quantile_interpolates() {
        let v = vec![0.0, 10.0, 20.0, 30.0];
        assert!((quantile(&v, 0.5) - 15.0).abs() < 1e-9);
        assert_eq!(quantile(&v, 0.0), 0.0);
        assert_eq!(quantile(&v, 1.0), 30.0);
    }
}
