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
    let mut v = Vec::new();
    for t in 1..flux.len().saturating_sub(1) {
        if flux[t] > gamma
            && flux[t] >= flux[t - 1]
            && flux[t] > flux[t + 1]
        {
            v.push(t);
        }
    }
    v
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

/// 由滞回激活生成音符事件（起止、力度、tick）
pub fn build_events(
    h: &[Vec<f64>],
    grid: &[Vec<f64>],
    onset_set: &[usize],
    p: &EventParams,
) -> Vec<NoteEvent> {
    let a = hysteresis(h, p.theta_hi, p.theta_lo);
    let t_count = a.len();
    let m_count = if t_count > 0 { a[0].len() } else { 0 };
    let mut events: Vec<NoteEvent> = Vec::new();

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
                    push_event(&mut events, t_on, t_off, pitch_u8, grid, onset_set, p);
                }
                open = None;
            }
        }
        if let Some(t_on) = open {
            let t_off = t_count;
            if t_off - t_on >= p.min_frames.max(1) {
                push_event(&mut events, t_on, t_off, pitch_u8, grid, onset_set, p);
            }
        }
    }
    events.sort_by_key(|e| (e.tick_on, e.pitch));
    events
}

fn push_event(
    events: &mut Vec<NoteEvent>,
    t_on: usize,
    t_off: usize,
    pitch: u8,
    grid: &[Vec<f64>],
    onset_set: &[usize],
    p: &EventParams,
) {
    if p.require_onset {
        let near = onset_set.iter().any(|&o| o.abs_diff(t_on) <= 2);
        if !near {
            return;
        }
    }
    let level = velocity_level(grid, t_on.min(grid.len().saturating_sub(1)), pitch, p);
    let span = (p.l_max - p.l_ref).max(1e-9);
    let v = (127.0 * (level - p.l_ref) / span).round().max(1.0).min(127.0) as u8;
    events.push(NoteEvent {
        pitch,
        velocity: v,
        t_on,
        t_off,
        tick_on: frame_to_tick(t_on, p.hop, p.fs, p.bpm, p.ppq),
        tick_off: frame_to_tick(t_off, p.hop, p.fs, p.bpm, p.ppq).max(
            frame_to_tick(t_on, p.hop, p.fs, p.bpm, p.ppq) + 1,
        ),
        level,
    });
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
}
