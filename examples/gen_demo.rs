//! 合成示例音频：三种"音色"的复音叠加，用于无外部素材端到端验证。
//! cargo run --example gen_demo -- demo.wav

use audio2multitrack_midi::wav;
use std::f64::consts::PI;

const FS: u32 = 44100;
const DUR: f64 = 6.0;

#[derive(Clone, Copy)]
enum Timbre {
    Warm,   // 基频主导，alpha_h = h^-2
    Odd,    // 奇次谐波为主，近似方波
    Bright, // 泛音衰减慢，alpha_h = h^-0.5
}

fn alpha(t: Timbre, h: usize) -> f64 {
    let x = h as f64;
    match t {
        Timbre::Warm => 1.0 / (x * x),
        Timbre::Odd => {
            if h % 2 == 1 { 1.0 / x } else { 0.0 }
        }
        Timbre::Bright => 1.0 / x.sqrt(),
    }
}

fn env(t: f64, start: f64, dur: f64) -> f64 {
    let u = t - start;
    if u < 0.0 || u > dur {
        return 0.0;
    }
    let a = 0.012_f64;
    let r = 0.18_f64;
    if u < a {
        u / a
    } else if u > dur - r {
        (dur - u) / r
    } else {
        0.75 + 0.25 * (-3.0 * (u - a)).exp()
    }
}

fn note(x: &mut [f64], t0: f64, dur: f64, pitch: u8, timbre: Timbre, gain: f64) {
    let f = 440.0 * (2.0_f64).powf((pitch as f64 - 69.0) / 12.0);
    let mut norm = 0.0_f64;
    for h in 1..=8 {
        norm += alpha(timbre, h);
    }
    let i0 = (t0 * FS as f64).floor().max(0.0) as usize;
    let i1 = ((t0 + dur) * FS as f64).ceil().min(x.len() as f64) as usize;
    for i in i0..i1 {
        let t = i as f64 / FS as f64;
        let e = env(t, t0, dur) * gain / norm;
        let mut s = 0.0_f64;
        for h in 1..=8 {
            let fh = f * h as f64;
            if fh < (FS as f64) / 2.0 {
                s += alpha(timbre, h) * (2.0 * PI * fh * t).sin();
            }
        }
        x[i] += s * e;
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "demo.wav".to_string());
    let n = (FS as f64 * DUR) as usize;
    let mut x = vec![0.0_f64; n];

    // 暖音色：低音区持续和弦
    for (p, t0) in [(48u8, 0.0_f64), (55, 2.0), (60, 4.0)] {
        note(&mut x, t0, 1.8, p, Timbre::Warm, 0.55);
    }
    // 奇次谐波：中音区旋律
    for (p, t0) in [(64u8, 0.3_f64), (67, 1.8), (71, 3.3), (67, 4.8)] {
        note(&mut x, t0, 1.2, p, Timbre::Odd, 0.35);
    }
    // 明亮泛音：高音区点缀
    for (p, t0) in [(72u8, 0.9_f64), (76, 2.4), (79, 3.9), (76, 5.1)] {
        note(&mut x, t0, 0.9, p, Timbre::Bright, 0.30);
    }

    // 归一化防削波
    let peak = x.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
    if peak > 0.95 {
        for v in x.iter_mut() {
            *v *= 0.95 / peak;
        }
    }
    match wav::write_wav(&path, &x, FS) {
        Ok(()) => println!("已生成 {} ({} 帧, {} Hz, 3 种音色复音叠加)", path, n, FS),
        Err(e) => eprintln!("失败: {}", e),
    }
}
