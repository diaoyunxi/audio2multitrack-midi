//! 端到端集成测试：合成复音 -> transcribe -> SMF 字节校验

use audio2multitrack_midi::{midi, transcribe, wav, Config};
use std::f64::consts::PI;

fn synth(fs: f64, dur: f64) -> Vec<f64> {
    let n = (fs * dur) as usize;
    let mut x = vec![0.0_f64; n];
    // 音色 1：基频主导（220Hz, A3）
    // 音色 2：明亮泛音（440Hz, A4，泛音衰减慢）
    for i in 0..n {
        let t = i as f64 / fs;
        let e = if t < 0.02 { t / 0.02 } else { 1.0 };
        let warm = 0.5 * (2.0 * PI * 220.0 * t).sin() + 0.08 * (2.0 * PI * 440.0 * t).sin();
        let bright = 0.32 * (2.0 * PI * 440.0 * t).sin()
            + 0.20 * (2.0 * PI * 880.0 * t).sin()
            + 0.14 * (2.0 * PI * 1320.0 * t).sin();
        x[i] = e * (warm + bright) * 0.4;
    }
    x
}

#[test]
fn end_to_end_produces_multitrack_smf() {
    let fs = 22050.0_f64;
    let w = wav::Wav { samples: synth(fs, 1.5), sample_rate: fs, channels: 1 };
    let mut cfg = Config::default();
    cfg.fft_size = 1024;
    cfg.hop = 256;
    cfg.iterations = 30;
    cfg.clusters = 3;
    cfg.theta_hi = 0.12;
    cfg.theta_lo = 0.05;

    let (tracks, report) = transcribe(&w, &cfg).expect("转录失败");
    assert!(report.frames > 5);
    assert!(report.events > 0, "应产生音符事件");
    assert!(tracks.len() >= 1 && tracks.len() <= cfg.clusters);

    let bytes = midi::to_bytes(&tracks, &midi::MidiConfig { ppq: cfg.ppq, bpm: cfg.bpm, channel: 0 });
    assert_eq!(&bytes[0..4], b"MThd");
    assert_eq!(&bytes[8..10], &[0, 1]); // format 1
    assert_eq!(&bytes[10..12], &[0, (tracks.len() + 1) as u8]);
    let mtrk = bytes.windows(4).filter(|w| *w == *b"MTrk").count();
    assert_eq!(mtrk, tracks.len() + 1);

    let total: usize = tracks.iter().map(|t| t.events.len()).sum();
    assert_eq!(total, report.events);
    for t in tracks.iter() {
        for e in t.events.iter() {
            assert!(e.velocity >= cfg.vel_floor && e.velocity <= 127);
            assert!(e.tick_off > e.tick_on);
            assert!(e.pitch <= 127);
        }
    }
    // 至少存在一条 note-on 报文 (0x90)
    assert!(bytes.windows(3).any(|w| w[0] == 0x90));
}

#[test]
fn formula_consistency() {
    use audio2multitrack_midi::dsp;
    assert!((dsp::midi_to_freq(69.0) - 440.0).abs() < 1e-9);
    assert_eq!(dsp::nearest_midi(dsp::midi_to_freq(60.0)), 60);
    // f_{m+12} = 2 f_m：文档「字典列不正交」的根源
    assert!((dsp::midi_to_freq(81.0) - 2.0 * dsp::midi_to_freq(69.0)).abs() < 1e-9);
}
