//! 新功能集成测试：SMF 解析 -> 加法合成 -> WAV 往返（纯数学部分，不依赖外部工具）

use audio2multitrack_midi::{midi, output, smf, synth, wav};

fn ev(p: u8, on: u64, off: u64, v: u8) -> audio2multitrack_midi::events::NoteEvent {
    audio2multitrack_midi::events::NoteEvent {
        pitch: p,
        velocity: v,
        t_on: 0,
        t_off: 1,
        tick_on: on,
        tick_off: off,
        level: 0.0,
    }
}

fn demo() -> Vec<u8> {
    midi::to_bytes(
        &[
            midi::TimbreTrack {
                label: "warm".into(),
                program: 41,
                events: vec![ev(60, 0, 480, 110), ev(55, 480, 960, 90)],
            },
            midi::TimbreTrack {
                label: "bright".into(),
                program: 81,
                events: vec![ev(72, 0, 960, 120)],
            },
        ],
        &midi::MidiConfig { ppq: 480, bpm: 120.0, channel: 0 },
    )
}

#[test]
fn smf_to_wav_roundtrip() {
    let bytes = demo();
    let s = smf::parse(&bytes).unwrap();
    assert_eq!(s.ntrk, 3);
    let notes = smf::to_play_notes(&s);
    assert_eq!(notes.len(), 3);
    // 120BPM / PPQ480: tick 960 = 1s
    assert!((notes[2].end_sec - 1.0).abs() < 1e-9);

    let mut sc = synth::SynthConfig::default();
    sc.sample_rate = 8000;
    sc.tail_sec = 0.1;
    let pcm = synth::render(&notes, &sc);
    assert_eq!(pcm.len(), 8800); // (1.0 + 0.1) * 8000
    assert!(pcm.iter().any(|&v| v.abs() > 0.1));

    let wav_bytes = wav::write_wav_bytes(&pcm, sc.sample_rate);
    let w = wav::read_wav_bytes(&wav_bytes).unwrap();
    assert_eq!(w.samples.len(), pcm.len());
    assert_eq!(w.sample_rate, 8000.0);
    assert_eq!(w.channels, 1);
    let err = w.samples.iter().zip(pcm.iter())
        .map(|(a, b)| (a - b).abs()).sum::<f64>() / pcm.len() as f64;
    assert!(err < 1e-4, "WAV 往返误差 {}", err);
}

#[test]
fn synth_is_deterministic_and_program_sensitive() {
    let s = smf::parse(&demo()).unwrap();
    let notes = smf::to_play_notes(&s);
    let mut sc = synth::SynthConfig::default();
    sc.sample_rate = 8000;
    let a = synth::render(&notes, &sc);
    let b = synth::render(&notes, &sc);
    assert_eq!(a, b);
    // 把所有音符改成同一 program 后波形应不同
    let mut alt = notes.clone();
    for n in alt.iter_mut() { n.program = 41; }
    let c = synth::render(&alt, &sc);
    assert_ne!(a, c, "谐波权重应受 program 影响");
}

#[test]
fn tempo_changes_duration() {
    let mut s = smf::parse(&demo()).unwrap();
    assert_eq!(s.tempo[0].1, 500_000); // 120 BPM
    let n120 = smf::to_play_notes(&s);
    assert!((n120[2].end_sec - 1.0).abs() < 1e-9); // tick 960 -> 1s

    s.tempo = vec![(0, 1_000_000)]; // 60 BPM
    let n60 = smf::to_play_notes(&s);
    assert!((n60[2].end_sec - 2.0).abs() < 1e-9, "60BPM 下应变为 2s");

    // 中途变速：tick 480 处切到 60BPM，总时长 0.5 + 1.0 = 1.5s
    s.tempo = vec![(0, 500_000), (480, 1_000_000)];
    assert!((smf::tick_to_sec(&s, 960) - 1.5).abs() < 1e-9);
}

#[test]
fn dry_run_and_player_list_are_safe() {
    // 不依赖音频设备：dry-run 只拼命令，不启动进程
    let pcm = vec![0.0_f64; 1000];
    let r = output::play(&pcm, 8000, output::Player::Auto, true);
    if let Ok(s) = r {
        assert!(s.starts_with("[dry-run]"));
    }
    // 指定不存在的播放器必须给出明确错误，而不是静默成功
    assert!(output::play(&pcm, 8000, output::Player::Aplay, true).is_err()
        || output::tool_exists("aplay"));
}

#[test]
fn s16le_length() {
    let s = smf::parse(&demo()).unwrap();
    let notes = smf::to_play_notes(&s);
    let mut sc = synth::SynthConfig::default();
    sc.sample_rate = 8000;
    let pcm = synth::render(&notes, &sc);
    assert_eq!(synth::to_s16le(&pcm).len(), pcm.len() * 2);
}
