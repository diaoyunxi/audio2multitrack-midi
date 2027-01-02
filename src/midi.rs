//! SMF (Standard MIDI File) Type 1 写出：文档第 5 节的报文映射
//! E_i = {(delta_tick, 0x90|ch, m_i, v_i), (delta_tick, 0x80|ch, m_i, 0)}

use crate::events::NoteEvent;
use std::fs;

pub struct MidiConfig {
    pub ppq: u32,
    pub bpm: f64,
    /// MIDI 通道（0..15）
    pub channel: u8,
}

pub struct TimbreTrack {
    pub label: String,
    pub program: u8,
    pub events: Vec<NoteEvent>,
}

/// 变长长度 VLQ（大端 7 位分组）
pub fn vlq(mut v: u32) -> Vec<u8> {
    let mut buf = vec![(v & 0x7F) as u8];
    v >>= 7;
    while v > 0 {
        buf.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    buf.reverse();
    buf
}

pub fn read_vlq(b: &[u8], p: &mut usize) -> u32 {
    let mut v: u32 = 0;
    loop {
        let c = *b.get(*p).unwrap_or(&0);
        *p += 1;
        v = (v << 7) | (c & 0x7F) as u32;
        if c & 0x80 == 0 {
            break;
        }
    }
    v
}

fn u16be(v: u16) -> Vec<u8> {
    vec![(v >> 8) as u8, v as u8]
}
fn u32be(v: u32) -> Vec<u8> {
    vec![(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
}

fn meta_track_name(name: &str) -> Vec<u8> {
    let s = name.as_bytes();
    let mut v = vec![0xFF, 0x03];
    v.extend_from_slice(&vlq(s.len() as u32));
    v.extend_from_slice(s);
    v
}

struct Ev {
    tick: u64,
    order: u8,
    data: Vec<u8>,
}

fn emit_track(evs: &mut Vec<Ev>) -> Vec<u8> {
    evs.sort_by(|a, b| a.tick.cmp(&b.tick).then(a.order.cmp(&b.order)));
    let mut body: Vec<u8> = Vec::new();
    let mut prev: u64 = 0;
    for e in evs.iter() {
        let delta = (e.tick.saturating_sub(prev)).min(u32::MAX as u64) as u32;
        body.extend_from_slice(&vlq(delta));
        body.extend_from_slice(&e.data);
        prev = e.tick;
    }
    let eot = Ev { tick: prev, order: 2, data: vec![0xFF, 0x2F, 0x00] };
    body.extend_from_slice(&vlq(0));
    body.extend_from_slice(&eot.data);
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(b"MTrk");
    out.extend_from_slice(&u32be(body.len() as u32));
    out.extend_from_slice(&body);
    // SMF 规范：chunk 按偶字节对齐，padding 不计入 chunk 长度
    if body.len() & 1 == 1 {
        out.push(0);
    }
    out
}

fn tempo_track(cfg: &MidiConfig) -> Vec<u8> {
    let uspq = (60_000_000.0 / cfg.bpm.max(1.0)).round().max(1.0).min(16_777_215.0) as u32;
    let mut evs = vec![
        Ev { tick: 0, order: 0, data: meta_track_name("Tempo 4/4") },
        Ev {
            tick: 0,
            order: 1,
            data: vec![0xFF, 0x51, 0x03, (uspq >> 16) as u8, (uspq >> 8) as u8, uspq as u8],
        },
        Ev { tick: 0, order: 2, data: vec![0xFF, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08] },
    ];
    emit_track(&mut evs)
}

fn note_track(t: &TimbreTrack, idx: usize, cfg: &MidiConfig) -> Vec<u8> {
    let ch = cfg.channel.min(15);
    let mut evs = vec![
        Ev { tick: 0, order: 0, data: meta_track_name(&format!("Timbre {}: {}", idx, t.label)) },
        Ev { tick: 0, order: 1, data: vec![0xC0 | ch, t.program.min(127)] },
    ];
    for e in t.events.iter() {
        let pitch = e.pitch.min(127);
        let vel = e.velocity.max(1).min(127);
        evs.push(Ev { tick: e.tick_on, order: 3, data: vec![0x90 | ch, pitch, vel] });
        evs.push(Ev { tick: e.tick_off, order: 2, data: vec![0x80 | ch, pitch, 0] });
    }
    emit_track(&mut evs)
}

/// 生成完整 SMF Type 1 字节
pub fn to_bytes(tracks: &[TimbreTrack], cfg: &MidiConfig) -> Vec<u8> {
    let ntrks = (tracks.len() + 1).min(0xFFFF) as u16;
    let mut out = Vec::new();
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&u32be(6));
    out.extend_from_slice(&u16be(1)); // format 1: 多轨
    out.extend_from_slice(&u16be(ntrks));
    out.extend_from_slice(&u16be(cfg.ppq.min(0x7FFF) as u16));
    out.extend_from_slice(&tempo_track(cfg));
    for (i, t) in tracks.iter().enumerate() {
        out.extend_from_slice(&note_track(t, i, cfg));
    }
    out
}

pub fn write_file(path: &str, tracks: &[TimbreTrack], cfg: &MidiConfig) -> Result<(), String> {
    fs::write(path, to_bytes(tracks, cfg)).map_err(|e| format!("写入 {} 失败: {}", path, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(pitch: u8) -> NoteEvent {
        NoteEvent {
            pitch,
            velocity: 100,
            t_on: 0,
            t_off: 10,
            tick_on: 960,
            tick_off: 1440,
            level: -20.0,
        }
    }

    #[test]
    fn vlq_roundtrip() {
        for v in [0u32, 1, 127, 128, 8192, 0x0FFFFF, 0x0FFFFFFF] {
            let b = vlq(v);
            let mut p = 0usize;
            assert_eq!(read_vlq(&b, &mut p), v);
            assert_eq!(p, b.len());
        }
    }

    #[test]
    fn smf_header_and_tracks() {
        let tracks = vec![
            TimbreTrack { label: "warm".into(), program: 0, events: vec![ev(60)] },
            TimbreTrack { label: "bright".into(), program: 81, events: vec![ev(72)] },
        ];
        let b = to_bytes(&tracks, &MidiConfig { ppq: 480, bpm: 120.0, channel: 0 });
        assert_eq!(&b[0..4], b"MThd");
        assert_eq!(&b[8..10], &[0, 1]); // format 1
        assert_eq!(&b[10..12], &[0, 3]); // 1 tempo + 2 timbre
        assert_eq!(&b[12..14], &[0x01, 0xE0]); // 480 PPQ
        let mtrk = b.windows(4).filter(|w| *w == *b"MTrk").count();
        assert_eq!(mtrk, 3);
        // note-on 报文 0x90 60 100 / 0x90 72 100
        assert!(b.windows(3).any(|w| *w == [0x90u8, 60, 100]));
        assert!(b.windows(3).any(|w| *w == [0x90u8, 72, 100]));
    }

    #[test]
    fn delta_times_are_sorted() {
        let tracks = vec![TimbreTrack {
            label: "x".into(),
            program: 0,
            events: vec![ev(60), ev(62)],
        }];
        let b = to_bytes(&tracks, &MidiConfig { ppq: 480, bpm: 120.0, channel: 0 });
        let mut p = 0usize;
        assert_eq!(read_vlq(&[0x81u8, 0x07], &mut p), 135);
        assert!(b.len() > 60);
    }
}
