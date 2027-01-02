//! SMF 读取与音符还原（midi.rs 写出的逆过程）。
//!
//! 解析 MThd/MTrk、VLQ delta-time、running status、tempo meta (0xFF51)、
//! program change (0xC0)、note-on/off (0x90/0x80)，并把 tick 按 tempo map 积分成秒：
//!   time(tick) = Σ_segments (tick − seg_start) · uspq / (PPQ · 10^6)

use crate::midi::read_vlq;

#[derive(Clone, Debug)]
pub struct SmfNote {
    pub pitch: u8,
    pub velocity: u8,
    pub tick_on: u64,
    pub tick_off: u64,
    pub program: u8,
    pub channel: u8,
}

#[derive(Clone, Debug)]
pub struct SmfTrack {
    pub name: Option<String>,
    pub program: u8,
    pub notes: Vec<SmfNote>,
}

#[derive(Clone, Debug)]
pub struct Smf {
    pub format: u16,
    pub ntrk: u16,
    /// 每四分音符 tick（假定 SMPTE 以外的正 division）
    pub ppq: u16,
    pub tracks: Vec<SmfTrack>,
    /// (tick, 微秒/四分音符)，按 tick 升序
    pub tempo: Vec<(u64, u32)>,
}

#[derive(Clone, Debug)]
pub struct PlayNote {
    pub pitch: u8,
    pub velocity: u8,
    pub start_sec: f64,
    pub end_sec: f64,
    pub program: u8,
    pub channel: u8,
    pub track: usize,
}

fn u16be(b: &[u8], p: usize) -> Result<u16, String> {
    if p + 2 > b.len() {
        return Err("数据截断 (u16)".into());
    }
    Ok(((b[p] as u16) << 8) | b[p + 1] as u16)
}
fn u32be(b: &[u8], p: usize) -> Result<u32, String> {
    if p + 4 > b.len() {
        return Err("数据截断 (u32)".into());
    }
    Ok(((b[p] as u32) << 24)
        | ((b[p + 1] as u32) << 16)
        | ((b[p + 2] as u32) << 8)
        | b[p + 3] as u32)
}

/// 解析完整 SMF 字节
pub fn parse(b: &[u8]) -> Result<Smf, String> {
    if b.len() < 14 || &b[0..4] != b"MThd" {
        return Err("不是 SMF：缺少 MThd".into());
    }
    let hdr_len = u32be(b, 4)? as usize;
    if hdr_len < 6 || b.len() < 8 + hdr_len {
        return Err("MThd 长度非法或数据截断".into());
    }
    let format = u16be(b, 8)?;
    let ntrk = u16be(b, 10)?;
    let div = u16be(b, 12)?;
    if div & 0x8000 != 0 {
        return Err("暂不支持 SMPTE division（仅支持 PPQ）".into());
    }
    if div == 0 {
        return Err("division 不能为 0".into());
    }

    let mut p = 8 + hdr_len;
    let mut tracks: Vec<SmfTrack> = Vec::new();
    let mut tempo: Vec<(u64, u32)> = Vec::new();

    while p + 8 <= b.len() && tracks.len() < ntrk as usize {
        if &b[p..p + 4] != b"MTrk" {
            // 跳过未知 chunk
            let sz = u32be(b, p + 4)? as usize;
            p = (p + 8 + sz + (sz & 1)).min(b.len());
            continue;
        }
        let sz = u32be(b, p + 4)? as usize;
        let body = p + 8;
        let end = (body + sz).min(b.len());
        if body > end {
            return Err("MTrk 长度非法".into());
        }
        let (tr, tp) = parse_track(&b[body..end])?;
        tracks.push(tr);
        tempo.extend(tp);
        p = body + sz + (sz & 1);
    }
    if tracks.is_empty() {
        return Err("SMF 中没有任何 MTrk".into());
    }
    tempo.sort_by_key(|x| x.0);
    if tempo.is_empty() || tempo[0].0 != 0 {
        tempo.insert(0, (0, 500_000)); // 默认 120 BPM
    }
    // 同 tick 的重复 tempo 只保留第一条（Vec::dedup 语义）
    tempo.dedup_by_key(|x| x.0);

    Ok(Smf { format, ntrk, ppq: div, tracks, tempo })
}

fn parse_track(body: &[u8]) -> Result<(SmfTrack, Vec<(u64, u32)>), String> {
    let mut q = 0usize;
    let mut tick: u64 = 0;
    let mut running: Option<u8> = None;
    let mut name: Option<String> = None;
    let mut program: u8 = 0;
    let mut open: Vec<(u64, u8, u8, u8, u8)> = Vec::new(); // tick,pitch,vel,ch,program
    let mut notes: Vec<SmfNote> = Vec::new();
    let mut tempo: Vec<(u64, u32)> = Vec::new();

    while q < body.len() {
        let dt = read_vlq(body, &mut q) as u64;
        tick += dt;
        if q >= body.len() {
            break;
        }
        let mut st = body[q];
        if st & 0x80 != 0 {
            q += 1;
            if st < 0xF0 {
                running = Some(st);
            } else {
                running = None;
            }
        } else {
            st = running.ok_or("缺少状态字节却出现数据字节")?;
        }

        if st == 0xFF {
            if q >= body.len() {
                break;
            }
            let typ = body[q];
            q += 1;
            let len = read_vlq(body, &mut q) as usize;
            let stop = (q + len).min(body.len());
            let data = &body[q.min(stop)..stop];
            q = stop;
            match typ {
                0x03 => name = Some(String::from_utf8_lossy(data).into_owned()),
                0x51 if data.len() >= 3 => {
                    tempo.push((tick, (data[0] as u32) << 16 | (data[1] as u32) << 8 | data[2] as u32));
                }
                0x2F => break, // End of Track
                _ => {}
            }
            continue;
        }
        if st == 0xF0 || st == 0xF7 {
            let len = read_vlq(body, &mut q) as usize;
            q = (q + len).min(body.len());
            continue;
        }
        if !(0x80..0xF0).contains(&st) {
            return Err(format!("不支持的状态字节 0x{:02X}", st));
        }
        let typ = st & 0xF0;
        let ch = st & 0x0F;
        let n_data: usize = if typ == 0xC0 || typ == 0xD0 { 1 } else { 2 };
        if q + n_data > body.len() {
            return Err("报文数据截断".into());
        }
        let d1 = body[q] & 0x7F;
        let d2 = if n_data == 2 { body[q + 1] & 0x7F } else { 0 };
        q += n_data;
        match typ {
            0xC0 => program = d1,
            0x90 if d2 > 0 => open.push((tick, d1, d2, ch, program)),
            0x90 | 0x80 => {
                if let Some(pos) = open.iter().position(|o| o.1 == d1 && o.3 == ch) {
                    let (t0, p, v, c, pg) = open.remove(pos);
                    notes.push(SmfNote {
                        pitch: p,
                        velocity: v,
                        tick_on: t0,
                        tick_off: tick.max(t0 + 1),
                        program: pg,
                        channel: c,
                    });
                }
            }
            _ => {}
        }
    }
    // 未闭合的 note-on 用最后一个 tick 收尾
    let last = tick.max(1);
    for (t0, p, v, c, pg) in open {
        notes.push(SmfNote {
            pitch: p,
            velocity: v,
            tick_on: t0,
            tick_off: last.max(t0 + 1),
            program: pg,
            channel: c,
        });
    }
    Ok((SmfTrack { name, program, notes }, tempo))
}

/// tick -> 秒（按 tempo map 分段积分）
pub fn tick_to_sec(smf: &Smf, tick: u64) -> f64 {
    let ppq = smf.ppq as f64;
    let mut sec = 0.0_f64;
    let mut prev_tick: u64 = 0;
    let mut prev_uspq: u32 = smf.tempo[0].1.max(1);
    for &(t, uspq) in smf.tempo.iter() {
        if t >= tick {
            break;
        }
        sec += (t - prev_tick) as f64 * prev_uspq as f64 / (ppq * 1e6);
        prev_tick = t;
        prev_uspq = uspq.max(1);
    }
    sec += (tick.saturating_sub(prev_tick)) as f64 * prev_uspq as f64 / (ppq * 1e6);
    sec
}

/// 把 SMF 展开为带物理时间的音符列表（按起始时间排序）
pub fn to_play_notes(smf: &Smf) -> Vec<PlayNote> {
    let mut out = Vec::new();
    for (ti, tr) in smf.tracks.iter().enumerate() {
        for n in tr.notes.iter() {
            out.push(PlayNote {
                pitch: n.pitch,
                velocity: n.velocity,
                start_sec: tick_to_sec(smf, n.tick_on),
                end_sec: tick_to_sec(smf, n.tick_off),
                program: n.program,
                channel: n.channel,
                track: ti,
            });
        }
    }
    out.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.pitch.cmp(&b.pitch))
    });
    out
}

pub fn read_file(path: &str) -> Result<Smf, String> {
    let b = std::fs::read(path).map_err(|e| format!("读取 {} 失败: {}", path, e))?;
    parse(&b)
}

/// 人类可读摘要，probe 子命令与调试用
pub fn summary(smf: &Smf, notes: &[PlayNote]) -> String {
    let duration = notes.iter().fold(0.0_f64, |a, n| a.max(n.end_sec));
    let bpm = 60e6 / smf.tempo[0].1.max(1) as f64;
    let mut s = format!(
        "SMF format {} / {} 轨 / PPQ {} / 初始 {:.2} BPM / {:.2}s / {} 音符\n",
        smf.format, smf.ntrk, smf.ppq, bpm, duration, notes.len()
    );
    for (i, tr) in smf.tracks.iter().enumerate() {
        s.push_str(&format!(
            "  轨 {}: {:?} program={} {} 音符\n",
            i,
            tr.name.as_deref().unwrap_or("(unnamed)"),
            tr.program,
            tr.notes.len()
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi::{MidiConfig, TimbreTrack};

    fn demo_smf() -> Vec<u8> {
        let ev = |p: u8, on: u64, off: u64| crate::events::NoteEvent {
            pitch: p,
            velocity: 100,
            t_on: 0,
            t_off: 1,
            tick_on: on,
            tick_off: off,
            level: 0.0,
        };
        crate::midi::to_bytes(
            &[
                TimbreTrack { label: "warm".into(), program: 41, events: vec![ev(60, 0, 480)] },
                TimbreTrack { label: "bright".into(), program: 81, events: vec![ev(72, 480, 960)] },
            ],
            &MidiConfig { ppq: 480, bpm: 120.0, channel: 0 },
        )
    }

    #[test]
    fn roundtrip_write_then_parse() {
        let b = demo_smf();
        let s = parse(&b).unwrap();
        assert_eq!(s.format, 1);
        assert_eq!(s.ntrk, 3);
        assert_eq!(s.ppq, 480);
        assert_eq!(s.tracks.len(), 3);
        assert_eq!(s.tracks[1].program, 41);
        assert_eq!(s.tracks[2].program, 81);
        let n = to_play_notes(&s);
        assert_eq!(n.len(), 2);
        assert_eq!(n[0].pitch, 60);
        assert_eq!(n[1].pitch, 72);
        assert_eq!(n[1].program, 81);
    }

    #[test]
    fn tick_to_seconds_uses_tempo_map() {
        let b = demo_smf();
        let s = parse(&b).unwrap();
        // 120BPM / PPQ 480 -> 1 四分音符 = 0.5s
        assert!((tick_to_sec(&s, 480) - 0.5).abs() < 1e-9);
        let n = to_play_notes(&s);
        assert!((n[0].start_sec - 0.0).abs() < 1e-9);
        assert!((n[0].end_sec - 0.5).abs() < 1e-9);
        assert!((n[1].end_sec - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_non_smf() {
        assert!(parse(b"hello").is_err());
    }
}
