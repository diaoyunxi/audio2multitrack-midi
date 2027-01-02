//! 输出后端：WAV 写出、MP3 编码、音频播放。
//!
//! WAV 与 PCM 生成全是纯数学；**MP3 编码与设备播放必须借助系统工具**，
//! 这两件事无法用「纯数学公式」完成：MP3 需要心理声学模型、子带滤波与
//! 霍夫曼码表，播放需要 OS 音频栈。这里用 std::process 调用外部命令，
//! 不引入任何 crate 依赖，检测不到工具就明确报错，不假装成功。

use crate::synth::to_s16le;
use crate::wav;
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoder {
    Auto,
    Ffmpeg,
    Lame,
}

#[derive(Clone, Debug)]
pub struct Mp3Config {
    pub bitrate_kbps: u32,
    pub encoder: Encoder,
}

impl Default for Mp3Config {
    fn default() -> Self {
        Mp3Config { bitrate_kbps: 192, encoder: Encoder::Auto }
    }
}

pub fn tool_exists(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

/// 把 s16le PCM 通过 stdin 喂给命令，返回 (stdout, stderr) 摘要
fn pipe_to(mut cmd: Command, pcm: &[u8], label: &str) -> Result<(), String> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!("未找到 {}，请安装后重试（或换 --encoder/--player）；原始错误: {}", label, e)
            } else {
                format!("启动 {} 失败: {}", label, e)
            }
        })?;
    // 播放器可能因无音频设备立刻退出，此时写 stdin 会 Broken pipe；
    // 先收好错误，等进程结束再合并 stderr 一起报告，避免只看到一句管道错。
    let write_err = if let Some(mut sin) = child.stdin.take() {
        sin.write_all(pcm).err()
    } else {
        None
    };
    let out = child
        .wait_with_output()
        .map_err(|e| format!("等待 {} 失败: {}", label, e))?;
    let err = String::from_utf8_lossy(&out.stderr);
    let detail = err.trim().chars().take(400).collect::<String>();
    if !out.status.success() {
        return Err(format!(
            "{} 提前退出（常见原因：无音频设备/缺少显示/参数不支持），退出码 {:?}: {}",
            label, out.status.code(), detail
        ));
    }
    if let Some(e) = write_err {
        return Err(format!(
            "{} 提前关闭输入（常见原因：无音频设备）：{}；{}",
            label, e, detail
        ));
    }
    Ok(())
}

/// 写 WAV（复用 src/wav.rs 的 16-bit PCM 写出）
pub fn write_wav(path: &str, pcm: &[f64], sample_rate: u32) -> Result<(), String> {
    wav::write_wav(path, pcm, sample_rate)
}

/// PCM -> MP3：先合成 s16le，再交给 ffmpeg(libmp3lame) 或 lame
pub fn write_mp3(
    path: &str,
    pcm: &[f64],
    sample_rate: u32,
    cfg: &Mp3Config,
) -> Result<String, String> {
    let raw = to_s16le(pcm);
    let br = cfg.bitrate_kbps.max(32).min(320);
    let pick = match cfg.encoder {
        Encoder::Ffmpeg => Some("ffmpeg"),
        Encoder::Lame => Some("lame"),
        Encoder::Auto => {
            if tool_exists("ffmpeg") { Some("ffmpeg") }
            else if tool_exists("lame") { Some("lame") }
            else { None }
        }
    };
    let tool = pick.ok_or(
        "未找到 MP3 编码器：需要 ffmpeg（带 libmp3lame）或 lame。\
         纯数学公式无法产生 MP3 码流，请安装其一后重试",
    )?;

    match tool {
        "ffmpeg" => {
            let mut c = Command::new("ffmpeg");
            c.args([
                "-hide_banner", "-loglevel", "error", "-y",
                "-f", "s16le", "-ar", &sample_rate.to_string(), "-ac", "1",
                "-i", "pipe:0", "-codec:a", "libmp3lame",
                "-b:a", &format!("{}k", br), path,
            ]);
            pipe_to(c, &raw, "ffmpeg")?;
        }
        _ => {
            // lame -s 单位是 kHz
            let khz = format!("{:.3}", sample_rate as f64 / 1000.0);
            let mut c = Command::new("lame");
            c.args([
                "-b", &br.to_string(), "-r", "-s", &khz, "-m", "m", "-", path,
            ]);
            pipe_to(c, &raw, "lame")?;
        }
    }
    Ok(tool.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Player {
    Auto,
    Ffplay,
    Aplay,
    Paplay,
    Afplay,
}

impl Player {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Player::Auto),
            "ffplay" => Some(Player::Ffplay),
            "aplay" => Some(Player::Aplay),
            "paplay" => Some(Player::Paplay),
            "afplay" => Some(Player::Afplay),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Player::Auto => "auto",
            Player::Ffplay => "ffplay",
            Player::Aplay => "aplay",
            Player::Paplay => "paplay",
            Player::Afplay => "afplay",
        }
    }
    fn tool(self) -> &'static str {
        match self {
            Player::Auto => "",
            Player::Ffplay => "ffplay",
            Player::Aplay => "aplay",
            Player::Paplay => "paplay",
            Player::Afplay => "afplay",
        }
    }
}

/// 当前环境可用的播放器列表（按优先级）
pub fn available_players() -> Vec<Player> {
    [Player::Ffplay, Player::Aplay, Player::Paplay, Player::Afplay]
        .iter()
        .copied()
        .filter(|p| tool_exists(p.tool()))
        .collect()
}

/// 构造播放命令；返回 (命令, 是否需要临时 wav 文件)
fn player_command(
    player: Player,
    sample_rate: u32,
    wav_path: Option<&str>,
) -> Result<(Command, bool), String> {
    let chosen = if player == Player::Auto {
        available_players().into_iter().next().ok_or(
            "未找到音频播放器：需要 ffplay / aplay / paplay / afplay 之一。\
             无音频设备时可用 --dry-run 只验证命令，或用 synth 子命令导出 WAV",
        )?
    } else {
        if !tool_exists(player.tool()) {
            return Err(format!("指定的播放器 {} 不可用", player.tool()));
        }
        player
    };
    let fs = sample_rate.to_string();
    let mut c = Command::new(chosen.tool());
    match chosen {
        Player::Ffplay => {
            c.args(["-f", "s16le", "-ar", &fs, "-ac", "1",
                    "-nodisp", "-autoexit", "-loglevel", "error", "-i", "pipe:0"]);
            Ok((c, false))
        }
        Player::Aplay => {
            c.args(["-f", "S16_LE", "-r", &fs, "-c", "1", "-q"]);
            Ok((c, false))
        }
        Player::Paplay => {
            c.args(["--raw", "--format=s16le", "--rate", &fs, "--channels=1"]);
            Ok((c, false))
        }
        Player::Afplay => {
            // macOS afplay 不接受 stdin，改写临时 WAV
            let p = wav_path.ok_or("afplay 需要临时 WAV 文件路径")?;
            c.arg(p);
            Ok((c, true))
        }
        Player::Auto => unreachable!(),
    }
}

/// 播放 PCM。dry_run=true 时只返回将执行的命令描述，不启动进程。
pub fn play(
    pcm: &[f64],
    sample_rate: u32,
    player: Player,
    dry_run: bool,
) -> Result<String, String> {
    let chosen = if player == Player::Auto {
        available_players().into_iter().next().ok_or(
            "未找到音频播放器：需要 ffplay / aplay / paplay / afplay 之一",
        )?
    } else {
        player
    };
    let tmp = std::env::temp_dir().join("audio2midi_play.wav");
    let (mut cmd, needs_wav) = player_command(chosen, sample_rate, tmp.to_str())?;
    let desc = format!("{} {:?}", chosen.tool(), cmd.get_args().collect::<Vec<_>>());
    if dry_run {
        return Ok(format!("[dry-run] {} ({} 帧 PCM)", desc, pcm.len()));
    }
    if needs_wav {
        wav::write_wav(tmp.to_str().unwrap_or("audio2midi_play.wav"), pcm, sample_rate)?;
        let out = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("播放器 {} 启动失败: {}", chosen.tool(), e))?;
        if !out.status.success() {
            return Err(format!(
                "播放器 {} 退出码 {:?}: {}",
                chosen.tool(),
                out.status.code(),
                String::from_utf8_lossy(&out.stderr).trim().chars().take(400).collect::<String>()
            ));
        }
    } else {
        pipe_to(cmd, &to_s16le(pcm), chosen.tool())?;
        return Ok(format!("已通过 {} 播放 {} 帧", chosen.tool(), pcm.len()));
    }
    Ok(format!("已通过 {} 播放 {} 帧", chosen.tool(), pcm.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn player_parse_and_name_roundtrip() {
        for s in ["auto", "ffplay", "aplay", "paplay", "afplay"] {
            assert_eq!(Player::parse(s).unwrap().name(), s);
        }
        assert!(Player::parse("nope").is_none());
    }

    #[test]
    fn dry_run_never_spawns() {
        // 即便环境无播放器，dry_run 也应给出命令描述或明确的不可用错误
        let pcm = vec![0.0_f64; 100];
        let r = play(&pcm, 44100, Player::Auto, true);
        if let Ok(s) = r {
            assert!(s.starts_with("[dry-run]"));
            assert!(s.contains("帧 PCM"));
        }
    }

    #[test]
    fn wav_write_works() {
        let p = std::env::temp_dir().join("a2m_output_test.wav");
        let path = p.to_str().unwrap();
        write_wav(path, &[0.0, 0.5, -0.5], 8000).unwrap();
        let w = crate::wav::read_wav(path).unwrap();
        assert_eq!(w.samples.len(), 3);
        assert_eq!(w.sample_rate, 8000.0);
        let _ = std::fs::remove_file(p);
    }
}
