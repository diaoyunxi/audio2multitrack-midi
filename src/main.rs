//! CLI：纯 std 参数解析，无 clap 等第三方依赖。
//!
//! 为向后兼容，第一个参数不是子命令时默认按 transcribe 处理。

use audio2multitrack_midi::{output, smf, synth, Config, Rule};

fn help() -> &'static str {
    "audio2midi - 纯 Rust 数学公式：音频 <-> 多轨 MIDI，含合成/播放/导出

用法:
  audio2midi <子命令> [选项]

子命令:
  transcribe   WAV -> 多轨 MIDI（默认，可省略子命令名）
  synth        MIDI -> WAV（纯数学加法合成）
  mp3          MIDI -> MP3（合成 + 外部编码器 ffmpeg/lame）
  play         播放 MIDI（合成 + 系统播放器）
  probe        只解析 MIDI 并打印摘要，不发声

── transcribe ──────────────────────────────────────────
  -i, --input <wav>      输入 PCM WAV（多声道先下混）
  -o, --output <mid>     输出 SMF Type 1
  --fft-size <N>         STFT 长度，2 的幂 (4096)
  --hop <H>              帧移 (256)
  --pitch-lo/--pitch-hi <m>   音高范围 (21/108)
  --bins-per-semitone <n>    音高格细分 (1)
  --harmonics <H>        谐波数 (6)
  --lambda <f>           L1 稀疏权重 (0.02)
  --iterations <n>       迭代次数 (60)
  --rule ista|kl         求解器 (ista)
  --harmonic-gate <rho0> 谐波一致性门限 (0.15)
  --event-gate <rho0>    事件级谐波校验 (0.10)
  --frame-sparsity <k>   帧内相对稀疏 (0.12)
  --semitone-nms <r>     半音轴 NMS 半径 (1)
  --top-k <n>            每帧最多激活数 (4)
  --theta-hi/--theta-lo <f>   滞回阈值 (0.25/0.12)
  --gamma <f>            起音 flux 绝对下限 (0)
  --onset-c <f>          自适应阈值 mu+c*sigma (1.6)
  --onset-window <n>     局部统计窗口 (20)
  --onset-min-gap <n>    起音最小峰间距 (6)
  --onset-tol <n>        起音对齐容差帧数 (6)
  --lref/--lmax <dB>     固定力度映射（指定即关闭自动估计）
  --vel-floor <1..127>   力度下限 (20)
  --no-auto-level        关闭力度分位数自动估计
  --min-frames <n>       最短事件帧数 (3)
  --require-onset        要求起点对齐谱通量起音
  --bpm <f>              恒定速度 (120)
  --ppq <n>              每四分音符 tick (480)
  --channel <0..15>      MIDI 通道 (0)
  --clusters <K>         音色簇数 (3)

── synth / mp3 / play 共用 ─────────────────────────────
  -i, --input <mid>      输入 SMF
  --sample-rate <Hz>     合成采样率 (44100)
  --gain <f>             合成增益 (0.85)
  --tail <sec>           末尾静音余量 (0.25)
  --harmonics <H>        每音谐波数 (8)
  --attack <sec>         起音时长 (0.012)
  --release <sec>        释音时长 (0.18)
  --peak <0..1>          目标峰值 (0.92)

── synth ───────────────────────────────────────────────
  -o, --output <wav>     输出 16-bit PCM WAV

── mp3 ─────────────────────────────────────────────────
  -o, --output <mp3>     输出 MP3
  --bitrate <kbps>       码率 (192)
  --encoder auto|ffmpeg|lame   编码器选择 (auto)

── play ────────────────────────────────────────────────
  --player auto|ffplay|aplay|paplay|afplay   播放器 (auto)
  --volume <f>           音量缩放 0..2 (1.0)
  --dry-run              只打印将执行的播放命令，不真播
  --list-players         列出本机可用播放器

── 其他 ────────────────────────────────────────────────
  -h, --help             显示本帮助

示例:
  audio2midi -i in.wav -o out.mid --clusters 3
  audio2midi synth -i out.mid -o out.wav
  audio2midi mp3 -i out.mid -o out.mp3 --bitrate 192
  audio2midi play -i out.mid --dry-run
"
}

fn parse_f64(v: &str, name: &str) -> Result<f64, String> {
    v.parse::<f64>().map_err(|_| format!("{} 需要数字，得到 '{}'", name, v))
}
fn parse_usize(v: &str, name: &str) -> Result<usize, String> {
    v.parse::<usize>().map_err(|_| format!("{} 需要非负整数，得到 '{}'", name, v))
}
fn parse_u8(v: &str, name: &str) -> Result<u8, String> {
    v.parse::<u8>().map_err(|_| format!("{} 需要 0..255 整数，得到 '{}'", name, v))
}
fn parse_u32(v: &str, name: &str) -> Result<u32, String> {
    v.parse::<u32>().map_err(|_| format!("{} 需要非负整数，得到 '{}'", name, v))
}

/// 通用 key/value 扫描：返回 (选项, 取值) 与布尔开关集合
fn scan(args: &[String], flags: &[&str]) -> Result<(Vec<(String, String)>, Vec<String>), String> {
    let mut pairs = Vec::new();
    let mut bools = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print!("{}", help());
            std::process::exit(0);
        }
        if flags.contains(&a) {
            bools.push(a.to_string());
            i += 1;
            continue;
        }
        if !a.starts_with('-') {
            return Err(format!("意外的位置参数 '{}'（用 --help 查看用法）", a));
        }
        if i + 1 >= args.len() {
            return Err(format!("选项 {} 缺少取值", a));
        }
        pairs.push((a.to_string(), args[i + 1].clone()));
        i += 2;
    }
    Ok((pairs, bools))
}

fn opt<'a>(pairs: &'a [(String, String)], keys: &[&str]) -> Option<&'a str> {
    pairs.iter().find(|(k, _)| keys.contains(&k.as_str())).map(|(_, v)| v.as_str())
}
fn required<'a>(pairs: &'a [(String, String)], keys: &[&str]) -> Result<&'a str, String> {
    opt(pairs, keys).ok_or_else(|| format!("缺少 {}（用 --help 查看用法）", keys.join("/")))
}
fn unknown(pairs: &[(String, String)], allowed: &[&str]) -> Result<(), String> {
    for (k, _) in pairs {
        if !allowed.iter().any(|a| *a == k) {
            return Err(format!("未知选项 {}（用 --help 查看用法）", k));
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("错误: {}", e);
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let (cmd, rest) = if args.len() > 1 {
        match args[1].as_str() {
            "transcribe" => ("transcribe", &args[2..]),
            "synth" => ("synth", &args[2..]),
            "mp3" => ("mp3", &args[2..]),
            "play" => ("play", &args[2..]),
            "probe" => ("probe", &args[2..]),
            _ => ("transcribe", &args[1..]),
        }
    } else {
        ("transcribe", &args[1..])
    };
    match cmd {
        "transcribe" => cmd_transcribe(rest),
        "synth" => cmd_synth(rest),
        "mp3" => cmd_mp3(rest),
        "play" => cmd_play(rest),
        "probe" => cmd_probe(rest),
        _ => unreachable!(),
    }
}

const TRANSCRIBE_OPTS: &[&str] = &[
    "-i", "--input", "-o", "--output", "--bpm", "--ppq", "--fft-size", "--hop",
    "--pitch-lo", "--pitch-hi", "--bins-per-semitone", "--harmonics", "--lambda",
    "--iterations", "--rule", "--theta-hi", "--theta-lo", "--gamma", "--onset-c",
    "--onset-window", "--onset-min-gap", "--onset-tol", "--harmonic-gate",
    "--event-gate", "--frame-sparsity", "--semitone-nms", "--top-k", "--lref",
    "--lmax", "--vel-floor", "--min-frames", "--clusters", "--channel",
];

fn cmd_transcribe(args: &[String]) -> Result<(), String> {
    let (pairs, bools) = scan(args, &["--require-onset", "--no-auto-level"])?;
    unknown(&pairs, TRANSCRIBE_OPTS)?;
    let mut cfg = Config::default();
    for (k, v) in pairs.iter() {
        let s = v.as_str();
        match k.as_str() {
            "--bpm" => cfg.bpm = parse_f64(s, k)?,
            "--ppq" => cfg.ppq = parse_u32(s, k)?,
            "--fft-size" => cfg.fft_size = parse_usize(s, k)?,
            "--hop" => cfg.hop = parse_usize(s, k)?,
            "--pitch-lo" => cfg.pitch_lo = parse_u8(s, k)?,
            "--pitch-hi" => cfg.pitch_hi = parse_u8(s, k)?,
            "--bins-per-semitone" => cfg.bins_per_semitone = parse_usize(s, k)?,
            "--harmonics" => cfg.harmonics = parse_usize(s, k)?,
            "--lambda" => cfg.lambda = parse_f64(s, k)?,
            "--iterations" => cfg.iterations = parse_usize(s, k)?,
            "--rule" => cfg.rule = match s {
                "ista" => Rule::Ista,
                "kl" => Rule::Kl,
                _ => return Err("--rule 只能是 ista 或 kl".into()),
            },
            "--theta-hi" => cfg.theta_hi = parse_f64(s, k)?,
            "--theta-lo" => cfg.theta_lo = parse_f64(s, k)?,
            "--gamma" => cfg.gamma = parse_f64(s, k)?,
            "--onset-c" => cfg.onset_c = parse_f64(s, k)?,
            "--onset-window" => cfg.onset_window = parse_usize(s, k)?,
            "--onset-min-gap" => cfg.onset_min_gap = parse_usize(s, k)?,
            "--onset-tol" => cfg.onset_tolerance = parse_usize(s, k)?,
            "--harmonic-gate" => cfg.harmonic_gate = parse_f64(s, k)?,
            "--event-gate" => cfg.event_gate = parse_f64(s, k)?,
            "--frame-sparsity" => cfg.frame_sparsity = parse_f64(s, k)?,
            "--semitone-nms" => cfg.semitone_nms = parse_usize(s, k)?,
            "--top-k" => cfg.top_k = parse_usize(s, k)?,
            "--lref" => { cfg.l_ref = parse_f64(s, k)?; cfg.auto_level = false; }
            "--lmax" => { cfg.l_max = parse_f64(s, k)?; cfg.auto_level = false; }
            "--vel-floor" => cfg.vel_floor = parse_u8(s, k)?,
            "--min-frames" => cfg.min_frames = parse_usize(s, k)?,
            "--clusters" => cfg.clusters = parse_usize(s, k)?,
            "--channel" => cfg.channel = parse_u8(s, k)?,
            _ => {}
        }
    }
    cfg.require_onset = bools.iter().any(|b| b == "--require-onset");
    if bools.iter().any(|b| b == "--no-auto-level") {
        cfg.auto_level = false;
    }
    let input = required(&pairs, &["-i", "--input"])?;
    let out = required(&pairs, &["-o", "--output"])?;
    if !cfg.fft_size.is_power_of_two() {
        return Err("--fft-size 必须是 2 的幂".into());
    }
    if cfg.hop == 0 || cfg.bpm <= 0.0 || cfg.clusters == 0 || cfg.pitch_hi <= cfg.pitch_lo {
        return Err("参数取值非法（hop/bpm/clusters/pitch 范围）".into());
    }
    if cfg.theta_hi <= cfg.theta_lo || cfg.l_max <= cfg.l_ref {
        return Err("需满足 theta_hi > theta_lo 且 lmax > lref".into());
    }
    if cfg.vel_floor == 0 || cfg.vel_floor > 127 {
        return Err("--vel-floor 需在 1..127".into());
    }
    let report = audio2multitrack_midi::run(input, out, &cfg)?;
    println!(
        "完成: {} -> {}\n\
         音频 {:.2}s, {} Hz, {} 声道, {} 帧\n\
         谱通量起音 {}, 音符事件 {} (谐波校验剔除 {}), 音色轨道 {}\n\
         PPQ {}, BPM {}, 规则 {:?}",
        input, out, report.duration_sec, report.sample_rate, report.channels,
        report.frames, report.onsets, report.events, report.filtered_events,
        report.tracks, cfg.ppq, cfg.bpm, cfg.rule,
    );
    Ok(())
}

const SYNTH_OPTS: &[&str] = &[
    "-i", "--input", "-o", "--output", "--sample-rate", "--gain", "--tail",
    "--harmonics", "--attack", "--release", "--peak",
];
const MP3_OPTS: &[&str] = &[
    "-i", "--input", "-o", "--output", "--sample-rate", "--gain", "--tail",
    "--harmonics", "--attack", "--release", "--peak", "--bitrate", "--encoder",
];
const PLAY_OPTS: &[&str] = &[
    "-i", "--input", "--sample-rate", "--gain", "--tail", "--harmonics",
    "--attack", "--release", "--peak", "--player", "--volume",
];

fn parse_synth(pairs: &[(String, String)]) -> Result<synth::SynthConfig, String> {
    let mut c = synth::SynthConfig::default();
    for (k, v) in pairs.iter() {
        let s = v.as_str();
        match k.as_str() {
            "--sample-rate" => c.sample_rate = parse_u32(s, k)?,
            "--gain" => c.gain = parse_f64(s, k)?,
            "--tail" => c.tail_sec = parse_f64(s, k)?,
            "--harmonics" => c.harmonics = parse_usize(s, k)?,
            "--attack" => c.attack_sec = parse_f64(s, k)?,
            "--release" => c.release_sec = parse_f64(s, k)?,
            "--peak" => c.peak = parse_f64(s, k)?,
            _ => {}
        }
    }
    if c.sample_rate == 0 {
        return Err("--sample-rate 必须 > 0".into());
    }
    if c.sample_rate > 384_000 {
        return Err("--sample-rate 过大".into());
    }
    if c.gain < 0.0 || c.peak <= 0.0 || c.peak > 1.0 {
        return Err("--gain 需非负，--peak 需在 (0,1]".into());
    }
    Ok(c)
}

fn cmd_synth(args: &[String]) -> Result<(), String> {
    let (pairs, _) = scan(args, &[])?;
    unknown(&pairs, SYNTH_OPTS)?;
    let input = required(&pairs, &["-i", "--input"])?;
    let out = required(&pairs, &["-o", "--output"])?;
    let sc = parse_synth(&pairs)?;
    let r = audio2multitrack_midi::midi_to_wav(input, out, &sc)?;
    println!(
        "完成: {} -> {}\n  {} 音符, {} Hz, {} 帧 ({:.2}s), 峰值 {:.3}",
        input, out, r.notes, r.sample_rate, r.frames, r.duration_sec, r.peak
    );
    Ok(())
}

fn cmd_mp3(args: &[String]) -> Result<(), String> {
    let (pairs, _) = scan(args, &[])?;
    unknown(&pairs, MP3_OPTS)?;
    let input = required(&pairs, &["-i", "--input"])?;
    let out = required(&pairs, &["-o", "--output"])?;
    let sc = parse_synth(&pairs)?;
    let mut mc = output::Mp3Config::default();
    if let Some(v) = opt(&pairs, &["--bitrate"]) {
        mc.bitrate_kbps = parse_u32(v, "--bitrate")?;
    }
    if let Some(v) = opt(&pairs, &["--encoder"]) {
        mc.encoder = match v {
            "auto" => output::Encoder::Auto,
            "ffmpeg" => output::Encoder::Ffmpeg,
            "lame" => output::Encoder::Lame,
            _ => return Err("--encoder 只能是 auto|ffmpeg|lame".into()),
        };
    }
    let (r, tool) = audio2multitrack_midi::midi_to_mp3(input, out, &sc, &mc)?;
    println!(
        "完成: {} -> {} (编码器 {})\n  {} 音符, {} Hz, {} 帧 ({:.2}s), 码率 {}k",
        input, out, tool, r.notes, r.sample_rate, r.frames, r.duration_sec, mc.bitrate_kbps
    );
    Ok(())
}

fn cmd_play(args: &[String]) -> Result<(), String> {
    let (pairs, bools) = scan(args, &["--dry-run", "--list-players"])?;
    unknown(&pairs, PLAY_OPTS)?;
    if bools.iter().any(|b| b == "--list-players") {
        let v = output::available_players();
        if v.is_empty() {
            println!("未检测到可用播放器（ffplay/aplay/paplay/afplay）");
        } else {
            println!("可用播放器: {}", v.iter().map(|p| p.name()).collect::<Vec<_>>().join(", "));
        }
        return Ok(());
    }
    let input = required(&pairs, &["-i", "--input"])?;
    let sc = parse_synth(&pairs)?;
    let mut player = output::Player::Auto;
    if let Some(v) = opt(&pairs, &["--player"]) {
        player = output::Player::parse(v).ok_or("--player 只能是 auto|ffplay|aplay|paplay|afplay")?;
    }
    let volume = match opt(&pairs, &["--volume"]) {
        Some(v) => parse_f64(v, "--volume")?,
        None => 1.0,
    };
    let dry = bools.iter().any(|b| b == "--dry-run");
    let (r, msg) = audio2multitrack_midi::play_midi(input, &sc, player, volume, dry)?;
    println!(
        "{} <- {}\n  {} 音符, {} Hz, {} 帧 ({:.2}s)\n  {}",
        if dry { "试运行" } else { "播放" }, input,
        r.notes, r.sample_rate, r.frames, r.duration_sec, msg
    );
    Ok(())
}

fn cmd_probe(args: &[String]) -> Result<(), String> {
    let (pairs, _) = scan(args, &[])?;
    unknown(&pairs, &["-i", "--input"])?;
    let input = required(&pairs, &["-i", "--input"])?;
    let s = smf::read_file(input)?;
    let n = smf::to_play_notes(&s);
    print!("{}", smf::summary(&s, &n));
    Ok(())
}
