//! CLI：audio2midi --input in.wav --output out.mid [公式参数]
//! 纯 std 参数解析，无 clap 等第三方依赖。

use audio2multitrack_midi::{Config, Rule};

fn help() -> &'static str {
    "audio2midi - 纯数学公式：多声道杂糅音频 -> 按音色分轨的多轨 MIDI

用法:
  audio2midi --input <wav> --output <mid> [选项]

必需:
  -i, --input <path>       输入 PCM WAV（多声道会先下混为单通道混合）
  -o, --output <path>      输出 SMF Type 1 多轨 MIDI

时频与音高格 (文档第 1 节):
  --fft-size <N>           STFT 长度，2 的幂 (默认 4096)
  --hop <H>                帧移 (默认 256)
  --pitch-lo <m>           最低 MIDI 音高 (默认 21)
  --pitch-hi <m>           最高 MIDI 音高 (默认 108)
  --bins-per-semitone <n>  CQT 型音高格细分 (默认 1)

字典与稀疏分解 (第 2 节):
  --harmonics <H>          谐波数 (默认 6)
  --lambda <f>             L1 稀疏权重 (默认 0.02)
  --iterations <n>         迭代次数 (默认 60)
  --rule ista|kl           平方距离+ISTA 或 KL-NMF (默认 ista)

先验项 (破解 f_{m+12}=2f_m 的八度歧义，0 可关闭):
  --harmonic-gate <rho0>   谐波一致性门限，基频占比低于此值衰减 (默认 0.15)
  --frame-sparsity <kappa> 帧内相对稀疏截断，低于帧最大值该比例的列置 0 (默认 0.12)
  --semitone-nms <r>       半音轴非极大抑制半径，0 关闭 (默认 1)
  --top-k <n>              L0 先验：每帧最多保留 n 个激活，0 关闭 (默认 4)
  --event-gate <rho0>      事件级谐波一致性门限，0 关闭 (默认 0.10)

事件化 (第 4 节):
  --theta-hi <f>           滞回上阈 (默认 0.25)
  --theta-lo <f>           滞回下阈 (默认 0.12)
  --gamma <f>              起音 flux 绝对下限 (默认 0)
  --onset-c <f>            自适应阈值 mu + c*sigma (默认 1.6)
  --onset-window <n>       局部统计窗口帧数 (默认 20)
  --onset-min-gap <n>      起音最小峰间距帧数 (默认 6)
  --lref <dB>              力度 L_ref；指定即关闭自动估计 (默认自动)
  --lmax <dB>              力度 L_max；指定即关闭自动估计 (默认自动)
  --vel-floor <1..127>     力度下限 (默认 20)
  --no-auto-level          关闭力度分位数自动估计
  --min-frames <n>         最短事件帧数 (默认 3)
  --require-onset          要求事件起点对齐谱通量起音
  --onset-tol <n>          起音对齐容差帧数 (默认 6)

时值与报文 (第 4/5 节):
  --bpm <f>                恒定速度 (默认 120)
  --ppq <n>                每四分音符 tick (默认 480)
  --channel <0..15>        MIDI 通道 (默认 0)

音色分轨:
  --clusters <K>           音色簇数 = 最多轨道数 (默认 3)

其他:
  -h, --help               显示本帮助

示例:
  cargo run --example gen_demo -- demo.wav
  cargo run --release -- -i demo.wav -o demo.mid --clusters 3 --bpm 120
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

fn main() {
    if let Err(e) = real_main() {
        eprintln!("错误: {}", e);
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Config::default();
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print!("{}", help());
                return Ok(());
            }
            "--require-onset" => {
                cfg.require_onset = true;
                i += 1;
                continue;
            }
            "--no-auto-level" => {
                cfg.auto_level = false;
                i += 1;
                continue;
            }
            _ => {}
        }
        if i + 1 >= args.len() {
            return Err(format!("选项 {} 缺少取值（用 --help 查看用法）", a));
        }
        let v = args[i + 1].as_str();
        match a {
            "-i" | "--input" => input = Some(v.to_string()),
            "-o" | "--output" => output = Some(v.to_string()),
            "--bpm" => cfg.bpm = parse_f64(v, a)?,
            "--ppq" => cfg.ppq = parse_usize(v, a)? as u32,
            "--fft-size" => cfg.fft_size = parse_usize(v, a)?,
            "--hop" => cfg.hop = parse_usize(v, a)?,
            "--pitch-lo" => cfg.pitch_lo = parse_u8(v, a)?,
            "--pitch-hi" => cfg.pitch_hi = parse_u8(v, a)?,
            "--bins-per-semitone" => cfg.bins_per_semitone = parse_usize(v, a)?,
            "--harmonics" => cfg.harmonics = parse_usize(v, a)?,
            "--lambda" => cfg.lambda = parse_f64(v, a)?,
            "--iterations" => cfg.iterations = parse_usize(v, a)?,
            "--rule" => {
                cfg.rule = match v {
                    "ista" => Rule::Ista,
                    "kl" => Rule::Kl,
                    _ => return Err("--rule 只能是 ista 或 kl".to_string()),
                }
            }
            "--theta-hi" => cfg.theta_hi = parse_f64(v, a)?,
            "--theta-lo" => cfg.theta_lo = parse_f64(v, a)?,
            "--gamma" => cfg.gamma = parse_f64(v, a)?,
            "--onset-c" => cfg.onset_c = parse_f64(v, a)?,
            "--onset-window" => cfg.onset_window = parse_usize(v, a)?,
            "--onset-min-gap" => cfg.onset_min_gap = parse_usize(v, a)?,
            "--onset-tol" => cfg.onset_tolerance = parse_usize(v, a)?,
            "--harmonic-gate" => cfg.harmonic_gate = parse_f64(v, a)?,
            "--frame-sparsity" => cfg.frame_sparsity = parse_f64(v, a)?,
            "--semitone-nms" => cfg.semitone_nms = parse_usize(v, a)?,
            "--top-k" => cfg.top_k = parse_usize(v, a)?,
            "--event-gate" => cfg.event_gate = parse_f64(v, a)?,
            "--lref" => {
                cfg.l_ref = parse_f64(v, a)?;
                cfg.auto_level = false;
            }
            "--lmax" => {
                cfg.l_max = parse_f64(v, a)?;
                cfg.auto_level = false;
            }
            "--vel-floor" => cfg.vel_floor = parse_u8(v, a)?,
            "--min-frames" => cfg.min_frames = parse_usize(v, a)?,
            "--clusters" => cfg.clusters = parse_usize(v, a)?,
            "--channel" => cfg.channel = parse_u8(v, a)?,
            _ => return Err(format!("未知选项 {}（用 --help 查看用法）", a)),
        }
        i += 2;
    }

    let input = input.ok_or("缺少 --input")?;
    let output = output.ok_or("缺少 --output")?;
    if !cfg.fft_size.is_power_of_two() {
        return Err("--fft-size 必须是 2 的幂".to_string());
    }
    if cfg.hop == 0 || cfg.bpm <= 0.0 || cfg.clusters == 0 || cfg.pitch_hi <= cfg.pitch_lo {
        return Err("参数取值非法（hop/bpm/clusters/pitch 范围）".to_string());
    }
    if cfg.theta_hi <= cfg.theta_lo || cfg.l_max <= cfg.l_ref {
        return Err("需满足 theta_hi > theta_lo 且 lmax > lref".to_string());
    }
    if cfg.vel_floor == 0 || cfg.vel_floor > 127 {
        return Err("--vel-floor 需在 1..127".to_string());
    }

    let report = audio2multitrack_midi::run(&input, &output, &cfg)?;
    println!(
        "完成: {} -> {}\n\
         音频 {:.2}s, {} Hz, {} 声道, {} 帧\n\
         谱通量起音 {}, 音符事件 {} (谐波校验剔除 {}), 音色轨道 {}\n\
         PPQ {}, BPM {}, 规则 {:?}",
        input,
        output,
        report.duration_sec,
        report.sample_rate,
        report.channels,
        report.frames,
        report.onsets,
        report.events,
        report.filtered_events,
        report.tracks,
        cfg.ppq,
        cfg.bpm,
        cfg.rule,
    );
    Ok(())
}
