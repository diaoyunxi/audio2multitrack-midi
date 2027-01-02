//! 多声道杂糅音频 -> 按音色分轨的多轨 MIDI（SMF Type 1）
//!
//! 全部为纯 Rust + 文档中的数学公式，无第三方 crate、无模型权重、无外部运行时。
//! 公式索引（对应问答分享文档）：
//!   第 0 节  x(t)=sum_i s_i(t)+eps，MAP: argmin D(x, sum s_i) + lambda R(E)
//!   第 1 节  STFT A[k,t]；f_m=440*2^((m-69)/12)；CQT 型音高格 B[b,t]=sum_k A phi_b
//!   第 2 节  谐波字典 W[k,m]；min_H ||A-WH||^2 + lambda ||h_t||_1
//!   第 3 节  YIN 差分函数 / 谐波乘积谱（单音闭式近似，作为可复用估计器）
//!   第 4 节  谱通量 O[t]；滞回 a_m[t]；力度 L_i,v_i；Delta tick
//!   第 5 节  0x90|ch / 0x80|ch 报文映射
//!   音色分轨 = 谐波包络特征 + 确定性 k-means（文档未覆盖，属无监督启发式）

pub mod decompose;
pub mod dsp;
pub mod events;
pub mod midi;
pub mod output;
pub mod smf;
pub mod synth;
pub mod timbre;
pub mod wav;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// 平方距离 + L1 稀疏：ISTA 近端梯度
    Ista,
    /// KL 散度 NMF 乘性更新
    Kl,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub fft_size: usize,
    pub hop: usize,
    pub pitch_lo: u8,
    pub pitch_hi: u8,
    pub bins_per_semitone: usize,
    pub harmonics: usize,
    pub lambda: f64,
    pub iterations: usize,
    pub rule: Rule,
    pub theta_hi: f64,
    pub theta_lo: f64,
    pub gamma: f64,
    pub l_ref: f64,
    pub l_max: f64,
    pub bpm: f64,
    pub ppq: u32,
    pub clusters: usize,
    pub min_frames: usize,
    pub require_onset: bool,
    /// --require-onset 的起音对齐容差（帧）
    pub onset_tolerance: usize,
    /// 谐波一致性先验门限 rho0（0 = 关闭）
    pub harmonic_gate: f64,
    /// 每帧相对稀疏截断 kappa（0 = 关闭）
    pub frame_sparsity: f64,
    /// 半音轴非极大抑制半径（0 = 关闭）
    pub semitone_nms: usize,
    /// L0 先验：每帧最多保留的激活数（0 = 关闭）
    pub top_k: usize,
    /// 事件级谐波一致性门限（0 = 关闭）
    pub event_gate: f64,
    /// 自适应起音阈值系数 c
    pub onset_c: f64,
    /// 自适应起音局部窗口（帧）
    pub onset_window: usize,
    /// 起音最小峰间距（帧）
    pub onset_min_gap: usize,
    /// 力度映射 L_ref/L_max 用事件能量分位数自动估计
    pub auto_level: bool,
    /// 力度下限
    pub vel_floor: u8,
    pub channel: u8,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            fft_size: 4096,
            hop: 256,
            pitch_lo: 21,
            pitch_hi: 108,
            bins_per_semitone: 1,
            harmonics: 6,
            lambda: 0.02,
            iterations: 60,
            rule: Rule::Ista,
            theta_hi: 0.25,
            theta_lo: 0.12,
            gamma: 0.0,
            l_ref: -60.0,
            l_max: 0.0,
            bpm: 120.0,
            ppq: 480,
            clusters: 3,
            min_frames: 3,
            require_onset: false,
            onset_tolerance: 6,
            harmonic_gate: 0.15,
            frame_sparsity: 0.12,
            semitone_nms: 1,
            top_k: 4,
            event_gate: 0.10,
            onset_c: 1.6,
            onset_window: 20,
            onset_min_gap: 6,
            auto_level: true,
            vel_floor: 20,
            channel: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Report {
    pub frames: usize,
    pub sample_rate: f64,
    pub channels: usize,
    pub onsets: usize,
    pub events: usize,
    pub filtered_events: usize,
    pub tracks: usize,
    pub duration_sec: f64,
}

fn normalize_grid(grid: &mut [Vec<f64>]) {
    let max = grid
        .iter()
        .flat_map(|r| r.iter())
        .fold(0.0_f64, |a, &v| a.max(v));
    if max > 0.0 {
        for row in grid.iter_mut() {
            for v in row.iter_mut() {
                *v /= max;
            }
        }
    }
}

/// 主流程：WAV -> STFT -> 字典稀疏分解 -> 事件化 -> 音色聚类 -> 多轨 SMF
pub fn transcribe(w: &wav::Wav, cfg: &Config) -> Result<(Vec<midi::TimbreTrack>, Report), String> {
    let fft_size = cfg.fft_size.max(64).next_power_of_two();
    let hop = cfg.hop.max(1);
    let fs = w.sample_rate;
    if fs <= 0.0 || w.samples.is_empty() {
        return Err("音频为空或采样率非法".to_string());
    }

    // 第 1 节
    let frames = dsp::stft_magnitude(&w.samples, fft_size, hop);
    if frames.is_empty() {
        return Err(format!("音频过短，不足一帧 (N={})", fft_size));
    }
    let mut grid = dsp::pitch_grid(
        &frames, fs, fft_size, cfg.pitch_lo, cfg.pitch_hi, cfg.bins_per_semitone,
    );
    normalize_grid(&mut grid);

    // 第 2 节
    let dict = dsp::harmonic_dictionary(
        fft_size, fs, cfg.pitch_lo, cfg.pitch_hi, cfg.harmonics,
    );
    let mut h = match cfg.rule {
        Rule::Ista => decompose::ista(&frames, &dict, cfg.lambda, cfg.iterations),
        Rule::Kl => decompose::nmf_kl(&frames, &dict, cfg.iterations),
    };
    // R(E) 的四项先验：谐波一致性（破解 f_{m+12}=2f_m 八度歧义）
    // + 帧内相对稀疏 + 半音轴 NMS（破解低音区字典列频率重叠）
    // + L0 音数上界
    decompose::harmonic_consistency_gate(
        &mut h, &frames, fs, fft_size, cfg.pitch_lo, cfg.harmonics, cfg.harmonic_gate,
    );
    decompose::frame_sparsity(&mut h, cfg.frame_sparsity);
    decompose::semitone_nms(&mut h, cfg.semitone_nms);
    decompose::top_k_sparsity(&mut h, cfg.top_k);
    decompose::normalize(&mut h);

    // 第 4 节：平滑谱通量 + 自适应阈值/最小峰间距
    let flux = events::smoothed_flux(&grid);
    let onset_set = events::adaptive_onsets(
        &flux, cfg.gamma, cfg.onset_c, cfg.onset_window, cfg.onset_min_gap,
    );
    let ep = events::EventParams {
        theta_hi: cfg.theta_hi,
        theta_lo: cfg.theta_lo,
        hop,
        fs,
        bpm: cfg.bpm,
        ppq: cfg.ppq,
        pitch_lo: cfg.pitch_lo,
        bins_per_semitone: cfg.bins_per_semitone,
        l_ref: cfg.l_ref,
        l_max: cfg.l_max,
        min_frames: cfg.min_frames,
        require_onset: cfg.require_onset,
        onset_tolerance: cfg.onset_tolerance,
        auto_level: cfg.auto_level,
        vel_floor: cfg.vel_floor,
    };
    let mut evs = events::build_events(&h, &grid, &onset_set, &ep);
    let filtered_events = events::filter_by_harmonic_consistency(
        &mut evs, &frames, fs, fft_size, cfg.harmonics, cfg.event_gate,
    );

    // 音色分轨
    let tc = timbre::TimbreConfig {
        harmonics: cfg.harmonics,
        fft_size,
        fs,
        pitch_lo: cfg.pitch_lo,
        bins_per_semitone: cfg.bins_per_semitone,
        clusters: cfg.clusters.max(1),
    };
    let (assign, centers) = timbre::assign_tracks(&evs, &frames, &grid, &tc);
    let mut groups: Vec<Vec<events::NoteEvent>> = vec![Vec::new(); centers.len()];
    for (i, e) in evs.iter().enumerate() {
        let c = assign[i].min(groups.len().saturating_sub(1));
        groups[c].push(e.clone());
    }
    let mut tracks: Vec<midi::TimbreTrack> = Vec::new();
    for (c, g) in groups.into_iter().enumerate() {
        if g.is_empty() {
            continue; // 空簇不产出空轨
        }
        let (label, program) = timbre::describe(&centers[c]);
        tracks.push(midi::TimbreTrack {
            label: label.to_string(),
            program,
            events: g,
        });
    }

    let report = Report {
        frames: frames.len(),
        sample_rate: fs,
        channels: w.channels,
        onsets: onset_set.len(),
        events: evs.len(),
        filtered_events,
        tracks: tracks.len(),
        duration_sec: w.samples.len() as f64 / fs,
    };
    Ok((tracks, report))
}

/// 端到端：读 WAV 文件，写多轨 MIDI 文件
pub fn run(input: &str, output: &str, cfg: &Config) -> Result<Report, String> {
    let w = wav::read_wav(input)?;
    let (tracks, report) = transcribe(&w, cfg)?;
    let mc = midi::MidiConfig { ppq: cfg.ppq, bpm: cfg.bpm, channel: cfg.channel };
    midi::write_file(output, &tracks, &mc)?;
    Ok(report)
}

/// 读 SMF -> 展开音符 -> 加法合成，返回 (PCM, 采样率, 音符数)
pub fn midi_to_pcm(
    input: &str,
    cfg: &synth::SynthConfig,
) -> Result<(Vec<f64>, u32, usize), String> {
    let smf = smf::read_file(input)?;
    let notes = smf::to_play_notes(&smf);
    let n = notes.len();
    let pcm = synth::render(&notes, cfg);
    Ok((pcm, cfg.sample_rate, n))
}

/// MIDI -> WAV（纯数学合成）
pub fn midi_to_wav(
    input: &str,
    output: &str,
    cfg: &synth::SynthConfig,
) -> Result<synth::SynthReport, String> {
    let (pcm, fs, n) = midi_to_pcm(input, cfg)?;
    output::write_wav(output, &pcm, fs)?;
    Ok(synth::SynthReport::from_pcm(&pcm, n, fs))
}

/// MIDI -> MP3（合成 + 外部编码器）
pub fn midi_to_mp3(
    input: &str,
    output: &str,
    sc: &synth::SynthConfig,
    mc: &output::Mp3Config,
) -> Result<(synth::SynthReport, String), String> {
    let (pcm, fs, n) = midi_to_pcm(input, sc)?;
    let tool = output::write_mp3(output, &pcm, fs, mc)?;
    Ok((synth::SynthReport::from_pcm(&pcm, n, fs), tool))
}

/// 播放 MIDI（合成 + 系统播放器）
pub fn play_midi(
    input: &str,
    sc: &synth::SynthConfig,
    player: output::Player,
    volume: f64,
    dry_run: bool,
) -> Result<(synth::SynthReport, String), String> {
    let (mut pcm, fs, n) = midi_to_pcm(input, sc)?;
    let g = volume.max(0.0).min(2.0);
    if (g - 1.0).abs() > 1e-9 {
        for v in pcm.iter_mut() {
            *v = (*v * g).max(-1.0).min(1.0);
        }
    }
    let msg = output::play(&pcm, fs, player, dry_run)?;
    Ok((synth::SynthReport::from_pcm(&pcm, n, fs), msg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_consistent() {
        let c = Config::default();
        assert!(c.fft_size.is_power_of_two());
        assert!(c.pitch_hi > c.pitch_lo);
        assert!(c.theta_hi > c.theta_lo);
        assert!(c.l_max > c.l_ref);
    }
}
