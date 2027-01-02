# audio2multitrack-midi

**纯 Rust / 纯数学公式**：输入一段多声道杂糅（复音混合）的音频，输出**按音色分轨的多轨 MIDI（SMF Type 1）**。

无第三方 crate、无预训练模型、无 ONNX/C 依赖；`Cargo.toml` 的 `[dependencies]` 为空。
实现的是问答文档里那套「估计器 / 正则化优化」公式链，而不是 `MIDI = F(x)` 的闭式解——文档已说明后者不存在。

## 快速开始

```bash
cargo build --release
cargo run --example gen_demo -- demo.wav          # 生成合成复音示例（3 种音色叠加）
cargo run --release -- -i demo.wav -o demo.mid --clusters 3 --bpm 120
cargo test                                       # 单元测试 + 端到端集成测试
```

`demo.mid` 是 Type 1：Track 0 为速度/拍号轨，之后每个音色簇一条轨道，轨内允许复音。

## 公式对照

| 文档章节 | 实现 | 位置 |
|---|---|---|
| 第 0 节 | `argmin D(x, Σsᵢ) + λR(E)`，以字典+稀疏先验近似 | `lib.rs` |
| 第 1 节 | STFT `A[k,t]`；`f_m=440·2^((m-69)/12)`；`B[b,t]=Σ_k A[k,t]φ_b(k)` | `dsp.rs` |
| 第 2 节 | `W[k,m]=Σ_h α_{m,h} g(k·fs/N − h·f_m)`；`min_H ‖A−WH‖²+λ‖h_t‖₁` | `dsp.rs` / `decompose.rs` |
| 第 3 节 | YIN 差分函数 `d'[τ]`、谐波乘积谱 `P[m]`（单音闭式估计器，可复用） | `dsp.rs` |
| 第 4 节 | 谱通量 `O[t]`、滞回 `a_m[t]`、`L_i/v_i`、`Δtick` | `events.rs` |
| 第 5 节 | `0x90|ch` / `0x80|ch`，VLQ delta-time，MThd/MTrk | `midi.rs` |
| 文档未覆盖 | 谐波包络特征 + 确定性 k-means 音色聚类 | `timbre.rs` |

求解器两种，均固定字典 `W` 只更新激活 `H`：

- `--rule ista`：平方距离 + L1，近端梯度 `H ← max(H − η(GH − C) − ηλ, 0)`，`G=WᵀW`、`C=WᵀA`，步长 `η=1/L`（Gershgorin 行和）。
- `--rule kl`：KL-NMF 乘性更新 `H ← H ⊙ (Wᵀ(A/(WH))) / (Wᵀ1)`。

## 按音色分轨怎么做

文档只到「音高/事件」层，没有音色模型。这里把音色定义为**谐波能量分布的 6 维数学特征**，再做无监督分群：

1. `φ(e) = [基频占比 r₁, 奇次谐波占比, 谐波衰减指数 β, 谐波阶数重心, 谐波包络平坦度, 起音陡度]`，全部由该音自身的谐波峰集合 `α_h` 计算，**不含绝对音高信息**（旧版用整帧全谱质心会被同时响的其他音和音区污染）；
2. 逐维 z-score 标准化；
3. 确定性 k-means（按第 1 维排序等距取初始中心，固定 60 次迭代，结果可复现）；
4. 每个非空簇 = 一条 MIDI 轨道，簇中心经启发式规则给出可读标签与 GM program。

**这不是乐器识别**，只是谱包络分群：`--clusters K` 是「最多轨道数」，空簇不产出空轨。轨道标签（warm/bright/hollow/balanced）与 GM program 仅用于让 MIDI 打开后听感有区分，不代表真实乐器分类。

## 输入与假设

- 输入：**PCM WAV**（16/24/32-bit 整型或 32/64-bit float）。多声道先等幅下混为单通道混合 `x[n]`，即文档第 0 节的 `x(t)=Σᵢ sᵢ(t)+ε(t)`。
- 输出：SMF Type 1，`--ppq` 为 division，Track 0 写 tempo meta（μs/四分音符 = 60e6/BPM）与 4/4 拍号。
- 假设**恒定 BPM**；无速度跟踪、无节拍对齐、无音符量化。
- 力度仍是文档线性式 `v = clip(127·(L−L_ref)/(L_max−L_ref), floor, 127)`，但默认改用**本次事件能量的 5%/95% 分位数**自动估计 `L_ref/L_max`，力度下限 `--vel-floor` 默认 20；指定 `--lref/--lmax` 或 `--no-auto-level` 可退回固定值。
- 因 `f_{m+12}=2f_m`，字典列不正交（高八度基频 = 低八度二次谐波），分解本身不唯一。`R(E)` 里补了四组纯代数先验让 `argmin` 有可用唯一解：谐波一致性门限 `--harmonic-gate`、帧内相对稀疏 `--frame-sparsity`、半音轴非极大抑制 `--semitone-nms`、L0 音数上界 `--top-k`，另有事件级复核 `--event-gate`。全部可用 0 关闭。

## 先验与默认值（为什么这样设）

单靠 `‖A−WH‖² + λ‖h_t‖₁` 会把一份能量摊薄到一串相邻半音上（低音区半音间隔小于 `df=fs/N`，字典列高度相关），并产生八度鬼音。逐项修补：

| 先验 | 公式 / 作用 | 默认 |
|---|---|---|
| `--harmonic-gate` | `ρ_m[t] = E₁/(Σ_h E_h)`，`h ← h·clip(ρ/ρ₀,0,1)`；无基频证据的列衰减 | 0.15 |
| `--event-gate` | 事件持续期上重估 `ρ(e)`，低于门限直接剔除 | 0.10 |
| `--frame-sparsity` | 低于帧最大值 `κ` 倍的列置 0 | 0.12 |
| `--semitone-nms` | 半音轴 1D NMS，`h_m ← h_m·1[h_m=max_{|q−m|≤r}h_q]` | 1 |
| `--top-k` | 每帧只保留最大的 k 个激活（L0 投影） | 4 |

起音侧把固定阈值换成平滑谱通量 + 自适应 `μ+c·σ` 阈值（`--onset-c`、`--onset-window`）与最小峰间距（`--onset-min-gap`），避免 log 域把微小波动放大成上百个伪起音。`--require-onset` 的对齐容差由 `--onset-tol` 控制。

## 调参直觉

默认 `fft_size=4096`、`theta=0.25/0.12`。在 `gen_demo` 合成示例上默认参数得到 11 个事件、9 个音高全对、音高命中率 100%、无低音鬼音，3 条音色轨恰好对应 3 组合成音色；CI 每轮会把 `tools/eval_midi.py` 的量化指标随产物一起发布。

| 现象 | 调整 |
|---|---|
| 事件太少 | 降低 `--theta-hi/--theta-lo`、`--lambda`、`--event-gate` |
| 相邻半音连成一串 | 提高 `--semitone-nms`，降低 `--top-k`，或增大 `--fft-size` |
| 八度误判/鬼音 | 提高 `--harmonic-gate`、`--event-gate`、`--lambda`，或 `--rule kl` |
| 力度都偏小 | 提高 `--vel-floor`，或手动指定 `--lref/--lmax` |
| 起音切分过碎 | 提高 `--gamma`、`--onset-c`、`--onset-min-gap`、`--min-frames` |
| 轨道混在一起 | 增大 `--clusters`，减小 `--hop` 提升时间分辨率 |

## 目录

```
src/dsp.rs         FFT / STFT / 音高格 / 谐波字典 / YIN / HPS
src/wav.rs         WAV 读写（含多声道下混）
src/decompose.rs   ISTA / KL-NMF / 谐波一致性 / 稀疏与 NMS 先验
src/events.rs      谱通量 / 自适应起音 / 滞回 / 力度 / 事件级校验 / tick
src/timbre.rs      音色特征 / 标准化 / k-means / 标签
src/midi.rs        VLQ / SMF Type 1 写出
src/lib.rs         Config 与主流程 transcribe()
src/main.rs        CLI
examples/gen_demo.rs  合成复音示例音频
tests/pipeline.rs     端到端校验
tools/eval_midi.py    SMF 解析与转录质量量化（CI 产出 metrics.json）
```

MIT License.
