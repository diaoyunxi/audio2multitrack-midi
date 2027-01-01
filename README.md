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

1. `φ(e) = [基频占比 r₁, 奇次谐波占比, 谐波衰减指数 β, 归一化谱质心, 谱平坦度, 起音陡度]`；
2. 逐维 z-score 标准化；
3. 确定性 k-means（按第 1 维排序等距取初始中心，固定 60 次迭代，结果可复现）；
4. 每个非空簇 = 一条 MIDI 轨道，簇中心经启发式规则给出可读标签与 GM program。

**这不是乐器识别**，只是谱包络分群：`--clusters K` 是「最多轨道数」，空簇不产出空轨。轨道标签（warm/bright/hollow/balanced）与 GM program 仅用于让 MIDI 打开后听感有区分，不代表真实乐器分类。

## 输入与假设

- 输入：**PCM WAV**（16/24/32-bit 整型或 32/64-bit float）。多声道先等幅下混为单通道混合 `x[n]`，即文档第 0 节的 `x(t)=Σᵢ sᵢ(t)+ε(t)`。
- 输出：SMF Type 1，`--ppq` 为 division，Track 0 写 tempo meta（μs/四分音符 = 60e6/BPM）与 4/4 拍号。
- 假设**恒定 BPM**；无速度跟踪、无节拍对齐、无音符量化。
- 力度映射 `L_ref/L_max` 基于已归一化到 `[0,1]` 的音高格 `B`，默认 `-60 / 0` dB。
- 因 `f_{m+12}=2f_m`，字典列不正交（高八度基频 = 低八度二次谐波），分解本身不唯一；`λ`、滞回阈值、时间连续性先验是让 `argmin` 有唯一解的必要条件，不是工程 trick。调参见 `--help`。

## 调参直觉

| 现象 | 调整 |
|---|---|
| 事件太少 | 降低 `--theta-hi/--theta-lo`、`--lambda` |
| 八度误判/鬼音 | 提高 `--lambda`，增大 `--harmonics`，或 `--rule kl` |
| 力度都偏小 | 降低 `--lref` 或提高 `--lmax` |
| 起音切分过碎 | 提高 `--gamma`、`--min-frames` |
| 轨道混在一起 | 增大 `--clusters`，减小 `--hop` 提升时间分辨率 |

## 目录

```
src/dsp.rs         FFT / STFT / 音高格 / 谐波字典 / YIN / HPS
src/wav.rs         WAV 读写（含多声道下混）
src/decompose.rs   ISTA 稀疏分解 / KL-NMF / 归一化
src/events.rs      谱通量 / 滞回 / 力度 / tick
src/timbre.rs      音色特征 / 标准化 / k-means / 标签
src/midi.rs        VLQ / SMF Type 1 写出
src/lib.rs         Config 与主流程 transcribe()
src/main.rs        CLI
examples/gen_demo.rs  合成复音示例音频
tests/pipeline.rs     端到端校验
```

MIT License.
