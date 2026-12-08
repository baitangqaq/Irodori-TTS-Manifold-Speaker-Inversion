# Irodori-TTS v5 Speaker Inversion 进阶指南：用 64-Token 流形热启动解决高情绪音色跑偏

[English](README.md) | 简体中文

> **TL;DR（一句话总结）**
> 官方默认的 Speaker Inversion（`16 tokens` + `init_std=0.02` 随机初始化）在高情绪演绎（哭腔、喘息、大笑、怒斥）下容易变尖、丢胸声，甚至不如直接 Zero-Shot。
> 无需修改任何模型代码，只需要：**① 用冻结的 60M 说话人编码器做 64-Token 满幅度 K-Means 初始化（Token #0 放全局均值）** + **② 给训练数据补齐 `style_captions`** + **③ 低学习率短步数微调（`lr=1e-3`，30–80 步）**，就能用一个 **196 KB** 的 `.speaker.safetensors` 文件在强情绪下把低频胸声拉回 `+13 ~ +15 dB`，稳定追平甚至超越多段音频 Zero-Shot。

---

## 一、为什么默认的 16-Token 随机初始化在强情绪下容易翻车？

对照 `irodori_tts/model.py` 和 `docs/architecture.md` 的前向计算，核心原因其实非常直白，一共有三个：

### 1. Key 归一化了，但 Value 没有归一化（范数差了几十倍）

看 `irodori_tts/model.py` 中 `JointAttention.project_context` 和 `_encode_speaker` 的实现：

```python
# JointAttention.project_context
K_speaker = self.k_norm(self.wk_speaker(state))  # 经过 RMSNorm，对向量长度不敏感
V_speaker = self.wv_speaker(state)               # 没有 Norm，输出幅度与 ||state|| 成正比

# TextToLatentRFDiT._encode_speaker
if isinstance(inversion, SpeakerInversionEmbedding):
    return inversion(...)                        # 直接跳过 self.speaker_norm
else:
    speaker = self.speaker_norm(self.speaker_encoder(ref, speaker_mask))
    return _prepend_masked_mean_token(speaker, speaker_mask)
```

- **走 Zero-Shot 时**：参考音频经过 `speaker_encoder` 和 `speaker_norm` 后，每个说话人 token 的 L2 范数稳定在 **`~29.7`**，且 **Token #0** 是整段音频的全局均值（`docs/architecture.md` 也提到 Duration Predictor 直接读取 Token #0）。
- **走默认 Speaker Inversion 时**：它跳过了 `speaker_norm`，从 `init_std = 0.02`（初始 L2 范数约 **`0.55`**，比正常小了 **54 倍**）开始训练。
  - 由于 Key 经过了 `k_norm`，注意力权重照样会分给这些 token；
  - 但 **Value 没有归一化**，注入主干的音色信号强度直接缩水！实际测下来，传统随机训练跑几百步，token 范数往往也只能爬到 `3.7–5.1`（不到正常值的 1/5）；如果同时开了 `style_captions` 且调低学习率，满幅度的 `style` 会抢走梯度，speaker 范数甚至停在 `1.3` 左右，几乎不起作用。

### 2. Joint Attention 里，16 个 Token 抢不过几十个 Style Token

DiT 每一层的 `JointAttention` 是在**同一个 Softmax** 里同时看 `[目标帧, text, speaker, style]` 的：
- 多段 Zero-Shot（比如 40–50 秒参考音）会送进去 **~280 个满幅度 speaker token**；
- 默认 Speaker Inversion 只有 **16 个 token**，面对 `style_caption` 带来的 **40–60 个满幅度 ModernBERT token**，在决定基频和发声方式的高噪阶段（`t ∈ [0.7, 1.0]`），16 个 token 在 Softmax 里占的权重太小，很容易被 `style` 的通用先验（比如强情绪自动飙高音）直接盖过去。

### 3. 训练时不写 `style_captions`，会把“平淡语气”焊死在音色里

如果训练语料没有 `style_captions`（日志里 `conditioning/style_missing_rate: 1.0`），模型为了降 loss，会把素材原本的平淡语速、平缓语调一并塞进说话人 token。推理时一旦要求强烈情绪，说话人向量和 `style_caption` 就会互相打架，导致声音发僵或变尖。

---

## 二、标准做法：64-Token 流形初始化 + 情绪解耦微调

### 第一步：运行 `init_proto64.py` 生成 64-Token 满幅度初始原型

- **Token #0**：放干净常态语料的全局均值（对齐 `_prepend_masked_mean_token` 和 Duration Predictor）；
- **Tokens #1–63**：用保持真实范数的 K-Means 聚出 63 个代表性声学原型（还原到 `L2 ≈ 29.7`）；
- 可选 `--high-emo-dir`：如果你的语料包含哭戏、怒斥等强情绪片段，可分层分配 `10%–25%`（如 `8/64`）给高情绪原型。

```bash
python init_proto64.py \
  --irodori-root /path/to/Irodori-TTS \
  --checkpoint /path/to/Irodori-TTS-v5-Small/model.safetensors \
  --ref-dir /path/to/clean_refs \
  --out proto64.speaker.safetensors \
  --num-tokens 64 \
  --precision bf16
```

> **提示**：生成出的 `proto64.speaker.safetensors`（196 KB）**哪怕 0 步训练直接 `--ref-embed` 推理**，就已经能追平甚至超越多段 Zero-Shot。

### 第二步：给训练集补齐 `style_captions`

在 `train_manifest.jsonl` 中为每条样本补上符合真实语气的 2–3 条日语 `style_captions`，确认训练日志里 `conditioning/style_missing_rate: 0.0`。

### 第三步：低学习率温和热启动微调

参考 [`configs/train_v5_small_si_warm64.yaml`](configs/train_v5_small_si_warm64.yaml)，在官方模板上设置：
- `speaker_inversion_tokens: 64`
- `speaker_inversion_init_embedding: "path/to/proto64.speaker.safetensors"`
- `learning_rate: 0.001`、`lr_scheduler: cosine`、`max_steps: 60`（30–100 步即可）

---

## 三、对照实验结果

在同一套高情绪三段式哭喘测试脚本、相同 `seed` 与默认线性采样器下，使用冻结 60M 说话人编码器余弦相似度与 `120–350 Hz` 胸声保留度（相对无损原音的 Δ dB，越接近 0 越不发尖）对比：

| 方案 | Token 数 | Token 平均 L2 | 60M 说话人相似度 (全段 / 三段均值) | `120–350 Hz` 胸声保留 | 文件大小 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 默认随机初始化（16 tok） | 16 | `5.06` | `0.883` / `0.929` | `-26.5 dB` | 49 KB |
| 默认随机初始化 + 强解耦（欠拟合） | 16 | `1.31` | `0.879` / `0.902` | `-24.9 dB` | 49 KB |
| Multi-WAV Zero-Shot（~45s） | ~280 | `29.93` | `0.888` / `0.913` | `-16.8 dB` | ~4 MB WAV |
| 零训练 `proto16`（仅修范数） | 16 | `29.29` | `0.872` / `0.908` | `-29.8 dB` | 49 KB |
| **零训练 `proto64`（修范数 + 64 tok）** | **64** | **`29.77`** | **`0.896` / `0.936`** | **`-14.1 dB`** | **196 KB** |
| **`warm64` 热启动微调 + 声质保底提示** | **64** | **`29.77`** | **`0.895` / `0.938`** | **`-11.4 dB`** | **196 KB** |

![64-Token流形热启动消融验收图](assets/ablation_64tok_zh.png)

---

## 四、实用避坑与适用边界

1. **素材宁缺毋滥**：50 秒干净无损原音通常胜过混入大量发闷人声分离素材的 4 分钟语料；若混入剧集高情绪分离素材，建议先用 60M 编码器过滤，再用 `--high-emo-dir` 控制占比在 `10%–25%`。
2. **默认线性采样器足够好用**：无需魔改隐藏采样参数；低沉声线演强情绪时，在 `style_caption` 开头加一句低音保底描述（如 `元の低めで落ち着いた声質を保ったまま、`），并避免台词中出现与角色声区严重冲突的高音拟声词；多段拼接请使用交叉淡化（crossfade）避免硬切爆音。
3. **推理显式开启 `bf16`**：`RuntimeKey` 默认 `fp32`，显式传 `model_precision="bf16"` 可减半显存与单步延迟、降低笔记本显卡瞬时功耗与 Windows TDR 超时风险。
4. **适用边界**：若目标声优在底座预训练语料中覆盖极高，Zero-Shot 本身就能非常接近上限；本方法对**小众音色、低沉声线强情绪反差、以及 196 KB 轻量推理部署**收益最显著。
