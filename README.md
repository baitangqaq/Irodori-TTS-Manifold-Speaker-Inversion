# Manifold-Initialized 64-Token Speaker Inversion for Irodori-TTS v5

English | [简体中文](README_zh.md)

A practical, zero-architecture-change recipe and CLI helper for improving **Speaker Inversion** in [`Aratako/Irodori-TTS`](https://github.com/Aratako/Irodori-TTS) v5 — especially for expressive / high-emotion speech (crying, breathy drama, shouting, anger) and lower-pitched voices.

> **TL;DR**
> Default Speaker Inversion (`16 tokens`, random Gaussian init `init_std=0.02`, no `style_captions`) often loses chest resonance and drifts in timbre under strong `style_caption` guidance.
> Using only native Irodori-TTS v5 options:
> 1. Initialize **64 tokens** directly from the frozen 60M `speaker_encoder + speaker_norm` manifold via **norm-preserving K-Means** (`Token #0` = global mean summary token, matching `DurationPredictor`),
> 2. Annotate training manifests with accurate `style_captions` (`style_missing_rate = 0.0`), and
> 3. Run gentle manifold-preserving fine-tuning (`lr=1e-3`, cosine, 30–80 steps).
>
> Result: a compact **196 KB** `.speaker.safetensors` file that recovers **`+13 to +15 dB`** of low-frequency chest voice (`120–350 Hz`) under intense emotions and matches or outperforms multi-WAV Zero-Shot — **even at 0 training steps**.

---

## Why Default Speaker Inversion Drifts Under Strong Emotion

Looking at `irodori_tts/model.py` and `docs/architecture.md`, three straightforward mechanics explain the gap:

### 1. Key/Value Norm Asymmetry (`k_norm` vs. Unnormalized `wv_speaker`)

In `JointAttention.project_context` and `TextToLatentRFDiT._encode_speaker`:

```python
# JointAttention.project_context
K_speaker = self.k_norm(self.wk_speaker(state))  # RMSNorm -> scale-invariant
V_speaker = self.wv_speaker(state)               # No norm -> linear in ||state||_2

# TextToLatentRFDiT._encode_speaker
if isinstance(inversion, SpeakerInversionEmbedding):
    return inversion(...)                        # Bypasses self.speaker_norm
else:
    speaker = self.speaker_norm(self.speaker_encoder(ref, speaker_mask))
    return _prepend_masked_mean_token(speaker, speaker_mask)
```

- **Zero-Shot path:** Reference latents pass through `speaker_norm` (`RMSNorm(768)`), yielding token L2 norms of **`~29.7`**, with **Token #0** serving as the global mean summary token (which `DurationPredictor` also reads directly).
- **Default Speaker Inversion path:** Bypasses `speaker_norm` and starts from `init_std = 0.02` (initial token L2 norm **`~0.55`**, **54x smaller** than the real manifold).
  - Because Keys are normalized by `k_norm`, attention still routes to the speaker tokens, but **Values (`wv_speaker`) scale linearly with `||state||_2`**, severely attenuating speaker injection.
  - Even after hundreds of steps at `lr=0.01`, random-init tokens typically reach only `L2 ≈ 3.7–5.1` (<18% of real Value magnitude). When `style_captions` are enabled with smaller LR, full-norm `V_style` absorbs most of the gradient and leaves speaker tokens near `L2 ≈ 1.3`.

### 2. Joint Attention Softmax Competition (`16` vs. `64` Tokens)

Each DiT block runs a **single unified Softmax** over `[target, text, speaker, voice, style, prefix]`:
- Multi-WAV Zero-Shot (~45s audio) supplies **~280 full-norm speaker tokens**.
- Default Speaker Inversion supplies only **16 tokens**, competing against **40–60 full-norm ModernBERT `style_caption` tokens** during the high-noise phase (`t ∈ [0.7, 1.0]`) where global F0 and vocal register (chest vs. head/falsetto) are decided.

### 3. Prosody Entanglement Without `style_captions`

When a Speaker Inversion manifest omits `style_captions` (`style_missing_rate = 1.0`), calm speaking prosody gets baked into the speaker tokens, fighting expressive `style_caption` guidance at inference time.

---

## Method & Quickstart

### Step 1: Generate a 64-Token Manifold Prototype (`proto64`)

Run [`init_proto64.py`](init_proto64.py) on clean reference clips (lossless / high-SNR preferred).
- **Token #0** stores the global mean of core reference tokens (aligning with `_prepend_masked_mean_token` and `DurationPredictor`).
- **Tokens #1–63** are K-Means centroids rescaled back to the exact `speaker_norm` L2 norm (`~29.7`).
- Optional `--high-emo-dir` reserves a small stratified budget (e.g. `8/64` tokens, ~12.5%) for expressive/crying clips so real high-emotion vocal-tract formants are preserved without destabilizing neutral speech.

```bash
python init_proto64.py \
  --irodori-root /path/to/Irodori-TTS \
  --checkpoint /path/to/Irodori-TTS-v5-Small/model.safetensors \
  --ref-dir /path/to/clean_refs \
  --out proto64.speaker.safetensors \
  --num-tokens 64 \
  --precision bf16
```

With optional stratified high-emotion clips (e.g. crying / shouting scenes):

```bash
python init_proto64.py \
  --irodori-root /path/to/Irodori-TTS \
  --checkpoint /path/to/Irodori-TTS-v5-Small/model.safetensors \
  --ref-dir /path/to/clean_refs \
  --high-emo-dir /path/to/expressive_refs \
  --high-emo-tokens 8 \
  --out proto64_stratified.speaker.safetensors
```

> **Tip:** `proto64.speaker.safetensors` (196 KB) is **already usable at 0 training steps** via `--ref-embed`.

### Step 2: Add Accurate `style_captions` to Your Training Manifest

Include 2–3 natural Japanese style descriptions matching each utterance's actual delivery (calm, smiling, stern, sad, crying, etc.) so `conditioning/style_missing_rate` stays `0.0`:

```json
{
  "text": "……もう、戻れないんだよね。",
  "latent_path": "latents/sample_01.pt",
  "num_frames": 180,
  "style_captions": [
    "落ち着いた低めのトーンを保ち、静かに感情を滲ませて語る演技。",
    "過度な誇張はなく、自然な間と抑揚をつけて切なく話す。"
  ]
}
```

### Step 3: Gentle Manifold-Preserving Warm-Start Fine-Tuning

See [`configs/train_v5_small_si_warm64.yaml`](configs/train_v5_small_si_warm64.yaml). Key overrides over the official `train_v5_small_speaker_inversion.yaml`:

```yaml
train:
  speaker_inversion_enabled: true
  speaker_inversion_tokens: 64
  speaker_inversion_init_embedding: "path/to/proto64.speaker.safetensors"
  precision: bf16
  learning_rate: 0.001    # Keep LR low — tokens already sit on the real manifold
  lr_scheduler: cosine
  warmup_steps: 8
  min_lr_scale: 0.1
  max_steps: 60           # 30-100 steps (~10-20 epochs)
```

---

## Ablation Results

Evaluated on an expressive 3-beat dramatic crying/breathless benchmark with identical text, seed, and default linear sampler. Metrics are measured via Irodori-TTS v5's frozen **60M Speaker Reference Encoder** cosine similarity and **`120–350 Hz` chest-voice band retention** (`Δ dB` vs. clean reference audio; closer to `0 dB` means better chest-voice preservation):

| Method | Tokens | Mean Token L2 | 60M Speaker Sim (Full / Per-Beat Mean) | `120–350 Hz` Chest Retention | File Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Default random init (16 tok) | 16 | `5.06` | `0.883` / `0.929` | `-26.5 dB` | 49 KB |
| Random init + `style_captions` (underfit) | 16 | `1.31` | `0.879` / `0.902` | `-24.9 dB` | 49 KB |
| Multi-WAV Zero-Shot (~45s) | ~280 | `29.93` | `0.888` / `0.913` | `-16.8 dB` | ~4 MB WAV |
| Zero-training `proto16` (norm fixed only) | 16 | `29.29` | `0.872` / `0.908` | `-29.8 dB` | 49 KB |
| **Zero-training `proto64` (norm + 64 tok)** | **64** | **`29.77`** | **`0.896` / `0.936`** | **`-14.1 dB`** | **196 KB** |
| **`warm64` fine-tuned + timbre-anchored style** | **64** | **`29.77`** | **`0.895` / `0.938`** | **`-11.4 dB`** | **196 KB** |

![64-Token Manifold Warm-Start Ablation](assets/ablation_64tok_en.png)

> **Key takeaway:** Comparing `proto16` vs. `proto64` (both 0 training steps, same data, same `L2 ≈ 29.5`), simply increasing token count from `16 → 64` recovers **`+15.7 dB`** of chest voice under strong emotion, directly confirming the Joint Attention Softmax competition effect.

---

## Practical Tips & Scope

1. **Clean audio beats large muffled datasets:** 50–60s of clean lossless dialogue outperforms several minutes of heavily muffled vocal-separated tracks. If you include vocal-separated expressive clips (e.g. anime crying scenes), filter them by 60M encoder cosine similarity first and allocate `10%–25%` of tokens via `--high-emo-dir`.
2. **Inference settings (default linear sampler works great):**
   - Standard linear sampler (`cfg_scale_speaker 5.5–5.8`, `cfg_scale_style 3.6–4.0`, `cfg_scale_tag 2.2–2.6`, `cfg_min_t 0.5`) works cleanly without touching hidden sampler overrides.
   - For lower-pitched characters in intense scenes, prefix `style_caption` with a timbre anchor (e.g., `元の低めで落ち着いた声質を保ったまま、...`) and avoid out-of-character high-pitched interjections in the text itself (which shift the base CFG velocity `v_full`).
3. **Use `model_precision="bf16"` for inference:** `RuntimeKey` defaults to `fp32`. Explicitly setting `model_precision="bf16"` matches training precision, cuts VRAM and step latency roughly in half, and avoids GPU power spikes / Windows TDR timeouts on long multi-branch CFG batches.
4. **When does this help most?** Voices already heavily represented in pretraining often perform very well in Zero-Shot out of the box. This method delivers the largest gains for **under-represented / distinctive timbres, lower-pitched voices performing extreme emotional shifts, and lightweight deployment (196 KB vs. multi-WAV references)**.

## License

MIT — built for and tested with [`Aratako/Irodori-TTS`](https://github.com/Aratako/Irodori-TTS) v5-Small.
