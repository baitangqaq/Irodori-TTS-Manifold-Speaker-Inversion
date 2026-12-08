#!/usr/bin/env python3
"""Build a manifold-scale N-token Speaker Inversion initialization file (.speaker.safetensors)
for Irodori-TTS v5 directly from reference audio using the frozen 60M Speaker Reference Encoder.

Key properties:
  - Token #0: Global mean of core reference tokens (matches `_prepend_masked_mean_token` & Duration Predictor).
  - Tokens #1..(N-1): Norm-preserving K-Means prototypes at exact `speaker_norm` L2 scale (~29.7).
  - Optional stratified allocation for expressive / high-emotion clips (`--high-emo-dir` + `--high-emo-tokens`).
  - Usable immediately at 0 training steps (`--ref-embed`) or as `speaker_inversion_init_embedding` for gentle warm-start fine-tuning.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def norm_preserving_kmeans(
    X: np.ndarray,
    k: int,
    *,
    n_iter: int = 45,
    seed: int = 42,
) -> np.ndarray:
    """Cluster (N, D) speaker_norm tokens and restore real-manifold L2 norm on every centroid."""
    rng = np.random.default_rng(seed)
    n_samples, dim = X.shape
    if n_samples <= k:
        return X.astype(np.float32, copy=True)

    # k-means++ initialization
    centers = np.empty((k, dim), dtype=np.float32)
    centers[0] = X[int(rng.integers(0, n_samples))]
    for c in range(1, k):
        dists = np.min(np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
        probs = dists / (float(np.sum(dists)) + 1e-12)
        centers[c] = X[int(rng.choice(n_samples, p=probs))]

    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centers = np.copy(centers)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centers[j] = X[mask].mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-5):
            break
        centers = new_centers

    # Averaging shrinks L2 norm due to intra-cluster variance; restore real speaker_norm scale
    target_norm = float(np.mean(np.linalg.norm(X, axis=1)))
    c_norms = np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8
    return (centers * (target_norm / c_norms)).astype(np.float32)


def collect_audio_files(folder: Path) -> list[Path]:
    exts = {".wav", ".flac", ".ogg", ".mp3"}
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"No audio files ({sorted(exts)}) found in {folder}")
    return files


def extract_speaker_tokens(runtime, audio_files: list[Path], patch_sequence_with_mask) -> np.ndarray:
    """Encode audio files through DACVAE -> frozen speaker_encoder -> speaker_norm."""
    all_tokens: list[np.ndarray] = []
    with torch.no_grad():
        for wav_path in audio_files:
            lat = runtime.codec.encode_file(wav_path)[0].to(
                runtime.model.device, dtype=runtime.model.dtype
            )
            lat_b = lat.unsqueeze(0)
            mask_b = torch.ones((1, lat.shape[0]), dtype=torch.bool, device=lat.device)
            patched, pmask = patch_sequence_with_mask(
                lat_b, mask_b, runtime.model.cfg.speaker_patch_size
            )
            spk = runtime.model.speaker_norm(runtime.model.speaker_encoder(patched, pmask))
            all_tokens.append(spk[0].float().cpu().numpy())
    return np.concatenate(all_tokens, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a 64-token manifold-initialized .speaker.safetensors embedding for Irodori-TTS v5."
    )
    parser.add_argument(
        "--irodori-root",
        type=Path,
        default=Path("."),
        help="Path to the cloned Aratako/Irodori-TTS repository root (added to sys.path).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to Irodori-TTS v5 checkpoint (.safetensors or .pt).",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        required=True,
        help="Directory of clean core reference audio clips (lossless / high-SNR preferred).",
    )
    parser.add_argument(
        "--high-emo-dir",
        type=Path,
        default=None,
        help="Optional directory of expressive / high-emotion clips (crying, shouting, etc.) for stratified prototypes.",
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=64,
        help="Total number of speaker tokens (default: 64; token #0 is the global mean summary token).",
    )
    parser.add_argument(
        "--high-emo-tokens",
        type=int,
        default=8,
        help="Number of prototype tokens reserved for --high-emo-dir when provided (default: 8, ~12.5%% of 64).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path ending with '.speaker.safetensors'.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for encoding (default: cuda if available).",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["bf16", "fp32"],
        default="bf16",
        help="Model precision for encoding (default: bf16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for k-means++ initialization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_tokens < 2:
        raise ValueError("--num-tokens must be >= 2")
    if not str(args.out).endswith(".speaker.safetensors"):
        raise ValueError(f"--out must end with '.speaker.safetensors', got: {args.out}")

    repo_root = args.irodori_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    from irodori_tts.model import patch_sequence_with_mask
    from irodori_tts.speaker_inversion import save_speaker_inversion_safetensors

    core_files = collect_audio_files(args.ref_dir)
    hi_files = collect_audio_files(args.high_emo_dir) if args.high_emo_dir is not None else []

    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=args.checkpoint,
            model_device=args.device,
            codec_device=args.device,
            model_precision=args.precision,
        )
    )

    print(f"Encoding {len(core_files)} core reference clips ({args.precision})...")
    core_tokens = extract_speaker_tokens(runtime, core_files, patch_sequence_with_mask)
    token0 = core_tokens.mean(axis=0, keepdims=True).astype(np.float32)

    if hi_files:
        k_hi = max(1, min(int(args.high_emo_tokens), args.num_tokens - 2))
        k_core = args.num_tokens - 1 - k_hi
        print(f"Encoding {len(hi_files)} expressive clips (allocating {k_hi}/{args.num_tokens} tokens)...")
        hi_tokens = extract_speaker_tokens(runtime, hi_files, patch_sequence_with_mask)
        core_protos = norm_preserving_kmeans(core_tokens, k=k_core, seed=args.seed)
        hi_protos = norm_preserving_kmeans(hi_tokens, k=k_hi, seed=args.seed)
        embed = np.concatenate([token0, core_protos, hi_protos], axis=0)
    else:
        core_protos = norm_preserving_kmeans(core_tokens, k=args.num_tokens - 1, seed=args.seed)
        embed = np.concatenate([token0, core_protos], axis=0)

    runtime.unload()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_speaker_inversion_safetensors(args.out, {"speaker_embedding": torch.from_numpy(embed)})

    mean_l2 = float(np.mean(np.linalg.norm(embed, axis=1)))
    real_mean = core_tokens.mean(axis=0)
    cos_sim = float(
        np.dot(embed.mean(axis=0), real_mean)
        / (np.linalg.norm(embed.mean(axis=0)) * np.linalg.norm(real_mean) + 1e-8)
    )
    print(
        f"Saved {args.out} | shape={embed.shape} | mean_L2={mean_l2:.2f} | "
        f"cos_to_core_mean={cos_sim:.4f} | size={args.out.stat().st_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
