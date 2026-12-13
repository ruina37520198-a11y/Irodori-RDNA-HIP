"""Pack Semantic-DACVAE-Japanese-32dim weights.pth into native 100% FP32 .rdac container.

Sacred Vocoder Invariant: ZERO quantization in DACVAE encoder/decoder!
Optimizations baked losslessly at pack time (FP64 -> FP32):
  1. Strip all dead watermark tensors (wm_model.post/decoder/msg_processor, unused ELU/causal branches).
  2. Fold WeightNorm (weight_g * weight_v / ||weight_v||_2) in FP64 -> FP32.
  3. Store Conv1d weights in Channel-Last GEMM layout [C_out, K, C_in] and ConvTranspose1d in
     [K * C_out, C_in] (row-major [K, C_out, C_in] so single GEMM produces [T_in, K, C_out] -> col2im!).
  4. Precompute Snake1d inv_alpha = 1.0 / (alpha + 1e-9) in FP64 -> FP32.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

MAGIC = b"RDAC"
VERSION = 1
ALIGN = 64


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


ALLOWED_REAL_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _req_real_float(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dtype not in ALLOWED_REAL_FLOAT_DTYPES:
        raise ValueError(f"Unsupported source dtype {t.dtype} for {name}")
    return t


def fold_weight_norm(sd: dict[str, torch.Tensor], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    """Fold PyTorch weight_norm(dim=0): w = g * v / ||v||_2(dim=(1,2)) in FP64 -> FP32."""
    wg_raw = _req_real_float(sd[f"{prefix}.weight_g"], f"{prefix}.weight_g")
    wv_raw = _req_real_float(sd[f"{prefix}.weight_v"], f"{prefix}.weight_v")
    b_raw  = _req_real_float(sd[f"{prefix}.bias"],     f"{prefix}.bias")
    if wv_raw.ndim != 3 or tuple(wg_raw.shape) != (int(wv_raw.shape[0]), 1, 1):
        raise ValueError(f"Unexpected weight_norm shapes in {prefix}: weight_v={tuple(wv_raw.shape)}, weight_g={tuple(wg_raw.shape)}")
    wg = wg_raw.to(torch.float64)
    wv = wv_raw.to(torch.float64)
    if not torch.isfinite(wg).all() or not torch.isfinite(wv).all():
        raise ValueError(f"Non-finite weight_norm parameters in {prefix}")
    # PyTorch weight_norm dim=0 computes L2 norm over all dims except dim 0
    norm = torch.linalg.vector_norm(wv, dim=tuple(range(1, wv.ndim)), keepdim=True)
    if (norm <= 0).any() or not torch.isfinite(norm).all():
        raise ValueError(f"Zero or non-finite weight_v L2 norm in {prefix}")
    w = (wg * (wv / norm)).to(torch.float32).contiguous().numpy()
    b = b_raw.to(torch.float32).contiguous().numpy()
    if not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError(f"Non-finite folded conv weight/bias in {prefix}")
    return w, b


def conv1d_tc_weight(w_oik: np.ndarray) -> np.ndarray:
    """[C_out, C_in, K] -> [C_out, K, C_in] contiguous for Channel-Last im2col GEMM."""
    return np.ascontiguousarray(np.transpose(w_oik, (0, 2, 1)), dtype=np.float32)


def convtr1d_tc_weight(w_iok: np.ndarray) -> np.ndarray:
    """[C_in, C_out, K] -> [K, C_out, C_in] contiguous so GEMM(W_t, X_tc^T) yields [T_in, K, C_out]."""
    return np.ascontiguousarray(np.transpose(w_iok, (2, 1, 0)), dtype=np.float32)


def snake_pair(sd: dict[str, torch.Tensor], key: str) -> tuple[np.ndarray, np.ndarray]:
    a64 = _req_real_float(sd[key], key).to(torch.float64).reshape(-1)
    if not torch.isfinite(a64).all():
        raise ValueError(f"Non-finite Snake1d alpha in {key}")
    denom = a64 + 1e-9
    if (denom.abs() < 1e-12).any():
        raise ValueError(f"Singular Snake1d alpha + 1e-9 in {key}")
    alpha = a64.to(torch.float32).contiguous().numpy()
    inv_alpha = (1.0 / denom).to(torch.float32).contiguous().numpy()
    if not np.isfinite(alpha).all() or not np.isfinite(inv_alpha).all():
        raise ValueError(f"Non-finite Snake1d output in {key}")
    return alpha, inv_alpha


def pack_dacvae(src_pth: Path, out_path: Path) -> None:
    t0 = time.perf_counter()
    ckpt = torch.load(str(src_pth), map_location="cpu", weights_only=True)
    kwargs = ckpt["metadata"]["kwargs"]
    sd = ckpt["state_dict"]

    tensors: list[tuple[str, np.ndarray]] = []

    def add_conv(dst_name: str, src_prefix: str):
        w, b = fold_weight_norm(sd, src_prefix)
        tensors.append((f"{dst_name}.w", conv1d_tc_weight(w)))
        tensors.append((f"{dst_name}.b", b))

    def add_convtr(dst_name: str, src_prefix: str):
        w, b = fold_weight_norm(sd, src_prefix)
        tensors.append((f"{dst_name}.w", convtr1d_tc_weight(w)))
        tensors.append((f"{dst_name}.b", b))

    def add_snake(dst_name: str, src_key: str):
        a, ia = snake_pair(sd, src_key)
        tensors.append((f"{dst_name}.a", a))
        tensors.append((f"{dst_name}.ia", ia))

    # --- Quantizer in_proj / out_proj (k=1) ---
    add_conv("quant.in_proj", "quantizer.in_proj")
    add_conv("quant.out_proj", "quantizer.out_proj")

    # --- Encoder ---
    add_conv("enc.in_conv", "encoder.block.0")
    for b_idx in range(4):
        sp = f"encoder.block.{b_idx + 1}.block"
        for r_idx in range(3):
            rp = f"{sp}.{r_idx}.block"
            add_snake(f"enc.b{b_idx}.r{r_idx}.s0", f"{rp}.0.alpha")
            add_conv(f"enc.b{b_idx}.r{r_idx}.c0", f"{rp}.1")
            add_snake(f"enc.b{b_idx}.r{r_idx}.s1", f"{rp}.2.alpha")
            add_conv(f"enc.b{b_idx}.r{r_idx}.c1", f"{rp}.3")
        add_snake(f"enc.b{b_idx}.s_down", f"{sp}.3.alpha")
        add_conv(f"enc.b{b_idx}.down", f"{sp}.4")
    add_snake("enc.out_snake", "encoder.block.5.alpha")
    add_conv("enc.out_conv", "encoder.block.6")

    # --- Decoder (active non-watermark chain ONLY!) ---
    add_conv("dec.in_conv", "decoder.model.0")
    # In DecoderBlock.forward: active indices are block[0] (Snake), block[1] (ConvTr),
    # block[4] (ResUnit d=1), block[5] (ResUnit d=3), block[8] (ResUnit d=9)!
    res_indices = (4, 5, 8)
    for b_idx in range(4):
        sp = f"decoder.model.{b_idx + 1}.block"
        add_snake(f"dec.b{b_idx}.s_up", f"{sp}.0.alpha")
        add_convtr(f"dec.b{b_idx}.up", f"{sp}.1")
        for r_out, r_src in enumerate(res_indices):
            rp = f"{sp}.{r_src}.block"
            add_snake(f"dec.b{b_idx}.r{r_out}.s0", f"{rp}.0.alpha")
            add_conv(f"dec.b{b_idx}.r{r_out}.c0", f"{rp}.1")
            add_snake(f"dec.b{b_idx}.r{r_out}.s1", f"{rp}.2.alpha")
            add_conv(f"dec.b{b_idx}.r{r_out}.c1", f"{rp}.3")
    # Final output head: wm_model.encoder_block.pre[0] (Snake1d 96) -> pre[1] (NormConv1d 96->1 k=7) -> Tanh
    add_snake("dec.out_snake", "decoder.wm_model.encoder_block.pre.0.alpha")
    add_conv("dec.out_conv", "decoder.wm_model.encoder_block.pre.1")

    meta_obj = {
        "format": "rdac-v1",
        "sample_rate": int(kwargs["sample_rate"]),
        "hop_length": int(np.prod(kwargs["encoder_rates"])),
        "encoder_dim": int(kwargs["encoder_dim"]),
        "encoder_rates": [int(x) for x in kwargs["encoder_rates"]],
        "latent_dim": int(kwargs["latent_dim"]),
        "decoder_dim": int(kwargs["decoder_dim"]),
        "decoder_rates": [int(x) for x in kwargs["decoder_rates"]],
        "codebook_dim": int(kwargs["codebook_dim"]),
    }
    meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")

    header_size = 32
    dir_entry_size = 96
    meta_offset = align_up(header_size + len(tensors) * dir_entry_size)
    data_cursor = align_up(meta_offset + len(meta_bytes))

    entries = []
    payloads = []
    for name, arr in tensors:
        if arr.ndim < 1 or arr.ndim > 4 or any(int(d) <= 0 for d in arr.shape):
            raise ValueError(f"Tensor {name} has invalid shape {arr.shape} (require rank 1..4 with positive dims)")
        raw = arr.tobytes()
        off = align_up(data_cursor)
        entries.append((name, arr.shape, off, len(raw)))
        payloads.append((off, raw))
        data_cursor = off + len(raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(struct.pack("<4sIIIQQ", MAGIC, VERSION, len(entries), 0, meta_offset, len(meta_bytes)))
        assert out.tell() == header_size
        for name, shape, off, nbytes in entries:
            nb = name.encode("utf-8")
            assert len(nb) < 60, f"Name too long: {name}"
            name_padded = nb + b"\x00" * (60 - len(nb))
            dims = list(shape) + [0] * (4 - len(shape))
            out.write(struct.pack("<60sI4IQQ", name_padded, len(shape), *dims, off, nbytes))
        out.seek(meta_offset)
        out.write(meta_bytes)
        for off, raw in payloads:
            cur = out.tell()
            if off > cur:
                out.write(b"\x00" * (off - cur))
            out.write(raw)

    total_bytes = out_path.stat().st_size
    dt = time.perf_counter() - t0
    h = hashlib.sha256()
    with open(out_path, "rb") as rf:
        while chunk := rf.read(8 * 1024 * 1024):
            h.update(chunk)
    print(f"[OK] Packed {out_path} ({total_bytes / 1024**2:.2f} MiB, {total_bytes:,} B) in {dt:.2f}s")
    print(f"     active_tensors={len(entries)} (100% native FP32, WeightNorm folded, dead watermark stripped)")
    print(f"     sha256={h.hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to Semantic-DACVAE weights.pth")
    ap.add_argument("--out", required=True, help="Output .rdac path")
    args = ap.parse_args()
    pack_dacvae(Path(args.src), Path(args.out))


if __name__ == "__main__":
    main()
