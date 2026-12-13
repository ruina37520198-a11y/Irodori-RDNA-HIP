"""Pack Irodori-TTS-v5-Small (RF or MeanFlow) .safetensors + tokenizer/ into native .rird container.

Container format: RIRD v1 (64-byte aligned, mirrors .rcv3):
  Header (48 bytes):
    magic[4]       = b"RIRD"
    version        = 1 (uint32)
    quant_mode     = 0 (F16_F32 lossless mixed), 1 (F32 pure), 2 (Q8I_G64_F32)
    n_tensors      = uint32
    meta_offset    = uint64 (JSON config metadata)
    meta_len       = uint64
    tok_offset     = uint64 (binary Unigram tokenizer table)
    tok_len        = uint64
  Directory (n_tensors * 128 bytes):
    name[96]       = UTF-8 null-terminated tensor name
    dtype          = 0 (F32), 1 (F16), 2 (Q8I_G64), 3 (I8)
    ndim           = uint32
    dims[4]        = uint32[4]
    offset         = uint64 (64-byte aligned byte offset from file start)
    nbytes         = uint64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"RIRD"
VERSION = 1
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8I = 2
DTYPE_I8 = 3

ALIGN = 64


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def should_keep_f32(name: str, shape: tuple[int, ...], mode: str) -> bool:
    """Precision policy (matches .rcv3 audio-lossless philosophy):
    Keep 1D norms/biases, conditioning MLPs, AdaLN low-rank projections, in/out latents,
    condition projectors, and duration predictor heads in native FP32.
    Only compress large 2D Transformer matrices (ModernBERT, DiT blocks, Speaker/Prefix encoders).
    """
    if mode == "f32":
        return True
    if len(shape) != 2:
        return True
    rows, cols = shape
    if rows * cols < 4096:
        return True
    # Keep latent input/output, timestep MLPs, AdaLN low-rank, condition projectors, and dur heads in FP32
    keep_prefixes = (
        "in_proj.",
        "out_proj.",
        "cond_module.",
        "delta_cond_module.",
        "text_encoder.",
        "caption_encoder.",
        "style_encoder.",
        "speaker_encoder.in_proj.",
        "prefix_encoder.in_proj.",
        "duration_predictor.token_input_proj.",
        "duration_predictor.token_out_proj.",
        "duration_predictor.scope_rate_out_proj.",
        "duration_predictor.unit_out_proj.",
    )
    if name.startswith(keep_prefixes):
        return True
    if ".attention_adaln." in name or ".mlp_adaln." in name:
        return True
    return False


def build_tokenizer_blob(tok_dir: Path) -> bytes:
    """Serialize HuggingFace Unigram tokenizer.json into a fast binary table for C++20.
    Binary layout:
      uint32 magic = 0x544F4B55 ("UKOT")
      uint32 vocab_size (total tokens including added_tokens, e.g., 102414)
      uint32 unk_id, bos_id, eos_id, pad_id
      uint32 n_added_special (added tokens matched verbatim before Unigram DP)
      For each token i in [0..vocab_size):
        float32 score
        uint16  byte_len
        uint8   flags (bit0 = is_added, bit1 = is_special)
        uint8   reserved
        bytes[byte_len] utf8 piece
    """
    tj_path = tok_dir / "tokenizer.json"
    if not tj_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {tok_dir}")
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "Unigram":
        raise ValueError(f"Expected Unigram tokenizer, got {model.get('type')!r}")

    vocab_list = model["vocab"]  # list of [piece, score]
    unk_id = int(model.get("unk_id", 0))
    pieces: list[tuple[str, float, int]] = []
    for p, s in vocab_list:
        sf = float(s)
        if not np.isfinite(sf):
            raise ValueError(f"Non-finite unigram score for piece {p!r}: {sf}")
        pieces.append((str(p), sf, 0))

    added = tj.get("added_tokens", [])
    seen_added_ids: set[int] = set()
    max_id = len(pieces) - 1
    for at in added:
        tid = int(at["id"])
        if tid < 0 or tid >= 1_000_000:
            raise ValueError(f"Added token ID out of valid range [0, 1000000): {tid}")
        if tid in seen_added_ids:
            raise ValueError(f"Duplicate added token ID: {tid}")
        seen_added_ids.add(tid)
        if tid > max_id:
            max_id = tid
    if max_id + 1 > len(pieces):
        pieces.extend([("", 0.0, 0)] * (max_id + 1 - len(pieces)))

    bos_id, eos_id, pad_id = 1, 2, 3
    n_added = 0
    for at in added:
        tid = int(at["id"])
        content = str(at["content"])
        is_special = bool(at.get("special", False))
        score = pieces[tid][1] if tid < len(vocab_list) else 0.0
        flags = 1 | (2 if is_special else 0)
        pieces[tid] = (content, score, flags)
        n_added += 1
        if content == "<s>":
            bos_id = tid
        elif content == "</s>":
            eos_id = tid
        elif content == "<pad>":
            pad_id = tid

    buf = bytearray()
    buf += struct.pack("<7I", 0x544F4B55, len(pieces), unk_id, bos_id, eos_id, pad_id, n_added)
    for content, score, flags in pieces:
        b = content.encode("utf-8")
        if len(b) > 65535:
            raise ValueError(f"Token too long: {len(b)}")
        buf += struct.pack("<fHBB", score, len(b), flags, 0)
        buf += b
    return bytes(buf)


def pack_irodori(src_safetensors: Path, out_path: Path, mode: str = "f16") -> None:
    t0 = time.perf_counter()
    tok_dir = src_safetensors.parent / "tokenizer"
    tok_blob = build_tokenizer_blob(tok_dir)

    with safe_open(str(src_safetensors), framework="pt", device="cpu") as f:
        raw_meta = dict(f.metadata() or {})
        cfg_json = json.loads(raw_meta["config_json"])
        te_json = json.loads(raw_meta["text_encoder_config_json"])
        keys = sorted(f.keys())
        # Group DiT blocks.<i>.attention.{wq,wk,wv,gate}.weight and mlp.{w1,w3}.weight
        # back-to-back (exact 256-byte aligned!) so the engine runs 1 fused GEMM with 0 extra VRAM
        # while keeping individual tensor names 100% intact for runtime LoRA patching!
        ordered_keys = []
        used = set()
        for i in range(64):
            qkvg = [
                f"blocks.{i}.attention.wq.weight",
                f"blocks.{i}.attention.wk.weight",
                f"blocks.{i}.attention.wv.weight",
                f"blocks.{i}.attention.gate.weight",
            ]
            if all(k in f.keys() for k in qkvg):
                ordered_keys.extend(qkvg)
                used.update(qkvg)
            w13 = [f"blocks.{i}.mlp.w1.weight", f"blocks.{i}.mlp.w3.weight"]
            if all(k in f.keys() for k in w13):
                ordered_keys.extend(w13)
                used.update(w13)
        for k in keys:
            if k not in used:
                ordered_keys.append(k)
        keys = ordered_keys

        meta_obj = {
            "format": "rird-v1",
            "quant_mode": mode,
            "model_config": cfg_json,
            "text_encoder_config": te_json,
        }
        meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        header_size = 48
        dir_entry_size = 136
        dir_size = len(keys) * dir_entry_size

        meta_offset = align_up(header_size + dir_size)
        tok_offset = align_up(meta_offset + len(meta_bytes))
        data_cursor = align_up(tok_offset + len(tok_blob))

        entries = []
        payloads = []
        counts = {"f32": 0, "f16": 0, "i8": 0}
        bytes_by_dtype = {"f32": 0, "f16": 0, "i8": 0}

        for k in keys:
            t = f.get_tensor(k)
            shape = tuple(int(d) for d in t.shape)
            if len(shape) < 1 or len(shape) > 4 or any(d <= 0 for d in shape):
                raise ValueError(f"Tensor {k} has invalid shape {shape} (require rank 1..4 with positive dims)")

            if t.dtype not in (torch.int8, torch.float16, torch.bfloat16, torch.float32):
                raise ValueError(f"Unsupported source dtype {t.dtype} for tensor {k}")

            if t.dtype == torch.int8:
                dtype_code = DTYPE_I8
                raw = t.contiguous().numpy().tobytes()
                counts["i8"] += 1
                bytes_by_dtype["i8"] += len(raw)
            elif should_keep_f32(k, shape, mode):
                dtype_code = DTYPE_F32
                tf32 = t.to(torch.float32)
                if tf32.numel() and not torch.isfinite(tf32).all():
                    raise ValueError(f"Tensor {k} contains NaN/Inf!")
                raw = tf32.contiguous().numpy().tobytes()
                counts["f32"] += 1
                bytes_by_dtype["f32"] += len(raw)
            else:
                dtype_code = DTYPE_F16
                # Check finiteness and exact FP16 max bound before F16 cast
                tf32 = t.to(torch.float32)
                if tf32.numel() and not torch.isfinite(tf32).all():
                    raise ValueError(f"Tensor {k} contains NaN/Inf!")
                amax = float(tf32.abs().max().item()) if tf32.numel() else 0.0
                if amax > float(torch.finfo(torch.float16).max):
                    raise ValueError(f"Tensor {k} amax={amax} overflows FP16!")
                raw = tf32.to(torch.float16).contiguous().numpy().tobytes()
                counts["f16"] += 1
                bytes_by_dtype["f16"] += len(raw)

            off = align_up(data_cursor)
            entries.append((k, dtype_code, shape, off, len(raw)))
            payloads.append((off, raw))
            data_cursor = off + len(raw)

    quant_mode_id = {"f16": 0, "f32": 1}[mode]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(
            struct.pack(
                "<4sIIIQQQQ",
                MAGIC,
                VERSION,
                quant_mode_id,
                len(entries),
                meta_offset,
                len(meta_bytes),
                tok_offset,
                len(tok_blob),
            )
        )
        assert out.tell() == header_size
        for name, dtype_code, shape, off, nbytes in entries:
            nb = name.encode("utf-8")
            if len(nb) >= 96:
                raise ValueError(f"Tensor name too long ({len(nb)}): {name}")
            name_padded = nb + b"\x00" * (96 - len(nb))
            dims = list(shape) + [0] * (4 - len(shape))
            out.write(struct.pack("<96sII4IQQ", name_padded, dtype_code, len(shape), *dims, off, nbytes))

        out.seek(meta_offset)
        out.write(meta_bytes)
        out.seek(tok_offset)
        out.write(tok_blob)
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
    print(f"[OK] Packed {out_path} ({total_bytes / 1024**3:.3f} GiB, {total_bytes:,} B) in {dt:.2f}s")
    print(f"     mode={mode} | tensors={len(entries)} (F16={counts['f16']} [{bytes_by_dtype['f16']/1024**2:.1f} MB], F32={counts['f32']} [{bytes_by_dtype['f32']/1024**2:.1f} MB], I8={counts['i8']})")
    print(f"     tokenizer_blob={len(tok_blob)/1024**2:.2f} MB | sha256={h.hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to Irodori-TTS model.safetensors")
    ap.add_argument("--out", required=True, help="Output .rird path")
    ap.add_argument("--mode", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()
    pack_irodori(Path(args.src), Path(args.out), args.mode)


if __name__ == "__main__":
    main()
