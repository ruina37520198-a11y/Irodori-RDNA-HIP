"""Pack Irodori-TTS-v5-Small-MF + Semantic-DACVAE-Fast-Decoder into Zen 5 AVX-512 CPU containers.

1) .icpu (Irodori CPU Model Container, 64-byte aligned):
   Header (48 bytes):
     magic[4]       = b"ICPU"
     version        = 1 (uint32)
     quant_mode     = 0 (bf16), 1 (int8_dit: BF16 encoders + W8A8 DiT), 2 (int8_all: W8A8 MB + DiT)
     n_tensors      = uint32
     meta_offset    = uint64 (JSON metadata)
     meta_len       = uint64
     tok_offset     = uint64 (binary UKOT Unigram tokenizer table)
     tok_len        = uint64
   Directory (n_tensors * 136 bytes):
     name[96]       = UTF-8 null-terminated tensor name
     dtype          = 0 (F32), 1 (BF16_RAW), 2 (BF16_PACK16), 3 (I8_PACK16), 4 (I8_RAW)
     ndim           = uint32
     dims[4]        = uint32[4]  (logical dims, e.g., [N, K])
     offset         = uint64     (64-byte aligned byte offset from file start)
     nbytes         = uint64

   Pre-packed weight layouts (zero runtime repacking, direct AVX-512 outer-product streaming!):
     - BF16_PACK16: W [N, K] -> pad N to 16, K to 2 -> reshape [N_pad/16, 16, K_pad/2, 2]
                    -> transpose (0, 2, 1, 3) => [N_pad/16, K_pad/2, 16, 2] uint16 BF16!
     - I8_PACK16:   W [N, K] -> per-row scale[N_pad] (F32), q = round(W/scale) in [-127,127] (I8),
                    rowsum[N_pad] = sum_k q[n, k] (I32).
                    pad N to 16, K to 4 -> transpose [N_pad/16, K_pad/4, 16, 4] int8!
                    Stored sequentially: [packed_i8] + [pad to 64B] + [scale F32 * N_pad] + [rowsum I32 * N_pad].

2) .ilfm (100% FP32 Fast-Decoder + DACVAE Encoder Container, 64-byte aligned):
   Header (32 bytes):
     magic[4]       = b"ILFM"
     version        = 1 (uint32)
     n_tensors      = uint32
     flags          = uint32 (bit0 = has_dacvae_encoder)
     meta_offset    = uint64
     meta_len       = uint64
   Directory (n_tensors * 104 bytes):
     name[64]       = UTF-8 null-terminated tensor name
     dtype          = 0 (F32_RAW), 5 (F32_PACK16: [N_pad/16, K, 16] F32 for AVX-512 FP32 GEMM!)
     ndim           = uint32
     dims[4]        = uint32[4]
     offset         = uint64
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

ALIGN = 64

DTYPE_F32         = 0
DTYPE_BF16_RAW    = 1
DTYPE_BF16_PACK   = 2
DTYPE_I8_PACK     = 3
DTYPE_I8_RAW      = 4
DTYPE_F32_PACK    = 5
DTYPE_I8_G80_PACK = 6


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def f32_to_bf16_u16(t: torch.Tensor) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 as uint16 numpy array."""
    bf = t.to(torch.float32).to(torch.bfloat16).contiguous()
    return bf.view(torch.uint16).numpy()


def pack_bf16_16x2(t: torch.Tensor) -> bytes:
    """Pack [N, K] tensor into [N_pad/16, K_pad/2, 16, 2] BF16 uint16 bytes."""
    assert t.ndim == 2
    N, K = int(t.shape[0]), int(t.shape[1])
    N_pad = (N + 15) & ~15
    K_pad = (K + 1) & ~1
    u16 = f32_to_bf16_u16(t)
    if N_pad != N or K_pad != K:
        padded = np.zeros((N_pad, K_pad), dtype=np.uint16)
        padded[:N, :K] = u16
        u16 = padded
    # [N_pad/16, 16, K_pad/2, 2] -> [N_pad/16, K_pad/2, 16, 2]
    packed = np.ascontiguousarray(
        u16.reshape(N_pad // 16, 16, K_pad // 2, 2).transpose(0, 2, 1, 3)
    )
    return packed.tobytes()


def pack_i8_16x4(t: torch.Tensor) -> bytes:
    """Pack [N, K] tensor into W8A8 VNNI layout:
       [packed_i8: N_pad/16 * K_pad/4 * 16 * 4] (padded to 64B)
       + [scale: float32[N_pad]] (padded to 64B)
       + [rowsum: int32[N_pad]]
    """
    assert t.ndim == 2
    N, K = int(t.shape[0]), int(t.shape[1])
    N_pad = (N + 15) & ~15
    K_pad = (K + 3) & ~3
    w = t.to(torch.float32).contiguous().numpy()
    amax = np.max(np.abs(w), axis=1)  # [N]
    scale = np.maximum(amax, 1e-8) / 127.0
    q = np.rint(w / scale[:, None]).clip(-127.0, 127.0).astype(np.int8)

    q_pad = np.zeros((N_pad, K_pad), dtype=np.int8)
    q_pad[:N, :K] = q
    scale_pad = np.zeros((N_pad,), dtype=np.float32)
    scale_pad[:N] = scale.astype(np.float32)
    rowsum_pad = np.sum(q_pad.astype(np.int32), axis=1).astype(np.int32)

    packed = np.ascontiguousarray(
        q_pad.reshape(N_pad // 16, 16, K_pad // 4, 4).transpose(0, 2, 1, 3)
    ).tobytes()
    pad1 = b"\x00" * (align_up(len(packed)) - len(packed))
    scale_b = scale_pad.tobytes()
    pad2 = b"\x00" * (align_up(len(scale_b)) - len(scale_b))
    rowsum_b = rowsum_pad.tobytes()
    return packed + pad1 + scale_b + pad2 + rowsum_b


def pack_i8_g80_16x4(t: torch.Tensor) -> bytes:
    """Pack [N, K] tensor into Group-K=80 (20 quads/group) W8A8 VNNI layout:
       [packed_i8: (N_pad/16, n_groups, 20, 16, 4) int8] (padded to 64B)
       + [scale: (N_pad/16, n_groups, 16) float32] (padded to 64B)
       + [rowsum: (N_pad/16, n_groups, 16) int32]
    Zero K-padding waste for both K=1280 (16x80) and K=3680 (46x80)!
    """
    assert t.ndim == 2
    N, K = int(t.shape[0]), int(t.shape[1])
    N_pad = (N + 15) & ~15
    n_strips = N_pad // 16
    n_groups = (K + 79) // 80
    K_pad = n_groups * 80

    w = np.zeros((N_pad, K_pad), dtype=np.float32)
    w[:N, :K] = t.to(torch.float32).contiguous().numpy()
    # [n_strips, 16, n_groups, 80] -> [n_strips, n_groups, 16, 80]
    wg = w.reshape(n_strips, 16, n_groups, 80).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(wg), axis=-1)  # [n_strips, n_groups, 16]
    scale = (np.maximum(amax, 1e-8) / 127.0).astype(np.float32)
    q = np.rint(wg / scale[..., None]).clip(-127.0, 127.0).astype(np.int8)
    rowsum = np.sum(q.astype(np.int32), axis=-1).astype(np.int32)  # [n_strips, n_groups, 16]

    # [n_strips, n_groups, 16, 20, 4] -> [n_strips, n_groups, 20, 16, 4]
    packed = np.ascontiguousarray(
        q.reshape(n_strips, n_groups, 16, 20, 4).transpose(0, 1, 3, 2, 4)
    ).tobytes()
    pad1 = b"\x00" * (align_up(len(packed)) - len(packed))
    scale_b = np.ascontiguousarray(scale).tobytes()
    pad2 = b"\x00" * (align_up(len(scale_b)) - len(scale_b))
    rowsum_b = np.ascontiguousarray(rowsum).tobytes()
    return packed + pad1 + scale_b + pad2 + rowsum_b


def pack_f32_16x1(arr: np.ndarray) -> bytes:
    """Pack [N, K] FP32 array into [N_pad/16, K, 16] FP32 bytes for AVX-512 FP32 outer-product GEMM."""
    assert arr.ndim == 2
    N, K = arr.shape
    N_pad = (N + 15) & ~15
    w = np.asarray(arr, dtype=np.float32)
    if N_pad != N:
        padded = np.zeros((N_pad, K), dtype=np.float32)
        padded[:N, :] = w
        w = padded
    packed = np.ascontiguousarray(w.reshape(N_pad // 16, 16, K).transpose(0, 2, 1))
    return packed.tobytes()


def build_tokenizer_blob(tok_dir: Path) -> bytes:
    """Exact UKOT binary Unigram tokenizer table (compatible with ird_tok)."""
    tj_path = tok_dir / "tokenizer.json"
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "Unigram":
        raise ValueError(f"Expected Unigram tokenizer, got {model.get('type')!r}")

    vocab_list = model["vocab"]
    unk_id = int(model.get("unk_id", 0))
    pieces: list[tuple[str, float, int]] = [(str(p), float(s), 0) for p, s in vocab_list]

    added = tj.get("added_tokens", [])
    max_id = max([len(pieces) - 1] + [int(at["id"]) for at in added])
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
        buf += struct.pack("<fHBB", score, len(b), flags, 0)
        buf += b
    return bytes(buf)


def should_keep_f32(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2:
        return True
    rows, cols = shape
    if rows * cols < 4096:
        return True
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
        "duration_predictor.",
    )
    if name.startswith(keep_prefixes):
        return True
    if ".attention_adaln." in name or ".mlp_adaln." in name:
        return True
    return False


def is_dit_mlp_linear(name: str) -> bool:
    """Main 12-layer DiT MLP hot matrices (w13, w2 — 63.3% of DiT GEMM FLOPs).
    Keeping DiT Attention in BF16 + quantizing MLP with Group-80 W8A8 eliminates
    per-row quantization collapse (0/8 <15 dB drops, MEAN 25.5 dB vs FP32)!"""
    return name.startswith("blocks.") and (".mlp.w13." in name or ".mlp.w2." in name)


def is_speaker_enc_linear(name: str, shape: tuple[int, ...]) -> bool:
    """8-layer SpeakerEnc runs ONCE per reference voice (cached in 4-slot LRU -> 0 ms runtime cost).
    Keeping its 2D weights in F32_PACK raises SpeakerEnc fidelity from 30.9 dB -> >110 dB!"""
    return len(shape) == 2 and name.startswith("speaker_encoder.blocks.")


def pack_icpu(src_safetensors: Path, out_path: Path, mode: str = "bf16") -> None:
    t0 = time.perf_counter()
    tok_blob = build_tokenizer_blob(src_safetensors.parent / "tokenizer")

    with safe_open(str(src_safetensors), framework="pt", device="cpu") as f:
        raw_meta = dict(f.metadata() or {})
        cfg_json = json.loads(raw_meta["config_json"])
        te_json = json.loads(raw_meta["text_encoder_config_json"])
        all_keys = set(f.keys())

        # Collect fused & regular tensors
        consumed = set()
        tensors_to_pack: list[tuple[str, torch.Tensor]] = []

        # 1. Fuse DiT blocks (12 layers): [wq, wk, wv, gate] -> wqkvg; [w1, w3] -> w13
        for i in range(int(cfg_json["num_layers"])):
            qkvg_keys = [
                f"blocks.{i}.attention.wq.weight",
                f"blocks.{i}.attention.wk.weight",
                f"blocks.{i}.attention.wv.weight",
                f"blocks.{i}.attention.gate.weight",
            ]
            tensors_to_pack.append(
                (f"blocks.{i}.attention.wqkvg.weight", torch.cat([f.get_tensor(k) for k in qkvg_keys], dim=0))
            )
            consumed.update(qkvg_keys)

            w13_keys = [f"blocks.{i}.mlp.w1.weight", f"blocks.{i}.mlp.w3.weight"]
            tensors_to_pack.append(
                (f"blocks.{i}.mlp.w13.weight", torch.cat([f.get_tensor(k) for k in w13_keys], dim=0))
            )
            consumed.update(w13_keys)

        # 2. Fuse Speaker & Prefix LatentEncoders (8 layers each)
        for enc_name, n_lay in [("speaker_encoder", int(cfg_json["speaker_layers"])),
                                ("prefix_encoder", int(cfg_json["prefix_layers"]))]:
            for i in range(n_lay):
                qkvg_keys = [
                    f"{enc_name}.blocks.{i}.attention.wq.weight",
                    f"{enc_name}.blocks.{i}.attention.wk.weight",
                    f"{enc_name}.blocks.{i}.attention.wv.weight",
                    f"{enc_name}.blocks.{i}.attention.gate.weight",
                ]
                if all(k in all_keys for k in qkvg_keys):
                    tensors_to_pack.append(
                        (f"{enc_name}.blocks.{i}.attention.wqkvg.weight",
                         torch.cat([f.get_tensor(k) for k in qkvg_keys], dim=0))
                    )
                    consumed.update(qkvg_keys)
                w13_keys = [f"{enc_name}.blocks.{i}.mlp.w1.weight", f"{enc_name}.blocks.{i}.mlp.w3.weight"]
                if all(k in all_keys for k in w13_keys):
                    tensors_to_pack.append(
                        (f"{enc_name}.blocks.{i}.mlp.w13.weight",
                         torch.cat([f.get_tensor(k) for k in w13_keys], dim=0))
                    )
                    consumed.update(w13_keys)

        # 3. Remaining tensors in deterministic sorted order
        for k in sorted(all_keys):
            if k not in consumed:
                tensors_to_pack.append((k, f.get_tensor(k)))

    meta_obj = {
        "format": "icpu-v1",
        "quant_mode": mode,
        "model_config": cfg_json,
        "text_encoder_config": te_json,
    }
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    header_size = 48
    dir_entry_size = 136
    meta_offset = align_up(header_size + len(tensors_to_pack) * dir_entry_size)
    tok_offset = align_up(meta_offset + len(meta_bytes))
    data_cursor = align_up(tok_offset + len(tok_blob))

    entries = []
    payloads = []
    stats = {k: [0, 0] for k in ("f32", "f32_pack", "bf16_raw", "bf16_pack", "i8_pack", "i8_g80", "i8_raw")}

    for name, t in tensors_to_pack:
        shape = tuple(int(d) for d in t.shape)
        if t.dtype == torch.int8:
            dtype_code = DTYPE_I8_RAW
            raw = t.contiguous().numpy().tobytes()
            stats["i8_raw"][0] += 1; stats["i8_raw"][1] += len(raw)
        elif name.endswith("tok_embeddings.weight"):
            # Token embeddings are indexed by row -> raw BF16 (half RAM vs F32, instant lookup!)
            dtype_code = DTYPE_BF16_RAW
            raw = f32_to_bf16_u16(t).tobytes()
            stats["bf16_raw"][0] += 1; stats["bf16_raw"][1] += len(raw)
        elif should_keep_f32(name, shape):
            dtype_code = DTYPE_F32
            raw = t.to(torch.float32).contiguous().numpy().tobytes()
            stats["f32"][0] += 1; stats["f32"][1] += len(raw)
        elif is_speaker_enc_linear(name, shape):
            dtype_code = DTYPE_F32_PACK
            raw = pack_f32_16x1(t.to(torch.float32).contiguous().numpy())
            stats["f32_pack"][0] += 1; stats["f32_pack"][1] += len(raw)
        elif mode == "int8_dit" and is_dit_mlp_linear(name):
            dtype_code = DTYPE_I8_G80_PACK
            raw = pack_i8_g80_16x4(t)
            stats["i8_g80"][0] += 1; stats["i8_g80"][1] += len(raw)
        elif mode == "int8_all":
            dtype_code = DTYPE_I8_G80_PACK
            raw = pack_i8_g80_16x4(t)
            stats["i8_g80"][0] += 1; stats["i8_g80"][1] += len(raw)
        else:
            dtype_code = DTYPE_BF16_PACK
            raw = pack_bf16_16x2(t)
            stats["bf16_pack"][0] += 1; stats["bf16_pack"][1] += len(raw)

        off = align_up(data_cursor)
        entries.append((name, dtype_code, shape, off, len(raw)))
        payloads.append((off, raw))
        data_cursor = off + len(raw)

    qmode_id = {"bf16": 0, "int8_dit": 1, "int8_all": 2}[mode]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(struct.pack(
            "<4sIIIQQQQ",
            b"ICPU", 1, qmode_id, len(entries),
            meta_offset, len(meta_bytes), tok_offset, len(tok_blob)
        ))
        assert out.tell() == header_size
        for name, dtype_code, shape, off, nbytes in entries:
            nb = name.encode("utf-8")
            if len(nb) >= 96:
                raise ValueError(f"Tensor name too long: {name}")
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
    print(f"[OK] Packed {out_path.name} ({total_bytes / 1024**3:.3f} GiB, {total_bytes:,} B) in {dt:.2f}s | mode={mode}")
    for k, (cnt, nb) in stats.items():
        if cnt > 0:
            print(f"     {k:10s}: {cnt:4d} tensors ({nb / 1024**2:7.1f} MiB)")


def fold_weight_norm(sd: dict[str, torch.Tensor], prefix: str) -> tuple[np.ndarray, np.ndarray]:
    wg = sd[f"{prefix}.weight_g"].to(torch.float64)
    wv = sd[f"{prefix}.weight_v"].to(torch.float64)
    b  = sd[f"{prefix}.bias"].to(torch.float32).contiguous().numpy()
    norm = torch.linalg.vector_norm(wv, dim=tuple(range(1, wv.ndim)), keepdim=True)
    w = (wg * (wv / norm)).to(torch.float32).contiguous().numpy()
    return w, b


def snake_pair(sd: dict[str, torch.Tensor], key: str) -> tuple[np.ndarray, np.ndarray]:
    a64 = sd[key].to(torch.float64).reshape(-1)
    alpha = a64.to(torch.float32).contiguous().numpy()
    inv_alpha = (1.0 / (a64 + 1e-9)).to(torch.float32).contiguous().numpy()
    return alpha, inv_alpha


def pack_ilfm(src_fast_pth: Path, out_path: Path, src_dacvae_pth: Path | None = None) -> None:
    """Pack 100% FP32 LFM Fast-Decoder (9.2M, 24 kHz) + Folded DACVAE Encoder (48 kHz)
    + optional full 48 kHz Semantic-DACVAE Decoder (84M, 100% FP32, WeightNorm folded)
    into one zero-copy mmap .ilfm container!
      Header flags:
        bit0 (1) = has 48 kHz DACVAE encoder (enc.*, quant.in_proj.*)
        bit1 (2) = has 48 kHz Semantic-DACVAE decoder (quant.out_proj.*, dac.*)
        bit2 (4) = has 24 kHz LFM Fast-Decoder (dec.*)
    """
    t0 = time.perf_counter()
    payload = torch.load(str(src_fast_pth), map_location="cpu", weights_only=True)
    assert payload["format"] == "semantic-dacvae-fast-decoder" and payload["version"] == 1
    lfm_cfg = payload["decoder"]["config"]
    lfm_sd  = payload["decoder"]["state_dict"]
    enc_kw  = payload["encoder"]["kwargs"]
    enc_sd  = payload["encoder"]["state_dict"]

    items: list[tuple[str, int, tuple[int, ...], bytes]] = []

    def add_f32_raw(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        items.append((name, DTYPE_F32, tuple(int(d) for d in a.shape), a.tobytes()))

    def add_f32_pack(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        assert a.ndim == 2
        items.append((name, DTYPE_F32_PACK, tuple(int(d) for d in a.shape), pack_f32_16x1(a)))

    # --- 1. LFM Fast-Decoder (100% FP32, linear weights pre-packed [N_pad/16, K, 16]!) ---
    add_f32_pack("dec.in_proj.weight", lfm_sd["in_proj.weight"].numpy())
    add_f32_raw("dec.in_proj.bias",    lfm_sd["in_proj.bias"].numpy())
    add_f32_raw("dec.norm.weight",     lfm_sd["norm.weight"].numpy())
    add_f32_pack("dec.head.weight",    lfm_sd["head.weight"].numpy())
    add_f32_raw("dec.head.bias",       lfm_sd["head.bias"].numpy())

    attn_layers = set(int(x) for x in lfm_cfg["attention_layers"])
    for i in range(int(lfm_cfg["num_layers"])):
        p = f"layers.{i}."
        dp = f"dec.b{i}."
        add_f32_raw(dp + "op_in_norm",   lfm_sd[p + "operator_norm.weight"].numpy())
        add_f32_raw(dp + "op_out_norm",  lfm_sd[p + "post_operator_norm.weight"].numpy())
        add_f32_raw(dp + "ffn_in_norm",  lfm_sd[p + "ffn_norm.weight"].numpy())
        add_f32_raw(dp + "ffn_out_norm", lfm_sd[p + "post_ffn_norm.weight"].numpy())

        if i in attn_layers:
            # Fuse q_proj [256, 256] + k_proj [64, 256] + v_proj [64, 256] -> [384, 256] (exact multiple of 16!)
            qkv = np.concatenate([
                lfm_sd[p + "self_attn.q_proj.weight"].numpy(),
                lfm_sd[p + "self_attn.k_proj.weight"].numpy(),
                lfm_sd[p + "self_attn.v_proj.weight"].numpy(),
            ], axis=0)
            add_f32_pack(dp + "attn.qkv.w", qkv)
            add_f32_raw(dp + "attn.g.w",    lfm_sd[p + "self_attn.g_proj.weight"].numpy())
            add_f32_raw(dp + "attn.q_norm", lfm_sd[p + "self_attn.q_norm.weight"].numpy())
            add_f32_raw(dp + "attn.k_norm", lfm_sd[p + "self_attn.k_norm.weight"].numpy())
            add_f32_pack(dp + "attn.o.w",   lfm_sd[p + "self_attn.o_proj.weight"].numpy())
        else:
            add_f32_pack(dp + "conv.in.w",  lfm_sd[p + "conv.in_proj.weight"].numpy())
            # Depthwise conv [256, 1, 7] -> store transposed [7, 256] for direct SIMD channel broadcast!
            dw = lfm_sd[p + "conv.conv.weight"].numpy().squeeze(1)  # [256, 7]
            add_f32_raw(dp + "conv.dw.w",   np.ascontiguousarray(dw.T))  # [7, 256]
            add_f32_pack(dp + "conv.out.w", lfm_sd[p + "conv.out_proj.weight"].numpy())

        # Fuse FFN w1 + w3 -> [2304, 256]
        w13 = np.concatenate([
            lfm_sd[p + "feed_forward.w1.weight"].numpy(),
            lfm_sd[p + "feed_forward.w3.weight"].numpy(),
        ], axis=0)
        add_f32_pack(dp + "ffn.w13.w", w13)
        add_f32_pack(dp + "ffn.w2.w",  lfm_sd[p + "feed_forward.w2.weight"].numpy())

    # --- 2. DACVAE Encoder (100% FP32, WeightNorm folded, Channel-Last [C_out, K*C_in] packed!) ---
    def add_conv1d_from(sd_map: dict[str, torch.Tensor], dst_name: str, src_prefix: str, pack16: bool = True):
        w_oik, b = fold_weight_norm(sd_map, src_prefix)  # [C_out, C_in, K]
        w_2d = np.ascontiguousarray(np.transpose(w_oik, (0, 2, 1))).reshape(w_oik.shape[0], -1)
        if pack16 and w_2d.shape[0] >= 16:
            add_f32_pack(f"{dst_name}.w", w_2d)
        else:
            add_f32_raw(f"{dst_name}.w", w_2d)
        add_f32_raw(f"{dst_name}.b", b)

    def add_convtr1d_from(sd_map: dict[str, torch.Tensor], dst_name: str, src_prefix: str):
        w_iok, b = fold_weight_norm(sd_map, src_prefix)  # [C_in, C_out, K]
        # [K, C_out, C_in] -> flatten [K*C_out, C_in] so single GEMM yields [T_in, K, C_out] -> col2im!
        w_2d = np.ascontiguousarray(np.transpose(w_iok, (2, 1, 0))).reshape(w_iok.shape[2] * w_iok.shape[1], w_iok.shape[0])
        add_f32_pack(f"{dst_name}.w", w_2d)
        add_f32_raw(f"{dst_name}.b", b)

    def add_snake_from(sd_map: dict[str, torch.Tensor], dst_name: str, src_key: str):
        a, ia = snake_pair(sd_map, src_key)
        add_f32_raw(f"{dst_name}.a", a)
        add_f32_raw(f"{dst_name}.ia", ia)

    add_conv1d_from(enc_sd, "enc.in_conv", "encoder.block.0")
    for b_idx in range(4):
        sp = f"encoder.block.{b_idx + 1}.block"
        for r_idx in range(3):
            rp = f"{sp}.{r_idx}.block"
            add_snake_from(enc_sd,  f"enc.b{b_idx}.r{r_idx}.s0", f"{rp}.0.alpha")
            add_conv1d_from(enc_sd, f"enc.b{b_idx}.r{r_idx}.c0", f"{rp}.1")
            add_snake_from(enc_sd,  f"enc.b{b_idx}.r{r_idx}.s1", f"{rp}.2.alpha")
            add_conv1d_from(enc_sd, f"enc.b{b_idx}.r{r_idx}.c1", f"{rp}.3")
        add_snake_from(enc_sd,  f"enc.b{b_idx}.s_down", f"{sp}.3.alpha")
        add_conv1d_from(enc_sd, f"enc.b{b_idx}.down",   f"{sp}.4")
    add_snake_from(enc_sd,  "enc.out_snake", "encoder.block.5.alpha")
    add_conv1d_from(enc_sd, "enc.out_conv",  "encoder.block.6")
    add_conv1d_from(enc_sd, "quant.in_proj", "quantizer.in_proj")

    flags = 1 | 4  # bit0 = dacvae_encoder, bit2 = lfm_fast_decoder
    dac_dec_meta = None

    # --- 3. Optional Full 48 kHz Semantic-DACVAE Decoder (100% FP32, WeightNorm folded, dead watermark stripped!) ---
    if src_dacvae_pth is not None:
        dac_ckpt = torch.load(str(src_dacvae_pth), map_location="cpu", weights_only=True)
        dac_kw = dac_ckpt["metadata"]["kwargs"]
        dac_sd = dac_ckpt["state_dict"]

        add_conv1d_from(dac_sd, "quant.out_proj", "quantizer.out_proj")
        add_conv1d_from(dac_sd, "dac.in_conv",    "decoder.model.0")
        res_indices = (4, 5, 8)
        for b_idx in range(4):
            sp = f"decoder.model.{b_idx + 1}.block"
            add_snake_from(dac_sd,    f"dac.b{b_idx}.s_up", f"{sp}.0.alpha")
            add_convtr1d_from(dac_sd, f"dac.b{b_idx}.up",   f"{sp}.1")
            for r_out, r_src in enumerate(res_indices):
                rp = f"{sp}.{r_src}.block"
                add_snake_from(dac_sd,  f"dac.b{b_idx}.r{r_out}.s0", f"{rp}.0.alpha")
                add_conv1d_from(dac_sd, f"dac.b{b_idx}.r{r_out}.c0", f"{rp}.1")
                add_snake_from(dac_sd,  f"dac.b{b_idx}.r{r_out}.s1", f"{rp}.2.alpha")
                add_conv1d_from(dac_sd, f"dac.b{b_idx}.r{r_out}.c1", f"{rp}.3")
        add_snake_from(dac_sd,  "dac.out_snake", "decoder.wm_model.encoder_block.pre.0.alpha")
        add_conv1d_from(dac_sd, "dac.out_conv",  "decoder.wm_model.encoder_block.pre.1", pack16=False)

        flags |= 2  # bit1 = dacvae_decoder_48k
        dac_dec_meta = {
            "sample_rate": int(dac_kw["sample_rate"]),
            "hop_length": int(np.prod(dac_kw["decoder_rates"])),
            "decoder_dim": int(dac_kw["decoder_dim"]),
            "decoder_rates": [int(x) for x in dac_kw["decoder_rates"]],
            "latent_dim": int(dac_kw["latent_dim"]),
        }

    meta_obj = {
        "format": "ilfm-v1",
        "decoders": (["fast24k", "dacvae48k"] if (flags & 2) else ["fast24k"]),
        "lfm_config": lfm_cfg,
        "encoder_kwargs": {
            "sample_rate": int(enc_kw["sample_rate"]),
            "hop_length": int(np.prod(enc_kw["encoder_rates"])),
            "encoder_dim": int(enc_kw["encoder_dim"]),
            "encoder_rates": [int(x) for x in enc_kw["encoder_rates"]],
            "latent_dim": int(enc_kw["latent_dim"]),
            "codebook_dim": int(enc_kw["codebook_dim"]),
        },
    }
    if dac_dec_meta is not None:
        meta_obj["dacvae_decoder"] = dac_dec_meta
    meta_bytes = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")

    header_size = 32
    dir_entry_size = 104
    meta_offset = align_up(header_size + len(items) * dir_entry_size)
    data_cursor = align_up(meta_offset + len(meta_bytes))

    entries = []
    payloads = []
    for name, dtype_code, shape, raw in items:
        off = align_up(data_cursor)
        entries.append((name, dtype_code, shape, off, len(raw)))
        payloads.append((off, raw))
        data_cursor = off + len(raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(struct.pack("<4sIIIQQ", b"ILFM", 1, len(entries), flags, meta_offset, len(meta_bytes)))
        assert out.tell() == header_size
        for name, dtype_code, shape, off, nbytes in entries:
            nb = name.encode("utf-8")
            assert len(nb) < 64, f"Name too long: {name}"
            name_padded = nb + b"\x00" * (64 - len(nb))
            dims = list(shape) + [0] * (4 - len(shape))
            out.write(struct.pack("<64sII4IQQ", name_padded, dtype_code, len(shape), *dims, off, nbytes))
        out.seek(meta_offset)
        out.write(meta_bytes)
        for off, raw in payloads:
            cur = out.tell()
            if off > cur:
                out.write(b"\x00" * (off - cur))
            out.write(raw)

    total_bytes = out_path.stat().st_size
    dt = time.perf_counter() - t0
    print(f"[OK] Packed {out_path.name} ({total_bytes / 1024**2:.2f} MiB, {total_bytes:,} B) in {dt:.2f}s | tensors={len(entries)} | flags={flags} (100% FP32)")


def main():
    ap = argparse.ArgumentParser(description="Pack Irodori-TTS-v5-Small-MF + DualCodec (24k Fast-Decoder + 48k Semantic-DACVAE) into .icpu/.ilfm")
    ap.add_argument("--mf-src", default="", help="Path to Irodori-TTS-v5-Small-MF model.safetensors (required unless --codec-only)")
    ap.add_argument("--fast-src", default="", help="Path to Semantic-DACVAE-Japanese-32dim-Fast-Decoder weights.pth (required unless --model-only)")
    ap.add_argument("--dacvae-src", default="", help="Optional path to 48 kHz Semantic-DACVAE-Japanese-32dim weights.pth (enables DualCodec .ilfm)")
    ap.add_argument("--out-dir", default="./weights", help="Output directory for packed .icpu and .ilfm files")
    ap.add_argument("--modes", nargs="+", default=["bf16", "int8_dit"], choices=["bf16", "int8_dit", "int8_all"])
    ap.add_argument("--codec-only", action="store_true", help="Only pack codec .ilfm without repacking .icpu")
    ap.add_argument("--model-only", action="store_true", help="Only pack model .icpu without repacking codec .ilfm")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    if not args.model_only:
        if not args.fast_src:
            ap.error("--fast-src is required unless --model-only is set")
        dac_path = Path(args.dacvae_src) if args.dacvae_src and Path(args.dacvae_src).is_file() else None
        if dac_path is not None:
            pack_ilfm(Path(args.fast_src), out_dir / "Irodori_DualCodec_F32.ilfm", src_dacvae_pth=dac_path)
        else:
            pack_ilfm(Path(args.fast_src), out_dir / "FastCodec_24k_F32.ilfm")

    if not args.codec_only:
        if not args.mf_src:
            ap.error("--mf-src is required unless --codec-only is set")
        for m in args.modes:
            pack_icpu(Path(args.mf_src), out_dir / f"Irodori_v5_Small_MF_{m.upper()}.icpu", mode=m)


if __name__ == "__main__":
    main()
