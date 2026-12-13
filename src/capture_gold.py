"""Capture PyTorch FP32 golden fixtures for every sub-module of Irodori-TTS-v5-Small + DACVAE.

Enables module-by-module SNR verification via:
  rdna_irodori.exe --model Irodori_v5_Small_RDNA_F16.rird --codec Semantic_DACVAE_JA_32d_F32.rdac --verify-gold <out_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def save_f32(out_dir: Path, name: str, tensor: torch.Tensor):
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    arr.tofile(out_dir / f"{name}.f32")
    return list(arr.shape)


def save_i32(out_dir: Path, name: str, tensor: torch.Tensor):
    arr = tensor.detach().to(device="cpu", dtype=torch.int32).contiguous().numpy()
    arr.tofile(out_dir / f"{name}.i32")
    return list(arr.shape)


def main():
    ap = argparse.ArgumentParser(description="Capture PyTorch FP32 golden fixtures for rdna_irodori --verify-gold")
    ap.add_argument("--checkpoint", required=True, help="Path to Irodori-TTS-v5-Small model.safetensors or HF repo")
    ap.add_argument("--codec", required=True, help="Path to Semantic-DACVAE-Japanese-32dim weights.pth or HF repo")
    ap.add_argument("--ref-wav", required=True, help="Path to a clean 48 kHz Japanese speaker reference WAV")
    ap.add_argument("--out-dir", required=True, help="Output directory for golden .f32/.i32/.json fixtures")
    ap.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    ap.add_argument("--irodori-repo", default="", help="Optional local Irodori-TTS repo path")
    ap.add_argument("--dacvae-repo", default="", help="Optional local dacvae repo path")
    args = ap.parse_args()

    for p in (args.irodori_repo, args.dacvae_repo):
        if p and p not in sys.path:
            sys.path.insert(0, p)

    import torchaudio
    from irodori_tts.audio_io import load_audio
    from irodori_tts.guidance import CfgGuidance
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    from irodori_tts.rf import draw_initial_noise, sample_euler_rf_cfg
    from irodori_tts.text_normalization import normalize_text, tag_dropout_text

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = InferenceRuntime.from_key(RuntimeKey(
        checkpoint=args.checkpoint,
        model_device=args.device,
        codec_repo=args.codec,
        model_precision="fp32",
        codec_device=args.device,
        codec_precision="fp32",
    ))
    model, codec = rt.model, rt.codec
    dev = args.device

    raw_text = "[soft breathy giggle]ふふっ、もう、そんな真面目な顔をしてどうしたの？[brief pause]<whisper>ここだけの秘密なんだけど……私、あなたのことがすごく好きなの。</whisper>"
    style_caption = "少しからかうような優しい口調から、後半は耳元でささやくように静かで親密に。"
    norm_text = normalize_text(raw_text, preserve_tags=True)
    untagged_text = tag_dropout_text(norm_text)

    tok_tests = [
        norm_text, untagged_text, "Style: " + style_caption,
        "Voice: 明るく澄んだ響きを持つ、高めの若い女性の声。",
        "[cheerful, excited, animated]わぁ、すごい！[quick gasp]ねえ見て見て、あそこに流れ星が落ちたよ！<fast>早くお願いごとしなきゃ！</fast>",
        "今夜の月明かりは、いつもよりずっと澄み渡っているわね。遠い異国の伝説みたいに、静かで不思議な気持ちになるの。",
        "おかえりなさい。今日も一日、本当にお疲れさま。よかったら、少しだけ私のそばで休んでいかない？",
        "12345 ABC abc ！？「テスト」……—ー",
    ]
    (out_dir / "tokenizer_gold.json").write_text(
        json.dumps([{"text": s, "ids": rt.tokenizer.encode(s).tolist()} for s in tok_tests], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    shapes = {}
    with torch.inference_mode():
        wav_raw, sr_raw = load_audio(args.ref_wav)
        wav_48k = wav_raw.unsqueeze(0)
        if wav_48k.shape[1] != 1:
            wav_48k = wav_48k.mean(dim=1, keepdim=True)
        if sr_raw != codec.sample_rate:
            wav_48k = torchaudio.functional.resample(wav_48k, sr_raw, codec.sample_rate)
        wav_norm = codec._normalize_loudness(wav_48k.squeeze(1)[0], codec.sample_rate, -16.0)
        shapes["ref_wav_48k_norm"] = save_f32(out_dir, "ref_wav_48k_norm", wav_norm)
        ref_latent = codec.encode_waveform(wav_raw.unsqueeze(0), sr_raw, normalize_db=-16.0)
        shapes["ref_latent"] = save_f32(out_dir, "ref_latent", ref_latent)

        text_ids = rt.tokenizer.encode(norm_text).unsqueeze(0).to(dev)
        text_mask = torch.ones_like(text_ids, dtype=torch.bool)
        untagged_ids = rt.tokenizer.encode(untagged_text).unsqueeze(0).to(dev)
        untagged_mask = torch.ones_like(untagged_ids, dtype=torch.bool)
        style_ids = rt.caption_tokenizer.encode("Style: " + style_caption).unsqueeze(0).to(dev)
        style_mask = torch.ones_like(style_ids, dtype=torch.bool)
        voice_ids = rt.caption_tokenizer.encode("Voice: ").unsqueeze(0).to(dev)
        voice_mask = torch.zeros_like(voice_ids, dtype=torch.bool)

        for k, t in [("text_ids", text_ids), ("untagged_ids", untagged_ids), ("style_ids", style_ids), ("voice_ids", voice_ids)]:
            shapes[k] = save_i32(out_dir, k, t)

        text_state, text_mask_out = model.encode_text(text_ids, text_mask)
        untagged_state, _ = model.encode_text(untagged_ids, untagged_mask)
        style_state, style_mask_out = model.encode_style_caption(style_ids, style_mask)
        voice_state, voice_mask_out = model.encode_voice_caption(voice_ids, voice_mask)
        speaker_latent = ref_latent.to(dev)
        speaker_mask = torch.ones((1, speaker_latent.shape[1]), device=dev, dtype=torch.bool)
        speaker_state, speaker_mask_out = model.encode_speaker(speaker_latent, speaker_mask)
        prefix_state, prefix_mask_out = model.encode_prefix(None, None, batch_size=1, device=dev, dtype=torch.float32)

        for k, t in [("text_state", text_state), ("untagged_state", untagged_state), ("style_state", style_state), ("speaker_state", speaker_state)]:
            shapes[k] = save_f32(out_dir, k, t)

        pred_dur = model.predict_duration(
            text_state=text_state, text_mask=text_mask_out,
            voice_state=voice_state, voice_mask=voice_mask_out,
            style_state=style_state, style_mask=style_mask_out,
            speaker_state=speaker_state, speaker_mask=speaker_mask_out,
        )
        shapes["pred_dur"] = save_f32(out_dir, "pred_dur", pred_dur)
        seq_len = int(round(float(pred_dur.item())))
        init_noise = draw_initial_noise(batch_size=1, sequence_length=seq_len, latent_dim=model.config.latent_dim, device=torch.device(dev), seed=42)
        shapes["init_noise"] = save_f32(out_dir, "init_noise", init_noise)

        t0 = torch.tensor([1.0], device=dev, dtype=torch.float32)
        v_step0 = model.forward_with_encoded_conditions(
            x_t=init_noise, t=t0,
            text_state=text_state, text_mask=text_mask_out,
            voice_state=voice_state, voice_mask=voice_mask_out,
            style_state=style_state, style_mask=style_mask_out,
            speaker_state=speaker_state, speaker_mask=speaker_mask_out,
            prefix_state=prefix_state, prefix_mask=prefix_mask_out,
        )
        shapes["v_step0"] = save_f32(out_dir, "v_step0", v_step0)

        guidance = CfgGuidance(cfg_scale_text=3.0, cfg_scale_speaker=5.0, cfg_scale_voice=3.0, cfg_scale_style=5.0, cfg_scale_tag=5.0)
        lat_40 = sample_euler_rf_cfg(
            model=model,
            text_input_ids=text_ids, text_mask=text_mask,
            untagged_text_input_ids=untagged_ids, untagged_text_mask=untagged_mask,
            voice_caption_input_ids=voice_ids, voice_caption_mask=voice_mask,
            style_caption_input_ids=style_ids, style_caption_mask=style_mask,
            speaker_latent=speaker_latent, speaker_mask=speaker_mask,
            prefix_latent=None, prefix_mask=None,
            sequence_length=seq_len, num_steps=40, guidance=guidance, initial_noise=init_noise,
        )
        shapes["lat_40"] = save_f32(out_dir, "lat_40", lat_40)
        wav_40 = codec.decode_latent(lat_40).squeeze()
        shapes["wav_40"] = save_f32(out_dir, "wav_40", wav_40)

    (out_dir / "gold_manifest.json").write_text(json.dumps({
        "raw_text": raw_text, "norm_text": norm_text, "untagged_text": untagged_text,
        "style_caption": style_caption, "seq_len": seq_len, "shapes": shapes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GOLD] Captured all golden fixtures to {out_dir}")


if __name__ == "__main__":
    main()
