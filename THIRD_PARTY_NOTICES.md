# Third-Party Notices

This distribution includes or interoperates with the following third-party software and models:

1. **Irodori-TTS v5-Small & Irodori-TTS v5-Small-MF (4-Step MeanFlow)** (`Aratako/Irodori-TTS`, `Aratako/Irodori-TTS-v5-Small`, `Aratako/Irodori-TTS-v5-Small-MF`)
   - License: MIT License
   - Upstream: https://github.com/Aratako/Irodori-TTS
   - Model cards: https://huggingface.co/Aratako/Irodori-TTS-v5-Small, https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF
2. **Semantic-DACVAE-Japanese-32dim & Fast-Decoder (24 kHz LFM)** (`Aratako/Semantic-DACVAE-Japanese-32dim`, `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder`)
   - License: MIT License (derived from Meta/Facebook DACVAE, Apache-2.0)
   - Upstream: https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim, https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder
3. **Facebook Research DACVAE** (`facebookresearch/dacvae`)
   - License: Apache License 2.0
   - Upstream: https://github.com/facebookresearch/dacvae
4. **ModernBERT-ja-310m** (`sbintuitions/modernbert-ja-310m`)
   - License: MIT License
5. **AMD ROCm 10.2 Runtime Libraries (bundled in the GPU Windows portable release ZIP only)**
   - Components: `amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll`, `rocm_kpack.dll`, `libhipblaslt.dll`, `libtensilelite-host.dll`, `origami.dll`, and associated kernel libraries (`rocblas/library/`, `hipblaslt/library/gfx1201/`, `.kpack/blas_lib_gfx1201.kpack`).
   - Licenses: Included verbatim under `licenses/` inside the GPU portable ZIP (MIT / NCSA / Apache-2.0 with LLVM Exception).
   - Note: The Pure-CPU binary (`irodori_cpu.exe`) has **zero** ROCm / external runtime DLL dependencies.
