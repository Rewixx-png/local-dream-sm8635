# Local Dream — Snapdragon 8s Gen 3 (SM8635) & Qwen-Image 2.1 Edition

Android on-device Stable Diffusion & DiT image generation app with dedicated local support for **Qwen-Image 2.1** and **Qwen-Image 2.1 Turbo** on **Snapdragon 8s Gen 3 (SM8635 / Hexagon v73, 4 MiB VTCM, Adreno 735)** — tested for compatibility across **iQOO Z9 Turbo** (12/16 GB RAM, Android 16) while preserving full compatibility with Snapdragon 8 Gen 2 (SM8550), 8 Gen 3 (SM8650), 8 Elite (SM8750+), SD1.5, SDXL, Z-Image, FLUX.2/3, and Krea 2.

## Why SM8635 Needed a Dedicated Inference Path

Snapdragon 8s Gen 3 (`SM8635`) is **not** equivalent to Snapdragon 8 Gen 3 (`SM8650`):

| Property | SM8635 (8s Gen 3) | SM8650 (8 Gen 3) | SM8550 (8 Gen 2) |
| --- | --- | --- | --- |
| Hexagon DSP Arch | **v73** (`ndev=1`) | v75 | v73 (`ndev=1`) |
| VTCM | **4 MiB** | 8 MiB | 8 MiB |
| FP16 HMX | **Unsupported / returns zeros** | Supported | Supported |
| INT8 HMX (`weight.b`) | **Supported** | Supported | Supported |
| FastRPC 32-bit IOVA | ~2.0–2.5 GiB (probed in 256 MiB steps) | ~3.1 GiB | ~2.0–3.0 GiB |

### Key Architectural Fixes Implemented

1. **INT8 HMX Backend & Runtime 3-Way HMX Capability Probe (`ggml-hexagon`)**
   - Startup probe tests **FP16 HMX**, **INT8 W8A8 HMX (`Q4_0`/`Q8_0`)**, and **ConvRot (`weight.n:2x` vs in-VTCM `weight.b:deep` unpack)** at session init.
   - Automatically latches `hmx_i8only` when FP16 HMX fails/returns zeros (no whitelist-only bypass).
   - Routes `Q4_0` / `Q8_0` / `F8_E4M3` / `MXFP4` 2D matmuls (Qwen3-VL-8B text encoder & DiT boundary linears) to INT8 HMX (`matmul-w8a8.c`).
   - Routes DiT attention to INT8 HMX Flash Attention with key-partitioning (`flash-attn-w8a8.c`) sized for 4 MiB VTCM.
   - Prevents F16 Conv2D/Conv3D HMX weight repacking when FP16 HMX is inactive.
2. **ConvRot W4A8 with Automatic In-VTCM W8A8 & CPU Fallbacks**
   - Native `weight.n:2x` runs when hardware-verified; if `weight.n:2x` fails probe while `weight.b:deep` passes, `op_matmul_convrot` transparently unpacks packed 4-bit nibbles in VTCM to signed `int8` and runs `weight.b:deep` on INT8 HMX using the exact same `dit-convrot.safetensors` weights (~2.31 MiB min VTCM for `K=12288`, fits 4 MiB VTCM).
   - Exact VTCM budget check in `supports_op` + multi-threaded NEON/scalar CPU `GGML_OP_MUL_MAT_CONVROT` fallback (`ggml-cpu`).
3. **v73 Stability, Graph Cutting & Memory Streaming**
   - Qwen-Image 2.1 graph cutting (`mark_graph_cut`) + 256 MiB-step FastRPC `vmem` measurement + automatic `--max-vram` budgeting and `all=disk` weight streaming.
   - v73 16-bit 2D DMA descriptor splitting, pre-v79 `Vqf32` GroupNorm fix + 4 MiB VTCM vector-chunking fix, RMSNorm-SiLU DMA fix, work-queue barrier fix, safe HMX power-on/degradation, and `soft-fail` on v73/v75 so DSP errors never crash `127.0.0.1:8081`.
   - Qwen-Image 2.1 WanVAE routed to CPU (`vae=CPU`, `vae_conv_direct=false`) with spatial tiling (`tile_size=48` latents) above 512×512 to avoid v73 FP16 HMX zeros and OOM at 1024×1024.
   - Output pixel content validator (`min`/`max`/`mean`/`std`) detects blank/constant corrupted outputs.
4. **Android Integration**
   - Explicit `DitEngine.SocProfile` separating `SM8635` (v73, 4 MiB VTCM, broken FP16 HMX, 512px default Qwen, low-RAM streaming ON) from `SM8650` and `SM8550`, keeping `SM8635` out of the 8 MiB SD1.5 QNN bucket (`"min"`).
   - Settings toggles for **DiT low RAM mode** and **DiT CPU fallback**, structured error messages (`htp_session_lost`, `htp_compute_limit`, `dit_corrupt_output`), and startup capability logging.
   - Package ID `io.github.xororz.localdream` preserved for drop-in compatibility.

## Building on GitHub Actions

This repository builds the complete ARM64 APK and runs simulator + unit checks automatically on GitHub Actions (`.github/workflows/build-apk.yml`):

1. **`dit-engine-and-sim-tests`**: Builds `libdit_engine.so` + Hexagon skels (`v73..v85`), verifies zero `__qf_*` undefined symbols in all skels, runs the host C++ ConvRot test (`tests/test_convrot_cpu.cpp`), and runs `hexagon-sim -mv73` (4 MiB VTCM) tests (`tests/test_convrot_sim.c` & `tests/test_w8a8_sim.c`).
2. **`core-native`**: Fetches QNN SDK `2.51.0.260929` runtime components, builds `libstable_diffusion_core.so` (`arm64-v8a`), and stages `qnnlibs` + licenses.
3. **`android-apk`**: Runs `ktlintCheck`, `detekt`, `testBasicDebugUnitTest`, and `assembleBasicRelease`, validates APK contents, and uploads `LocalDream_armv8a_3.0.0-alpha.9.apk` as a workflow artifact.

## On-Device Verification (iQOO Z9 Turbo / SM8635)

Physical SM8635 generation must be verified on real hardware (Hexagon simulator validates ISA/numerics, not OEM FastRPC/HMX firmware quirks). See the ADB checklist below:

```bash
# 1. Install ARM64 APK
adb install -r LocalDream_armv8a_3.0.0-alpha.9.apk

# 2. Check device SoC and clear logs
adb shell getprop ro.soc.model
adb logcat -c

# 3. Capture diagnostic logs during Qwen-Image 2.1 Turbo (512x512, 8 steps, batch=1)
adb logcat -v time \
  BackendService:I BgGenService:I GenerationService:I \
  adsprpc:V cdsp:V *:E \
  | grep -E "BackendService|BgGenService|GenerationService|ggml-hex|DitEngine|HMX|ConvRot|fastrpc|adsprpc|htp_" \
  | tee sm8635_qwen21_test.log
```

## License & Attribution

Licensed under **CC BY-NC 4.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full third-party attribution including upstream Local Dream, `happyyzy/stable-diffusion.cpp`, `ggml-org/llama.cpp` MIT kernels, and `AbrahamPaulJ/nightmare-mobile` CC BY-NC 4.0 INT8 HMX drivers).
