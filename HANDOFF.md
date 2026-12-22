# Engineering & AI Handoff Document — Muse Glimmer 1.5 (`gfx1151` 1M + Speculative Decode)

This document captures the full optimization journey, architectural invariants, measured benchmarks, pitfalls, and remaining optimization opportunities for this `muse_legacy` Gufo extension fork (`src/muse_glimmer/`). It is written so an engineer or AI agent can resume work immediately without re-discovering past findings. See also [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md) for the verbose developer journal covering hypotheses, false trails, and lessons learned.

---

## 1. Target Hardware & Reference Models

- **Target Hardware:** AMD Strix Halo APU (**Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151`**), `40` CUs (`80` wave32 SIMDs), `128 GiB` unified memory (`LPDDR5X-8533` 256-bit bus, ~`212 GB/s` sustained memory bandwidth ceiling; `gfx1151` WMMA `16x16x16` FP16->FP32 matrix cores).
- **Primary Target Model:** [`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) — `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf`
  - **Dimensions:** `52` layers (`39` SWA `window = 2048` + `13` NoPE global `Q4_0`-packed KV layers), `H = 6656`, `MLP = 19968`, `heads = 32`, `kv_heads = 2`, `head_dim = 128`, `vocab = 202048`.
  - **Tensor Breakdown (`731` tensors, `16.922 GB` weights):** `365` `Q4_K` (`~12.9 GB`), `53` `Q6_K` (`~4.0 GB`: `26x ffn_down`, `26x attn_v`, `1x output.weight` head `202048x6656` = `1.10 GB`), `313` FP32 vectors/norms/embeddings.
- **Primary Speculative Drafter:** `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (`5` DFlash-2 blocks, `H = 6656`, `heads = 32`, `kv_heads = 8`, `head_dim = 128`, `window = 2048`, `81` tensors / `1.561 GB`, `35/35` block matrices repacked to `kW4A8Q40`).
- **Vision Projector:** `mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf`.
- **Priority Rule:** **Quality and numerical parity first, speed second.** Never trade away accuracy or needle recall for synthetic speedups.

---

## 2. Starting Baseline vs. Current State

| Metric (`Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M` + `dflash-Q4_0`) | Starting Baseline | Current State (Post-15D) |
|---|---:|---:|
| Max GGUF + DFlash context | `32,768` (hardcoded cap) | **`1,048,576` (native 1M)** |
| Device memory @ 1M ctx | OOM / unsupported (>70 GB linear) | **`25.07 GB`** (`22.90 GB` target + `2.17 GB` DFlash) |
| `gufo bench` `pp512 / tg128` | `137.78 / 43.48 tok/s` (@ 8K cap) | **`359+` cold / `64.45 tok/s`** (@ 1M ctx) |
| `gufo bench` `pp2048 / tg128` | `188.46 / 42.52 tok/s` (@ 8K cap) | **`373.09 / 63.13 tok/s`** |
| `gufo bench` `pp4096 / tg128` | `40.37 tok/s` (post-13A) | **`361.73 / 58.82 tok/s`** |
| `gufo bench` `pp16384 / tg128` | `210.58 tok/s` prefill (pre-14A) | **`363.51 / 60.25 tok/s`** |
| `gufo bench` `pp32768 / tg128` | unsupported / slow | **`54.80 tok/s` decode** |
| Live `gufo serve` (uncached, `1M` ctx) | `~25–27 tok/s` @ 5K | **`40.2–50.3 tok/s`** short, **`35–40 tok/s`** @ 7–9K, **`46.7 tok/s`** @ 22K |

*(Undrafted single-token floor `--muse-draft-max 0`: `~8.79 tok/s`, set by reading `~15.8 GB` of target weights per token over LPDDR5X.)*

---

## 3. Complete Phase-by-Phase Optimization Log

### Phase A & Context Expansion (`32K -> 512K -> 1M`)
- **Files:** `runner_options.hpp`, `gguf_plan.hpp/.cpp`, `hip/upload_plan.hpp/.cpp`, `gguf_ops.hip`, `draft_ops.hip`, `hip_drafter.hip`, `gguf_engine_hip.hip`, `session.cpp`, `runner.cpp`, `extension.json`.
- **Changes:**
  1. Raised `kMaxContext` to `1,048,576` (`1M`) for GGUF and DFlash-2 while keeping BF16 safetensors capped at `32,768`.
  2. Converted `RopeTables` angle computation (`p * pow(base, -2i/dim)`) to `double` before casting to `float` (prevents catastrophic precision loss at `p ~ 1,000,000`).
  3. Widened KV offset arithmetic (`KeyOffset<Draft>`) to 64-bit `std::size_t` throughout `gguf_ops.hip` and `draft_ops.hip`.
  4. **SWA Ring Buffers:** Allocated `SwaRingCapacity(context, window)` (`2048 + kSwaRingSlack(64) = 2112` positions) on the `39` sliding target layers and all `5` DFlash layers, plus `Engine::CanTruncate(n)` so speculative rollbacks stay coherent without full replay.
  5. **Auto Q4 Global KV:** Contexts `> 65536` automatically enable `--muse-q4-kv` for 1.5 GGUF (`13` global layers pack to `KvGroup` Q4, `136–160 B/pos`; SWA and DFlash stay FP16).

### Phase B & Prefill Route (`hipBLASLt` BF16 + `FastPrefillRows`)
- **Files:** `prefill_fast.hip/.hpp`, `gguf_engine_hip.hip/.hpp`, `engine.hpp`, `drafter_source.cpp`.
- **Changes:**
  1. Set `PrefillRoute::kFast` as default (`--muse-prefill fast`): chunks of `>= 96` rows (up to `1024` rows) dequantize weights to BF16 and multiply via `hipBLASLt`.
  2. Added `DequantW4A8ToBf16Kernel` and `DequantCoalescedQ6KToBf16Kernel` so `fast` prefill works seamlessly with `kW4A8`, `kW4A8Mixed`, `kCoalescedQ4K`, and `kCoalescedQ6K`.
  3. **Critical Fix (`BorrowPrefillTaps`):** `DrafterSource` was clamping wide prefill chunks to `kChunkRows = 64` (`< fast_min_rows = 96`), silently bypassing fast prefill whenever DFlash was attached. Added `Engine::FastPrefillRows(rows)` so wide prefills use `1024`-row fast chunks (`210 -> 363 tok/s`) while verification (`rows <= 16`) keeps zero-copy device taps.

### Phases 2–12 (Core Kernels, Mixed Coalesced Q4_K, W4A8 Q4_0, Adaptive Draft)
- **`FlashPrefillAttention128` (Phase 2) & `FastGlobalFlashPrefill128` (Phase 10A/11):** `16x16x16` WMMA FlashAttention-2 kernels for SWA FP16 and Global Q4 KV (`KvGroup` direct decode).
- **`ParallelAttention128` / `ParallelGlobalAttention128` (Phase 3) & `GqaGlobalAttention128<16>` (Phase 6):** Multi-wave decode (`rows <= 5`) and 16:1 GQA Split-K global decode with `MergeGlobalSplits<16>`.
- **Block-Sparse Global Attention (Phase 5):** Exact-upper-bound `64`-token `key_bounds` + `SelectGlobalBlocks` + `SparseGlobalAttention128`. Currently kept **opt-in** (`allow_sparse = false` by default) because aggressive top-K block pruning risked missing isolated needles at long context; `key_bounds` remain maintained.
- **Lossless `kCoalescedQ4K` (Phase 9B) & `kW4A8Q40` (Phase 10B):** Repacks `Q4_K` target matrices in place into `16`-channel coalesced tiles reading FP32 activations directly (no INT8 activation loss), and repacks `35/35` DFlash `Q4_0` matrices to `kW4A8Q40` INT8 WMMA.
- **Adaptive Drafting & GPU Greedy Verify (Phase 12):** `--muse-draft-adaptive=true --muse-draft-max 15`, `SoftcapArgmaxRows` on-device argmax for eligible greedy requests.

### Phases 13A, 13B-1, 13B-2 (Fusion & Full HIP Graph Capture)
- **Phase 13A (`gguf_ops.hip`, `hip_drafter.hip`):** Fused `ResidualAddRmsNorm` (bit-exact `BlockSumDouble`) and `SwiGlu`-into-INT8 `Prepare` packing in DFlash.
- **Phase 13B-1 (`hip_drafter.hip/.hpp`, `draft_ops.hip/.hpp`):** Captured HIP graph per proposal width (`propose_graphs[n]`) in `HipDrafter::BlockPass` using `GraphScalars { uint32_t anchor; uint32_t pad; size_t start; }` (`static_assert(offsetof(start) == 8)` — fixed an earlier `4`-byte offset bug that caused draft/decode collapse), plus `*FromPtr` draft kernels (`GatherDraftRowsFromPtr`, `RopeNeoxFromPtr`, `WriteDraftKvFromPtr`, `TiledAttention128DraftFromPtr`). Removed `std::getenv` calls in HIP sources to satisfy `check.sh lint`.
- **Phase 13B-2 (`gguf_engine_hip.hip`, `gguf_ops.hip/.hpp`):** Captured entire `52`-layer `GgufEngine::Impl::Append` (`rows = 1..16`, `length >= 255`, `graph_start` device scalar) using `PrepareHeads128FromPtr`, `TiledAttention128TargetFromPtr`, `WriteGlobalKvFromPtr`, `UpdateGlobalKeyBoundsFromPtr`, and `GlobalKvAttentionFromPtr`. Verified `884/884` parity checks (`PARITY: ok`, `1.29x` speed at 8 rows / 12 layers).

### Phases 14A, 14B, 14C (Coalesced `Q4_K` & `Q6_K` Bandwidth Saturation)
- **Phase 14A (`w4a8.hip/.hpp`, `gguf_device_model.hip`, `prefill_fast.hip`):** Zero-extra-memory `kCoalescedQ6K` (`Q6CoalescedTile` = `3,360 B`: `d[16]`, `scales[16][16]`, `ql[8][4][16]`, `qh[8][2][16]`) across all `53` `Q6_K` tensors (`~4.0 GB` weights). `28/28` parity checks passed (`0 / 6,922,240` BF16 dequant mismatches).
- **Phase 14B (`w4a8.hip`):** `Q4KCoalescedWmmaKernel` group-hoisted `Q4KHeader` loads (once per 256-weight group instead of 4x), `__floats2half2_rn` paired decode, `NTiles ∈ {4, 8}` (`N=128` channel tiling sharing `aTile`), `Split-K` GEMV and per-shape `Split-K` WMMA routing (`1.09–4.54x`, up to `261 GB/s` WMMA / `295 GB/s` GEMV).
- **Phase 14C (`w4a8.hip`):** Same group-hoisted decode + `__floats2half2_rn` + `NTiles ∈ {4, 8}` + `LaunchRoutedQ6KWmma` / `Split-K` GEMV overhaul for `CoalescedQ6KMatmul` across `attn_v` (`1.32–4.36x`), `ffn_down` (`1.05–1.56x`, `187–194 GB/s` WMMA / `219.5 GB/s` GEMV), and `output.weight` (`205–226 GB/s`).

### Phases 15A, 15B, 15C, 15D (`RoundProfile`-Driven Verification & Draft Speedups)
- **Phase 15A (`gguf_ops.hip/.hpp`, `gguf_engine_hip.hip`):**
  - Fixed `ForwardStart(!graph_round)` in `gguf_engine_hip.hip` so `RoundProfile` doesn't break HIP graph capture with `hipEventRecord`.
  - `RoundProfile` + `GgufProfile` revealed `verify forward` jumped `+32.0 ms/round` from `512` (`113.83 ms`) to `5,650` ctx (`145.81 ms`), with `attention = 42.03 ms/round`, because `FastGlobalFlashPrefill128` (`dim3(1, 4)`) and `FlashPrefillAttention128` (`dim3(1, 8)`) launched only `4` and `8` workgroups on `40` CUs for `rows = 6..16`.
  - Implemented `FastGlobalFlashPrefillSplitK<8>` (`2.7–5.3x` faster) and `FlashPrefillAttention128SplitK<4>` (`2.2–3.3x` faster) sharing `global_split_scratch` (`kGraphRows * 32 * 32 * 130 * sizeof(float)` = `8.52 MB`) + `MergeGlobalSplits`. Cut `attention` `42.03 -> 16.12 ms/round` (`2.61x`), `GRAPHED_GREEDY_5K` verify forward `145.81 -> 121.38 ms/round`.
- **Phase 15B (`gguf_ops.hip/.hpp`, `gguf_engine_hip.hip`):**
  - Added register-resident `PostNormAddRmsNorm` (`kRowThreads = 256`, `kRegMax = 32` unrolled register cache, bit-exact `__fmul_rn` rounding match to `RmsNormKernel<true>`), fusing `103` `PostNormAdd + InputNorm` pairs per forward (`52` intra-layer + `51` inter-layer with optional device `tap` write). `84/84` bit-exact parity (`0` bit mismatches), `norms` `11.91 -> 8.88 ms/round` (`-26%`), `0` compiler warnings.
- **Phase 15C (`gguf_ops.hip/.hpp`, `hip_drafter.hip`):**
  - Parameterized `FlashPrefillAttention128SplitK<4, true>` for DFlash (`8` KV heads, `4` Q heads/KV, non-causal `[firstKey .. s + block_end]` proposal block). Cut `propose forward` at `5K` ctx `13.27 -> 10.17 ms/round` (`-23%`), raising `gufo bench` `tg128` to `64.45` (`512`), `63.13` (`2K`), `58.82` (`4K`), `58.24` (`8K`), `60.25` (`16K`), `54.80` (`32K`).
- **Phase 15D (`w4a8.hip/.hpp`, `tests/gpu_q4_kernels_test.cpp`):**
  - Implemented & benchmarked `CoalescedQ4KSwiGlu` (`Splits=1` fused `gate+up+SwiGLU`, parity worst `7.534e-5`). At `m=19968, k=6656`, `Splits=1` matched the `Splits=4/8` baseline at `~0.99x` (`~190 GB/s` saturation), so per the measure-before-wire rule it was kept in `w4a8` and tested but NOT wired over the faster `Splits=4/8` path.
  - Integrated Phases 15A–15C regression tests into `tests/gpu_q4_kernels_test.cpp` (`--attention`, `--q4-kv`, `--w4a8`).

---

## 4. Critical Guardrails & Pitfalls (Read Before Editing!)

1. **NEVER pass host `std::vector::data()` pointers into HIP kernels:** Always allocate device buffers (`native::DeviceBuffer` / `hipMalloc`). Passing host pointers triggers `amdgpu` KFD faults / `MODE2` resets and kills the desktop session.
2. **NO `std::getenv` (or `popen`, `system`, `fork`, `socket`, `asm`) in `src/` or `extension.cmake`, and NO user-home or system-temp host paths in tracked files:** Enforced by `./tools/dev/check.sh lint`.
3. **Stop GPU services before raw HIP kernel tests:** `gfx1151` (`amdgpu.cwsr_enable=0`) shares KFD/MES across processes; stop heavy `gufo serve` services before running standalone HIP kernel parity tests or microbenchmarks.
4. **Keep `GraphScalars` layout exact:** `HipDrafter` passes `GraphScalars { uint32_t anchor; uint32_t pad; size_t start; }` (`static_assert(offsetof(start) == 8)`).
5. **Preserve `global_split_scratch` contract:** Callers passing non-null `split_scratch` to `GlobalKvAttention*` or `TiledAttention128*` for `rows = 6..16` MUST allocate at least `16 * 32 * 32 * 130 * sizeof(float)` (`8.52 MB`).
6. **`BlockSumDouble` thread count & register cache:** `RmsNormKernel` and `PostNormAddRmsNormKernel` use `kRowThreads = 256` (`blockDim.x`); changing block size changes FP64 summation order and breaks bit-exact parity. `kRegMax = 32` (`256 * 32 = 8192 >= 6656`) must remain statically indexed so `reg_v` does not spill to local memory.
7. **Empty-split / masked-row rule in Split-K attention:** Any split whose tile range is empty or whose keys are all masked for row `i` MUST preserve `m[i] = -INFINITY` and `sum[i] = 0.F` (never clamp `-INFINITY` to `0.F`) and publish that identity into `split_scratch` so `MergeGlobalSplits` weighs it as `expf(-INFINITY) = 0`.
8. **NPU Offload (Vetted & Abandoned):** Strix Halo's XDNA NPU (`/dev/accel*`) was evaluated for decode/draft offloading and rejected — this workload is unified-memory bandwidth/latency-bound inside captured HIP graphs with K-quant WMMA; splitting across host<->NPU synchronization would regress latency.

---

## 5. Build, Test, Lint & Install Commands

All commands assume execution from the repository root (`$REPO`):

```sh
# 1. Static lint (must exit 0)
./tools/dev/check.sh lint

# 2. Install/rebuild extension inside Gufo runtime (mount $HOME/.cargo if offline)
GUFO_PODMAN_ARGS="-v $PWD:/ext_src:ro -e CARGO_HOME=/opt/cargo -v $HOME/.cargo:/opt/cargo:ro" \
  gufo extension install --yes /ext_src
```

For standalone `hipcc` kernel tests (`tests/gpu_q4_kernels_test.cpp`) against a local Gufo SDK/build tree (`$GUFO_DIR`, `$ROCM_PATH=/opt/rocm`), compile with:
`-std=c++20 -O2 -Wall -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt --offload-arch=gfx1151`
and run:
```sh
LD_LIBRARY_PATH=/opt/rocm/lib ./gpu_q4_kernels_test --attention
LD_LIBRARY_PATH=/opt/rocm/lib ./gpu_q4_kernels_test --q4-kv
LD_LIBRARY_PATH=/opt/rocm/lib ./gpu_q4_kernels_test --w4a8
```

---

## 6. Remaining Bottlenecks & Next Optimization Backlog

Current `RoundProfile` (`GRAPHED_GREEDY_512` / `GRAPHED_GREEDY_5K` at `rows = 15..16`, `16 tok/round`):
- `verify forward`: **`108.28 ms`** (`512` ctx) / **`121.28 ms`** (`5K` ctx) — target weight bytes read per forward are `~15.8 GB` (`74.5 ms` absolute theoretical LPDDR5X ceiling at `212 GB/s`; `CoalescedQ4K`/`Q6K` already achieve `~185–261 GB/s`).
- `propose forward`: **`8.85 ms`** (`512` ctx) / **`10.17 ms`** (`5K` ctx)
- `verify head` + `propose head`: **`~11.7 ms`** (`5.76 + 5.94 ms`, `output.weight` `1.10 GB` Q6_K)
- `SERVED` sampling overhead (`AllLogits` `13 MB` D2H + CPU `SelectToken` top-k/top-p): **`~3.2 ms/round`**

Highest-leverage next steps:
1. **Live Speculative Acceptance & Adaptive Draft Policy (`35–53 tok/s` served vs `110–120 tok/s` greedy):** Real sampled requests accept `~43%–54%` (`~5–7 tok/round` vs `16` greedy). Auditing DFlash confidence thresholds / early-exit stop criteria (`HipDrafter::Propose`) and adaptive `n` curve on real prompts can yield large served `tok/s` wins without touching target GEMMs.
2. **Long-Context (`64K–1M`) NIAH & Block-Sparse Global Attention Validation:** `MUSE_GLOBAL_SPARSE` (Phase 5) is currently off by default. Measure real `128K–512K` needle recall and decode latency with calibrated `top-k` block budgets (`128+` blocks instead of `32`) before considering opt-in/default enablement.
3. **GPU Top-K / Top-P Sampling (`SpecDecoder` + `gguf_ops`):** Eliminates the `13 MB` `AllLogits` D2H memcpy and CPU scan (`~3.2 ms/round` saved on non-greedy `gufo serve` requests).
4. **Full CMake/CTest Integration:** Wire `gpu_q4_kernels_test` and the `phase13b2` engine graph parity tests into the standard SDK `check.sh configure` / test runner build.
