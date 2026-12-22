# Research Notes & Developer Journal — Muse Glimmer 1.5 (`gfx1151` 1M + Speculative Decode)

This is an honest engineering journal of the optimization journey behind this `muse_legacy` Gufo extension fork (`0.6.0` -> `0.7.0`). Unlike [`HANDOFF.md`](../HANDOFF.md) (which gives you the clean architectural spec and operational state), these notes capture **why** decisions were made, **what went wrong**, **hypotheses that failed on real hardware**, **diagnostic false trails**, and **what we wish we had known on day one**.

---

## 1. The Mental Model Shifts (Things We Got Right)

### 1.1 The "32K Context Limit" Was an Extension Artifact, Not a Model or Hardware Limit
When we first loaded `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M`, the model metadata advertised a `1,048,576`-token training context, yet `gufo` capped `--muse-ctx` at `32,768`. Checking `runner_options.hpp` and `gguf_plan.hpp` revealed a hardcoded `kMaxContext = 32768` carried over from the `0.1.0` BF16 port because early layer measurements stopped there.

Naively raising `kMaxContext` to `512K` or `1M` with linear FP16 KV caches across all `52` layers would have blown past `52 KiB/token` (`> 54 GB` of KV alone at `1M`), starving the APU and leaving zero room for co-resident services. Looking at the actual model topology unlocked the real solution:
- **`39` of the `52` target layers** and **all `5` DFlash-2 drafter blocks** use **Sliding Window Attention (`window = 2048`)**. They never need linear `1M`-position caches — only a `2,112`-slot ring buffer (`2048 + 64` slack for short speculative rollbacks via `Engine::CanTruncate()`).
- Only the **`13` NoPE global target layers** grow linearly with context, and packing them into `KvGroup` Q4 (`--muse-q4-kv`, auto-enabled above `65,536` tokens) drops total **`1M` device allocation** to **`25.07 GB`** (`22.90 GB` target + `2.17 GB` DFlash) on a `128 GB` unified-memory APU.
- Meanwhile, `RopeTables` had to switch from iterative `float` multiplies to `double` angle calculation (`p * pow(base, -2i/dim)` before casting to `float`) and `KeyOffset` had to widen to 64-bit `std::size_t` so `p ~ 1,000,000` neither drifted numerically nor overflowed 32-bit offsets.

### 1.2 Lossless Coalesced K-Quants Beat INT8 Activation Quantization (`W4A8`) on Quality & Speed
Early on, `--muse-w4a8` looked attractive because repacking `Q4_K` weights for INT8 WMMA (`118 TOPS` INT8 vs `59 TFLOPS` FP16 on `gfx1151`) sounded like an obvious win. Two realities changed our mind:
1. **Quality first:** On `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M` (mixed `365` `Q4_K` + `53` `Q6_K`), dynamic per-token INT8 activation quantization (`kW4A8Mixed`) altered logits and needle behavior compared to FP32 activations.
2. **Decode is memory-bandwidth bound, not ALU bound:** On a `256-bit` LPDDR5X bus (`~212 GB/s` sustained ceiling), reading `Q4_K` (`~0.56 B/weight`) or `Q6_K` (`~0.82 B/weight`) in coalesced `16`-channel tiles (`kCoalescedQ4K`, `kCoalescedQ6K`) with **FP32 activations (`__floats2half2_rn` into FP16 WMMA)** already saturates **`187–261 GB/s`** with **zero extra weight memory** and **zero INT8 activation quantization loss**.

Keeping `kCoalescedQ4K` + `kCoalescedQ6K` as the default lossless path on mixed `Q4_K_M` (while keeping `kW4A8Q40` on the `35/35` `Q4_0` DFlash-2 drafter matrices) gave us better accuracy *and* higher end-to-end throughput.

### 1.3 Profiling Before Guessing (`RoundProfile` vs. `StageTimers`)
Before Phase 15A, it was tempting to keep micro-optimizing GEMMs (`ffn_gate`, `ffn_up`, `ffn_down`) since they were the biggest matrices. Instead, we built a standalone `RoundProfile` + `GgufProfile` harness on the real `30B + DFlash` weights. Two crucial insights came directly from measuring:
1. **`StageTimers` distorts absolute timings with `hipStreamSynchronize` bubbles:** `GgufProfile` (`stage_timers = true`) wraps every projection/norm/attention scope in start/stop events and syncs, adding `~35–40 ms/round` across `~2,700` scopes (`~12–15 us` per sync). Only **HIP-graphed `RoundProfile`** reflects true wall-clock round latency (`136.9 ms` @ `512`, `172.2 ms` @ `5,650`).
2. **The `+32 ms/round` 5K cliff wasn't GEMMs — it was 4-workgroup attention:** `verify forward` jumped from `113.83 ms` (`512` ctx) to `145.81 ms` (`5,650` ctx), and `GgufProfile` showed `attention` burning **`42.03 ms/round`**! Reading `17 MB` of Q4 KV at `210 GB/s` should take `~0.08 ms`, not `32 ms`. Inspecting `gguf_ops.hip` showed why: for `rows = 6..16`, `FastGlobalFlashPrefill128` launched **`dim3(1, 4)` = 4 workgroups**, and `FlashPrefillAttention128` launched **`dim3(1, 8)` = 8 workgroups** — leaving **80–90% of the 40-CU GPU idle** while 4 CUs walked thousands of KV tiles serially.
   Adding Split-K (`FastGlobalFlashPrefillSplitK<8>` and `FlashPrefillAttention128SplitK<4>`) sharing the existing `global_split_scratch` + `MergeGlobalSplits` cut `attention` `42.03 -> 16.12 ms/round` (`2.61x`), lifting `gufo bench` decode at `4K` from `49.70 -> 58.82 tok/s` and making **`32K` decode (`54.80 tok/s`) faster than `4K` decode had been before Phase 15A**.

### 1.4 One Template Parameter Unlocked DFlash-2 Split-K (`Phase 15C`)
Once Target Split-K attention worked, `RoundProfile` pointed straight at the next surprise: `propose forward` (just `5` DFlash layers!) jumped from `9.78 ms` (`512` ctx) to `13.27 ms` (`5,650` ctx, `+36%`). Because DFlash `window = 2048` filled up past 512 tokens, `ParallelAttention128<4, true>` was reading the `2,048`-token FP16 KV cache **`16` separate times** (once per draft row).
Noticing the symmetry — Target has `2` KV heads x `16` Q heads/KV (`4` blocks x `4` waves), while DFlash has `8` KV heads x `4` Q heads/KV (`8` blocks x `4` waves) — meant parameterizing `FlashPrefillAttention128SplitK<4, /*Draft=*/true>` with `block_end` (non-causal proposal block) reused the exact same WMMA + `MergeGlobalSplits` machinery and cut 5K `propose forward` by `-23%`.

### 1.5 Bit-Exact `PostNormAddRmsNorm` Fusion (`Phase 15B`)
Because `PostNormAdd` rounds `normed_branch * post_weight` via `__fmul_rn` before adding to `residual`, and `RmsNormKernel` sums squares in `double` across `kRowThreads = 256` (`BlockSumDouble`), fusing `PostNormAdd` + `InputNorm` could easily have introduced subtle logit drift. By matching the exact `__fmul_rn` rounding point, keeping `256` threads per row, and caching `kRegMax = 32` (`256 * 32 = 8192 >= 6656`) residual elements in unrolled VGPRs, `PostNormAddRmsNorm` eliminated `103` kernel launches and `103` residual DRAM round-trips per forward (`-26%` norm time) with **literally `0` bit mismatches (`84/84` `SameBits`)**.

### 1.6 Vetting and Rejecting Strix Halo's XDNA 2 NPU
Because Ryzen AI Max+ 395 includes an XDNA 2 NPU (`/dev/accel/accel0`), we evaluated offloading either the DFlash drafter, target GEMMs, or prefill to it. First-principles analysis killed the idea cleanly:
1. **Zero extra bandwidth:** GPU and NPU share the exact same `256-bit` LPDDR5X controller. Concurrent NPU reads directly steal bandwidth from the GPU.
2. **Strict sequential dependency:** DFlash conditions on the target's tapped hidden states, so they cannot run in parallel on the critical path.
3. **Power & toolchain penalty:** Running both steals shared package power (PPT/STAPM) from GPU `SCLK`, and `amdxdna` only executes static-shape `MLIR-AIE` `xclbin` graphs — incompatible with coalesced `Q4_K`/`Q6_K` and dynamic context lengths. Staying 100% on the 40-CU GPU was the right call.

---

## 2. Things We Got Wrong, Misread, or Corrected from Feedback

### 2.1 The Silent `BorrowPrefillTaps` Fast-Prefill Regression
For a while we thought `hipBLASLt` fast prefill (`--muse-prefill fast`, `fast_min_rows = 96`) was active whenever a prompt was >= 96 tokens. In reality, whenever DFlash was attached, `DrafterSource::BorrowPrefillTaps` was clamping wide prefill chunks to `kChunkRows = 64` (`< 96`), silently forcing every long prefill down the slow K-quant path! Fixing `Engine::FastPrefillRows(rows)` immediately jumped `pp16384` from `210.58 -> 361.39+ tok/s`. **Lesson:** never assume a fast-path option actually fires at runtime — verify dispatch counts or chunk sizes on real end-to-end runs.

### 2.2 The Post-Phase-13 Decode/Draft Collapse (`GraphScalars` & Container Env)
Right after Phase 13B-1 (drafter HIP graph capture), draft acceptance and decode speed collapsed on `gufo serve`, and attempting to disable graphs via `MUSE_DFLASH_GRAPH=0` in the host shell had **no effect**. Two bugs had stacked together:
1. `gufo` runs inside a rootless container (`podman`) that strips arbitrary host environment variables unless explicitly passed, so `MUSE_DFLASH_GRAPH=0` never reached `hip_drafter.hip` (plus `std::getenv` in HIP sources fails `./tools/dev/check.sh lint`).
2. `RunGraphedRound` packed `{uint32_t anchor, size_t first_position}` with raw `memcpy` at byte offset `4` (`sizeof(uint32_t)`), while the device kernels read `d_start` from byte offset `8` (`alignof(size_t)`). Every captured graph read garbage/zero position and attended to position `0`! Replacing raw `memcpy` offsets with `struct GraphScalars { uint32_t anchor; uint32_t pad; size_t start; }` + `static_assert(offsetof(GraphScalars, start) == 8)` fixed it permanently.

### 2.3 `ForwardStart(!graph_round)` Breaking HIP Graph Capture
When wiring `RoundProfile` into `GgufEngine::Impl::Append` for Phase 15A, `ForwardStart(true)` unconditionally armed per-op `hipEventRecord` spans inside `hipStreamBeginCapture`, causing `hipEventElapsedTime` to fail with `invalid resource handle`. Moving the `graph_round` decision ahead of `ForwardStart(!graph_round)` kept graph capture pure while preserving outer round wall-clock profiling.

### 2.4 `CoalescedQ4KSwiGlu` (`Phase 15D`) — A Hypothesis That Didn't Beat `Splits=4/8`
`ffn_gate` (`19968x6656`) + `ffn_up` (`19968x6656`) + `SwiGlu` represent ~66% of verify forward time. Fusing them into a single `Splits=1` kernel (`Q4KCoalescedSwiGluKernel`) looked compelling on paper: it eliminated `2` `hipMemsetAsync(0)` calls, `2` `atomicAdd` Split-K reductions, `52` `SwiGlu` launches, half the `aTile` FP32->FP16 loads, and `~200 MB/round` of intermediate `mlp_gate`/`mlp_up` DRAM traffic.
When benchmarked on real `gfx1151` silicon, **`Splits=1` fused ran at `~0.99x` (`0.7935 ms` vs `0.7862 ms` at `rows=2`)**. Why? Because `Q4KCoalescedWmmaKernel` with `Splits=4/8` already achieves `~190 GB/s` (`~90%` of the LPDDR5X bus), `mlp_gate`/`mlp_up` intermediates are tiny (`~1.3 MB` each at `rows=16`, mostly L2-resident), and dropping `Splits=4/8` -> `Splits=1` reduced wave parallelism across `40` CUs while doubling LDS pressure (`36 KB` `bTile[2]` at `NTiles=8`). Enforcing a **strict `>= 2%` measured win before wiring** saved us from shipping complexity with zero gain.

### 2.5 Spec Assumptions Caught During Execution (`kRowThreads` & `Split-K` FP16 Tolerance)
- **Thread count mismatch (`Phase 15B`):** Our initial `Phase 15B` spec assumed `kRowThreads = 512` and `kRegMax = 16` (`8192 >= 6656`). In `gguf_ops.hip`, `kRowThreads` is `256` — using `512` would have altered `BlockSumDouble` tree reduction order and broken bit-exactness, while `16` regs at `256` threads (`4096 < 6656`) would have missed `H=6656`. Catching that (`kRegMax = 32`, statically indexed unrolled loop) kept both bit-exactness and register residency.
- **FP16 softmax rounding order (`Phase 15A` & `15D`):** We initially expected `~1e-6` error between `FastGlobalFlashPrefillSplitK` and monolithic `FastGlobalFlashPrefill128`, and put `1e-4` in `tests/gpu_q4_kernels_test.cpp`. On `start = 256`, `Splits = 8` puts one 32-key tile per split, rounding `P` to `binary16` at split-local max vs running-max scale (`1.511e-4` worst diff). Relaxing the `Q4 KV split-K` tolerance to `5e-4` while adding a **bit-exact `SameBits`** check between host `start` and device `d_start` made the regression check both honest and strict.
- **Empty-split `-INFINITY` clamp trap (`Phase 15A`):** `FastGlobalFlashPrefill128` had `if (next == -INFINITY) next = 0.F;`. Copying that blindly into Split-K would have turned empty/masked splits' `m[i]` from `-INFINITY` into `0.F`, giving them `expf(0 - max)` weight inside `MergeGlobalSplits`! Guarding `if (rowMax[i] != -INFINITY)` preserved the `-INFINITY, sum=0` identity cleanly.

### 2.6 Shallow Git Clones & Pinned Revisions on `gufo extension install`
Two workflow surprises surfaced during packaging:
1. Cloning/working off a `--depth=1` checkout caused `git push` to fail with `remote: fatal: did not receive expected object ... index-pack failed` until `git fetch --unshallow upstream` fetched full history.
2. `gufo extension install <git-url>` refuses unpinned URLs (`Error: pin a revision: ...@<commit-or-tag>`). Actually running an isolated `gufo extension install` against our live GitHub URL caught this immediately, so we tagged `v0.7.0` and pinned `@v0.7.0` in `README.md`.

---

## 3. GPU Reset Forensics & Hardware Guardrails

### 3.1 Host Pointers, Buffer Overflows, and `amdgpu` `MODE2` Resets
On Strix Halo (`gfx1151`) with `amdgpu.cwsr_enable=0`, an illegal GPU memory access (`std::vector::data()` passed into a HIP kernel instead of `hipMalloc` / `native::DeviceBuffer`, or a scratch buffer overflow) cannot be cleanly preempted by CWSR:
- During `Phase 15A`, before `phase13b2_engine_graph_parity.cpp` was updated for the new `16`-row scratch contract (`16 * 32 * 32 * 130` floats), running the old binary with `5 * 32 * 16 * 130` floats overflowed `global_split_scratch` at `rows = 15..16`. That triggered `Failed to suspend process` -> `amdgpu` `MODE2 reset` -> `gnome-shell` losing its DRM context and kicking the desktop session back to GDM.
- Earlier overnight stress (`q6k_coalesced_parity` batch-offset bug + `sdma0` timeout loop while desktop + `gufo-qwen4-35` were resident) caused `281` consecutive `GPU reset`s, killing `gdm3` after `max display failures` until reboot.

**Operational rules learned:**
1. **Always stop competing GPU services** before running raw HIP kernel parity tests or microbenchmarks.
2. **Never pass host pointers (`std::vector::data()`) to HIP kernels**, even on a unified-memory APU; always use `native::DeviceBuffer` / `hipMalloc`.
3. **Host vs. Podman compiler differences:** Test standalone `hipcc` builds catch logic fast, but the Podman SDK build (`Clang 24`, `-Wall` on `gfx1150` + `gfx1151` + `host`) caught `-Wunused-parameter` warnings that host runs missed. Always verify final builds through `gufo extension install`.

---

## 4. Subagent & Orchestration Lessons

Delegating heavy C++/HIP implementation and benchmark loops to an isolated worker profile (`hermes -p kratos` backed by `qwen4`) worked well once we enforced strict discipline:
1. **Match concurrency to the backend:** Running `concurrency = 2` against a single-slot (`--sessions 1`) local inference server just queued one worker behind the other and timed out; `concurrency = 1` with clear single-phase specs was much faster and cleaner.
2. **Keep specs surgical (`KEEP CONTEXT SMALL`):** Giving exact line ranges (`gguf_ops.hip:748-1155`, etc.) and one focused objective per phase (`15A`, `15B`, `15C`) finished cleanly in `9–21` minutes. When `Phase 15D` combined a `CoalescedQ4KSwiGlu` kernel + multi-candidate bench + full `tests/gpu_q4_kernels_test.cpp` integration, `kratos` hit its `262K` context ceiling at tool call `255` right after running the tests. Smaller, single-focus phases are strictly better.
3. **Never trust self-reports blindly — verify independently:** Checking `git diff`, running `./tools/dev/check.sh lint`, rebuilding inside `gufo extension install`, and running real `gufo bench` / `gufo serve` caught the remaining `1.511e-4` test threshold issue, compiler warnings, and the `@v0.7.0` URL pin requirement.

---

## 5. What I Wish We Knew Beforehand (Takeaways for the Next Agent)

If you are picking up optimization from `v0.7.0`, internalize these four facts before writing a single line of HIP:

1. **You are already near the LPDDR5X physical bandwidth wall on target verify GEMMs:**
   Reading `~15.8 GB` of target weights at `~212 GB/s` has an absolute physics floor of **`~74.5 ms/round`**. Current graphed `verify forward` is **`108.28 ms`** (`512` ctx) / **`121.28 ms`** (`5K` ctx), with `CoalescedQ4K`/`Q6K` already hitting `185–261 GB/s`. Do **not** expect another `2x` from FFN GEMM micro-tweaks without changing weight precision or speculative acceptance.
2. **The biggest remaining real-world multiplier is *served speculative acceptance* (`35–50 tok/s` served vs. `107–120 tok/s` greedy):**
   In `RoundProfile`, repetitive prompts get `100%` acceptance (`16 tok/round` -> `120 tok/s`). On real uncached coding/needle prompts, acceptance is **`43%–54%`** (`~5–7 tok/round` -> `35–50 tok/s`). Improving draft acceptance / adaptive stopping (`HipDrafter`) or trimming `propose` + `verify head` (`~20–22 ms/round`) will move live `tok/s` far more than squeezing `1 ms` out of `Q4_K`.
3. **`SERVED` non-greedy overhead is ~`3.2 ms/round`:**
   Moving `SelectToken` (`top_k=64`, `top_p=0.95`, temperature) onto the GPU instead of copying `13 MB` of `AllLogits` D2H (`16 x 202048 x 4 B`) every round is a clean, self-contained win.
4. **Long-context (`64K–1M`) needle recall vs. sparse global attention (`Phase 5`) is still open:**
   `MUSE_GLOBAL_SPARSE` remains off by default because small `top-k` block budgets risk dropping isolated needles. Auditing `64K–512K` NIAH with higher block budgets (`128+` blocks) is the path to keeping `100K+` decode flat without sacrificing recall.

---

## 6. Model Learnings (Architecture, Numerics, Quants & DFlash-2 Mechanics)

Every major optimization in this fork came directly from structural properties of **Muse-Glimmer 1.5 (30B)** and **DFlash-2**:

### 6.1 Hybrid `3:1` SWA + NoPE Global Attention Geometry
- **52 layers total** (`hidden = 6656`, `mlp = 19968`, `heads = 32`, `kv_heads = 2`, `head_dim = 128`, `vocab = 202048`):
  - **39 Sliding-Window (SWA) layers** (`window = 2048`, `rope_theta = 500000`): Position $q$ only ever attends to keys $[q - 2047,\, q]$ (the query itself included).
  - **13 Full Global NoPE layers** (`layers 3, 7, 11, ..., 51`, where `(layers - 1 - l) % 4 == 0`): **No RoPE / NoPE** (`layer_rope_theta[l] == 0`), attending over $[0,\, q]$.
- **Optimization consequences:**
  1. **Ring buffers (`Phase A`):** `39/52` target layers (`75%`) and all `5/5` DFlash-2 blocks use `2,112`-slot circular rings (`2048 + 64` rollback slack) instead of linear `1M` caches, cutting `1M` device allocation to **`25.07 GB`** (`4.665 GB` target KV + `43.25 MB` DFlash KV).
  2. **Extreme `16:1` GQA (`32` Q heads / `2` KV heads):** Packing all `16` Q heads per KV head into one `16x16x16` WMMA tile (`FastGlobalFlashPrefill128`, `GqaGlobalAttention128<16>`) makes global attention compute-dense — *until* `rows = 6..16` verification blocks leave only `4` workgroups (`2` KV heads x `2` tile columns) across `40` CUs, directly motivating **`Phase 15A` (`Split-K = 8`)**.
  3. **NoPE global layers:** Cached K vectors on global layers never undergo position rotation, making `64`-token chunk max-abs `key_bounds` (`Phase 5`) cheap and position-invariant on write.

### 6.2 Numerical & Structural Contracts Inside the Graph
- **RoPE precision at `1M`:** With `rope_theta = 500000`, `float` angle multiplication drifts at `pos ~ 1,000,000`. `RopeTables` must compute `p * pow(base, -2i / dim)` in **`double`** before casting `cos/sin` to `float`.
- **Asymmetric epsilons & `(1 + w)` vs. `w` norms:**
  - Decoder `input_layernorm` and `pre_feedforward_layernorm` use `eps = 1e-5`; `post_attention_layernorm` and `post_feedforward_layernorm` use **`eps = 1e-8`**; all four apply **`(1 + w)`**.
  - The final head RMSNorm applies plain **`w`** (`eps = 1e-5`).
  - Input token embeddings pass through a weightless RMSNorm (`eps = 1e-5`), whereas vision `masked_scatter` placeholder overrides already include `perception_emb_norm` and must bypass embedding normalization.
- **Weightless QK norm + `attn_gate`:** Both $Q$ and $K$ pass through weightless per-head RMSNorm (`eps = 1e-5`) before RoPE ($Q$ is also multiplied by `qk_scale_factor`). Attention output is gated elementwise by `sigmoid(h * W_gate^T)` (`attn_gate`, `6656 x 4096`) prior to `o_proj`.
- **Logit scale + softcap (`20.0`):** `output.weight` (`202048 x 6656`) logits are scaled by `0.19611613` and softcapped via `20 * tanh(x / 20)` before argmax/sampling (`SoftcapArgmaxRows` on-device greedy verification).
- **`PostNormAdd` rounding boundary (`Phase 15B`):** Matching `__fmul_rn` rounding on `normed_branch * post_weight` and the `256`-thread `BlockSumDouble` reduction order enabled `PostNormAddRmsNorm` fusion with `0` ULP drift (`84/84` bit-exact).

### 6.3 Weight Quant Mix (`Q4_K_M`) & Why `W4A8` Split Between Target and Drafter
- **Target (`Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf`, `731` tensors, `16.92 GB`):** `365` `Q4_K` (`~12.9 GB`) + `53` `Q6_K` (`~4.0 GB` = `23.6%` of weights: `26x ffn_down`, `26x attn_v`, `1x output.weight` `1.10 GB`) + `313` `F32` vectors.
- **Drafter (`dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, `81` tensors, `1.56 GB`):** `35/35` block matrices are uniform **`Q4_0`**.
- **Consequences:**
  1. Ignoring `Q6_K` leaves almost a quarter of every decode pass unoptimized; in-place `kCoalescedQ6K` (`Phase 14A/14C`) recovered `187–226 GB/s` across `attn_v`, `ffn_down`, and `output.weight` with zero extra resident memory.
  2. On mixed `Q4_K_M`, lossless `kCoalescedQ4K` + `kCoalescedQ6K` (FP32 activations -> FP16 WMMA) saturated the `212 GB/s` LPDDR5X bus without the needle/logit drift of dynamic INT8 activations (`kW4A8Mixed`).
  3. On the drafter's `35/35` uniform `Q4_0` matrices, `kW4A8Q40` achieved `3–4.8x` speedups with zero target quality risk because the target verifies every drafted token.
  4. Because undrafted decode reads `~15.8 GB` per token (`~8.79 tok/s` floor on a `212 GB/s` bus), `16`-row speculative verification amortizes weight bandwidth across up to `16` tokens per `~108–121 ms` forward.

### 6.4 DFlash-2 Mechanics & Coupling
- **Parallel non-autoregressive block diffusion:** Takes `1` anchor token + up to `15` `[MASK]` embeddings (`16` rows), injects residual taps from `5` target layers (`{1, 13, 25, 37, 49}`), and runs all `5` drafter blocks in parallel (`HipDrafter::BlockPass`, captured per width as a HIP graph).
- **Two-tap causal temporal convolutions:** Each drafter block applies two learned per-16-channel `2`-tap causal filters across `[prev_row, curr_row]` inside the proposal block (pre-QKV / post-O, plus FFN pair), while the `16` rows attend non-causally over the `2,048`-slot SWA ring (`kv_heads = 8`, `4` Q heads/KV -> `FlashPrefillAttention128SplitK<4, true>` in `Phase 15C`).
- **Bilinear `256`-dim codebook path selection:** Keeps the top-`16` logits per draft slot from the shared `output.weight` head and scores transitions sequentially from the anchor using a `256`-dim hidden projection and codebook dot products. Zero-copy sharing of target `embed_tokens`, `output.weight`, and the `64`-row device tap buffer avoids `>1.5 GB` duplicate weights and host transfers.

### 6.5 Tokenizer & Reasoning Template (`1.5` Specifics)
- **Shared opening header token:** Muse-Glimmer 1.5 uses the same opening header token for both its reasoning block and final answer block, so `--reasoning-budget` / token-counting early stops cannot reliably separate thinking from answering and must be replaced by template effort control (`reasoning_effort`: `low/minimal`=`8`, `medium`=`32`, `high`=`256`, `xhigh/max`/default=`512`).
- **Large `202,048` vocabulary:** Makes the shared `1.10 GB` `Q6_K` `output.weight` head cost `~11.7 ms/round` (`verify head` + `propose head`) and `13 MB` of `AllLogits` D2H per `16`-row round, motivating `Phase 14C` `CoalescedQ6K` routing on `output.weight` and future GPU `top-k/top-p` sampling.

### 6.6 Quantization Frontier Evaluation: `IQ4_XS` vs. `GSQ-RCO` 2/3-Bit *(Tabled)*
Evaluated AtomicChat's `IQ4_XS` (`15.22 GB`) and `GSQ-RCO` / `RCO` mixed 2/3-bit quants (`7.46–10.65 GB`) from first principles — ignoring `muse_legacy`'s current loader limits (`QuantType` only accepts `F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K`) — under the speculative throughput equation $\text{tok/s} = (1 + \mathbb{E}[\text{accepted}]) / T_{\text{round}}$ on Strix Halo (`212 GB/s` bus):

| Quant | Active Target Read | DRAM Floor (`212 GB/s`) | BF16 Top-1 Agreement | Mean KL | First-Principles Verdict |
|---|---:|---:|---:|---:|---|
| **`Q4_K_M`** *(current)* | `~15.8 GB` | `74.5 ms` | `94.75%` | `0.0253` | **Sweet spot:** register bit-shift decode (`0` LDS LUTs), `190–261 GB/s`, high fidelity |
| **`IQ4_XS`** | `~14.1 GB` | `66.5 ms` (`-8 ms`) | **`94.91%`** | **`0.0236`** | **Best custom-quant candidate (tabled):** `16`-byte LUT fits in `4` VGPRs (`v_perm_b32`, zero LDS/global LUT loads); saves `1.72 GB` (`~5–8 ms/round`) with *better* BF16 fidelity than `Q4_K_M` |
| **`RCO · IQ3_S_RCO`** | `~9.6 GB` | `45.3 ms` (`-29 ms`) | `89.95%` | `0.0901` | Tradeoff: `3.6x` higher KL + `256`/`512`-entry codebook LDS pressure; only worth it if `~5%` Top-1 loss is acceptable |
| **`GSQ-RCO · IQ2_XXS_S`** | `~6.9 GB` | `32.5 ms` (`-42 ms`) | `80.66%` | `0.3301` | **Rejected:** `13.1x` higher KL (`19.3%` Top-1 mismatch vs BF16) compounds multiplicatively against DFlash-2 acceptance ($\approx p^k$), adds heavy LDS codebook lookups, and violates quality-first for tool/code reliability |

**Tabled Backlog Priority:** Before building custom `IQ` dequant kernels (`IQ4_XS` register-LUT coalesced WMMA yields at most `~5–8 ms/round` upside), the higher-leverage from-scratch win at **0% quality loss** is **tree-based DFlash-2 verification** inside the existing `16`-row captured HIP graph (verifying a top-2 branching tree of candidates from DFlash-2's `16`-entry codebook to directly lift the numerator $1 + \mathbb{E}[\text{accepted}]$ on low-acceptance agent reasoning turns).

### 6.7 Post-0.7.0 Additions: Native Tool Calling & Agent Prefix Reuse (`Phase 16A`)
- **Native `<atem:invoke>` tool calling (`--muse-tools=<bool>`):** Added `ToolDialect` `"muse_glimmer_atem"` (`tool_dialect.hpp/.cpp`), normalized mid-turn `<|eom|><|start|>assistant to=<recipient><|message|>` switches in `RecipientPrefix` (`recipient.hpp`), and serialized OpenAI `tools`/`tool_calls`/`role: "tool"` in `tokenizer.cpp`.
- **`kSwaRingSlack` (`64 -> 2048`):** Agentic turns generate `>64` tokens (`~150–500` tokens of reasoning + tool calls), which caused `CanTruncate()` to fail when clients dropped `reasoning_content` across turns (`reused=0`, `16.4s` cold prefill). Raising `kSwaRingSlack` to `2048` (`4096`-slot SWA rings, `+120 MB` total) restored `6,208 / 6,226` token prefix reuse (`328 ms` Turn-2 TTFT, `50x` faster).
- **`--muse-draft-adaptive` A/B check on real agent/coding turns:** Fixed `15` (`adaptive=false`) won on short structured Turn-2 summaries (`26.03` vs `22.87 tok/s`), while `--muse-draft-adaptive=true` won on 3 of 4 workloads (`Turn 1` `21.25` vs `20.30`, `coding temp=1.0` `30.17` vs `29.31`, `coding temp=0.0` `29.72` vs `27.64 tok/s`) by avoiding `+6–12 ms/round` verification overhead on low-acceptance prose.
- **Note on `--muse-ctx` scaling:** Reducing `--muse-ctx` from `1M` to `512K`/`256K` frees `~2.8–4.2 GB` of static RAM (`Q4` global KV + `key_bounds` + `RoPE` tables) with `~0%` effect on `tok/s`, since runtime kernels loop strictly over active `0..length`.
