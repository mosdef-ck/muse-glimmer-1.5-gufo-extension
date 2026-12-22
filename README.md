# Muse Glimmer 1.5 — 1M-Context Gufo Extension (`gfx1151`)

High-throughput [Gufo](https://github.com/gufo-org/gufo) extension (`muse_legacy` v0.7.0, extension API `>= 0.3.111`) for **Meta Muse Glimmer 1.5 (30B)** and **1.0** on AMD Strix Halo (**HIP, `gfx1151`**).

This fork builds on upstream [`mecattaf/muse-glimmer-gufo-extension`](https://github.com/mecattaf/muse-glimmer-gufo-extension) (`0.6.0`), keeping the non-colliding `muse_legacy` manifest name and providers (`muse_legacy`, `muse_legacy_jlens`, `muse_legacy_gguf`) while unlocking **native 1M (`1,048,576`) context for GGUF + DFlash-2**, **sliding-window ring buffers**, **hipBLASLt BF16 fast prefill**, **lossless coalesced `Q4_K`/`Q6_K` WMMA kernels**, **full target & drafter HIP graph capture**, **Split-K verification & draft attention**, and **fused `PostNormAddRmsNorm`**.

---

## Reference Models

This repository contains **extension source code only** (no model weights are included or uploaded). Optimizations were developed and verified against:

- **Target model (GGUF):** [`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) — `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf` (`731` tensors: `365` `Q4_K`, `53` `Q6_K`, `313` FP32 vectors)
- **Speculative drafter (GGUF):** `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` (`5`-layer DFlash-2; `35/35` `Q4_0` block matrices repacked to `W4A8 Q4_0`)
- **Vision projector & tokenizer:** `mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf` + standard Muse Glimmer 1.5 tokenizer files (`tokenizer.json`, `tokenizer_config.json`)

The manifest (`extension.json`) also declares built-in `gufo model install` profiles:

| Gufo model ID | Source | Notes |
|---|---|---|
| `muse-glimmer-1.5-30b-int4-q4-k` | Meta INT4 GGUF | Official INT4 export + DFlash-2 + vision |
| `muse-glimmer-1.5-30b-ud-q4-k-xl` | Unsloth UD-Q4_K_XL GGUF | High-accuracy dynamic INT4 + DFlash-2 + vision |
| `muse-glimmer-1.5-30b-q8-0` | Unsloth Q8_0 GGUF | 8-bit GGUF + DFlash-2 + vision |
| `muse-glimmer-1.5-30b` | Meta BF16 safetensors | 12-shard BF16 (capped at `32,768` context) |

---

## Installation

### Install directly from GitHub

```sh
gufo extension install https://github.com/mosdef-ck/muse-glimmer-1.5-gufo-extension.git@v0.7.0
```

Verify the installed extension and providers:

```sh
gufo extension list | grep muse_legacy
```

> **Tip for offline/containerized builds:** The Rust tokenizer (`src/muse_glimmer/tokenizer-rs`) builds with `cargo --frozen` using crates cached in `CARGO_HOME`. If building from a local checkout or without network inside a containerized `gufo` setup:
> ```sh
> cargo fetch --locked --manifest-path src/muse_glimmer/tokenizer-rs/Cargo.toml
> GUFO_PODMAN_ARGS="-e CARGO_HOME=/opt/cargo -v $HOME/.cargo:/opt/cargo:ro" gufo extension install --yes .
> ```
> If you previously installed an older `muse_legacy` release, run `gufo extension remove muse_legacy` first if needed.

### Build Requirements

- Linux Gufo SDK (`>= 0.3.111`)
- ROCm with HIP, **`hipBLAS`**, and **`hipBLASLt`** (`hip`, `roc::hipblas`, `roc::hipblaslt`)
- **Rust `>= 1.88`** (`cargo`, `rustc`) for `muse-glimmer-tokenizer`
- **Device memory (`gfx1151`):** `~25.07 GB` for `Q4_K_M` + `DFlash-2 Q4_0` at **1M context** (`22.90 GB` target + `2.17 GB` drafter), plus `~3.84 GB` if loading the vision tower

---

## Usage

### Prepare Models

Install a built-in profile:

```sh
gufo model install muse-glimmer-1.5-30b-ud-q4-k-xl
```

Or download [`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) (`Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, `mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf`, and `tokenizer/`) into a local directory (e.g., `/path/to/models/muse-glimmer-1.5-30b/`).

### Serve OpenAI-Compatible API (Recommended 1M-Context Config)

```sh
gufo serve llm \
  --host 0.0.0.0 \
  --port 1238 \
  --model /path/to/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --muse-dflash /path/to/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --muse-mmproj /path/to/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --muse-tokenizer /path/to/models/muse-glimmer-1.5-30b/tokenizer \
  --muse-prefill fast \
  --muse-ctx 1048576 \
  --muse-draft-adaptive=true \
  --muse-draft-max 15 \
  --served-model-name glimmer-30b \
  --sessions 1
```

### Benchmark (`gufo bench`)

```sh
gufo bench \
  --model /path/to/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf \
  --muse-dflash /path/to/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  --muse-mmproj /path/to/models/muse-glimmer-1.5-30b/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf \
  --muse-tokenizer /path/to/models/muse-glimmer-1.5-30b/tokenizer \
  --muse-prefill fast \
  --muse-ctx 1048576 \
  --muse-draft-adaptive=true \
  --muse-draft-max 15 \
  -p 512,2048,4096,8192,16384,32768 -n 128 -r 3
```

### Key Options

| Option | Default | Behavior |
|---|---|---|
| `--muse-ctx <N>` | `8192` | Supports up to **`1048576` (1M)** on GGUF + DFlash-2 (`32768` on BF16 safetensors). Contexts `> 65536` auto-enable `--muse-q4-kv` (`Q4` global KV + `FP16` SWA rings). |
| `--muse-prefill <fast\|exact>` | `fast` | `fast` dequantizes chunks of `>= 96` rows (up to `1024`) to BF16 and multiplies via `hipBLASLt`. `exact` uses per-row K-quant kernels. |
| `--muse-draft-adaptive=<bool>` | `false` | Enables adaptive DFlash-2 proposal depth up to `--muse-draft-max` (`0..15`; `0` disables speculation). |
| `--muse-w4a8` | off | Optional dynamic INT8 activation quantization on uniform `Q4_K` target matrices (leave off on mixed `Q4_K_M` to keep lossless `kCoalescedQ4K`/`kCoalescedQ6K`). |
| `--muse-tools=<bool>` | `true` *(1.5)* | Enables native `<atem:invoke>` tool calling (`tools`, `tool_calls`, `role: "tool"`) on Muse-Glimmer 1.5. Pass `--muse-tools=false` to disable tool calling and restore strict rejection. |

### Thinking Modes (`reasoning_effort`)

Muse Glimmer 1.5 controls chain-of-thought depth through prompt template effort levels rather than a separate token budget:

| Request `"reasoning_effort"` | Template Strength | Behavior |
|---|---:|---|
| *(omitted / default)* | `512` (`xhigh`) | Deepest reasoning |
| `"minimal"`, `"low"`, or `--think off` | `8` (`low`) | Minimal reasoning / fast direct replies |
| `"medium"` | `32` (`medium`) | Moderate reasoning |
| `"high"` | `256` (`high`) | High reasoning |
| `"xhigh"` or `"max"` | `512` (`xhigh`) | Maximum reasoning |

```sh
curl -s http://127.0.0.1:1238/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glimmer-30b","reasoning_effort":"low","max_tokens":256,"messages":[{"role":"user","content":"Explain sliding-window KV rings concisely."}]}'
```

*(Note: `--reasoning-budget` / `budget_tokens` is rejected on 1.5 because reasoning and answer headers share the same opening token.)*

---

## Performance Summary (`gfx1151` @ `1M` Allocated Context)

Measured on `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M` + `dflash-Q4_0` with `--muse-prefill fast --muse-ctx 1048576 --muse-draft-adaptive=true --muse-draft-max 15`:

| Context | `gufo bench` Prefill (`pp`) | `gufo bench` Decode (`tg128`) | Pre-Phase-15A Decode |
|---:|---:|---:|---:|
| `512` | `5,720.65 tok/s` *(prefix-cached repeats)* / `359 tok/s` cold | **`64.45 tok/s`** | `62.26 tok/s` |
| `2,048` | **`373.09 tok/s`** | **`63.13 tok/s`** | `54.49 tok/s` (`+15.9%`) |
| `4,096` | **`361.73 tok/s`** | **`58.82 tok/s`** | `49.70 tok/s` (`+18.4%`) |
| `8,192` | **`353.20 tok/s`** | **`58.24 tok/s`** | — |
| `16,384` | **`363.51 tok/s`** | **`60.25 tok/s`** | `210.58 tok/s` pp *(pre-14A)* |
| `32,768` | `655.92 tok/s` *(16K reused)* | **`54.80 tok/s`** | — |

Live HTTP `gufo serve` (uncached requests):
- **Short coding (`172–176` tok):** `1,213–1,242 tok/s` prefill, **`40.2–50.3 tok/s`** decode (`47.4%–53.8%` draft acceptance)
- **`7K–9.2K` prompts:** `366.5–372.5 tok/s` prefill, **`34.4–40.3 tok/s`** decode, exact needle recall
- **`22K` prompt (`22,233` tok):** `347.9 tok/s` prefill, **`46.7 tok/s`** decode (`53.4%` draft acceptance)

---

## What Changed vs. Upstream `0.6.0`

- **0.7.0:**
  - Native **1M (`1,048,576`) context** on GGUF + DFlash-2 (`double` `RopeTables`, 64-bit `size_t` KV offsets, SWA `2,112`-slot rings on `39` target + `5` DFlash layers, auto Q4 global KV `> 64K`).
  - Fixed `FastPrefillRows` clamp with DFlash taps so wide prefills always use the `1024`-row `hipBLASLt` BF16 path (`--muse-prefill fast`, default).
  - Zero-extra-memory coalesced `kCoalescedQ4K` & `kCoalescedQ6K` WMMA/GEMV kernels with group-hoisted decode, `__floats2half2_rn` pairing, `N=128` tiling, and per-shape `Split-K` routing (`187–261 GB/s`).
  - Full `52`-layer `GgufEngine::Impl::Append` and `HipDrafter::BlockPass` HIP graph capture (`*FromPtr` kernels, `GraphScalars` alignment).
  - `FastGlobalFlashPrefillSplitK` & `FlashPrefillAttention128SplitK` (Target SWA + DFlash) for `rows = 6..16` verification/proposal blocks.
  - Bit-exact register-resident `PostNormAddRmsNorm` fusion across `103` `PostNormAdd + InputNorm` boundaries per forward.
  - Integrated kernel regression tests into `tests/gpu_q4_kernels_test.cpp`.

---

## Tests, Docs & Handoff

- **Lint:** `./tools/dev/check.sh lint`
- **GPU regression tests:** `tests/gpu_q4_kernels_test.cpp` (`--attention`, `--q4-kv`, `--w4a8`)
- **Full engineering & AI handoff:** [`HANDOFF.md`](HANDOFF.md)
- **Optimization research journal:** [`docs/RESEARCH_NOTES.md`](docs/RESEARCH_NOTES.md)
- **Additional docs:** [`docs/RUNNER.md`](docs/RUNNER.md), [`docs/DFLASH2.md`](docs/DFLASH2.md), [`docs/W4A8.md`](docs/W4A8.md), [`docs/STATUS.md`](docs/STATUS.md)

## License & Attribution

MIT for this extension's code; adapted third-party components carry Apache-2.0 or BSD-3-Clause terms ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`UPSTREAM.md`](UPSTREAM.md)). Adapted from [`mecattaf/muse-glimmer-gufo-extension`](https://github.com/mecattaf/muse-glimmer-gufo-extension). Model weights and lens weights are not included in this repository.
