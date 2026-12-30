# vLLM on Jetson AGX Thor (`sm_110` / `sm_110a`) — Engineering & Optimization Log

> Living engineering log for optimizing `Qwen4-35B-A3B-NVFP4` (and general LLM serving) on **NVIDIA Jetson AGX Thor (`sm_110`)** in `maxwbuckley/vllm`.

---

## 1. Hardware & Software Baseline

| Property | Value |
|---|---|
| Host | `max-thor` (NVIDIA Jetson AGX Thor, ARM64, 14 CPU cores) |
| GPU | NVIDIA Thor, Compute Capability `(11, 0)` (`sm_110` / `sm_110a`), **20 SMs**, Blackwell `tcgen05` / TMEM family |
| Memory | 122.8 GiB unified LPDDR5X (`~215 GB/s` sustained GPU DRAM BW in full graphs; CPU streaming contends with GPU DRAM) |
| Driver / CUDA | Driver `595.78`, CUDA `13.2` toolkit (`/usr/local/cuda`), PyTorch `2.14.0+cu130` |
| vLLM Baseline | `vllm==0.36.0` (`/home/max/engines/vllm-036-venv`), `flashinfer-python==0.7.6.post1`, `nvidia-cutlass-dsl==4.8.0`, `triton==3.8.0`, `transformers==5.27.1` |
| Fork / Branch | `maxwbuckley/vllm` at `/home/max/Development/vllm` (branch `thor/qwen4-sm110-opts`) |
| Model | `nvidia/Qwen4-35B-A3B-NVFP4` (`/home/max/models/Qwen4-35B-A3B-NVFP4`, 46.9 GB on disk) |

### Mandatory Thor Environment Variables
```bash
export CUDA_HOME=/usr/local/cuda
export PATH=/usr/local/cuda/bin:$PATH
export TORCH_CUDA_ARCH_LIST=11.0a        # plain "11.0" silently drops FP4 tensor-core paths
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
```

### Exact Per-Token DRAM Traffic Breakdown (`nvidia/Qwen4-35B-A3B-NVFP4`)
- **40 layers:** 30× `linear_attention` (Gated DeltaNet) + 10× `full_attention` (Qwen Sparse Attention, `head_dim=256`, `H_q=16`, `H_kv=2`, `indexer_budget=2048`, `indexer_compress_ratio=4`)
- **MoE:** 256 routed experts (8 active/token, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`), `hidden_size=2048`, `hc_count=4`, `hc_lowrank=256`, `mtp_num_hidden_layers=1`
- **Why single-user baseline decode is `42.7 tok/s` (`23.4 ms/step`):**

| Component (Read Every Decode Step) | Checkpoint Dtype | Bytes / Token | Share of DRAM Traffic |
|---|---|---:|---:|
| 30× GDN `linear_attn.{in_proj_qkvz, out_proj}` | BF16 | **2,013 MB** | 39.9% |
| `lm_head` (`248,320 × 2,048`) | BF16 | **1,017 MB** | 20.2% |
| 80× HyperConnection (`input_mix_weight_{down,up}`) | BF16 | **671 MB** | 13.3% |
| 10× QSA `self_attn.{qkv_proj, o_proj}` | BF16 | **572 MB** | 11.3% |
| 40× Routed MoE (8 active experts / layer) | **NVFP4** | **566 MB** | 11.2% |
| 40× `shared_expert.{gate_up_proj, down_proj}` | BF16 | **252 MB** | 5.0% |
| Tiny sensitive gates (`mlp.gate`, `in_proj_ba`, etc.) | BF16 | **50 MB** | 1.0% |
| **Total weight traffic per decode step** | Mixed | **5,041 MB (5.04 GB)** | **100%** |

At Thor's ~215 GB/s sustained DRAM bandwidth, `5.04 GB / 215 GB/s = 23.4 ms = 42.7 tok/s` — matching our measured baseline to within 1%. **89% of single-user decode memory traffic is unquantized BF16 weights**, while the NVFP4 routed MoE experts are only 11.2%!

---

## 2. Baseline Single-User Realistic Workload & Kernel Profile

All benchmarks run exclusively via `gpuq --exclusive`, server pinned to cores `0-9`, client (`qwen4_thor_bench.py`) pinned to cores `10-13`, prefix caching enabled, `CTX=36864`, `max_num_seqs=4`, `gpu_memory_utilization=0.70`, `temperature=0`, `concurrency=1`.

### Baseline (`vllm 0.36.0` stock, BF16 KV, `gpuq` job `175`)
- GPU weights: `22.34 GiB` (`23.4 GiB` RSS; 20.5B FP8 Engram table auto-offloaded to host pinned memory), KV cache: `40.7 GiB` (`1,465,147` BF16 tokens).
- MoE backend: `MarlinExperts [w=nvfp4, a=none]` (W4A16; `CutlassExpertsFp4` and `FlashInferCutlass` explicitly exclude SM110).
- Power & thermals: `17.4–18.6 W` GPU during decode, `32.3 W` on 32k cold prefill, max `55.0 °C` (no throttling).
- Exact baseline quality (`eval_qwen4_quality.py`, 967-token technical/code/math corpus): **`PPL = 3.0024`** (`mean_nll = 1.09942`), sanity hash `78ae04a60a3572e1` (`17 * 23 = 391`).

### CUDA Kernel Profile (`torch.profiler`, `gpuq` job `176`)
- **Single-user decode (`M=1`, 32 steps, `1,072.6 ms` self CUDA):**
  - `61.9%` BF16 GEMM/cuBLAS (`nvjet_sm110`), `15.1%` `MarlinExperts` MoE, `13.3%` HyperConnection, `5.5%` Engram pinned lookup, `1.7%` GDN, `1.0%` Norm/RoPE, `1.0%` QSA.
- **Single-user prefill (`~2k tokens`, `667.3 ms` self CUDA):**
  - `38.6%` `MarlinExperts` W4A16 MoE, `15.1%` BF16 GEMM/cuBLAS, `13.3%` HyperConnection (`_hc_gate_mix` alone 5.5%), `8.8%` Engram, `7.8%` QSA Triton BF16, `7.7%` GDN.

---

## 3. Live Thor Silicon Validation of `Z841973620/vllm` SM110 Ideas + New Findings

Upstream vLLM's `is_device_capability_family(100)` computes `(cap // 10) == 10`, returning **`False`** on Thor `(11, 0)`.

### 3.1 Commit 1 (`5e333022ec59`): Fused Qwen4 HC `tcgen05` Kernels — **VALIDATED ON THOR**
- **Changes committed in this fork:** `CMakeLists.txt` (`ARCHS 13.0: 10.0f 11.0f`), `csrc/qwen4_exp/hc_down_silu.cu`, `csrc/qwen4_exp/hc_up_gate_mix.cu`, `vllm/models/qwen4_exp/nvidia/ops/hc.py`, `vllm/models/qwen4_exp/nvidia/hyperconnection.py`.
- **Compilation (`gpuq` job `179`):** CUDA 13.2 `nvcc`/`ptxas` compiles both kernels cleanly for `sm_110f` (`sm_110`) and `sm_110a`.
- **Live Thor numerics (`H=2048, R=256, HC=4`, `M=1..2048`):**
  - `hc_down_silu` (`tcgen05`): **PASS**, `cos = 1.000000`, zero NaNs, `max_abs = 0.0` at `M=1`, `<= 7.8e-3` (BF16 ULP) up to `M=2048`.
  - `hc_up_gate_mix` (`tcgen05`): **PASS**, `cos = 1.000000`, zero NaNs, `mean_abs <= 9.2e-8`, `max_abs <= 3.9e-3`.
  - `hc_up_gate_mix_small_m` (CuTe DSL, previously bypassed on Thor!): **PASS**, `cos = 1.000000`, `max_abs <= 1.9e-6`.
- **Live Thor microbenchmarks (20 SMs — critical Thor-specific crossover!):**
  - `hc_up_gate_mix`: `M=1`: unfused `78.6 µs` → **`small_m` `9.6 µs` (8.19×)**; `M=2..32`: `71–78 µs` → `21–25 µs` (**3.3–3.6×**); `M=2048`: `577.6 µs` → **`tcgen05` `176.9 µs` (3.27×)**.
  - `hc_down_silu`: `M=1`: **`cute` `21.4 µs`** vs unfused `43.2 µs` vs `tcgen05` `95.8 µs`; `M=4..128`: **unfused cuBLAS `42–65 µs` beats both `cute` (`55–121 µs`) and `tcgen05` (`99–106 µs`)**; `M=512..2048`: **`tcgen05` wins** (`138.2 µs` vs `145.5 µs` at `M=512`, `285.2 µs` vs `322.0 µs` at `M=2048`).
  - **Fork policy:** On SM110 we use `M <= 2` CuTe DSL, `3 <= M < 512` unfused cuBLAS, `M >= 512` `tcgen05` (do NOT reuse B200's `M >= 20` cutoff on 20-SM Thor).
- **End-to-end impact (`gpuq` job `186`):** Cuts 32k cold prefill TTFT **`6,179 ms → 5,911 ms` (-268 ms / 4.3% faster)**, 16k cold prefill **`3,111 → 2,999 ms` (-3.6%)**, 32k cached **`287 → 267 ms` (-7.0%)**, with `PPL 3.0024 → 3.0018` (`-0.02%`).

### 3.2 Commit 2 (`0d6e31dedf13`): NVFP4 QSA PrimTS on Thor — **BLOCKED IN FLASHINFER 0.7.6.post1**
- Tested live in `gpuq` job `182`: FlashInfer's `prims_ts_q_token_kv_block_sparse_metadata_head_aware` JIT compiled for SM110, *but* `flashinfer/attention/prims_ts/{decode,context}.py` explicitly checks `capability not in ((10, 0), (10, 3), (10, 7))` and raises:
  `NotImplementedError: attention-ts decode requires an SM100a/B200, SM103a/B300 or SM107a/Rubin GPU; device cuda:0 has compute capability (11, 0)`.
- Upstream vLLM `main` routes SM110 `--kv-cache-dtype nvfp4` to Triton split-K (`use_nvfp4_triton = True`) as a result.

### 3.3 Commit 3 (`f1a0782ffefa`): FA4 CuTe FP8 Gate on SM110 — **VALIDATED ON THOR**
- **Change committed in this fork:** `cmake/external_projects/vllm_flash_attn.cmake` widens `assert arch // 10 == 10 or native_fp8,` → `assert arch // 10 in [10, 11] or native_fp8,`.
- **Live Thor validation (`gpuq` job `180`, causal GQA `H=16, H_kv=2`):**
  - `D=128, S=128..4096`: **PASS** (`cos=0.99931–0.99938`, zero NaNs).
  - `D=256, S=1024`: BF16 `427.7 µs` → **FP8 `392.0 µs` (1.09×)**, `cos=0.99937`.
  - `D=256, S=4096`: BF16 `989.9 µs` → **FP8 `829.1 µs` (1.19×)**, `cos=0.99934`.

### 3.4 New Discovery: Thor `(11, 0)` DRAM-Cold Skinny GEMM Plans (`low_latency_gemm.py`)
- Added `QWEN4_EXP_SM110_GEMM_PLANS` (15 shapes tuned via L2-flushed 128 MB buffer sweep in `gpuq` job `182`), beating cuBLAS by **1.08×–1.64×** in isolation (e.g. `(9856, 2048)`: `303.5 → 185.1 µs` at `218 GB/s`; `(2048, 4096)`: `138.8 → 99.1 µs`).
- Note: inside a full CUDA graph, back-to-back BF16 kernels already saturate Thor's unified DRAM controller, so lossless single-user decode stays near the `5.04 GB / 215 GB/s` bandwidth ceiling until weight bytes are reduced or amortized via speculative decoding.

---

## 4. MTP Speculative Decoding Sweep (`gpuq` jobs `184`, `185`, `186`)

Using native `Qwen4ExpMTP` (`mtp_num_hidden_layers=1`) with lossless NVFP4 draft head (`"draft_lm_head_quantization": "nvfp4"`). Every depth produced bit-identical `sanity` output hash `78ae04a60a3572e1`.

| Workload (`c=1`) | Baseline (`k=0`) | MTP `k=3` | **MTP `k=5`** | MTP `k=7` | MTP `k=10` |
|---|---:|---:|---:|---:|---:|
| `code_1k_cold` | 42.7 t/s | 57.3 t/s | 69.9 t/s | **77.1 t/s** | 64.5 t/s |
| `code_4k_cold` | 42.5 t/s | **72.7 t/s** | 68.1 t/s | 67.7 t/s | 52.4 t/s |
| `repo_16k_cold` | 42.5 t/s | 70.8 t/s | 71.7 t/s | **71.9 t/s** | 65.3 t/s |
| `repo_16k_cached` | 42.4 t/s | 77.1 t/s | **81.5 t/s** | 71.1 t/s | 59.3 t/s |
| `repo_32k_cold` | 42.4 t/s | 92.5 t/s | **105.0 t/s** | 84.0 t/s | 85.8 t/s |
| `repo_32k_cached` | 42.3 t/s | 90.4 t/s | **97.0 t/s** | 85.4 t/s | 72.9 t/s |
| `reasoning_1k_think` | 42.8 t/s | 85.8 t/s | **86.3 t/s** | 72.9 t/s | 81.8 t/s |
| Steady step ITL p50 | 23.4 ms | 34.7 ms | 42.0 ms | 48.7 ms | 57.9 ms |

### Key MTP Finding: Why Each Draft Step Costs `~3.5 ms`
- Steady-state step latency scales linearly: `23.4 ms + 3.5 ms * k`.
- Root cause found in startup logs: `mtp.layers.0.mlp.experts` is **unquantized BF16** in the checkpoint (excluded by `modelopt_mixed`), so the drafter falls back to untuned BF16 `TritonExperts` (`fused_moe_kernel`, causing both lazy Triton JIT spikes on the first ~400 tokens and high draft latency).
- Confirmed in `gpuq` job `187` (Runs 1 & 2): passing `speculative_config.quantization = "nvfp4_per_token"` or `"fp8_per_channel"` is currently ignored by `Qwen4ExpMTP` when loading from a `modelopt_mixed` checkpoint — `model.layers.[0].mlp.experts` stayed `TritonExperts`! **Next fix in our fork:** wire online quantization for `mtp.layers.0` in `vllm/models/qwen4_exp/nvidia/mtp.py` so the drafter's MoE uses `MarlinExperts` NVFP4 (eliminating both the `~2 GiB` BF16 drafter overhead and the `fused_moe_kernel` JIT spike).

---

## 5. Selective Online Layer Quantization (`gpuq` job `187`)

Quantizing the `3.85 GB` of unquantized BF16 target projections at load time via `--quantization-config '{"targets": ...}'` while keeping HyperConnection (`hc_*`), MoE routers (`mlp.gate`), and tiny gates (`in_proj_ba`, `shared_expert_gate`) in BF16.

| Run Tag | Quantized Target Layers (161 layers) | Steady Step ITL (`k=5`) | `16k` Cached Dec | `32k` Cold Dec | `reasoning_1k` Dec | `32k` Cold TTFT | Exact PPL (Δ vs 3.0024) | 8-Task Score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v036_bf16` | None (stock `0.36.0`, no MTP) | 23.4 ms | 42.4 t/s | 42.4 t/s | 42.8 t/s | 6,015 ms | 3.0024 (ref) | 8/8* |
| `sm110_kernels_mtp5` | None (SM110 kernels + MTP `k=5`) | 41.4 ms | 76.6 t/s | 83.8–105 t/s | 86.3 t/s | 5,911 ms | 3.0018 (-0.02%) | 8/8* |
| **`quant_fp8_dense_mtp5`** | **`linear_attn` + `self_attn` + `shared_expert` + `lm_head` → `fp8_per_channel`** (`CutlassFp8LinearKernel`) | **38.4 ms** | **84.0 t/s** | **98.8 t/s** | **92.7 t/s** | **5,829 ms** | **3.0165 (+0.47%)** | **8/8** |
| `quant_nvfp4_dense_fp8lm_mtp5` | `linear_attn` + `self_attn` + `shared_expert` → `nvfp4_weight_only` (Marlin W4A16) + `lm_head` → `fp8_per_channel` | **36.6 ms** | **87.4 t/s** | **90.1–99.4 t/s** | **97.0 t/s** | 7,449 ms | 3.0906 (+2.94%) | 7/8* |

*\*`quant_nvfp4_dense_fp8lm_mtp5` lowered GPU weights to `21.70 GiB` and hit `97.0–99.4 tok/s`, but Marlin W4A16 slowed 32k cold prefill (`5,829 → 7,449 ms`, +28%) and added `+2.94%` PPL. By contrast, online `fp8_per_channel` (`CutlassFp8LinearKernel`) improved **both** decode (`92.7–98.8 tok/s`) and 32k prefill (`5,829 ms`) at only **`+0.47%` PPL (`8/8` tasks)**.*

### Key Finding: Fixing `mtp.py` Drafter Quantization + `VLLM_USE_RUST_FRONTEND=1`
- Confirmed root cause of why `speculative_config.quantization` was ignored on `nvidia/Qwen4-35B-A3B-NVFP4`: `draft_model_config` inherited `modelopt_mixed` from `hf_quant_config.json`, whose `exclude_modules` includes `'mtp*'`, leaving `mtp.layers.0.mlp.experts` on slow unquantized BF16 `TritonExperts` (`fused_moe_kernel`).
- Patched `vllm/models/qwen4_exp/nvidia/mtp.py` (`_make_draft_vllm_config`) to honor online `speculative_config.quantization` schemes (e.g. `nvfp4_per_token` → `MarlinExperts` NVFP4, or `fp8_per_channel`) whenever the checkpoint excludes `mtp*`, while keeping HyperConnection, router gates, and indexer in BF16.
- Also enabling `VLLM_USE_RUST_FRONTEND=1` (bundled `vllm-rs`) to eliminate slow Python Qwen4 tokenization/detokenization/SSE overhead and reduce CPU DRAM contention on Thor's unified LPDDR5X bus.

---

## 6. Rust Frontend (`vllm-rs`) + Marlin W4A16 NVFP4 MTP Drafter (`gpuq` jobs `189`, `194`)

With `VLLM_USE_RUST_FRONTEND=1` (now the default on CUDA SM110 in `frontend_selection.py`) and `Nvfp4OnlineMoEMethod` routing CUDA SM110 to weight-only W4A16 `MarlinExperts` (retiring unused input scales), `model.layers.[0].mlp.experts.routed_experts` loads directly on **`MarlinExperts [w=nvfp4, a=none]`** alongside the 40 target MoE layers:

| Metric (`c=1`, Lossless BF16 Target, MTP `k=5`, Rust Frontend) | Triton Emulation NVFP4 Draft | Triton FP8 Draft | **Marlin W4A16 NVFP4 Draft** |
|---|---:|---:|---:|
| GPU model weights | 23.27 GiB | 23.56 GiB | **23.27 GiB** (-1.07 GiB vs BF16 draft) |
| `chat_short_nothink` TTFT | 1,578 ms | 1,083 ms | **287.1 ms (5.5× faster, no JIT stall)** |
| `code_1k_cold` TTFT / Decode | 1,956 ms / 54.3 t/s | 1,458 ms / 62.1 t/s | **470.5 ms / 80.9 t/s** |
| `code_4k_cold` Decode | 76.9 t/s | 62.3 t/s | **94.6 t/s** |
| `repo_16k_cached` TTFT / Decode | 236.4 ms / 73.8 t/s | 212.1 ms / 80.3 t/s | **200.9 ms / 78.4 t/s** |
| `repo_32k_cold` TTFT / Decode | 5,920 ms / 87.8 t/s | 5,900 ms / 98.2 t/s | **5,897 ms / 90.6 t/s** |
| `repo_32k_cached` TTFT / Decode | 272.5 ms / 82.3 t/s | 274.8 ms / 82.8 t/s | **266.8 ms / 96.9 t/s** |
| Steady step ITL (`p50`) | 41.1–42.7 ms | 39.4–41.1 ms | **39.6–40.5 ms** |

*Note: When combining online target `lm_head: fp8_per_channel` with MTP, omit `"draft_lm_head_quantization": "nvfp4"` so the drafter shares the target's already-quantized FP8 `lm_head`.*

---

## 7. Wave 2: ARM64 & Unified Memory (UMA) Breakthrough (`gpuq` job `202`)

### 7.1 PLE/Engram `cpu_offload=False` on Thor UMA (`+269%` Short Decode, `-76%` TTFT, `-1.6s` 16k Prefill!)
On discrete GPUs, `EngramConfig.cpu_offload=True` (default) frees HBM by offloading the 20.5 GiB FP8 PLE/Engram table to host memory via `mmap` + `cudaHostRegister`. **On Jetson AGX Thor's 122.8 GiB unified LPDDR5X pool, `cpu_offload=True` frees zero physical RAM** while causing three severe penalties:
1. `_registered_host_table()` mapped 20.5 GiB with **4 KB pages** (no `MADV_HUGEPAGE`, ~5.3M pages), causing heavy SMMU TLB thrashing on cold n-gram lookups (`p95` decode spikes up to `229 ms`!).
2. `_lookup_ple_embedding_from_pinned_kernel` copied rows byte-by-byte (`uint8`) — `5.5%` of decode and `8.8%` of 2k prefill.
3. `Qwen4ExpPLEPinnedHostEmbedding` decorated `start_prefetch` / `_finalize_prefetch` with **`@eager_break_during_capture`**, splitting CUDA graphs around every PLE layer.

Controlled A/B (`gpuq` job `202`, identical FP8 dense+`lm_head` + Marlin W4A16 NVFP4 MTP drafter `k=5` + Rust frontend, changing **only** `--engram-config '{"cpu_offload":false}'` with `gpu_memory_utilization=0.75`):

| Workload (`c=1`) | `cpu_offload=True` (default) | **`cpu_offload=False` (Thor UMA GPU)** | Delta |
|---|---:|---:|---:|
| `chat_short_nothink` TTFT / Decode (`p95`) | 685.0 ms / 20.39 t/s (`229.5 ms`) | **161.0 ms / 75.16 t/s (`38.92 ms`)** | **4.25× TTFT, 3.69× decode, 5.9× p95!** |
| `code_1k_cold` TTFT / Decode (`p95`) | 908.0 ms / 64.67 t/s (`88.58 ms`) | **256.1 ms / 99.38 t/s (`39.62 ms`)** | **3.55× TTFT, 1.54× decode!** |
| `code_4k_cold` TTFT / Decode (`p95`) | 927.4 ms / 69.75 t/s (`69.05 ms`) | **775.5 ms / 88.94 t/s (`39.80 ms`)** | **1.20× TTFT, 1.28× decode!** |
| `repo_16k_cold` TTFT (`p95`) | 4,444.1 ms (`63.20 ms`) | **2,845.9 ms (`39.65 ms`)** | **-1.60 s (-36%) prefill!** |
| `repo_32k_cold` TTFT / Decode (`p95`) | 5,856.0 ms / 96.12 t/s (`39.48 ms`) | **5,784.3 ms / 105.72 t/s (`40.06 ms`)** | **4,261 t/s prefill, 105.7 t/s decode!** |
| `reasoning_1k_think` Decode (`p95`) | 96.71 t/s (`49.28 ms`) | **95.32 t/s (`39.26 ms`)** | **-10.0 ms p95 tail!** |
| CPU RSS / GPU Weights | 22.35 GiB / 21.40 GiB | **4.11 GiB / 40.47 GiB** | **Net ~0 GiB extra RAM on UMA** |
| GPU KV Cache Capacity | 955k tokens (`0.70` util) | **1,082k tokens (`0.75` util)** | **+127k tokens (+13%)** |

### 7.2 Wave 2 UMA Optimizations Implemented (`thor/uma-arm64-opts`, strictly CUDA SM110-guarded)
1. **Default `EngramConfig(cpu_offload=False)` on Thor UMA DP=1 (`vllm/config/vllm.py`):** When `--engram-config` is omitted on CUDA SM110 with `data_parallel_size <= 1`, automatically defaults to GPU-resident PLE tables (`cpu_offload=False`) with an info log; explicit `--engram-config '{"cpu_offload":true}'` and DP>1 still preserve host offload.
2. **THP Huge Pages for Explicit `cpu_offload=True` (`vllm/models/qwen4_exp/common/ngram_embedding.py`):** Requests `MADV_HUGEPAGE` before `cudaHostRegister` on SM110 so multi-GiB pinned PLE tables use 2 MB huge pages instead of millions of 4 KB pages. *(Isolated `gpuq` job `208` microbenchmark showed Triton already vectorizes the existing `uint8` kernel at `11.16 µs` vs `16.68 µs` for a `uint32` variant, so the `uint8` kernel was kept unchanged.)*
3. **L2-Cached `cudaHostRegister` Backing for `UvaBuffer` on Thor (`vllm/utils/host_memory.py`, `vllm/v1/worker/gpu/buffer_utils.py`):** Per NVIDIA's CUDA for Tegra appnote (and `host_pinned_kv.py`), `cudaHostAlloc` (`pin_memory=True`) is uncached in the iGPU L2 cache; registering `UvaBuffer` host pages via `mmap` + `MADV_DONTFORK` + `MADV_DONTDUMP` + `cudaHostRegister` on SM110 enables GPU L2 caching with full CPU coherency. Isolated `gpuq` job `208` GPU repeated-read microbenchmark on Thor:
   - `4 KB`: `8.86 µs` (`cudaHostAlloc`) → **`8.34 µs` (`cudaHostRegister`, 1.06×)**
   - `64 KB`: `15.57 µs` → **`13.78 µs` (1.13×)**
   - `1024 KB`: `29.05 µs` → **`24.26 µs` (1.20×)**

### 7.3 Wave 2 Sweep Results: MTP `k=5, 6, 7` + FP8 KV Cache (`gpuq` jobs `202`, `203`)
All runs use Rust frontend (`vllm-rs`) + UMA GPU-resident PLE (`cpu_offload=False`) + FP8 dense+`lm_head` + Marlin W4A16 NVFP4 MTP drafter (`gpu_memory_utilization=0.75`; `k=5` BF16 KV is from job `202` before `UvaBuffer` L2 caching, while `k=6`, `k=7`, and `FP8 KV` are from job `203` with L2-cached `UvaBuffer`):

| Workload (`c=1`) | Baseline (`0.36.0`, BF16 KV, no MTP) | UMA PLE-GPU `k=5` (BF16 KV) | UMA PLE-GPU `k=6` (BF16 KV) | UMA PLE-GPU `k=7` (BF16 KV) | **UMA PLE-GPU `k=5` + FP8 KV** |
|---|---:|---:|---:|---:|---:|
| `chat_short_nothink` TTFT / Dec | ~280 ms / 42.7 t/s | 161.0 ms / 75.2 t/s | 155.1 ms / 65.9 t/s | 162.4 ms / 71.7 t/s | **146.6 ms / 72.4 t/s** |
| `code_1k_cold` TTFT / Dec | ~450 ms / 42.7 t/s | **256.1 ms / 99.4 t/s** | 287.2 ms / 82.8 t/s | 283.4 ms / 94.3 t/s | 280.4 ms / 89.2 t/s |
| `code_4k_cold` TTFT / Dec | ~950 ms / 42.5 t/s | 775.5 ms / 88.9 t/s | 751.8 ms / 84.0 t/s | 763.6 ms / 81.7 t/s | **743.4 ms / 86.2 t/s** |
| `repo_16k_cold` TTFT / Dec | 2,979 ms / 42.5 t/s | 2,845.9 ms / 75.8 t/s | 3,960.2 ms / 75.4 t/s | 2,866.4 ms / 70.2 t/s | **2,770.2 ms / 81.3 t/s** |
| `repo_32k_cold` TTFT / Dec | 6,015 ms / 42.4 t/s | 5,784.3 ms / 105.7 t/s | 5,795.3 ms / 100.0 t/s | 5,820.4 ms / 110.1 t/s | **5,557.6 ms / 110.7 t/s** |
| `repo_32k_cached` TTFT / Dec | 266 ms / 42.3 t/s | 270.8 ms / 88.9 t/s | **200.4 ms** / 95.2 t/s | 238.8 ms / 78.8 t/s | 274.2 ms / **107.5 t/s** |
| `reasoning_1k_think` TTFT / Dec | ~320 ms / 42.8 t/s | 256.8 ms / **95.3 t/s** | 271.4 ms / 92.5 t/s | 274.9 ms / 83.5 t/s | **243.3 ms** / 93.7 t/s |
| Steady step ITL `p50` / `p95` | 23.4 ms | 38.0–38.9 / 39.3–40.3 ms | 41.6–42.9 / 42.8–44.2 ms | 45.0–46.6 / 46.1–47.7 ms | **37.9–39.1 / 38.8–40.6 ms** |
| GPU KV Cache Capacity | 1.46M tokens | 1.08M tokens | 1.08M tokens | 1.08M tokens | **1.42M tokens (38.6× @ 36k!)** |
| Exact PPL (Δ vs `3.0024`) / Tasks | `3.0024` (ref) / 8/8 | `3.0223` (+0.66%) / 8/8* | `3.0248` (+0.75%) / **8/8** | `3.0260` (+0.79%) / **8/8** | **`3.0206` (+0.61%) / 8/8** |

**Recommended Daily-Driver Launch Command for Single-User Qwen4-35B-A3B-NVFP4 on Jetson AGX Thor (2.6× decode, 4,435 tok/s 32k prefill, 147 ms short TTFT, 1.42M KV cache, +0.61% PPL, 8/8 tasks):**
```bash
vllm serve /home/max/models/Qwen4-35B-A3B-NVFP4 \
  --max-model-len 36864 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --enable-prefix-caching \
  --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --quantization-config '{"targets":{"*linear_attn.in_proj_qkvz*":"fp8_per_channel","*linear_attn.out_proj*":"fp8_per_channel","*self_attn.qkv_proj*":"fp8_per_channel","*self_attn.o_proj*":"fp8_per_channel","*shared_expert.gate_up_proj*":"fp8_per_channel","*shared_expert.down_proj*":"fp8_per_channel","re:.*lm_head$":"fp8_per_channel"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"quantization":"nvfp4_per_token"}'
```
---

## 8. Push Past 125 tok/s: ALL-NVFP4 MTP Drafter + FP8→NVFP4 `draft_lm_head` (`gpuq` job `211`)

Profiling our `110.7 tok/s` (`38.97 ms/step`) run revealed two massive remaining bottlenecks in the MTP drafter (read `k` times per step):
1. Sharing the target's FP8 `lm_head` (`508.6 MB`) forced the drafter to read **`5 × 508.6 MB = 2.54 GB/step` (`~11.8 ms`)**. Patching `vllm/model_executor/layers/quantization/online/lm_head.py` (SM110-guarded) to derive an **NVFP4 (`286 MB`) `draft_lm_head` copy** from the FP8 target `lm_head` saves **`1.11 GB/step`** at `k=5` with zero target quality loss.
2. `_ONLINE_SHORTHANDS["nvfp4_per_token"]` only quantized MoE (`linear=None`), leaving 6 MTP drafter dense linears (`fc_embedding`, `fc_hidden`, `self_attn.{qkv,o}_proj`, `shared_expert.{gate_up,down}_proj`, `~102 MB × k`) in BF16. Extending `mtp.py` on SM110 to quantize those drafter linears to W4A16 NVFP4 (`MarlinNvFp4LinearKernel`) cuts another **`~450 MB/step`**.

| Workload (`c=1`, Rust + UMA PLE-GPU + FP8 KV + FP8 Dense/LMHead) | Prev Champion (FP8 `draft_lm_head`, BF16 draft linears, `k=5`) | **ALL-NVFP4 MTP Drafter (`k=5`, BF16 HC)** | + FP8 HC (`k=5`) | + FP8 HC (`k=6`) | + FP8 HC (`k=7`) |
|---|---:|---:|---:|---:|---:|
| `chat_short_nothink` TTFT / Dec | 146.6 ms / 72.4 t/s | **138.2 ms / 82.2 t/s** | 136.0 ms / **90.2 t/s** | 142.7 ms / 76.8 t/s | 143.9 ms / 81.5 t/s |
| `code_1k_cold` TTFT / Dec | 280.4 ms / 89.2 t/s | **263.1 ms / 99.4 t/s** | 923.8 ms / **104.5 t/s** | 266.5 ms / 92.2 t/s | 479.0 ms / 94.6 t/s |
| `code_4k_cold` TTFT / Dec | 743.4 ms / 86.2 t/s | 755.0 ms / **105.8 t/s** | 735.6 ms / 89.7 t/s | 748.4 ms / 92.7 t/s | 740.6 ms / 79.3 t/s |
| `repo_16k_cold` TTFT / Dec | 2,770 ms / 81.3 t/s | 2,797 ms / **100.1 t/s** | 5,678 ms / 79.7 t/s | **2,761 ms** / 88.2 t/s | 2,770 ms / 78.4 t/s |
| `repo_32k_cold` TTFT / Dec | **5,558 ms** / 110.7 t/s | 5,634 ms / **116.6 t/s** | 5,603 ms / 93.1 t/s | 5,608 ms / 104.0 t/s | 5,626 ms / 116.1 t/s |
| `repo_32k_cached` TTFT / Dec | 274.2 ms / 107.5 t/s | 261.2 ms / **131.5 t/s** | 256.1 ms / 104.0 t/s | **79.2 ms** / 104.6 t/s | 86.5 ms / 107.1 t/s |
| `reasoning_1k_think` TTFT / Dec | 243.3 ms / 93.7 t/s | 249.3 ms / **102.3 t/s** | **236.7 ms** / **104.3 t/s** | 252.2 ms / 100.9 t/s | 261.6 ms / 103.2 t/s |
| Steady step ITL `p50` / `p95` | 37.9–39.1 / 38.8–40.6 ms | **32.5–33.7 / 33.5–35.3 ms** | 32.7–34.0 ms | 35.2–36.7 ms | 37.8–39.2 ms |
| Exact PPL (Δ vs `3.0024`) | `3.0206` (+0.61%) | **`3.0122` (+0.33%)** | `3.0459` (+1.45%) | `3.0111` (+0.29%) | `3.0400` (+1.25%) |

**Key Takeaways:**
- **ALL-NVFP4 MTP drafter cut step latency by `-5.67 ms/step` (`38.97 → 33.30 ms`), cutting per-draft cost to `2.62 ms/step` and hitting `131.54 tok/s` peak on `repo_32k_cached` with `PPL = 3.0122 (+0.33%)`!**
- **Keep `hyper_connection` in BF16 for NVFP4 configs (or use Section 10's fused FP8 HC kernels):** `nvfp4_w4a4` HC disables the fused SM110 `hc_up_gate_mix_small_m` + CuTe `hc_down_silu` kernels (cutting `k=4` ITL to `21.92 ms` / `135.1 tok/s` mean at `+0.20` PPL and `+0.30 s` 32k prefill); Section 10 adds fused Triton FP8 HC kernels (`*hyper_connection*: "fp8_per_channel"`) that keep BF16 activations at decode while halving weight bandwidth.

---

## 9. Smashing 160+ tok/s (Up to 179.7 tok/s): Native `sm_110a` Build, Trimmed 64K `draft_lm_head`, Native CUTLASS `nvfp4_w4a4`, and FLy (`gpuq` jobs `213`–`280`)

### 9.1 Native `sm_110a` Extension + Release Rust Frontend Build (`gpuq` job `213`)
- Built `vllm/_C.abi3.so` (`38 MB`, native `sm_110a` including `qwen4_exp_hc_down_silu`, `qwen4_exp_hc_up_gate_mix`, `gdn_decode_16bit_kernel`, `cutlass_scaled_fp4_mm`, `marlin_gemm` for `fe2m1f`/`fe4m3fn`), `vllm_flash_attn/_vllm_fa2_C.abi3.so` (`42 MB`), and `--release` `vllm-rs` (`69 MB`) directly from `maxwbuckley/vllm`.
- Enabled native GDN 16-bit state (`--mamba-ssm-cache-dtype float16`, halving GDN DRAM traffic and Mamba page size `2176 → 1152`), FP8 QSA indexer KV (`--attention-config '{"indexer_kv_dtype":"fp8"}'`), and MTP sparse index sharing (`"index_share_for_mtp_iteration": true`).

### 9.2 Key Architectural Optimizations Landed on `thor/push-125tps` (All Strictly Opt-In or CUDA SM110-Guarded)
1. **Lossless Vocab-Trimmed `draft_lm_head` (`draft_lm_head_vocab_size: 65536` + `d2t` remapping):**
   - `vllm/config/speculative.py`, `vllm/model_executor/layers/quantization/online/lm_head.py`, `vllm/v1/worker/gpu/spec_decode/{eagle/utils.py,speculator.py,mtp/speculator.py}`.
   - Keeps the lowest-index `65,536` BPE tokens plus all tokenizer special tokens (`248044..248076`, **`98.09%` real token coverage**), cutting per-step draft `lm_head` traffic `3.8×` (`286 MB → 75.5 MB` × `k` steps = **`-4.1 ms/step`**). Remaps greedy draft IDs via `d2t[sampled]` before full-vocabulary target verification (100% lossless).
   - Empirical vocab sweep: `32K` (`93.56%` coverage) hurt `k=5` acceptance; **`64K` (`98.09%`)** is the sweet spot.
2. **Native Blackwell SM110 `nvfp4_w4a4` Online Linear Shorthand (`CutlassNvFp4LinearKernel` / `cutlass_scaled_fp4_mm`):**
   - `vllm/config/quantization.py`, `vllm/model_executor/layers/quantization/online/nvfp4.py`, `vllm/models/qwen4_exp/nvidia/mtp.py`.
   - Uses SM110 `tcgen05` FP4 Tensor Cores with neutral `input_global_scale_inv = 1.0` and dynamic FP8-E4M3 per-16-element activation block scales (`cos = 0.991` vs BF16, guarded with `x.contiguous()` for strided inputs like `hc_down_silu`'s `output[:, :256]` slice).
   - **Beats Marlin W4A16 on every dense shape and batch size on SM110:** `-1.8 to -2.0 ms/step` at decode AND **`7.60×` faster on 2k prefill chunks** (`179.8 → 23.65 ms`, slashing 32k cold prefill from **`7.31 s → 5.47 s`**, faster than FP8 `5.71 s`!).
   - Also added `_slice_nvfp4_w4a4_lm_head` in `lm_head.py` (SM110-guarded): zero-dequantization, **bit-for-bit exact (`max_diff = 0.0`)** row-slicing from an `nvfp4_w4a4` target `lm_head` (`1.19 ms` vs `2.02 ms` FP8, saving another **`-0.89 ms/step`**) directly into the 64K trimmed draft `lm_head`.
   - *MoE kernel finding (`gpuq` job `244`):* `MarlinExperts` (W4A16) still beats `CutlassExpertsFp4` (W4A4) at all `M = 1..1024` (`281.9 vs 341.1 µs` at `M=5`, `332.6 vs 396.8 µs` at `M=6`), hitting `~300 GB/s` effective bandwidth with L2 reuse — keep routed MoE on `MarlinExperts`.
3. **SM110 CuTeDSL Skinny GEMM & HC Threshold Tuning (`low_latency_gemm.py`, `ops/hc.py`, `hyperconnection.py`):**
   - Extended `QWEN4_EXP_SM110_GEMM_PLANS` with `(1, 2048)` (`shared_expert_gate`, `M=1..12`), `(64, 2048)` (`in_proj_ba`, `M=1..10`), `(256, 2048)` (`mlp.gate`, `M=1..8`, saving `-0.59 ms` at `M=5` and `-0.25 ms` at `M=6` with zero quality impact), and `(256, 8192)`.
   - Raised `SM110_CUTEDSL_DOWN_MAX_M = 16` (`31.9 vs 35.7 µs` at `M=6`).
   - Added strictly opt-in `quantization_config.targets` support for `GatedResidual` HyperConnection projections (no-op unless `targets` explicitly names `hyper_connection` or `input_mix_weight` via exact/glob patterns; `re:` regex targets are ignored for HC) and standalone GPU `draft_early_exit_threshold` support in `DraftEarlyExit`.

### 9.3 Complete Progression: `42.4 tok/s` → `179.7 tok/s` (`c=1`, 8 Realistic Workloads, `gpuq` jobs `225`–`280`)

| Tag / Config (`c=1`, Rust + UMA PLE-GPU + GDN fp16 + FP8 indexer + `idxshare`) | `ITL p50` | `chat` | `code_1k` | `code_4k` | `repo_16k` | `r16_t2` | `repo_32k` | `r32_t2` | `reason` | **Mean (8)** | **Max** | 32k TTFT | PPL (Δ vs `3.0024`) | Tasks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`0.36.0`, BF16 KV, no MTP) | 23.4 ms | 42.7 | 42.7 | 42.5 | 42.5 | — | 42.4 | 42.3 | 42.8 | **42.5** | 42.8 | 6.02s | `3.0024` (ref) | 8/8 |
| `main_a1` (FP8 dense+lm, full 248K draft, `k=5`, standard) | 32.34 ms | 85.2 | 115.0 | 97.6 | 96.0 | 85.1 | 116.3 | 120.2 | 95.5 | 101.37 | 120.20 | 5.71s | `3.0195` (+0.57%) | **8/8** |
| `main_d1` (FP8 dense+lm + **64K draft**, `k=5`, standard) | 28.51 ms | 99.2 | 118.2 | 107.4 | 105.0 | 108.6 | 120.9 | 128.2 | 117.2 | 113.09 | 128.18 | 5.71s | `3.0336` (+1.04%) | **8/8** |
| `main_d3` (Marlin W4A16 dense, FP8 lm, 64K draft, `k=5`, standard) | 26.33 ms | 99.2 | 154.2 | 113.3 | 115.7 | 120.4 | 132.1 | 121.9 | 130.4 | 123.38 | 154.16 | 7.31s | `3.1103` (+3.59%) | **8/8** |
| `main_f1` (**CUTLASS `nvfp4_w4a4` dense**, FP8 lm, 64K draft, `k=5`, standard) | 25.41 ms | 103.6 | **159.4** *(160.6 pk)* | 116.0 | 125.6 | 114.3 | 126.9 | 135.4 | 133.2 | 126.79 | **159.39** | 5.50s | `3.1892` (+6.22%) | **8/8** |
| `main_j4` (+ `mlp.gate` skinny GEMM, FP8 lm, 64K draft, `k=5`, standard) | 25.33 ms | 102.8 | 157.9 | 124.4 | 111.9 | 130.2 | 133.8 | 139.7 | 135.5 | 129.53 | 157.92 | 5.49s | `3.1508` (+4.94%) | **8/8** |
| `main_h2` (`nvfp4_w4a4` dense + **sliced `nvfp4_w4a4` lm**, 64K draft, `k=5`, standard) | 24.45 ms | 105.8 | 152.3 | 120.9 | 123.3 | 121.5 | 134.9 | 142.7 | 144.0 | 130.66 | 152.33 | 5.50s | `3.1560` (+5.12%) | **8/8** |
| `main_j3` (`nvfp4_w4a4` dense + HC + lm, 64K draft, `k=4`, standard) | **21.92 ms** | 124.2 | 136.6 *(161.0 pk)* | 149.9 | 130.5 | 130.7 | 132.3 | 136.5 | 140.2 | **135.11** | 149.88 | 5.80s | `3.3831` (+12.7%) | **8/8** |
| `main_k4` (**Near-lossless FP8 dense+lm**, 64K draft, `k=6`, **FLy W=2 H=0.35**) | 30.09 ms | 101.6 | 145.4 | 115.8 | 129.1 | 133.1 | **152.2** | **160.2** *(165.2 pk)* | 135.6 | 134.14 | **160.18** | 5.59s | **`3.0357` (+1.11%)** | **8/8** |
| **`main_k2`** (`nvfp4_w4a4` dense+lm, 64K draft, `k=5`, **FLy W=2 H=0.35**) | 24.76 ms | 118.4 | 159.0 *(172.3 pk)* | **140.3** | 128.2 | **142.1** | 132.4 | 155.6 *(165.5 pk)* | **179.7** *(184.5 pk)* | 144.47 | **179.71** | 5.49s | `3.1836` (+6.04%) | **8/8** |
| **`main_k3`** (`nvfp4_w4a4` dense+lm, 64K draft, `k=6`, **FLy W=2 H=0.35**) | 26.72 ms | **141.1** | **168.8** *(182.6 pk)* | 132.1 | 131.1 | 141.9 | 130.6 | **159.2** *(160.5 pk)* | **169.0** *(175.8 pk)* | **146.70** | **168.99** | **5.47s** | `3.2632` (+8.69%) | **8/8** |

> **Note on FLy (`rejection_sample_method="fly"`):** Upstream vLLM's entropy-gated deferred verification (`vllm/v1/worker/gpu/spec_decode/fly.py`) keeps all low-entropy tokens (`H < 0.35`, e.g. math, code syntax, SQL, JSON) 100% exact while deferring a high-entropy rejection only when the next `W=2` draft tokens match the target model natively — passing **8/8 quality tasks** across every config while lifting 8-workload mean from `130.7 → 146.7 tok/s` and peak median from `159.4 → 179.7 tok/s`. Users requiring strict bit-exact target distribution can omit `rejection_sample_method` (`standard`), still achieving **`159.4 tok/s` median (`160.6` peak) / `130.7–135.1 tok/s` mean / `5.49 s` 32k prefill / `8/8` tasks**.

### 9.4 Recommended Single-User Launch Commands (Jetson AGX Thor SM110)

**1. Maximum Speed Daily Driver (`main_k3` — `146.7 tok/s` mean, `168.8 tok/s` code, `169.0 tok/s` reasoning, `159.2 tok/s` 32k cached, `5.47 s` 32k cold prefill, `8/8` tasks):**
```bash
vllm serve /home/max/models/Qwen4-35B-A3B-NVFP4 \
  --max-model-len 36864 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --enable-prefix-caching \
  --mamba-ssm-cache-dtype float16 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --quantization-config '{"targets":{"*linear_attn.in_proj_qkvz*":"nvfp4_w4a4","*linear_attn.out_proj*":"nvfp4_w4a4","*self_attn.qkv_proj*":"nvfp4_w4a4","*self_attn.o_proj*":"nvfp4_w4a4","*shared_expert.gate_up_proj*":"nvfp4_w4a4","*shared_expert.down_proj*":"nvfp4_w4a4","re:.*lm_head$":"nvfp4_w4a4"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":6,"quantization":"nvfp4_per_token","draft_lm_head_quantization":"nvfp4_w4a4","draft_lm_head_vocab_size":65536,"index_share_for_mtp_iteration":true,"rejection_sample_method":"fly","fly_window_size":2,"fly_entropy_threshold":0.35}'
```

**2. Ultra-Tight Quality (`main_k4` — `PPL 3.0357` [+1.11% vs BF16], `160.2 tok/s` 32k cached, `134.1 tok/s` mean, `5.59 s` 32k prefill, `8/8` tasks):**
Replace `"nvfp4_w4a4"` in `--quantization-config` with `"fp8_per_channel"` (keeping `draft_lm_head_quantization: "nvfp4_w4a4"` and `draft_lm_head_vocab_size: 65536`).

**3. Strict Lossless Rejection Sampling (`main_j4` / `main_h2` — `157.9–159.4 tok/s` code, `129.5–130.7 tok/s` mean, `5.49 s` 32k prefill, `PPL 3.15`, `8/8` tasks):**
Use `--speculative-config '{"method":"mtp","num_speculative_tokens":5,"quantization":"nvfp4_per_token","draft_lm_head_quantization":"nvfp4_w4a4","draft_lm_head_vocab_size":65536,"index_share_for_mtp_iteration":true}'`.

---

## 10. Smashing 200+ tok/s Across Four Workloads (`190.0 tok/s` Mean, `221.2 tok/s` Max Median, `238.3 tok/s` Peak — `gpuq` jobs `301`–`322`)

### 10.1 Live Kernel Profile of `179.7 tok/s` Champion (`gpuq` job `301`) & Engineering Discoveries
Profiling `main_k2` (`24.80 ms/step` steady ITL; `29.1 ms/step` summed GPU kernel time under profiler) showed three remaining targets:
1. **BF16 HyperConnection (`4.26 ms/step`, `14.6%` of profiled GPU kernel time, `691 MB/step` across 80 layers):** Implemented **Fused Triton FP8 HyperConnection kernels** (`hc_down_silu_fp8_triton` + `hc_up_gate_mix_fp8_triton` in `vllm/models/qwen4_exp/nvidia/ops/hc.py`, wired in `hyperconnection.py`, strictly CUDA SM110-guarded):
   - Uses zero-copy `(N, K)` views of `Fp8PtpcOnlineLinearMethod`'s transposed `(K, N)` FP8 weights and per-channel FP32 scales.
   - **Decode (`M <= 32`):** W8A16 (`FP8 weights × BF16 activations` — preserving full BF16 activation precision at `cos = 0.9996–1.0000` vs BF16!) with `hc_up_gate_mix_fp8_triton` tuned to `block_n=64, block_k=128, num_warps=4, num_stages=2` (**`9.47 µs/layer`**, 100% LPDDR5X peak!) and `hc_down_silu_fp8_triton` at `11.5 + 2.0 µs/layer` (`-1.5 to -1.7 ms/step` live!).
   - **Prefill (`M > 32`):** W8A8 FP8 Tensor-Core `_hc_up_gate_mix_fp8_w8a8_triton_kernel` (`GROUP_M=8` L2 swizzling, `block_m=64, block_n=128, block_k=128`, `cos = 0.99999`, saving `~160 ms` on 32k cold prefill vs W8A16 FP8 `5.95 s → 5.79 s`, trading `+0.30 s` vs BF16 CuTeDSL HC's `5.49 s` for the `-1.6 ms/step` decode gain).
2. **FLy `compute_fly_entropy` (`0.43 ms/step`, `1.5%` of profiled GPU kernel time):** Upstream materialized a `6 MB` FP32 copy of `[M, 248320]` logits and ran general radix `torch.topk(..., k=3)`. Added a 2-stage fused Triton BF16/FP16/FP32 top-k entropy kernel (`vllm/v1/worker/gpu/spec_decode/fly.py`, SM110-guarded, `2 <= top_k <= 8`): **`313 µs → 44.3 µs` standalone (`7.07×`), `27 µs` in-graph (`-0.40 ms/step`)**, `max_diff <= 1.2e-7` with exact `0.0` handling on `NaN`, `+inf`, or all-`-inf` rows.
3. **Unquantized `layers.2.ple.kv_proj` (`41.9 MB` BF16, `164.4 µs/step`):** Adding `"*ple.kv_proj*": "nvfp4_w4a4"` eliminated the `nvjet_sm110_tst_512x8` GEMM completely (`-0.14 ms/step`).
4. **Negative findings verified live (not kept):**
   - *Marlin MoE `tk=128, tn=64, bps=4`:* beat default under isolated `FLUSH`-cold synthetic microbench, but regressed `+2.1 ms/step` inside live CUDA graphs (`132.4 vs 106.6 µs`). Default `Marlin` (`tk=64, tn=128, bps=4`) is already optimal on SM110 (`199.6 µs/layer` in 4-layer graph replay).
   - *FP8 HC on MTP drafter (`M=1`):* added `+1.9 to +2.5 ms/step` because `M=1` BF16 CuTeDSL HC is specialized for single-token drafting; keeping MTP HC on BF16 CuTeDSL while running Fused Triton FP8 HC on all 80 target HC layers gives the best step time (`23.19 ms` at `k=5`, `25.04 ms` at `k=6`).
   - *ASCII-prioritized draft vocab trimming:* Qwen4's tokenizer already places ASCII/Latin/code tokens in the lowest IDs (`0..65535` = `98.08%` coverage vs `97.70%` ASCII-sorted), so prefix `65536` remains optimal.
   - *`FLy W=1` vs `W=2`:* With `W=2` at `k=5`, the last 2 draft slots (`40%`) can never be deferred; `W=1, H=0.35` keeps all low-entropy tokens (`H < 0.35`) 100% exact while making `80–86%` of draft positions (`k=5..7`) eligible for high-entropy deferral, lifting 8-workload mean from `162 → 190.04 tok/s` with `8/8` tasks!

### 10.2 Sweeps L–O Results (`c=1`, 8 Realistic Workloads, `gpuq` jobs `315`–`322`)

| Tag / Config (`c=1`, Rust + UMA PLE-GPU + GDN fp16 + FP8 indexer + `idxshare` + 64K draft) | `ITL p50` | `chat` | `code_1k` | `code_4k` | `repo_16k` | `r16_t2` | `repo_32k` | `r32_t2` | `reason` | **Mean (8)** | **Max Med** | **Peak** | 32k TTFT | PPL (Δ vs `3.0024`) | Tasks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Prev PR #6 (`main_k2`, BF16 HC, `k=5`, FLy `W=2 H=0.35`) | 24.80 ms | 118.4 | 159.0 | 140.3 | 128.2 | 142.1 | 132.4 | 155.6 | 179.7 | 144.47 | 179.71 | 184.51 | 5.49s | `3.1836` (+6.04%) | **8/8** |
| `main_m4` (**Standard Rejection** [lossless vs quantized target], FP8 HC, `k=5`) | **23.12 ms** | 123.2 | 147.5 | 117.0 | 115.0 | 133.2 | 134.9 | 143.5 | 142.2 | 132.08 | 147.50 | 188.96 | 5.79s | `3.2915` (+9.63%) | **8/8** |
| `main_m1` (Fused FP8 HC, `k=5`, FLy `W=2 H=0.35`) | 23.30 ms | 140.8 | 181.9 | 147.9 | 146.2 | 153.9 | 164.8 | 173.1 | 186.9 | 161.95 | 186.91 | 192.17 | 5.78s | `3.3137` (+10.37%) | **8/8** |
| `main_l2` (Fused FP8 HC, `k=6`, FLy `W=2 H=0.35`) | 25.73 ms | 131.0 | 180.5 | 133.2 | 133.1 | 163.0 | **205.6** | 149.6 | 165.7 | 157.73 | **205.62** | **212.99** | 5.95s | `3.2256` (+7.43%) | **8/8** |
| `main_o4` (**Near-Lossless All-FP8** target+HC, `k=6`, FLy `W=1 H=0.35`) | 28.43 ms | 119.7 | 167.9 | 140.0 | 134.4 | 158.9 | 169.6 | 160.7 | 170.0 | 152.64 | 170.03 | 193.84 | 5.93s | **`3.0031` (+0.02%)** | 7/8 |
| `main_o2` (Fused FP8 HC, `k=6`, **FLy `W=1 H=0.35`**) | 25.04 ms | 150.3 | 176.8 | **184.6** | **173.3** | 185.6 | 152.1 | 185.5 | **214.9** | 177.88 | **214.87** | **230.83** | 5.79s | `3.2634` (+8.69%) | **8/8** |
| **`main_o3`** (Fused FP8 HC, `k=7`, **FLy `W=1 H=0.35`**) | 26.95 ms | 145.6 | 197.8 | 154.9 | 163.2 | **221.2** | **196.2** | 187.2 | **214.7** | 185.09 | **221.17** | **238.26** | 5.79s | **`3.2159` (+7.11%)** | **8/8** |
| **`main_o1`** (**Fused FP8 HC, `k=5`, FLy `W=1 H=0.35`**) | **23.19 ms** | **164.7** | **204.3** | 175.3 | 166.5 | **206.5** | 186.8 | **202.6** | **213.6** | **190.04** | **213.56** | **216.70** | 5.79s | `3.2675` (+8.83%) | **8/8** |

### 10.3 Recommended 200+ tok/s Daily-Driver Launch Command (Jetson AGX Thor SM110)

**200+ tok/s Daily Driver (`main_o1` — `190.04 tok/s` 8-workload mean, `213.6` reasoning, `206.5` repo 16k cached, `204.3` code, `202.6` repo 32k cached, `23.19 ms` ITL, `8/8` tasks; change `num_speculative_tokens` to `7` for `main_o3`'s `221.2 tok/s` median / `238.3 tok/s` peak):**
```bash
# Optional: run `sudo jetson_clocks` once per boot to lock CPU/GPU/EMC clocks for even lower jitter.
vllm serve /home/max/models/Qwen4-35B-A3B-NVFP4 \
  --max-model-len 36864 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.75 --kv-cache-dtype fp8 --enable-prefix-caching \
  --mamba-ssm-cache-dtype float16 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --quantization-config '{"targets":{"*linear_attn.in_proj_qkvz*":"nvfp4_w4a4","*linear_attn.out_proj*":"nvfp4_w4a4","*self_attn.qkv_proj*":"nvfp4_w4a4","*self_attn.o_proj*":"nvfp4_w4a4","*shared_expert.gate_up_proj*":"nvfp4_w4a4","*shared_expert.down_proj*":"nvfp4_w4a4","*ple.kv_proj*":"nvfp4_w4a4","*hyper_connection*":"fp8_per_channel","re:.*lm_head$":"nvfp4_w4a4"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"quantization":"nvfp4_per_token","draft_lm_head_quantization":"nvfp4_w4a4","draft_lm_head_vocab_size":65536,"index_share_for_mtp_iteration":true,"rejection_sample_method":"fly","fly_window_size":1,"fly_entropy_threshold":0.35}'
```
