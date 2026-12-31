# BloodChonk

A clean-room, zero-Python **[Blood `0.0.28`](https://blood-lang.org/) (ARM64) + Blackwell CUDA 13.0 (`sm_121a`) + zero-NCCL `libibverbs` 200GbE RoCEv2** distributed TP4 inference engine built from scratch for **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (Mistral 5 Flash Preview: 422.1B total / 24.1B active, native OCP MXFP4 routed experts, 1M architecture, built-in sequential MTP-3 MoE drafter) across a 4-node switchless NVIDIA DGX Spark (GB10) ring.

No PyTorch, no vLLM, no NCCL, and no Python anywhere in the serving stack.

## Architecture

- **Blood `0.0.28` (`*.blood`, zero `std.Unsafe`) owns the distributed host, weight loader, Tekken v15 tokenizer, and OpenAI HTTP/SSE server:**
  - `config.blood` — Exact 52-block Mistral 5 Flash hybrid schedule (`40×` 3-Householder GDP linear attention + `12×` DSA Lightning Indexer Sparse MQA + `36×` Shortcut Latent MXFP4 MoE + `4×` Dense `ClampedReLU2(16.0)` FFNs + 3-stream Wide Residuals)
  - `weights.blood` — Native Blood manifest parser + pinned streaming GPU loader (`62.62 GiB/Spark` BF16 or `58.61 GiB/Spark` on-load per-row FP8 dense + native U8 MXFP4 experts; `~32–33 s` cold NVMe load across 4 Sparks)
  - `engine.blood` — Lockstep 4-Spark TP4 forward engine + built-in sequential **MTP-3** drafter (`SparseMQA + Latent MXFP4 MoE`) with instant zero-replay GDP snapshot rollback across all 40 linear-attention layers
  - `tekken.blood` — Native Blood Tekken v15 byte-BPE tokenizer (`262,144` vocab: `1,000` specials + `261,144` O(1) hash-table byte-BPE tokens + Mistral v15 chat template)
  - `server.blood` — Native Blood `std.sys.Net` + `std.json.Cursor` OpenAI HTTP/1.1 + SSE streaming server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `[THINK]`/`[/THINK]` → `reasoning_content` / `content` split, streaming UTF-8 buffering, RoCEv2 prompt broadcast from Rank 0 to Ranks 1–3)
  - `cuda_ffi.blood` / `fabric_ffi.blood` — Typed `extern service` FFI bindings (`BlCuda`, `BlFabric`) over opaque `u64` GPU device handles
- **Blackwell `sm_121a` CUDA + `libibverbs` (`cuda/bc_*.cu`, 0 bytes register spill stores/loads across all compiled kernels):**
  - `bc_fabric.cu` — Zero-NCCL dual-rail 200GbE RoCEv2 RDMA ring (double-buffered `2 × 64 MB` mapped unified arena, 2-hop bidirectional AllGather + strict canonical rank-order FP32 reduction, fused dual-tensor `allreduce2_bf16` for MoE shared+latent, `allgather_argmax` for vocab-sharded `lm_head`)
  - `bc_dense.cu` — Vectorized `cvt.rn.f16x2.e4m3x2` + `__ldcs` streaming FP8/BF16 decode GEMV (`235–242 GB/s` cold LPDDR5X = ~95% of GB10 peak), Blackwell `m16n8k16` Tensor Core prefill GEMM, FP32 `512→10` `sigmoid_bias_topk` router (`scale=3.16`), and local FP32 `lm_head` argmax
  - `bc_moe.cu` — Native OCP MXFP4 (`E2M1 × UE8M0`) Latent MoE (`1536 ↔ 7168`, TP4 `1792/Spark`): direct `__ldcs` decode for `M=1` (`203 GB/s`) and zero-atomic GPU expert-grouped CSR batching (`223 GB/s`, 0-ULP bit-exact with `M=1`) for `M > 1`
  - `bc_gdp.cu` — Causal width-4 depthwise `conv1d + SiLU`, register-resident 3-Householder Gated Delta Product recurrence (`K=128, V=64`) with per-token `_snap` state capture for instant MTP-3 rollback, and `RMSNormGated` (`norm_before_gate=False`)
  - `bc_attn.cu` — 528-byte FP8 MQA KV cache (`head_dim=256`, NoPE), 132-byte FP8 DSA Lightning Indexer K cache, 256-bin radix top-K selector (`topk=2048`), and direct / Split-K FP8 Sparse MQA attention
  - `bc_resid.cu` / `bc_mem.cu` — Vectorized 3-stream Wide Residuals (`max_forget=0.1`), RMSNorm, LayerNorm, and 64 MB pinned `pread()` + `POSIX_FADV_DONTNEED` weight streamer

## Verified Benchmarks (4× NVIDIA DGX Spark GB10, Switchless 200GbE RoCEv2 Ring)

### Microbenchmarks & Verification Gates

- **Kernel Contract Gate (`tests/test_kernels.py`):** **46/46 PASS** against independent FP64 NumPy oracles across hazard shapes (`M ∈ {1, 3, 4, 7, 13, 17, 33, 65}`, `seq=2500 > topk=2048`) with planted-fault rejection (`tests/kernel_gate.py`) and **0 register spills** (`ptxas -v`).
- **Real-Weight PyTorch Parity (`tests/test_real_layers.py` on real shards 01 & 13):**
  - Block 0 Post-GDP (3H delta + conv1d + `RMSNormGated` + Wide Residuals): **`cos = 1.000000`**, `max_abs = 1.221e-04`
  - Block 0 Post-Dense FFN (`ClampedReLU2(16.0)` + Wide Residuals): **`cos = 0.999999`**, `max_abs = 9.766e-04`
  - MTP0 DSA Sparse MQA FP8 KV vs BF16 ref: **`cos = 0.999416`**
  - MTP0 Router `512→10`: **10/10 exact expert IDs**
  - MTP0 Latent MXFP4 MoE (all 512 real experts + shared): **`cos = 0.999998`**
- **Zero-NCCL 4-Spark RoCEv2 AllReduce (`bloodchonk_bin fabric-test`):**
  - `3 KB` (MoE latent): **`15.1 µs`** (`max_err = 0.0`)
  - `11 KB` (hidden `M=1`): **`17.2 µs`** (`max_err = 0.0`)
  - `45 KB` (MTP-3 `M=4`): **`23.7 µs`** (`max_err = 0.0`)
  - `720 KB` (Prefill `M=64`): **`119.8 µs`** (`max_err = 0.0`)
- **Cold-DRAM Silicon Efficiency (`willow` GB10):** Dense FP8 GEMVs **`235–242 GB/s`** (~95% LPDDR5X peak); native MXFP4 MoE **`203–223 GB/s`**.

### Live 422B 4-Spark Decode Benchmarks (256 Greedy Tokens)

| Mode | Prompt | Cold Load | VRAM / Spark | Plain `M=1` | Built-in **MTP-3** | Mean Tok/Step | Greedy Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP8 Dense + Native MXFP4** | Prose | `32.8 s` | `58.61 GiB` | `28.02 tok/s` | **`48.52 tok/s`** | `2.87` | **`256 / 256`** |
| **FP8 Dense + Native MXFP4** | Rust Code | `33.7 s` | `58.61 GiB` | `28.01 tok/s` | **`43.54 tok/s`** | `2.58` | **`256 / 256`** |
| **BF16 Dense + Native MXFP4** | Prose | `33.7 s` | `62.62 GiB` | `18.70 tok/s` | **`25.92 tok/s`** | `2.18` | **`256 / 256`** |

Total verified lossless greedy parity: **`768 / 768` tokens** across all three 256-token suites.

## Usage

```bash
# 1. Sync & build CUDA + Blood across all 4 Sparks
./scripts/sparks.sh build

# 2. Verify zero-NCCL 4-Spark RoCEv2 fabric
./scripts/sparks.sh fabric-test

# 3. Shard HF checkpoint -> 4 x 62.62 GiB TP4 packs and distribute over 200GbE ring
./scripts/distribute_tp4.sh all

# 4. Run 4-Spark benchmark (plain M=1 vs built-in MTP-3 with parity check)
./scripts/sparks.sh bench "Explain hybrid linear attention in 2 sentences." 256 fp8 1 8192

# 5. Start live 4-Spark OpenAI HTTP/SSE server on willow:127.0.0.1:8888 (128K ctx)
./scripts/sparks.sh serve 8888 fp8 1 131072
```

## License

[MIT](LICENSE)
