# BloodChonk

BloodChonk runs [NemoChonk Flash 422B A24B Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) across **four NVIDIA DGX Sparks**. [Blood](https://blood-lang.org/) runs the host, tokenizer, cache and HTTP server. CUDA runs the model. The Sparks exchange tensors directly over a switchless dual-rail 200 GbE RoCEv2 ring using `libibverbs`.

The serving process needs no Python, PyTorch, vLLM or NCCL. This is a single-request, greedy, text-only engine specialized for one checkpoint and one TP4 topology.

## On four GB10s

With the model loaded, the four Sparks produced **64.3 tokens/s** on fresh prose and read **3,575 prompt tokens/s** on an 8,192-token input. After visiting seven other chats, asking a new question about the first one took **0.90 seconds** to the first answer, including reasoning.

| Measured on the same ring | Original | Tuned |
| --- | ---: | ---: |
| Fresh prose, code, math (tokens/s) | 40.0 / 39.6 / 42.6 | 64.3 / 63.8 / 74.5 |
| Read 8,192 prompt tokens | 7.70 s | 2.29 s |
| Read 130,944 prompt tokens | 240.93 s | 37.70 s |
| Process 32 more tokens after a cached 8,192 | 136.6 ms | 84.2 ms |
| New question after seven other chats, first answer | 7.69 s | 0.90 s |
| Server memory per Spark at 131,072 context | 61.61 GiB | 76.24 GiB |

We [repeated the short writing and prompt tests](BENCHMARKS.md#repeating-the-comparison) in both run orders. The longest prompt ran once per build. The eight-chat and memory rows use eight active histories with no extra cache on the tuned build.

**Longer answers.** Across [24 complete replies](BENCHMARKS.md#twenty-four-complete-answers), aggregate decode rose from **41.64 to 68.73 tokens/s**. Median first streamed text, including reasoning, arrived in 133 ms. The first answer after reasoning took 35.62 seconds, down from 59.29. All 24 streams matched the original plain greedy model. The timing comparison includes a one-line fix to the original speculative decoder, which otherwise diverged on 18 replies.

**Returning to older chats.** The [400-chat test](docs/cache.md#four-hundred-conversations) used an extra 4 GiB per Spark, bringing total process memory to 80.24 GiB per Spark. The server reused 99.68% of input tokens across 800 follow-ups and edits. In a separate stress test, [all eight full-window retries](docs/cache.md#at-the-last-position) resumed without rereading a token.

For a shorter wait, set [`reasoning_effort` to `low`](BENCHMARKS.md#shorter-reasoning-on-longer-questions). On the same 24 questions it brought median time to the first answer down to **12.54 seconds**. It changed all 24 answers, so the server still leaves effort unspecified unless requested.

## Run it

The scripts assume four ARM64 Sparks with Blood 0.0.28, CUDA 13.0 targeting `sm_121a`, the verbs headers and libraries, SSH access from a controller, and a working RoCEv2 ring. The rank order is `willow`, `magnolia`, `cypress`, `maple`. Set your SSH aliases, bootstrap IP and ring addresses in [sparks.sh](scripts/sparks.sh), [distribute_tp4.sh](scripts/distribute_tp4.sh) and [bc_fabric.cu](cuda/bc_fabric.cu) before building on a different network.

1. Put the 13 consolidated checkpoint shards and `tekken.json` under `~/model-lab-data/models/NemoChonk-Flash-422B-A24B-Preview` on rank 1. Leave room for four additional rank packs of about 63 GiB each on that host and one on each other host. The repository contains no model weights.
2. Run setup from the controller. Sharding and some tests use Python. The kernel tests need NumPy on rank 0. Set `BLOODCHONK_TEST_PYTHON` to a remote interpreter path if necessary.

```bash
./scripts/sparks.sh build
./scripts/sparks.sh test-kernels
./scripts/sparks.sh fabric-test
./scripts/sparks.sh test-reductions
./scripts/distribute_tp4.sh all    # once, skip for existing TP4 packs
```

3. Run benchmarks on idle GPUs with the server stopped.

```bash
./scripts/sparks.sh bench "Explain hybrid attention in two sentences." 256 fp8 1 8192
./scripts/sparks.sh prefill fp8 1 131072
```

For a full-length regression check, run this from the controller with serving stopped. It measures prompts through 130,944 tokens and checks the resulting sequences against the original plain greedy decoder.

```bash
set -o pipefail
./scripts/sparks.sh replay 128 1 1 fp8 131072 29559 long | python3 tests/check_replay.py long128
```

4. Start the server from the controller. The wrapper launches all four ranks asynchronously. Allow time for weight loading, then check the endpoint on rank 0.

```bash
# serve HTTP_PORT DENSE_FORMAT MTP CONTEXT FABRIC_PORT HISTORIES OVERFLOW_MIB [IDLE_MS]
./scripts/sparks.sh serve 8888 fp8 1 131072 29557 8 4096
```

This example keeps eight active histories and reserves another 4,096 MiB **per Spark** for older conversations. Under pressure the pool can borrow up to 7,230.5 MiB from those eight histories, leaving fewer checkpoints for deep edits. Use `0` for `OVERFLOW_MIB` to disable compact storage and loans. The [cache guide](docs/cache.md) shows how many older chats fit and what happens on an edit. The server reports these settings when it is ready.

For chat clients that return the last visible answer, append `200` after the compact memory budget to [prepare the next turn](BENCHMARKS.md#preparing-a-reply-during-a-pause) after a 200 ms pause. This uses additional GPU time and can slightly delay an intervening request. Omit the delay or use `0` to keep preparation off.

```bash
ssh willow 'curl -fsS http://127.0.0.1:8888/health'
```

The HTTP listener binds to loopback on rank 0. From that host or a local port forward, use `GET /v1/models` and `POST /v1/chat/completions`. The server accepts system, user and assistant text. Set `stream` to `true` for SSE. It separates `reasoning_content` from `content` and returns `usage.prompt_tokens_details.cached_tokens` on non-streaming requests.

```bash
curl -fsSN http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-flash-422b","messages":[{"role":"user","content":"Why does a transformer hum?"}],"max_tokens":512,"stream":true}'
```

For [Mistral’s reasoning settings](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview#reasoning-effort), add `"reasoning_effort":"low"`, `"high"` or `"max"` to the request. Omit the field or send `null` to keep the original BloodChonk prompt. Any other value returns HTTP 400. The setting goes into the prompt before the first user message, so changing it changes the cache key. Lower effort can shorten reasoning and change the answer. The benchmark client accepts `--reasoning-effort low` for a separate run.

A separate Blood task handles socket reads, health and model discovery. It hands complete POSTs to a single inference worker in readiness order. The [HTTP reader](http.blood) supports one request per connection with up to 64 KiB of headers and a 4 MiB body. Clients send `Content-Length`. Queued bodies use RAM.

`GET /health` reports HTTP liveness, `outstanding` (complete inference requests running or waiting) and `progress` (completed prefills and decode rounds since startup). Progress can stay flat throughout a long prefill. Use a real completion to verify model readiness. Before stopping, stop submitting work, let uploads finish and check for zero outstanding requests.

Check `~/model-lab-data/logs/bloodchonk_serve.log` on each rank. Once requests have finished, run `./scripts/sparks.sh stop-serve` from the controller. Restarting clears the in-memory histories.

## What the engine does

- **Weights and math.** [weights.blood](weights.blood) loads per-rank packs. The fast path converts dense weights to row-scaled FP8 on load and keeps the routed experts in native MXFP4. On four Sparks the loader [reorders down-projection weights](cuda/bc_moe_tp4.cuh) in place, so a group of zero activations can skip a weight read during decoding. Choose `bf16` for the alternate dense path. The [52-block schedule](config.blood) combines 40 gated delta product mixers, 12 sparse attention mixers, 36 routed expert layers and four dense feed-forward layers.
- **Prefill.** [engine.blood](engine.blood) batches up to 16,384 prompt rows. GPU kernels overlap projections and expert work with ring transfers. Long batches partition residual work by row, keep the original rank summation order and write selected projections straight to the registered network buffer. Large projections use the Tensor Memory Accelerator to load activations. The [long-context index](docs/indexer.md) rules out losing keys before computing the original scores of all contenders.
- **Decode.** [server.blood](server.blood) adapts how many tokens to propose. A compact signed index shortlists vocabulary entries for the **draft only**. For an uncertain first or second guess the target can [verify two alternatives at once](BENCHMARKS.md#giving-the-target-a-second-choice). Matching prompt passages or previous guesses from the same request can supply longer proposals. The target scores the full vocabulary, accepts only a matching greedy prefix and restores the recurrent state at the first disagreement. Set `MTP=0` for plain greedy decoding.
- **Prefix reuse.** The default eight histories retain attention rows, up to 96 recurrent checkpoints each and a saved state after the hidden opening marker. Short prompts stay local. Longer requests borrow free space in the compact pool or share a full window, which also handles rewinds without losing a longer chat. The cache matches token IDs, so stable system text and an unchanged transcript help. Exact retries still run target verification. Use fewer histories to trade reuse for memory.
- **Older conversations.** [Compact storage](docs/cache.md) keeps each Spark’s own recurrent state and one quarter of the replicated attention rows. When possible it keeps checkpoints both before and after the last question. Under pressure, it releases optional end checkpoints and borrows spare edit slots before evicting whole prompts. The next visit may reread a short tail. The model still verifies guesses from an earlier reply.
- **Scope.** Generation runs one request at a time. The cache is shared across requests in one process. Use it on a trusted endpoint. The API implements a subset of chat completions, with no sampling, tool execution, image processing or persistent session storage.

### Code map

| Component | Where to look |
| --- | --- |
| Tokenization | [Tekken v15](tekken.blood) handles 262,144 vocabulary entries and the chat template. For long byte sequences a tree tracks the next merge, updating only the neighboring pairs. |
| Tensor parallelism | [Fabric](cuda/bc_fabric.cu) uses two sets of five 256 MiB slots. Each set has four rank inputs and a packed result. It overlaps the bidirectional exchange with independent work and adds the four contributions in rank order. |
| Dense and expert matrices | [Dense kernels](cuda/bc_dense.cu) use warp reductions during decode and tensor cores for prefill. [Expert kernels](cuda/bc_moe.cu) group routed rows and unpack E2M1 × UE8M0 weights directly. Larger batches reuse weights across 64 or 128 rows. |
| Recurrent state | [Gated Delta Product](cuda/bc_gdp.cu) runs a width-four convolution and three Householder updates per step. The scan saves selected prompt checkpoints and the verifier can roll back to any accepted row. |
| Sparse attention | [Attention](cuda/bc_attn.cu) stores 528-byte KV rows and 132-byte index rows. It uses a deterministic top-2,048 index selection and shares keys across prefill queries. |
| Drafting | [Draft head](cuda/bc_draft.cuh) and [decoder](server.blood) propose up to seven neural guesses. Longer copy and retry proposals let the target check up to 64 rows at once. |
| Memory and residuals | [Memory](cuda/bc_mem.cu) streams the packs into device allocations. [Residual kernels](cuda/bc_resid.cu) handle the three residual streams and normalization. [CUDA](cuda_ffi.blood) and [fabric](fabric_ffi.blood) bindings expose device handles to Blood. |
| Validation | [Replay](replay.blood) drives the same prefill and decode functions used for serving. [Client benchmarks](tests/serve_bench.py) time actual streamed responses. [Readiness tests](tests/test_responsiveness.py) cover partial requests and status calls during inference. |

[MIT license](LICENSE) for the engine. Model terms are separate.
