# Faster generation, long prompts and returning chats

**January 1, 2027 · Four DGX Sparks · One request at a time**

BloodChonk generated **75.50 tokens/s** across 24 complete replies, up from 69.02. Reading 130,944 tokens took **33.46 s**, down from 37.67 s. In a rotation of 400 conversations the server could retry 400 whole prompts without reading any of them again. The previous release managed 221.

[Generation](#complete-replies) · [Reading](#reading-a-new-prompt) · [Saved chats](#returning-to-400-conversations) · [Engineering](#what-runs-on-each-spark) · [Other engines](#other-four-spark-reports) · [Reproduce](#repeat-the-measurements)

The release is [the previous published build](https://github.com/TrickRiggin/bloodchonk/tree/d162c77). Its [earlier 68.73 tokens/s result](../BENCHMARKS.md#twenty-four-complete-answers) is a separate measurement. The tables below compare fresh runs on the same switchless 200 GbE ring. We left the NemoChonk Flash 422B A24B Preview checkpoint, TP4 rank packs, FP8 dense weights, MXFP4 experts, tokenizer, greedy target and speculative policy in place. Each server used 131,072 positions, eight active histories and 4 GiB per Spark for older prompts. Model loading is outside request times.

**Which clock matters?** First text includes the reasoning stream. First answer starts at the first nonempty `content` event after reasoning. Both are measured at the client. The prompt timer inside the engine ends with the first prediction. Generation counts the remaining tokens, including a final stop token when one is emitted.

## Complete replies

[The 24 prompts](../tests/fresh_prompts.json) include writing, calculations, several languages, code and structured data. Each pass used an 8,192-token ceiling per question and excluded a separate warmup. Every timed answer reached a normal stop. The releases matched for all reasoning pieces, visible text and finish reasons. Default streams also matched the original plain greedy references. Low uses separate references from the previous release.

For each setting the order was release forward, update forward, update reverse, release reverse. Each pass started a new server. The client times below average the two runs of each prompt before taking the median across 24 prompts. The combined rate divides all timed tokens by their total generation time. We resampled the 24 paired prompts 10,000 times for each interval. These ranges describe the tested prompts. They do not estimate differences between machines.

### Default reasoning

| Measurement | Release | Update | Change |
| --- | ---: | ---: | ---: |
| Aggregate tokens/s | 69.02 | 75.50 | +9.4% |
| Forward order, tokens/s | 69.04 | 75.31 | +9.1% |
| Reverse order, tokens/s | 68.99 | 75.69 | +9.7% |
| First text | 133.8 ms | 126.9 ms | -5.2% |
| First answer | 35.59 s | 32.47 s | -8.8% |
| Complete response | 44.32 s | 40.48 s | -8.7% |
| Verification rounds | 49,718 | 49,718 | +0.0% |
| Mean generation time per round | 40.2 ms | 36.8 ms | -8.6% |
| Total generation time | 33.34 min | 30.48 min | -8.6% |

Each pass produced 69,057 output tokens with 69,033 timed. The update took less time to generate 24 of the 24 replies after combining both orders. The aggregate throughput change was +9.39% (paired 95% interval +9.02% to +9.78%). After warmup all prompts started with zero hits.

The two engines took the same number of rounds on each prompt. Each round proposes tokens and verifies them against the full model. The mean above divides total generation time by the number of rounds, including the other work in the decode loop. The speedup came from a shorter round.

### Low reasoning

| Measurement | Release | Update | Change |
| --- | ---: | ---: | ---: |
| Aggregate tokens/s | 68.12 | 74.68 | +9.6% |
| Forward order, tokens/s | 68.07 | 74.74 | +9.8% |
| Reverse order, tokens/s | 68.16 | 74.62 | +9.5% |
| First text | 129.7 ms | 123.6 ms | -4.8% |
| First answer | 12.49 s | 11.39 s | -8.8% |
| Complete response | 21.24 s | 19.62 s | -7.7% |
| Verification rounds | 27,680 | 27,680 | +0.0% |
| Mean generation time per round | 39.7 ms | 36.2 ms | -8.8% |
| Total generation time | 18.32 min | 16.71 min | -8.8% |

Each pass produced 37,455 output tokens with 37,431 timed. The update took less time to generate 24 of the 24 replies after combining both orders. The aggregate throughput change was +9.64% (paired 95% interval +9.29% to +9.97%). Every low-effort request after warmup reused a 14-token header. The setting changes the prompt and can change the answer. Choosing it is a separate decision from updating the engine.

<details>
<summary>Generation speed on every prompt, in tokens/s</summary>

| Prompt | Default release | Default update | Change | Low release | Low update | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `handoff` | 70.05 | 76.39 | +9.0% | 63.30 | 69.91 | +10.4% |
| `pipe` | 75.78 | 83.57 | +10.3% | 77.72 | 87.05 | +12.0% |
| `layout` | 63.05 | 69.11 | +9.6% | 62.38 | 68.82 | +10.3% |
| `queries` | 74.82 | 82.41 | +10.2% | 73.73 | 81.59 | +10.7% |
| `travel` | 63.52 | 69.20 | +8.9% | 59.97 | 65.23 | +8.8% |
| `grocery` | 81.73 | 90.40 | +10.6% | 92.61 | 102.51 | +10.7% |
| `friend` | 74.74 | 81.63 | +9.2% | 75.51 | 82.43 | +9.2% |
| `es` | 66.27 | 72.72 | +9.7% | 67.40 | 73.76 | +9.4% |
| `zh` | 66.55 | 72.25 | +8.6% | 57.68 | 62.20 | +7.8% |
| `rust` | 76.50 | 84.54 | +10.5% | 76.81 | 84.73 | +10.3% |
| `quantities` | 75.74 | 83.48 | +10.2% | 79.12 | 87.20 | +10.2% |
| `ocean` | 63.78 | 69.69 | +9.3% | 65.25 | 71.27 | +9.2% |
| `python` | 71.14 | 78.49 | +10.3% | 75.09 | 82.78 | +10.2% |
| `mapping` | 63.87 | 69.95 | +9.5% | 61.71 | 67.47 | +9.3% |
| `fr` | 65.35 | 70.78 | +8.3% | 68.98 | 74.94 | +8.6% |
| `ratio` | 83.38 | 91.43 | +9.6% | 81.46 | 89.89 | +10.4% |
| `sort` | 74.57 | 82.06 | +10.0% | 79.48 | 87.66 | +10.3% |
| `receipt` | 77.42 | 85.13 | +9.9% | 73.02 | 80.15 | +9.8% |
| `garden` | 59.76 | 64.94 | +8.7% | 55.46 | 60.14 | +8.4% |
| `iterator` | 64.27 | 70.67 | +9.9% | 67.28 | 73.95 | +9.9% |
| `water` | 66.55 | 72.28 | +8.6% | 66.52 | 72.95 | +9.7% |
| `jp` | 61.11 | 65.82 | +7.7% | 61.74 | 67.16 | +8.8% |
| `balance` | 71.58 | 77.74 | +8.6% | 68.23 | 74.93 | +9.8% |
| `reconcile` | 67.82 | 74.24 | +9.5% | 67.68 | 74.22 | +9.7% |

</details>

<details>
<summary>Client latency across individual requests</summary>

These are the median and 95th percentile of 48 individual requests per build and setting, before combining repeat measurements by prompt.

| Stage | Release p50 | Update p50 | Release p95 | Update p95 |
| --- | ---: | ---: | ---: | ---: |
| Default · First text | 133.6 ms | 127.4 ms | 147.8 ms | 147.8 ms |
| Default · First answer | 35.60 s | 32.47 s | 68.82 s | 62.45 s |
| Default · Complete response | 44.29 s | 40.41 s | 78.44 s | 71.09 s |
| Low · First text | 129.0 ms | 124.6 ms | 143.3 ms | 142.6 ms |
| Low · First answer | 12.50 s | 11.39 s | 41.55 s | 37.64 s |
| Low · Complete response | 21.23 s | 19.60 s | 49.17 s | 45.20 s |

</details>

## Reading a new prompt

These are internal timings on an already loaded model. We ran the release, the update, the update with the suite order reversed, then the release with the suite order reversed. Each cell uses the median time of two fresh reads. The throughput column divides prompt length by that duration.

| Tokens | Release wait | Update wait | Release tok/s | Update tok/s | Rate change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 144.6 ms | 142.0 ms | 885.3 | 901.5 | +1.8% |
| 512 | 265.3 ms | 249.1 ms | 1,930.0 | 2,055.5 | +6.5% |
| 1,024 | 409.7 ms | 381.4 ms | 2,499.3 | 2,684.7 | +7.4% |
| 2,048 | 683.4 ms | 619.3 ms | 2,996.7 | 3,307.0 | +10.4% |
| 4,096 | 1,217.2 ms | 1,114.0 ms | 3,365.1 | 3,676.9 | +9.3% |
| 8,192 | 2,291.2 ms | 2,058.1 ms | 3,575.4 | 3,980.3 | +11.3% |

After an 8,192-token prefix, appending 32 tokens took 89.5 ms on the release and 80.5 ms on the update. All four passes matched the 64-token fresh answer exactly. That isolated extension measures one shape. See [edited questions](#returning-to-400-conversations) for a separate client test.

### Filling the context

The following prompts use a separate replay with a 128-token reply. The 1,021- and 1,025-token cases straddle an attention boundary. The last case uses the entire 131,072-token window. Read time includes the first prediction. Generation speed uses the remaining 127 tokens. All IDs matched with and without speculation.

| Tokens | Release s | Update s | Release read/s | Update read/s | Read change | Release gen/s | Update gen/s | Gen change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,021 | 0.42 | 0.38 | 2,451.6 | 2,703.3 | +10.3% | 67.62 | 73.19 | +8.2% |
| 1,025 | 0.44 | 0.41 | 2,316.3 | 2,500.2 | +7.9% | 65.85 | 71.70 | +8.9% |
| 4,096 | 1.22 | 1.11 | 3,344.5 | 3,677.8 | +10.0% | 68.62 | 74.45 | +8.5% |
| 16,384 | 4.43 | 3.93 | 3,696.2 | 4,169.2 | +12.8% | 61.88 | 66.91 | +8.1% |
| 32,768 | 9.01 | 7.94 | 3,636.7 | 4,128.4 | +13.5% | 64.10 | 70.94 | +10.7% |
| 65,536 | 18.35 | 16.18 | 3,570.8 | 4,051.4 | +13.5% | 58.34 | 63.60 | +9.0% |
| 130,944 | 37.67 | 33.46 | 3,475.8 | 3,913.9 | +12.6% | 58.61 | 63.09 | +7.6% |

At 130,944 tokens the first prediction was ready in 33.46 s. That token opens reasoning and the server hides it. The first printable token was available after 33.49 s, down from 37.71 s. These are internal times before HTTP delivery.

<details>
<summary>Time to first prediction and first printable token</summary>

All 28 speculative replays below began with token 34 (the hidden marker) then 1073 (the letter I). The first verification round makes the letter available. Times start at model prefill, with tokenization already done. The last two columns isolate that extra round. Each cell is the median of the two passes per build.

| Tokens | First prediction before, s | After, s | First printable before, s | After, s | Extra before, ms | Extra after, ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1,021 | 0.416 | 0.378 | 0.449 | 0.408 | 32.2 | 30.5 |
| 1,025 | 0.443 | 0.410 | 0.472 | 0.439 | 30.0 | 28.6 |
| 4,096 | 1.225 | 1.114 | 1.256 | 1.144 | 31.5 | 30.2 |
| 16,384 | 4.433 | 3.930 | 4.465 | 3.961 | 31.8 | 30.7 |
| 32,768 | 9.010 | 7.937 | 9.042 | 7.968 | 31.8 | 30.6 |
| 65,536 | 18.353 | 16.176 | 18.386 | 16.207 | 32.2 | 31.0 |
| 130,944 | 37.673 | 33.456 | 37.706 | 33.489 | 33.0 | 32.2 |

</details>

### Fresh writing

The standard short replay generates 256 tokens per task. Values are median tokens/s on six speculative runs per task per build. The plain greedy columns use two runs per task per build. All repeats generated identical token IDs.

| Task | Release | Update | Change | Plain release | Plain update | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 63.28 | 69.86 | +10.4% | 37.31 | 39.00 | +4.5% |
| Code | 62.97 | 69.51 | +10.4% | 37.25 | 38.92 | +4.5% |
| Math | 73.93 | 81.93 | +10.8% | 36.91 | 38.86 | +5.3% |

## Returning to 400 conversations

We opened 400 different dispatch sheets, asked one follow-up on each, edited that question on each and retried the edit on each. Every turn had to wait through 399 other chats. **All 1,600 streamed responses matched** across builds, including the pickup codes, reasoning, visible text and finish status. We used one uninterrupted rotation per build. A partial run does not count.

Median time in milliseconds at the client, including the time spent reasoning.

| Visit | Text before | Text after | Answer before | Answer after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 2,061.0 | 1,875.6 | 2,903.7 | 2,648.7 | 2,931.8 | 2,679.6 |
| Follow-up | 130.1 | 122.1 | 953.0 | 867.3 | 989.3 | 897.9 |
| Edit | 110.9 | 87.3 | 806.7 | 720.4 | 846.1 | 758.1 |
| Retry | 42.1 | 7.1 | 283.7 | 187.4 | 283.9 | 188.8 |

On retries, the wait for text changed from **42.1 ms to 7.1 ms**. The actual answer started at 187.4 ms, compared with 283.7 ms before. The distinction matters because the model still generates the response.

| Visit | Input tokens | New before | New after | Full hits before | Full hits after | Markers before | Markers after |
|---|---:|---:|---:|---:|---:|---:|---:|
| Open | 2,768,012 | 2,768,012 | 2,768,012 | 0 | 0 | 0 | 0 |
| Follow-up | 2,775,192 | 12,586 | 12,586 | 0 | 0 | 0 | 0 |
| Edit | 2,775,192 | 5,406 | 2,019 | 0 | 0 | 0 | 0 |
| Retry | 2,775,192 | 2,502 | 0 | 221 | 400 | 0 | 400 |

The new-token counts include any tokens the client changed. The full-hit columns count requests that needed no new prompt rows. Marker reuse also saves the first reasoning step. Across the 800 follow-ups and edits, the fraction of prompt tokens reused changed from 99.6758% to 99.7369%. Retries are excluded from that fraction.

The update reread fewer tokens on 330 edits and the same number on the other 70. The first answer arrived earlier on all 1,600 paired requests in this run. The sum of client request times dropped from 2,066.1 to 1,850.5 seconds, saving 3.59 minutes. This excludes loading the model and pauses between requests.

<details>
<summary>Why retries got faster even when the whole prompt was already cached</summary>

On 221 retries the release retained every prompt token but still had to process the opening reasoning marker. The update reused that step on all 400 retries. The other 179 retries also avoided reconstructing the end of the previous question.

| What the release retained | Requests | First text before | First text after | Answer before | Answer after | Paired answer saving |
|---|---:|---:|---:|---:|---:|---:|
| Full prompt available | 221 | 40.9 | 6.9 | 237.2 | 186.2 | 51.1 |
| Some prompt rows missing | 179 | 111.5 | 7.5 | 308.4 | 188.6 | 121.7 |

Times are medians in milliseconds. The last column takes the median of each request’s saving. This can differ from subtracting the two answer medians.

</details>

<details>
<summary>Slower requests and memory</summary>

The 95th percentile across 400 requests per phase, in milliseconds.

| Visit | Text before | Text after | Answer before | Answer after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 2,101.8 | 1,895.7 | 3,121.3 | 2,825.7 | 3,158.6 | 2,852.8 |
| Follow-up | 135.1 | 128.3 | 1,482.9 | 1,353.4 | 1,525.8 | 1,385.7 |
| Edit | 115.8 | 105.4 | 1,399.9 | 1,253.7 | 1,402.1 | 1,278.9 |
| Retry | 114.0 | 8.5 | 434.2 | 315.6 | 434.2 | 315.6 |

Process memory in GiB at the end of each rotation, including the 4 GiB per-rank pool. The process measurement includes more than weights.

| Spark | Release | Update | Added |
| --- | ---: | ---: | ---: |
| 1 | 80.24 | 84.10 | 3.86 |
| 2 | 80.24 | 84.10 | 3.86 |
| 3 | 80.24 | 84.10 | 3.86 |
| 4 | 80.24 | 84.10 | 3.86 |

</details>

### Staying in one chat

A separate client completed five requests per sheet before opening the next. It submitted 24 sheets. All 120 streams matched the reference. The timings below are medians in milliseconds.

| Visit | Text before | Text after | Answer before | Answer after | Finish before | Finish after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 2,030.2 | 1,855.6 | 2,857.2 | 2,609.0 | 2,893.2 | 2,642.6 |
| Follow-up | 112.0 | 108.2 | 906.2 | 822.6 | 945.7 | 857.1 |
| Edit | 87.6 | 85.1 | 748.5 | 684.8 | 786.1 | 720.3 |
| Undo | 3.4 | 3.5 | 204.6 | 183.9 | 205.3 | 184.3 |
| Redo | 2.8 | 3.0 | 198.1 | 176.5 | 200.0 | 177.9 |

| Visit | New tokens before | New tokens after | Markers before | Markers after |
| --- | ---: | ---: | ---: | ---: |
| Open | 164,153 | 164,153 | 0 | 0 |
| Follow-up | 416 | 416 | 0 | 0 |
| Edit | 95 | 77 | 0 | 0 |
| Undo | 0 | 0 | 24 | 24 |
| Redo | 0 | 0 | 24 | 24 |

A saved prefix has to match the actual tokens and use compatible projection math. The cache can lose a marker or an entire record under pressure. Other lengths and visit orders can incur a different amount of work.

### A limit of the change

We also [edited an 8,192-token document](../tests/test_cache_pressure.py) under pressure with only 1 MiB of dedicated overflow space per Spark. On the same 13 edits both builds reread 299 unchanged tokens with free slots, 1,227 after filling the pool and 1,291 on the repeat. All 554 responses matched. Summed client time fell from 80.45 to 73.12 seconds in this single run. The benefit here came from faster computation. The new short-question records did not make deep edits cheaper in tokens.

## Other four-Spark reports

The rows below put the fresh prose and prompt runs in context. Only the two BloodChonk builds above ran the same requests on this ring. [Mia’s measurements](https://github.com/MiaAI-Lab/NemoChonk-Engine) used temperature 1 with thinking enabled for prose. Their client clock includes overhead that our internal prompt clock omits. Their roughly 32K and 128K prompts were slightly longer.

| Four Sparks | Prose, one stream | Read about 32K | Read about 128K |
|---|---:|---:|---:|
| BloodChonk update, greedy | 69.9 | 4,128.4 | 3,913.9 |
| Mia default | 62.3 | 3,096.7 | 3,085.5 |
| Mia FITQ-2, 3.5 bits per weight | 78.0 | 6,205.4 | 6,036.2 |

All rates are tokens/s. [GetRefined s23](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark/tree/2839a8b80846f4e2423a2dd33686ac8e6e8023a5#what-s23-adds) reports 79.6 tokens/s with six-bit decode copies and 86.6 with GPTQ copies on a 200 GbE switch. Their earlier s8 ring result of 53.6 tokens/s used a 2,200 MHz GPU clock cap. The different formats, networking and workloads prevent a direct ranking.

## Checking the result

We tested the production build with the previous CUDA library on the same hardware. Some checks compare the raw bits. Others compare against independently computed floating-point reference values using the tolerances in the tests.

| Check | Coverage |
|---|---|
| [Exact device tests](../tests/test_exact.py) | 5,915 fixtures. The expert row tests include FP32 route slots, BF16 outputs and fallback for unusual scales or inputs. |
| [Fabric](../tests/test_fabric.py) | Each rank checked 27 exact reductions, 11 compact histories, 19 index transfers, 35 shortcut and 33 residual reductions, 16 projection checks, 42 pipelined reductions and 56 uses of the original rank planes. |
| [Index bounds](../tests/test_index_bounds.cu) | 31,899,649 causal intervals including future positions, selected IDs and counts. The smaller sanitizer run checked 40,991. |
| [Kernel references](../tests/test_kernels.py), [real weights](../tests/test_real_layers.py) and [draft head](../tests/test_draft.py) | Independent numerical checks with injected errors. All 13 draft cases also compared 1,024 rescored logits exactly. |
| [Greedy replay](../tests/check_replay.py) | 15 work sequences, 7 reuse sequences and 10 retry sequences matched the original token IDs. |
| [Model state](../replay.blood) | FP8 with speculation and BF16 without it. Each included 184 short retries, 341 active edits, 67 state cases, 100 siblings, 50 archived markers and 20 resident restores. |

Four local GPU harnesses used Compute Sanitizer memory, initialization, race and synchronization checks. They covered sparse experts, the new row map, the strided projections and the lossless retry format. The packing check exercised every possible BF16 bit pattern, all 15 row counts and the exception fallback. A separate index test used memory checking. The earlier index test source had drifted from its CUDA interface. It now compiles and runs with `test-kernels`.

Two additional CPU simulations tracked which conversation owned representative bytes of each saved state. The first varied where a question began, the position of each change and pressure on the cache. The second included incomplete replies, changes before the question and prompts with a single output position remaining. In 680,000 simulated requests we forced 51,304 attempts to decline compact storage. The checks found no state belonging to a different prefix. The simulations exercise the storage and restore decisions. Actual GPU output is checked separately.

The [HTTP tests](../tests/test_serving.py) caught a change in the exact hit count. After a 131,064-token history, the first eight-token question reused those 131,064 tokens. Each of seven edits also reused the opening `[INST]` token. The first different token was the digit that followed. We verified the token IDs before updating the assertion. All eight retries and all eight restores after eviction hit 131,072 of 131,072 tokens.

A full window leaves room for just one prediction. A separate instrumented run compared the hidden, convolution, recurrent, attention, index and speculative state with a fresh 1,024-row reference for the original history, all eight branches, a rewind and a compact restore. All 11 checks matched byte for byte on all four ranks. The HTTP suite also compares a multi-token response before and after evicting a short edit, with the compact pool enabled and disabled. On a dedicated updated TP4 server, run `python3 tests/test_serving.py --full-context --overflow-mib 4096` for the 131,072-token configuration with eight histories.

We also checked 576 requests around 1,024-row boundaries with the compact pool off and on. A turn starting in the first nine rows of a chunk can require a different reduction when the prompt grows. Reusing the previous chunk and reading those rows again preserves the original arithmetic. At a regular 64-row checkpoint, the opening token can already be available even with the compact pool disabled. The HTTP suite also passed with 8,199 and 8,209 positions.

The timing tables above use the complete server or model. The engineering experiments below isolate individual changes. Each has its own control, so their percentages cannot be added.

## What runs on each Spark

Two experiments started with the [GetRefined s23 report](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark/tree/2839a8b80846f4e2423a2dd33686ac8e6e8023a5#what-s23-adds). We tested the ideas in Blood and CUDA on our switchless ring. The upstream patches target a different runtime and a switched network. We wrote independent implementations.

### Reading by row

[Patch 0139](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark/blob/2839a8b80846f4e2423a2dd33686ac8e6e8023a5/image/opt/0139-sparse-attention-by-rows.patch) keeps query rows local through sparse attention. The old BloodChonk path already divided key selection by row. Each Spark then sent the selected indices around the ring and worked on eight heads for every row.

The new path keeps a quarter of the query rows on each Spark and handles **all 32 heads** there. The devices share the new key, value and index rows so each retains a complete history for decode. Each of the four original output projections still rounds separately to BF16. The next operation adds the four planes in rank order in FP32 and rounds to BF16 at the same point as before.

The same division works for the shared and dense feed-forward layers and selected recurrent output projections. The recurrence itself stays in order. The loader gathers the existing FP8 weights and scales once. All four devices keep their original expert shards. There is no change to the files on disk.

| Extra resident data on each Spark in FP8 mode | Bytes |
|---|---:|
| Sparse attention | 935,460,864 |
| Shared feed-forward weights | 2,183,196,672 |
| Dense feed-forward weights | 761,806,848 |
| Recurrent outputs in 16 blocks without routed experts | 174,096,384 |
| **Total** | **4,054,560,768 (3.78 GiB)** |

An additional 23,855,156 bytes hold the expert row maps described below. The startup counters on rank zero differed by exactly 4,078,415,924 bytes (3.80 GiB), including those maps. Per-process memory above also includes the cache and working buffers.

The decision depends on both the batch of new tokens and how much history is visible. Here are mean times from the four-way comparison before folding the projection sums into the following operation. Each column used the same expert implementation. At each of 36 input shapes we ran four passes of each configuration, alternating the order. All 576 forwards agreed.

| Existing tokens | New tokens | Sharded, ms | Local feed-forward, ms | Also recurrent outputs, ms | Also attention, ms |
|---:|---:|---:|---:|---:|---:|
| 0 | 256 | 195.97 | 201.76 | 202.75 | 203.37 |
| 0 | 512 | 271.65 | 266.95 | 263.39 | 272.02 |
| 0 | 2,048 | 690.65 | 652.72 | 641.82 | 650.46 |
| 0 | 4,096 | 1,231.91 | 1,151.91 | 1,133.10 | 1,136.28 |
| 0 | 6,144 | 1,778.54 | 1,674.88 | 1,635.19 | 1,629.57 |
| 16,384 | 512 | 284.99 | 282.48 | 281.48 | 279.78 |
| 16,384 | 4,096 | 1,284.97 | 1,208.56 | 1,183.27 | 1,156.71 |

The FP8 server uses local feed-forward and selected recurrent outputs from 512 new tokens in a chunk. It also keeps attention local when there are at least 2,048 prior tokens or at least 6,144 new tokens. A 1,024-row reference workspace retains the old execution path for differential testing. The alternate BF16 mode keeps the sharded weights.

### Routed experts

[Patch 0140](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark/blob/2839a8b80846f4e2423a2dd33686ac8e6e8023a5/image/opt/0140-one-kernel-experts.patch) combines two expert projections in one GPU launch. We tried this on BloodChonk and kept two launches. In a replay of real routed activations, the best combined variant on a single row was within 0.2% of the old path. At four rows the best combined variant in that sweep took 374.95 µs against 346.42 µs. The target spends most verification steps at three or four rows.

The [new first projection](../cuda/bc_moe.cu) groups work that reads the same expert. The second processes up to three routed rows together, skips eligible zero activations and streams weight bytes while retaining scales in cache. The ordered slot contributions stay in FP32. No fixed-point atomics or new quantization enter the result. During prefill, a mask identifies input groups that can safely be skipped. This test distinguishes zero from a value that just happens to be small.

| Internal comparison | Previous | Selected | Throughput change |
|---|---:|---:|---:|
| Verify widths 1–8, equal weight | 37.888 ms | 35.454 ms | +6.87% |
| Same observations weighted by 6,596 actual verification decisions | 36.042 ms | 34.208 ms | +5.36% |
| Additional work folded into decode, separate confirmation | 35.221 ms | 34.912 ms | +0.89% |

The first two rows come from 3,200 forward passes across ten implementations at prefix lengths 128 and 6,840. The last row measures another change on four different prefixes of 384, 6,848, 32,640 and 121,846 tokens. That comparison used 2,304 passes across six variants. The new operations read the four rank contributions from the receive buffers directly, preserving the original rounding before normalization and residual updates. The consumer must be queued before the next exchange can release that buffer. These timings isolate verification. The complete-reply measurements include drafting, rejected proposals and streaming.

We kept the draft policy. Replaying 6,634 decisions on 31 prompts reproduced the original choices. None of the alternative policies tested delivered even 0.5% on both tuning and held-out prompts. We also dropped a larger prefill tile. All ten tested variants slowed the aggregate run, by 2.25–7.98% in throughput.

### Skipping a disconnected channel

The [GetRefined s22 notes](https://github.com/getrefined/nemochonk-flash-4x-dgx-spark/tree/2839a8b80846f4e2423a2dd33686ac8e6e8023a5#what-s22-adds) mention layers with many zero channels. We inspected the four original rank packs. Out of 132,120,576 expert channels across the 36 target layers, **22,145,703 (16.76%)** have zero weight at every position of the second projection. Those columns contain both signs of FP4 zero.

Each Spark scans its own weights before the normal in-memory transpose. It keeps a 16-bit row index and a skip flag in the same word. Eligible layers have at least **8%** disconnected channels. On these packs that selects 13 layers and 21,190,253 channels, covering 95.69% of the disconnected channels. The list costs 23,855,156 bytes per Spark. It needs no duplicate expert weights.

For a target step of up to eight rows, each warp can now skip the entire first projection for one such row. The other rows still use their original inputs, dot products, nonlinear function, rounding and output positions. We clear the private intermediate, check the input range and process live rows first. The second projection, route weights and sum retain their original order.

A zero weight is insufficient if its input can be nonfinite. A row with a first-projection scale above 2³² stays live. The loader also retains the row if any associated second-projection scale byte is above 250. This protects the path that expands weights to BF16. If any input magnitude exceeds 2³² or an input is nonfinite, the step computes every row. Even the sum of absolute values under those bounds is below 2⁷⁸. The activation uses 16 × tanh(x/16), takes the positive part and squares it. In the decode kernel each group of eight terms in the second projection starts at positive zero. The remaining finite nonzero terms before scaling are multiples of 2⁻¹³⁴. Removing a signed-zero product leaves the resulting dot unchanged. Tests compare the raw FP32 slots as well as the BF16 output.

| Tokens already read | Previous step, ms | With the row map, ms | Throughput change |
|---:|---:|---:|---:|
| 128 | 33.08 | 31.75 | +4.19% |
| 6,839 | 34.58 | 33.56 | +3.01% |
| 32,670 | 35.08 | 34.00 | +3.17% |
| 121,800 | 36.10 | 34.69 | +4.06% |

This compares two versions of the updated engine, isolating the work avoided by the row map. We paired the order of six choices over 2,304 full forward steps. Weighting widths 1–8 by the same 6,596 decisions gave 34.709 → 33.502 ms (+3.60%, paired 95% interval +2.86% to +4.36%). A second sweep with different contexts and inputs wrote each zero individually. At the same cutoff it gave +2.71% (+1.62% to +3.78%). Differences between nearby cutoffs were small. We rejected an extra branch to skip entire eight-value groups in the second projection. That version cost 6.6–9.0% on the two heavily affected layers tested with matching real activations.

### Using the same row map while reading

On a prompt, the first projection uses tensor cores. Each expert processes independent output rows in tiles. Moving live rows to the front lets an entire tile finish early if every row in it has a disconnected output. The device clears the private activation buffer while it checks the input magnitudes. It puts computed activations back in the original channel positions before the second projection. The standalone projection calls continue to return every activation.

We compared no map, an 8% threshold, 15% and 40% on the same build. Each of nine widths ran at two starting positions, zero and 6,843 tokens. We paired the run order in each direction for 288 full forward passes. All results and saved checkpoints matched the no-map path on all four ranks.

| New prompt rows | Cases | No map, ms | 8% cutoff, ms | Throughput gain | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 256–1,023 | 10 | 291.423 | 280.841 | 3.77% | 3.36–4.17% |
| 1,024–3,071 | 8 | 657.512 | 647.914 | 1.48% | 1.27–1.69% |
| All | 18 | 454.129 | 443.984 | 2.29% | 2.08–2.49% |

The aggregate uses mean time per shape. At 15% and 40% the gains were 2.27% and 1.86%. We kept 8% for both short target steps and medium prompts. Larger prompts still use the original row order. An initial 16,384-token trial ranged from a small loss to a tie. A second version at the selected cutoff saved only 0.28% at that length and needed an additional large-tile kernel.

A separate Nsight Systems trace on the first Spark confirmed that the prefill test launched the mapped 32-row kernel 13 times, the mapped 64-row kernel 52 times and the ordinary variants for other layers. We excluded all profiled runs from speed measurements.

## Saving short questions between visits

A new question and a retry want different things. An edit can reuse the state before the question. A retry benefits from the state after its last token and the state after the hidden reasoning marker. A full recurrent checkpoint here costs **14,808,064 bytes** per Spark. Keeping three full copies per archived question crowded other conversations out of the pool.

The [cache manager](../overflow.blood) can instead keep the boundary and record the model inputs needed to advance from it. Each token contributes its 5,632 hidden values and the 7,080 BF16 inputs to each of 40 recurrent layers. Replaying just those layers rebuilds a checkpoint partway through the question. The attention history, draft history and stored hidden rows are reused at their original positions. The model still computes the answer.

- Each row occupies 577,664 bytes. With 14 question rows and one opening marker, the working space is 8,664,960 bytes per history. Eight histories use 66.11 MiB per Spark. The limit comes from fitting the packed record and marker rows into half a checkpoint. Longer questions retain the existing checkpoint strategy.
- Lossless packing groups 256 BF16 values in 432 bytes. Sign and mantissa bits stay unchanged. Exponent codes cover zero, a band near the block mean and literal exponents. If a block needs more than 47 literals on **any** rank, all four switch to the existing strategy. They use the existing full checkpoint or fall back to the earlier boundary.
- Two records may share an unused checkpoint. The slot version invalidates both when that slot is reassigned. An edit can reuse the shared part of the question only when the token IDs and projection schedule both agree. While saving an edit, the engine can reuse a temporary cut that it can reproduce from the same inputs.
- An active sibling can keep the question boundary and the necessary rows for another edit. A short header originally computed as part of a wide prompt keeps that information even after the second edit. A request for just the short header can require different math. It must then start fresh.

### Moving attention rows back to a Spark

The compact pool splits the saved attention arrays over the ring. The restore path groups key and index transfers with a target of 768 KiB per rank. A pair stays together even if it exceeds the target. We swept 14 lengths through 131,071 rows. The times below cover the isolated task of restoring attention rows with the same contents and guards in both versions. An API request has additional work.

| Rows | Prior restore | Grouped restore |
|---:|---:|---:|
| 6,843 | 3.683 ms | 2.176 ms |
| 8,192 | 4.121 ms | 2.504 ms |
| 16,384 | 7.599 ms | 4.790 ms |
| 131,071 | 61.006 ms | 38.595 ms |

### Where tiny edits lost speed

An edit is split at the original 1,024-token boundaries so each part uses the same projection order as a fresh prompt. For example, an edit after 121,846 saved tokens has ten rows left in its current chunk. Adding 17 tokens needs a ten-row projection and a seven-row projection. Sending individual values from that second projection directly to the network buffer was expensive.

Across 2,760 trial passes with 1–255 new rows, sending the ordinary projection directly for every width reduced throughput by 11.1% at one to eight rows and 2.4% above 32. We kept the original handling above 32. For 9–32 rows the regular multiplication can write directly. Up to eight rows can use the vectorized decode projection only when the original computation used the narrow kernel. Otherwise the projection writes to device memory. Both small paths can combine rank contributions while reading them in the next operation.

A second test compared four implementations on six different prefixes through 121,846 tokens. It used three forward and reverse pairs per shape. All 2,592 passes matched the control for tokens, internal state and saved checkpoints. These changes were measured on top of the other improvements, with each shape given the same number of trials.

| New rows in request | Throughput gain | Paired 95% interval |
|---|---:|---:|
| 1–8 | 2.52% | 2.14–2.91% |
| 9–32 | 1.21% | 0.87–1.55% |
| All 108 shapes | 1.63% | 1.37–1.89% |
| Subset crossing a boundary with 1–8 rows left over | 2.36% | 1.88–2.86% |

The intervals resample paired passes within each shape. They estimate timing variation on these cases. The rows overlap and the percentages should not be added.

## Repeat the measurements

Use the [same four hosts and packs](../README.md#run-it) for both builds. Keep a separate copy of the prior [source tree](https://github.com/TrickRiggin/bloodchonk/tree/d162c77) and the CUDA library you built from it. The comparisons here used eight histories, 4,096 MiB of compact storage per Spark, FP8 dense weights, native MXFP4 experts, a 131,072-token context, speculative decoding and no idle preparation. Stop the server before building, testing a standalone kernel or running a replay.

### Correctness and fresh prompts

On a Spark with NumPy, use the new tree and the frozen library.

```bash
export LD_LIBRARY_PATH="$PWD/cuda/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
python3 tests/test_exact.py /path/to/previous/libbloodchonk_cuda.so --full
```

The reference library and the current library need to be visible to the same process. From the controller, each standalone invocation below loads its own copy of the model when needed.

```bash
set -eo pipefail
./scripts/sparks.sh test-kernels
./scripts/sparks.sh test-reductions
./scripts/sparks.sh fabric-test
./scripts/sparks.sh state-test fp8 1 131072
./scripts/sparks.sh state-test bf16 0 131072
./scripts/sparks.sh replay 320 1 1 fp8 131072 29559 work | python3 tests/check_replay.py work
./scripts/sparks.sh replay 512 1 1 fp8 131072 29559 reuse | python3 tests/check_replay.py reuse
./scripts/sparks.sh replay 256 3 0 fp8 131072 29559 retry | python3 tests/check_replay.py retry
./scripts/sparks.sh replay 256 3 1 fp8 131072 | python3 tests/check_replay.py standard
./scripts/sparks.sh prefill fp8 1 131072
./scripts/sparks.sh replay 128 1 1 fp8 131072 29559 long | python3 tests/check_replay.py long128
```

For timings, save the raw replay output with `tee` before the checker. Run the last three commands once per build, starting with the release. Then reverse both the build order and the command order. Keep the warmup out of the measurements. `pf_ms` ends with the first prediction. For generation use `draft=true` and divide tokens after the first prediction by the time spent generating them.

### Complete answers

Start a fresh server for each pass. Use the [loopback endpoint](../README.md#run-it) from rank zero or a local SSH tunnel on the controller. Start the client only after the server reports ready. Keep the client output and the rank-zero server log together for each pass. Use the same client checkout for both servers.

```bash
./scripts/sparks.sh serve 8888 fp8 1 131072 29557 8 4096
# After the server is ready, with a fresh output directory for this pass
out=$(mktemp -d)
python3 tests/serve_bench.py --fresh-replies forward --fresh-tokens 8192 > "$out/answers.jsonl"
ssh willow 'cat ~/model-lab-data/logs/bloodchonk_serve.log' > "$out/rank0.log"
python3 tests/check_answers.py "$out/answers.jsonl" --server "$out/rank0.log"
./scripts/sparks.sh stop-serve
```

Run the release and update forward, then the update and release with `reverse` in place of `forward`. The 96-token warmup comes first both ways. The answer check uses fixed digests of complete streams from the original greedy model. With `--server`, it also checks each server token count, matches the log order and reports generation speed. Add `--reasoning-effort low` to both clients for the separate low comparison and `--low` to both checks. Low uses its own references recorded on the previous tuned release.

For a combined rate, sum timed tokens across the two passes of a build and divide by the sum of the corresponding decode seconds. This omits the warmup and the first prediction of each reply. The client timing includes the wait for that prediction.

### Returning to saved conversations

Use a fresh server with the same settings. Keep it running between these two sets of requests. Use Bash for brace expansion in the second command. No other client should submit a prompt during the rotation.

```bash
set -e
out=$(mktemp -d)
python3 tests/serve_bench.py --rotate-orders 400 --edit-orders > "$out/visits.jsonl"
python3 tests/serve_bench.py --rotate-orders 400 --edit-orders \
  --reference "$out/visits.jsonl" --only edit-{1..400} > "$out/retries.jsonl"
ssh willow 'cat ~/model-lab-data/logs/bloodchonk_serve.log' > "$out/rank0.log"
python3 tests/check_rotation.py "$out/visits.jsonl" "$out/retries.jsonl" "$out/rank0.log"
```

For the other build, also give the first client command `--reference` pointing at the release's `visits.jsonl`. The client checks the requested pickup code. The [rotation checker](../tests/check_rotation.py) also checks all 1,600 request IDs, order, timing, prompt accounting and the complete response digest on each retry. It reports the work saved even when the cache capacity differs. For an immediate edit, undo and redo on the same sheet, run `python3 tests/serve_bench.py --immediate-edits 24` against a fresh server. Both clients measure one request at a time.

**TL;DR** The update generates full replies at 75.50 tokens/s and reads a nearly full window in 33.46 s. The main benefit for returning chats is the shorter wait to see text after a retry. It costs about 3.9 GiB of extra memory per Spark.
