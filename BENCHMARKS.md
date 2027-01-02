# Earlier four-Spark measurements, December 31, 2026 and January 1, 2027

**Historical results.** This page records the releases through [the 68.73 tokens/s build](https://github.com/TrickRiggin/bloodchonk/tree/d162c77). See [the next four-Spark comparison](docs/four-sparks.md) for the row-based prefill, expert kernels and short-question cache. Each comparison includes its own control runs.

[Complete answers](#twenty-four-complete-answers) · [Decode and prefill](#repeating-the-comparison) · [400 chats](docs/cache.md#four-hundred-conversations) · [Verification](#what-was-checked) · [Reproduce](#reproduce)

The timing tables for fresh replies, prefill and the two- and eight-chat tests compare the original release with [the tested engine](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e). The individual tuning experiments compare the versions named in each section.

All results use the same four GB10s, 200 GbE switchless ring, TP4 packs, Tekken tokenizer and greedy target. The baseline is [the previous engine at `47e7088`](https://github.com/TrickRiggin/bloodchonk/tree/47e7088). Both use FP8 dense weights and native MXFP4 routed experts. The model was already loaded. One request ran at a time.

An 8,192-token prompt took **2.29 seconds** to process. For a different question after switching between two long chats, the first answer text arrived in **0.78 seconds**. These measure different parts of the interaction.

## Time to an answer

[The HTTP workload](tests/serve_bench.py) builds two synthetic dispatch sheets with 156 service orders apiece and asks for a six-letter pickup code. Both runs used the same loopback SSH forwarding mode. Each request opened a new connection. Times start before the HTTP request and include tokenization, transport, prompt processing and generation up to the indicated event.

“First text” includes streamed reasoning. “Answer” starts at the first nonempty `content` delta. Neither clock stops at a role event or the hidden opening marker. All seven pickup codes matched the generator exactly, all requests ended normally, and the ordered reasoning and answer deltas had identical digests across builds.

| Request in order | Prompt | Cached before → after | First text before → after | Answer before → after | Finished before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open sheet A | 6,845 | 0 → 0 | 6,520.7 → 2,023.5 ms | 7,772.6 → 2,954.0 ms | 7,830.1 → 2,993.2 ms |
| New question on A | 6,863 | 6,845 → 6,845 | 182.2 → 112.0 ms | 1,025.9 → 736.2 ms | 1,084.4 → 775.5 ms |
| Open sheet B | 6,841 | 0 → 0 | 6,518.1 → 2,025.3 ms | 7,727.6 → 2,871.0 ms | 7,786.4 → 2,906.3 ms |
| Return to the same A question | 6,863 | 0 → 6,863 | 6,557.4 → 3.6 ms | 7,395.7 → 160.5 ms | 7,455.4 → 160.5 ms |
| Retry that question | 6,863 | 6,144 → 6,863 | 832.3 → 2.9 ms | 1,678.3 → 155.7 ms | 1,738.7 → 155.7 ms |
| Switch to B, ask a new question | 6,858 | 0 → 6,841 | 6,540.6 → 113.5 ms | 7,561.7 → 778.4 ms | 7,621.5 → 814.0 ms |
| Switch to A, edit the question | 6,863 | 0 → 6,859 | 6,555.1 → 85.8 ms | 7,820.6 → 639.2 ms | 7,876.8 → 675.5 ms |

Medians of three sequences per build. Each sequence started with the dispatch sheets absent from cache. The last two questions have different answers from every earlier question. The old single history lost the sheet when the other chat ran. The new engine restored 6,841 of 6,858 tokens and 6,859 of 6,863 respectively. The return and retry rows measure identical prompts.

### Twenty-four complete answers

The short decode tests can finish while the model is still reasoning. We used a separate [set of 24 prompts](tests/fresh_prompts.json) covering writing, code, arithmetic and several languages. These ran to a natural stop with the default reasoning behavior. All 24 produced visible answers before the 8,192-token output budget. The aggregate was **69,057 generated tokens** per pass, including reasoning and stops. Reading the prompt and starting to answer are quite different measurements here.

**Why the control needed a fix.** With the original speculative verifier, 18 of 24 streams differed from the same build running plain greedy. Both original speculative passes reproduced the same differences, even after reversing prompt order. The original and tuned plain greedy passes agreed on all 24, as did both tuned speculative passes. The first differences were near or beyond the [1,024-token attention transition](#long-context).

We changed one condition in a separate copy of [the original server](https://github.com/TrickRiggin/bloodchonk/blob/47e7088/server.blood). For a four-row batch starting at position 1,021, 1,022 or 1,023 it runs the existing one-row path. Everything else is unchanged, including all 68 GPU functions.

```diff
-    if use_mtp && w.mtp.loaded && rem_toks >= 2 {
+    if use_mtp && w.mtp.loaded && rem_toks >= 2 && (pos <= 1020 || pos >= 1024) {
```

That single change restored all 18 streams. We then timed a new set of four loads in corrected, tuned, tuned, corrected order. Both builds ran the prompts forward once and in reverse once. All prompt cache hit counts were zero. Each response matched the original plain greedy run in ordered reasoning and answer pieces, generated count and stop reason.

| Streamed replies | Original with boundary fix | Tuned | Tuned faster on |
| --- | ---: | ---: | ---: |
| First text including reasoning | 202.6 ms | 133.0 ms | 24/24 |
| First answer after reasoning | 59.29 s | 35.62 s | 24/24 |
| Completed answer | 73.14 s | 44.39 s | 24/24 |
| Aggregate decode, tokens/s | 41.64 | 68.73 | 24/24 |

Client times are medians across prompts after averaging each prompt's two runs. Decode divides the 69,033 tokens after the initial predictions by total decode seconds, averaged across runs. It includes the final stop token. All measurements are for one request at a time on a loaded server. The speed comparison never uses a shorter substitute answer.

With speculation disabled on both sides, one pass through the same 24 prompts gave the following results. These include the original build without any fix.

| Plain greedy | Original | Tuned |
| --- | ---: | ---: |
| First text | 179.5 ms | 131.6 ms |
| First answer | 91.48 s | 64.75 s |
| Completion | 123.42 s | 89.94 s |
| Aggregate decode, tokens/s | 26.29 | 36.29 |

#### Checking long answers

Use a newly loaded server for each pass. Use the current [client](tests/serve_bench.py) with FP8 dense weights, no explicit reasoning effort and 131,072 context. The [offline checker](tests/check_answers.py) checks the warmup, both supported orders, all response digests, finish reasons, piece counts and timing fields. The digest covers the ordered nonempty text deltas, including the field name. It does not include HTTP metadata or raw token IDs. Use the [replay checker](tests/check_replay.py) for token IDs.

```bash
python3 tests/serve_bench.py --fresh-replies forward --fresh-tokens 8192 > /tmp/bc-full.jsonl
python3 tests/check_answers.py /tmp/bc-full.jsonl
```

Use `reverse` for the second order. When checking the original server, add `--original-server` to the checker. It requires the old `stop` label for the deliberately capped 96-token warmup. The tuned server reports `length` there. That label is the only difference allowed by the option. The warmup is excluded from all timings.

### Optional reasoning effort

All engine comparisons omit `reasoning_effort`. A separate test asked four short questions and four dispatch lookups at each level, rotating the order across tasks. All 32 requests finished and returned the expected text. Median time to the first answer was 819 ms with the field omitted, 502 ms at `low`, 818 ms at `high` and 960 ms at `max`. The median number of nonempty text deltas dropped from 51 to 24.5 at `low`. These are eight simple tasks. More difficult work can need longer reasoning, and these settings can change the result.

The explicit prompts matched Mistral’s tokenizer (`mistral-common` 1.13.1) for six single-turn, multi-turn and Unicode fixtures at all three settings. The six omitted-field fixtures kept the original template. The [tokenizer tests](tests/test_tokenizer.py) include fixed token IDs. The [HTTP tests](tests/test_serving.py) check repeated and changed settings as well as invalid values.

#### Shorter reasoning on longer questions

The [24 complete answers](#twenty-four-complete-answers) above use the default. We also ran that prompt list on the tuned engine with `--reasoning-effort low`. Both settings ran forward and in reverse, each with a new server and the same 8,192-token budget. Every response finished. Client rows use the median of the two-run mean for each prompt.

| Measure | Omitted | Low |
| --- | ---: | ---: |
| First text | 131.8 ms | 130.2 ms |
| First answer | 35.63 s | 12.54 s |
| Completion | 44.63 s | 21.48 s |
| Output tokens per 24 prompts | 69,057 | 37,455 |

Low reduced time to first answer on all 24 prompts. It added 12 prompt tokens, and all 24 requests reused a shared 14-token opening after the warmup on both passes. With the field omitted they all started cold. The main difference was how much the model generated.

All 24 visible answers changed. The two settings gave the same key figures for five arithmetic questions, including 59 and 71 full pipe installations, 1,647 square feet of coverage and 1,771 square feet purchased, 21.6 liters of added solution, 99 shapes and a shortfall of 24 parts. Both grocery examples parsed as JSON with five orders each. The line items added up to every reported total. Those spot checks do not establish equal quality. The default is unchanged.

### Reusing unchanged messages

Before reading a message through Tekken again, the server can reuse token IDs from active or archived histories at the same template offset. Both ends must be special-token boundaries and the entire decoded byte sequence must match. No second copy of the message text is retained. A different template, effort setting or earlier message can still invalidate the model state. The model cache always compares the resulting prompt IDs separately.

Here are median milliseconds from sending a streaming request to receiving the first text. Each input contained 4,200 copies of a short line, with eight retries followed by eight different questions. The A/B builds shared the same GPU code, eight histories and a 4,096 MiB compact pool per rank. The change also switched the tokenizer to its ranked merge tree for pieces of eight or more bytes.

| Input | Prompt tokens | Retry before | Retry after | Changed question before | Changed question after |
| --- | ---: | ---: | ---: | ---: | ---: |
| English work notes | 100,846 | 8.16 | 7.35 | 114.20 | 113.47 |
| Mixed scripts, emoji and combining marks | 121,846 | 43.21 | 12.36 | 200.77 | 171.52 |

The long multilingual sample exercises costly tokenization. Ordinary English saved less than a millisecond on a retry. All 34 streamed results matched in finish reason, pieces and digest. Every retry reused the entire prompt and every edit read eight new tokens. A separate [tokenizer check](tests/test_tokenizer.py) matched fresh tokenization for 47,255 IDs across 19 cached templates. It also compared 39,993 plain IDs against the original tokenizer.

Run `python3 tests/serve_bench.py --message-reuse --reasoning-effort low` against a fresh 131,072-position server. Save the JSON lines and add `--reference` with that file on the second run. The timing covers HTTP and tokenization as well as model work. The test checks identical retries and equivalence across builds. It does not grade the content of the answers.

### Editing text inside one message

The same notes and the question can also arrive as one user message. A change near the end used to run all those bytes through byte-pair encoding again. Now the tokenizer checks earlier messages in active and compact histories, then backs up to a complete piece before the first difference. Both sides of the boundary have to match. For example, appending a digit can change the start of a run of numbers. After matching at least 64 bytes with at most 64 left to encode, the search can stop early. The full token IDs still determine which model state can be reused.

These are medians in milliseconds across eight different questions per input with low reasoning effort. Both builds had the same eight uncached prompt tokens per edit. First text includes any reasoning. First answer starts with the first nonempty visible response.

| Input | Typical prompt tokens | Text before | Text after | Answer before | Answer after |
| --- | ---: | ---: | ---: | ---: | ---: |
| English work notes | 100,844 | 115.61 | 113.74 | 415.14 | 414.83 |
| Mixed scripts, emoji and combining marks | 121,844 | 184.04 | 171.15 | 494.03 | 486.42 |

The 34 streams covering both openings, 16 identical retries and 16 changed questions matched in full. Run `python3 tests/serve_bench.py --inline-edits --reasoning-effort low` on a fresh 131,072-position server. This measures latency and checks repeatability, without grading the model's responses.

The [tokenizer test](tests/test_tokenizer.py) includes 13 message edits with 4,352 matching IDs. In a separate randomized check, 200,000 comparisons to full tokenization matched all 7,306,480 IDs. A version that allowed arbitrary split points failed on the seventh case.

An additional [eviction test](docs/cache.md#when-an-archived-document-gets-one-token-shorter) checked that shortening a long message by one token still left a usable checkpoint on the next edit.

A [separate test of archived documents](docs/cache.md#editing-a-document-after-it-leaves-the-active-histories) inserted eight other chats between visits. Median time to the first answer after an edit fell from **8.96 to 1.21 seconds** over 27 edits. On an [exact retry](docs/cache.md#saving-the-start-of-a-reply), a saved opening marker can also avoid the first decode step.

### Preparing a reply during a pause

After a response, chat clients usually return the visible assistant message with their next question. The optional final `serve` parameter sets an idle delay in milliseconds. With a positive delay the server can process that message in its rewind workspace. It starts only after a complete user turn, normal end of generation and a quiet interval. The default is **0**, which disables this extra GPU work.

The server retokenizes the visible reply, adds the end marker and runs ordinary prefill on those IDs. It excludes hidden reasoning. Generated rows use different arithmetic and cannot serve as prompt checkpoints. Work advances in batches of at most 1,024 rows. A waiting request can interrupt it after a group of four model blocks. The server discards an incomplete batch and can still use the last complete one. The next request must supply the same token prefix before that state can be committed. A mismatch discards the candidate. No reply is served from it.

We compared a 200 ms delay with preparation off. In one streaming run, all 42 responses matched. Across five follow-ups after a pause, median first text fell from **277.39 to 103.68 ms** and the first visible answer from **422.42 to 255.31 ms**. Two requests deliberately sent during preparation took an extra 9.3 and 4.3 ms to first text. The earlier version that finished the current batch before yielding added 109.8 and 15.0 ms.

A separate [nonstreaming test](tests/test_preparation.py) used low reasoning effort and compared the complete responses, including two replies longer than 1,024 visible tokens. All 33 completions matched. These are individual follow-ups, timed through the end of the reply. They exclude the wait between turns.

| Follow-up | Prompt tokens | Reused tokens, off → on | Finished in ms, off → on |
| --- | ---: | ---: | ---: |
| After a pause | 927 | 481 → 914 | 500.1 → 298.1 |
| Edited assistant reply | 425 | 229 → 229 | 416.0 → 410.7 |
| Sent immediately | 855 | 445 → 445 | 489.9 → 495.6 |
| Arrived during preparation | 855 | 445 → 445 | 501.6 → 508.6 |
| Another chat intervened | 325 | 180 → 180 | 338.1 → 354.2 |
| Prompt over 32K | 33,514 | 33,212 → 33,501 | 486.2 → 321.0 |
| Two complete batches | 3,231 | 1,633 → 3,218 | 859.6 → 295.1 |
| One batch before interruption | 3,375 | 1,705 → 2,729 | 905.2 → 582.3 |

The fully prepared long reply took 770 ms of background work to save about 565 ms on the next response. Preparation can help interactive clients that send the answer back. It wastes work if the session ends, changes chats or sends a different message. An immediate request can be a little slower if it interrupts that work. Server logs show `[prepare]` with completed rows and elapsed time, then `ahead` on the request that reused them.

To repeat on a dedicated endpoint, start a fresh server for each pass. Forward rank 0's port to the client, then capture the reference and compare it to the second pass.

```bash
# First serve with 8888 fp8 1 131072 29557 8 4096
python3 tests/test_preparation.py --large-replies > /tmp/replies-off.jsonl

# Then serve with 8888 fp8 1 131072 29557 8 4096 200
python3 tests/test_preparation.py --large-replies --idle-ms 200 \
  --reference /tmp/replies-off.jsonl > /tmp/replies-on.jsonl
```

### Eight active chats

A second workload opens eight distinct 156-order sheets, then revisits them in the same order with eight **new** questions. Seven conversations intervene between the first and second requests on each sheet. It ran once per build. All 16 requested codes were different, all were correct, and every streamed text sequence matched.

| Median of eight requests | Engine prefill before → after | First text before → after | Answer before → after | Finished before → after |
| --- | ---: | ---: | ---: | ---: |
| Open | 6,460.4 → 1,990.7 ms | 6,524.9 → 2,027.4 ms | 7,718.9 → 2,871.2 ms | 7,778.5 → 2,906.0 ms |
| Follow-up | 6,484.6 → 75.8 ms | 6,550.8 → 110.2 ms | 7,693.5 → 899.3 ms | 7,752.7 → 938.9 ms |

The original engine hit **0 of 8** previous prompts. The tuned server reused the complete first prompt on **8 of 8**, reading only 17–18 new tokens per follow-up. All 128 identical retries across those histories reused the full prompt and reproduced the original streamed replies. Reported process memory and open file counts were unchanged across five samples during those retries.

### Four hundred conversations

We repeated the rotation with 400 chats and a 4 GiB pool per Spark. Both servers had eight active histories. The comparison here starts from an [intermediate build](https://github.com/TrickRiggin/bloodchonk/tree/fdbe350) that could save a compact record but could still evict the next prompt needed. The tuned server reused **5,532,392 of 5,550,384 input tokens** across 400 follow-ups and 400 changed questions. Its median first answer went from 3.08 s to 948 ms on follow-ups and from 3.07 s to 799 ms on edits. The 400 exact retries are separate. All 1,600 streams matched, including reasoning and the expected pickup codes.

The [cache guide](docs/cache.md#four-hundred-conversations) includes medians, 95th percentiles, prompt work and storage at 100, 144 and 400 chats. Requests ran one at a time. How many conversations fit depends on their lengths and which edit checkpoints must be kept.

### Returning to older conversations

We rotated through 32 different dispatch sheets, asked a new question on each, then edited each second question. The comparison here starts from the **already tuned eight-history server** with the revised HTTP reader. It had to reread each sheet by the time we came back. The [32-chat build](https://github.com/TrickRiggin/bloodchonk/tree/7aa321a) shares temporary buffers and adds 2,048 MiB of compact storage per rank. Both ran once with a 131,072-token context. All 96 pickup codes were distinct and correct. The two builds produced identical streams, including reasoning.

| Median of 32 requests | Prompt hits | First text | First answer | Finished |
| --- | ---: | ---: | ---: | ---: |
| Open | 0 → 0 | 2,314.2 → 2,320.8 ms | 3,204.1 → 3,214.5 ms | 3,242.2 → 3,253.1 ms |
| Follow-up | 0 → 32 | 2,357.8 → 125.1 ms | 3,228.5 → 983.7 ms | 3,266.2 → 1,026.1 ms |
| Edit | 0 → 32 | 2,346.2 → 116.8 ms | 3,145.8 → 899.7 ms | 3,193.0 → 942.6 ms |

The follow-ups reused 218,871 tokens and read 557 new ones. The edits reused 219,012 and read 416, exactly 13 per edit. A separate pass repeated those edited requests. All 32 matched their original streams after promotion from compact storage. Median first text was 41.2 ms and first answer was 278.8 ms. These were exact retries.

An earlier [16-chat pressure test](docs/cache.md#keeping-more-conversations-under-pressure) held the budget at 240 MiB per Spark. Dropping optional end checkpoints before evicting whole conversations took the return visits from 0 to 48 hits. On a new question the median first answer went from 3.02 s to 0.98 s. All 64 streams matched the uncached reference.

The [180 MiB follow-up](docs/cache.md#sixteen-conversations-in-too-little-space) went below the capacity needed for one checkpoint per chat. Detecting a repeating scan saved 39 of 48 return visits. Lending space from active histories saved 48 of 48. Median time to the first answer on a new question fell from 2.97 seconds to 0.94 seconds. A [separate deep-edit test](docs/cache.md#the-cost-of-a-deep-edit) measures the work that can come back when those slots are busy.

### Returning to a pasted document

For an edit to the question at the end of a long user message, preserving just the start of the message forces the server to read the document again. The compact record now favors an existing checkpoint at least 64 tokens before the end when the final user message covers most of the prompt. Each ID up to the checkpoint must match. An edit one token before it invalidates that checkpoint.

We opened 16 synthetic 156-order sheets pasted into user messages. Eight also had brief system instructions. We then changed each question. One sheet stayed active on both builds because the shared system instructions kept its history in use. Across the other 15, the median fresh input fell from 6,841 tokens to 64. First text fell from 2,321 ms to 181 ms and first answer from 3,268 ms to 1,136 ms. All 32 responses matched through the end, including reasoning. These runs used the same 4,096 MiB compact pool per rank and differed in which checkpoint they kept.

The [pasted document test](tests/serve_bench.py) also fills every active slot with unrelated prompts between the two passes, forcing a restore even for the shared system message. All 16 edited sheets then came from compact storage. The median fell from 6,842 new tokens to 64, from 2,320 ms to 179 ms for first text and from 3,292 ms to 1,145 ms for the first answer. The two runs produced the same 32 complete streams and all pickup codes were correct.

## Fresh decode

The replay command clears history before every fresh pass and synchronizes the four ranks. Each prompt has a 256-token output budget. The rate counts the 255 tokens after the prefill seed, including any reasoning tokens. Plain greedy is one run per prompt. Speculative rates are medians of three independent runs per prompt. A separate 96-token warmup is excluded.

| Prompt | Plain before → after | Speculative before → after | Gain | New speculative passes (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Water systems | 28.23 → 37.38 | 40.12 → 64.04 | +59.6% | 63.74, 64.31, 64.04 |
| Rust LRU cache | 28.22 → 37.33 | 39.64 → 63.66 | +60.6% | 63.71, 63.66, 63.62 |
| Subset proof | 28.05 → 37.14 | 42.65 → 74.28 | +74.2% | 74.14, 74.45, 74.28 |

### Additional prompts

One fresh 320-token run per task. These measure generation speed and deterministic output agreement. Answer quality was not scored.

| Task | Prompt tokens | Before (tok/s) | After (tok/s) | Gain |
| --- | ---: | ---: | ---: | ---: |
| Outage scheduling | 67 | 41.93 | 66.53 | +58.7% |
| Customer reply | 53 | 35.78 | 60.00 | +67.7% |
| Python date ranges | 38 | 44.80 | 70.95 | +58.4% |
| Ticket arithmetic | 79 | 45.70 | 73.35 | +60.5% |
| Spanish explanation | 40 | 36.01 | 58.32 | +62.0% |
| Japanese translation | 67 | 49.02 | 82.51 | +68.3% |
| JSON extraction | 110 | 48.49 | 81.81 | +68.7% |

### Repeated passages and edits

One fresh 512-token run per task. A matching passage in the prompt or the text already generated can supply a longer draft. The target verifies the proposed tokens in order. Copying is a special case and should be reported separately from general writing.

| Task | Prompt tokens | Before (tok/s) | After (tok/s) | Gain |
| --- | ---: | ---: | ---: | ---: |
| Verbatim copy | 1,134 | 63.12 | 227.40 | +260.3% |
| Edit repeated records | 1,156 | 59.97 | 126.18 | +110.4% |
| Generate a table | 75 | 41.91 | 70.93 | +69.3% |

### Identical retries

The retry suite deliberately keeps the same prompt and its previous guesses. Each retry still runs the target verifier. Changing the prompt ends the exact retry. A related edit can still suggest draft tokens, which the target must verify. All three passes produced the same IDs as plain greedy.

| Prompt | First pass (tok/s) | Retry 1 | Retry 2 |
| --- | ---: | ---: | ---: |
| Water systems | 63.77 | 347.26 | 348.20 |
| Rust LRU cache | 63.49 | 346.18 | 347.83 |
| Subset proof | 74.39 | 348.90 | 351.34 |

## Prefill and prefix reuse

Engine clock from entering prefill through the first predicted token, including draft priming. These synthetic prompts were measured once per length with an empty history. The HTTP client sees additional work before it receives text.

| Prompt | Before (ms) | After (ms) | Before (tok/s) | After (tok/s) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 218.77 | 148.45 | 585.1 | 862.2 | 1.47× |
| 512 | 481.63 | 279.03 | 1,063.1 | 1,834.9 | 1.73× |
| 1,024 | 864.43 | 412.28 | 1,184.6 | 2,483.8 | 2.10× |
| 2,048 | 1,751.67 | 682.11 | 1,169.2 | 3,002.4 | 2.57× |
| 4,096 | 3,676.16 | 1,227.63 | 1,114.2 | 3,336.5 | 2.99× |
| 8,192 | 7,703.77 | 2,285.15 | 1,063.4 | 3,584.9 | 3.37× |

For the same 8,224-token prompt, a cold pass went from 7,858.99 to 2,370.98 ms. With 8,192 prompt tokens cached, processing the 32 new tokens went from **139.37 to 83.73 ms**. The warm and cold runs produced identical 64-token sequences within each build. The new cold pass is 28.3× as long as its warm pass.

### Long context

One pass per synthetic length. Output budgets match across builds, including 120 at the longest length. A 64-token prompt warmed up the engine. The replay includes whole-token comparisons at each length.

| Prompt tokens | Output tokens | Before prefill (s) | After prefill (s) | Before decode (tok/s) | After decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,021 | 128 | 0.860 | 0.417 | 43.92 | 66.70 |
| 1,025 | 128 | 0.911 | 0.444 | 46.76 | 66.34 |
| 4,096 | 128 | 3.693 | 1.232 | 45.76 | 68.73 |
| 16,384 | 128 | 16.419 | 4.439 | 42.51 | 62.25 |
| 32,768 | 128 | 36.885 | 8.968 | 39.51 | 65.58 |
| 65,536 | 128 | 89.986 | 18.246 | 36.36 | 59.14 |
| 130,944 | 120 | 241.910 | 37.617 | 31.67 | 58.68 |

**Correction at 1,021 tokens.** In the original build, a speculative batch could straddle the switch from direct attention to split attention at 1,024. In this fixture the 50th output was ID 1046. Plain greedy produced ID 1044. The verifier now ends the batch at the boundary and matches all 128 plain greedy IDs. The old speed in that row describes the original divergent pass. The comparison uses original plain greedy as the correctness reference for that row.

### Repeating the comparison

We compared the original with [the release build](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e) on the same ring in one session. The order was original, tuned, tuned, original. Every group loaded the weights anew for the writing test and again for the prefill test. The times exclude loading. We matched all 12,672 output IDs from the four writing runs, including their warmups, with the original greedy references. Each machine used the same model packs throughout.

The first three rows are median output tokens/s over **six** fresh runs per build and prompt. The last three disable speculation and report medians of two runs per build. The gain compares the two medians.

| Fresh writing | Original tokens/s | Tuned tokens/s | Gain |
| --- | ---: | ---: | ---: |
| Water systems | 40.01 | 64.34 | +60.8% |
| Rust LRU cache | 39.57 | 63.81 | +61.3% |
| Subset proof | 42.60 | 74.53 | +75.0% |
| Water systems · plain | 28.16 | 37.57 | +33.4% |
| Rust LRU cache · plain | 28.14 | 37.43 | +33.0% |
| Subset proof · plain | 28.00 | 37.20 | +32.9% |

Each prefill row shows the median of two runs per build. In each of the four 32-token additions, every one of the next 64 output IDs matched a full read.

| Prompt | Original ms | Tuned ms | Speedup |
| --- | ---: | ---: | ---: |
| 128 tokens | 215.92 | 144.43 | 1.49× |
| 512 tokens | 491.66 | 263.76 | 1.86× |
| 1,024 tokens | 865.56 | 410.25 | 2.11× |
| 2,048 tokens | 1,756.70 | 677.96 | 2.59× |
| 4,096 tokens | 3,683.54 | 1,213.10 | 3.04× |
| 8,192 tokens | 7,698.63 | 2,291.36 | 3.36× |
| 32 more after 8,192 | 136.63 | 84.23 | 1.62× |

A separate repeat of the 130,944-token prompt, original then tuned, took 240.93 and 37.70 seconds. Decode was 31.95 and 59.45 tokens/s respectively. Each run generated 120 tokens. As in the table above, these are single-ring measurements. Results can vary between runs.

### Filling the last eight positions

The 120-token budget in the timing table leaves eight spare positions in the original benchmark. In a separate check we generated all 128, reaching **131,072 prompt plus output tokens**. We gave the old plain greedy reference driver 132,096 positions for the longest input so it could retain its margin. The tested engine kept its normal 131,072 limit. We compared every ID at seven prompt lengths between 1,021 and 130,944, including both sides of the 1,024 boundary. Plain and speculative output matched the original target at all 896 positions plus the 96-token warmup. The [long128 check](tests/check_replay.py) contains the reference digests.

## Why the batch sizes change

Simply making prompt chunks bigger slowed down an early build. The same 8,192-token input took 7.42 s with 1,024-row chunks, 7.65 s at 2,048 and 8.37 s at 4,096. Larger batches became useful after changing the dense and expert kernels, partitioning residuals by row, and overlapping projection work with the ring exchange.

Two later experiments varied one set of GPU tiles at a time within a single weight load. The driver rotated the order of three variants across three runs at each size. It compared every final hidden row, the recurrent state, the live sparse attention cache and the selected token IDs. The tables show median **target forward time** in milliseconds on identical synthetic rows. These timings exclude serving, prefix snapshots and priming the draft model. They are separate from the prefill measurements above.

| Target rows | 32 rows per expert tile | 64 rows | 128 rows |
| ---: | ---: | ---: | ---: |
| 1,024 | 440.37 | **434.17** | 501.54 |
| 4,096 | 1,409.38 | **1,378.37** | 1,425.70 |
| 8,192 | 2,740.99 | 2,669.97 | **2,659.21** |
| 16,384 | 5,491.54 | 5,310.64 | **5,193.25** |

For the model's expert matrices, the release uses 32 rows below 1,024 inputs, 64 from 1,024 through 8,191, and 128 from 8,192. At shorter lengths a larger tile spends too much time on unfilled rows. Verification keeps its original reduction order.

| Target rows | Previous dense projection | 256 × 128, 32 columns per warp | 256 × 128, 64 columns per warp |
| ---: | ---: | ---: | ---: |
| 3,072 | 1,051.31 | 1,052.98 | 1,050.14 |
| 4,096 | 1,374.60 | **1,363.16** | 1,366.43 |
| 8,192 | 2,659.37 | **2,632.91** | 2,644.52 |
| 16,384 | 5,197.28 | **5,125.13** | 5,155.89 |

The first 96 KiB implementation used the 32-column-per-warp variant for eligible FP8 projections from 4,096 rows. At 8,192 rows this saved about 1%.

### Loading activations and attending to complete groups

The [dense kernels](cuda/bc_dense.cu) now load a 256 × 64 BF16 activation tile with one [Tensor Memory Accelerator transfer](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html). Two barriers alternate between tiles while the block expands FP8 weights. The kernel keeps the same order of K=16 multiply-accumulate instructions. Eligible FP8 projections start at 512, 1,024 or 2,048 rows depending on matrix shape and activation. The [attention kernels](cuda/bc_attn.cu) also check the validity mask once per full group of eight keys, retaining individual checks for partial groups.

The table gives median target forward times in milliseconds for six runs per method and width, with methods rotated within the same model load. This experiment used the earlier full-score index and excludes draft priming, prefix checkpoints and client time. We compared final hidden rows, convolution and recurrent state, attention rows, index keys and greedy token IDs at every length.

| Input rows | Previous transfer (ms) | TMA (ms) | TMA + group checks (ms) |
| ---: | ---: | ---: | ---: |
| 384 | 243.569 | 242.219 | 241.772 |
| 512 | 283.472 | 280.712 | 279.688 |
| 513 | 319.466 | 305.204 | 305.520 |
| 1,024 | 435.496 | 429.574 | 425.356 |
| 1,281 | 546.929 | 531.035 | 530.819 |
| 1,536 | 598.392 | 583.991 | 582.861 |
| 2,048 | 740.484 | 721.653 | 718.720 |
| 2,061 | 820.940 | 778.782 | 777.833 |
| 2,560 | 902.184 | 887.495 | 882.715 |
| 3,072 | 1,050.930 | 1,032.321 | 1,022.563 |
| 4,096 | 1,368.452 | 1,318.174 | 1,320.775 |
| 4,097 | 1,435.876 | 1,367.106 | 1,365.269 |
| 6,144 | 2,008.125 | 1,937.782 | 1,930.366 |
| 6,840 | 2,240.205 | 2,150.728 | 2,142.610 |
| 8,192 | 2,614.053 | 2,528.893 | 2,512.929 |
| 12,288 | 3,835.701 | 3,702.572 | 3,680.391 |
| 16,384 | 5,060.370 | 4,911.460 | 4,887.870 |

At 8,192 rows the two changes together saved about 101 ms per target pass. The masked path stays available when an index is missing or a key is outside the causal window.

### Matching the work to the input

Four-way row exchange now lets a Spark start the attention projection on its own rows, then on a neighbor's rows, then on the remaining half. The destination rows stay in time order. At 2,048 rows this saved 1.69% in the median of four paired comparisons. At 16,383 rows it saved 1.57% across three pairs. Shorter batches use the original exchange.

For long prompts, the indexer uses a coarse histogram to find a bin containing the 2,048th score. Every key in that bin and every higher bin stays in contention. A second selection uses all the original score bits and keeps ties in key order. If more than 3,200 keys qualify, the full row goes to the exact selector. In 372 timed calls during a 130,944-token replay, the average cumulative time per rank for selection fell from 2.63 s to 0.77 s. All selected indices, order and counts matched.

### Bounding scores before ranking the survivors

On the longest inputs, the engine can also skip most of the FP32 scoring pass. It uses integer matrix products to find lower and upper score bounds. Any key that could still make the top 2,048 is scored again with the original FP32 operations. The [derivation and test procedure](docs/indexer.md) cover ties, exceptional values, workspace reuse and fallback to the complete row. The full-score APIs keep their original output.

We ran both paths on the same model activations for a 130,944-token synthetic prompt. After preparing the queries, the instrumented build ran the full path, checked two screening variants in alternating order, then timed the full path again. The table compares the second full timing to the three-product candidate. It includes scoring and selection, excluding the host comparison. These are concurrent GPU times on separate ranks. They should not be summed as user latency.

| Rank | Eligible calls | Full scoring (ms) | Bounded scoring (ms) |
| ---: | ---: | ---: | ---: |
| 0 | 84 | 5,462.7 | 2,030.1 |
| 1 | 84 | 5,831.6 | 2,148.5 |
| 2 | 84 | 6,250.2 | 2,283.7 |
| 3 | 96 | 6,640.3 | 2,472.6 |

Both candidates reproduced all **2,916,089,856 ordered IDs** and the valid counts. In a separate uninstrumented run, the three-product version read the full prompt in **42.074 s** and generated at **53.30 tokens/s** after the first token. All eight long-prompt replays matched the original greedy decoder.

The [interval check](tests/test_index_bounds.cu) passed **31,899,649** causal comparisons, including candidates the algorithm discarded. The smaller sanitizer run exposed a race in the shared radix selector. One lane could publish the next rank before every lane read the current one. A warp barrier now separates those accesses. The corrected build passed the full interval check, **2,743** frozen-library comparisons, five real-weight checks and the four-rank communication suite. Compute Sanitizer reported zero errors or hazards in the smaller run. The full-prompt timing above preceded the explicit barrier.

#### Choosing when to screen

Screening has a fixed cost. The 312 comparisons below used real model inputs and two timings of each method per call. Values sum the per-call means across participating ranks. They measure selection work, excluding the rest of the forward pass. The ratio compares cumulative GPU time at each length.

| Keys | Calls | Full (ms) | Bounded (ms) | Full / bounded |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 24 | 28.075 | 38.261 | 0.734× |
| 4,608 | 12 | 16.617 | 19.152 | 0.868× |
| 4,832 | 12 | 24.988 | 31.418 | 0.795× |
| 5,120 | 12 | 28.153 | 34.186 | 0.824× |
| 5,127 | 12 | 20.828 | 22.353 | 0.932× |
| 5,457 | 12 | 17.824 | 17.648 | 1.010× |
| 5,760 | 12 | 26.151 | 25.357 | 1.031× |
| 6,144 | 36 | 92.132 | 92.753 | 0.993× |
| 6,837 | 12 | 28.386 | 24.539 | 1.157× |
| 7,248 | 12 | 41.207 | 36.685 | 1.123× |
| 7,269 | 12 | 56.953 | 55.413 | 1.028× |
| 7,680 | 24 | 80.908 | 67.758 | 1.194× |
| 8,192 | 24 | 110.996 | 94.794 | 1.171× |
| 9,216 | 12 | 65.123 | 51.207 | 1.272× |
| 9,664 | 12 | 55.737 | 42.015 | 1.327× |
| 10,240 | 12 | 62.612 | 45.561 | 1.374× |
| 10,903 | 12 | 93.245 | 66.850 | 1.395× |
| 12,288 | 24 | 208.425 | 134.128 | 1.554× |
| 14,538 | 12 | 129.435 | 76.368 | 1.695× |
| 16,384 | 12 | 161.429 | 87.929 | 1.836× |

At 6,144 keys the two paths were essentially tied. The engine switches at 6,656 keys for batches with at least 128 local queries and a complete prior set of 2,048 keys. The [differential suite](tests/test_exact.py) checks the three lengths around the switch and the three query sizes around 128.

### Revising an answer

When a prompt changes, a verified answer to the old prompt can suggest what to try next. If the edit replaces up to 16 ordinary tokens with up to 16 others, the server tries the same substitution in a **temporary copy** of the old answer. It skips template tokens, pure insertions and deletions. If the target chooses the same first text token, it can check up to 15 following guesses in one batch. An aligned match later in the answer can also take a longer step.

The old answer supplies no prompt tokens, model state or trusted predictions. An opening can look plausible and be completely wrong. The target checks it, commits only the matching run and supplies the correction. The state test corrupts the first, middle and final guesses in a 16-row batch and checks the full continuation against plain greedy. A fourth case accepts the entire opening.

We varied the proposal strategy over 24 dispatch edits and 24 other revisions. Each method used the same warm prompt with the exact-retry marker and guesses cleared. We alternated the order and ran each method twice with a 192-token budget. All 61,760 output IDs across five methods agreed. Counting decode after the prompt seed, the selected method improved throughput from 78.07 to 84.19 tokens/s (**7.84%**, 41 of 48 inputs faster). The 95% bootstrap interval across prompts was 5.84–10.02%. This measures edits with a previous answer available.

We then served 24 new pairs through the HTTP endpoint, with a budget of 384 tokens per request. The second request either amended a few words or changed tasks under the same system message. In these two builds four returns had no reusable checkpoint. A subsequent [short system message test](docs/cache.md#a-short-system-message-shared-by-different-questions) recovered all four. Repeating the 48 requests gave 24/24 return hits with the same complete streams and 13,061 generated tokens. Every streamed fragment, finish reason and prompt hit length matched across the 48 requests.

| Return visits only | Requests | Previous tokens/s | Revised tokens/s | Faster requests |
|---|---:|---:|---:|---:|
| Small edit | 16 | 75.33 | 77.98 | 16 |
| Change of subject | 8 | 74.08 | 75.11 | 5 |
| Combined | 24 | 74.95 | 77.11 | 21 |

The 24 returns needed 2,074 verification rounds, down from 2,153. The 24 initial requests took 2,055 rounds in both runs. Rates use the server's combined decode time. Some responses reached the budget during reasoning, so no answer latency is inferred from these timings. To check the same requests, run the first command against the comparison server, then the second against a fresh candidate.

```sh
python3 tests/serve_bench.py --revisions > /tmp/bloodchonk-edits.jsonl
python3 tests/serve_bench.py --revisions --reference /tmp/bloodchonk-edits.jsonl
```

### Giving the target a second choice

When the draft model stops early on its first or second guess, the [decoder](server.blood) can ask the target to check two possible tokens at the **same** position. The other child cannot attend to the first. Both start from the same recurrent state. The target's ordinary greedy choice decides which state survives, even if it rejects both. The extra row fits inside the existing output, context and attention limits.

The [indexer](cuda/bc_attn.cu) ranks indices on the logical path before translating the winning key back to its physical cache row. This matters for ties. The second child needs its own attention keys, recurrent snapshots and hidden row. If it wins, the decoder copies the winning keys into the committed path and uses the corresponding hidden row for the next step.

We ran 24 short prompts with a 192-token budget in a balanced order, twice per method. Each run started with an empty history. All **27,648 generated token IDs** matched across the methods and agreed with an earlier reference. For each method we summed the per-prompt median decode times, excluding the seed. The intervals resample the 24 prompts in pairs 80,000 times. They describe this workload.

| Second choice allowed | Target steps | Decode time | Throughput gain | 95% interval | Prompts faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Never, original single-ID scan | 1,747 | 67.389 s | Reference | | |
| First guess only | 1,694 | 66.059 s | 2.01% | 1.28–2.79% | 20 / 24 |
| First or second guess | 1,650 | 65.687 s | 2.59% | 1.30–3.95% | 20 / 24 |

The experiment included the cost of returning both IDs. It used the two-ID implementation before the separate scan improvement below.

We also tried ten questions about synthetic field records. For each question the prompt was already in memory. We cleared all saved reply guesses and the opening marker before every run. The one-token decoder ran once. Each speculative method ran twice in opposite orders. All **8,960 IDs** matched the reference, including each 128-token run's seed. The rates below count the remaining 127 tokens per run and use the mean elapsed time for each method.

| Prompt tokens | One token at a time | No second choice | First guess only | First or second guess |
| ---: | ---: | ---: | ---: | ---: |
| 2,026 | 35.89 | 83.48 | 83.55 | 82.37 |
| 6,834 | 35.6 | 67.88 | 66.45 | 68.23 |
| 16,320 | 34.97 | 79.63 | 79.63 | 78.13 |
| 21,472 | 34.81 | 65.31 | 67.41 | 66.69 |
| 32,770 | 34.78 | 67.65 | 68.58 | 68.81 |
| 41,995 | 34.6 | 63.38 | 63.2 | 63.25 |
| 65,503 | 34.32 | 59.18 | 61.4 | 62.4 |
| 80,120 | 34.13 | 61.45 | 62.22 | 63.96 |
| 113,702 | 33.54 | 60.46 | 62.44 | 62.51 |
| 130,930 | 33.46 | 56.03 | 56.61 | 55.48 |
| Combined, tokens/s | 34.59 | 65.49 | 66.29 | 66.39 |

The default allows either of the first two guesses. The gain here was **1.38%** overall, with a paired 95% bootstrap interval of −0.05% to 2.86%. On the seven inputs above 20,000 tokens it was **2.17%** (0.55–3.79%). Four of the ten inputs were slower, including the longest one.

#### Finding two candidates across four Sparks

The [vocabulary scan](cuda/bc_fabric.cu) already split a single row across 32 blocks. The new version writes partial winners directly into the rank's mapped send buffer, then merges them in place before the exchange. It uses 32 blocks per row for up to four rows, 16 through fifteen rows and eight above that. The order for ties is score first, then lowest global token ID.

Time per call in microseconds, including the exchange. For each of 48 groups of 80 calls we took the slowest rank's average, then the median across groups. These are isolated measurements. Five and eight rows were slightly slower than the original scan.

| Rows | Previous one-ID scan | New two-ID scan | Two IDs with a separate copy |
| ---: | ---: | ---: | ---: |
| 1 | 14.59 µs | 13.82 µs | 15.41 µs |
| 2 | 15.35 µs | 14.88 µs | 15.70 µs |
| 3 | 15.44 µs | 14.56 µs | 15.87 µs |
| 4 | 15.57 µs | 15.24 µs | 16.20 µs |
| 5 | 15.60 µs | 16.19 µs | 16.40 µs |
| 8 | 16.35 µs | 16.47 µs | 21.61 µs |
| 15 | 25.38 µs | 19.58 µs | 27.63 µs |
| 16 | 25.30 µs | 20.76 µs | 27.71 µs |
| 17 | 25.35 µs | 20.65 µs | 27.60 µs |
| 32 | 26.83 µs | 23.91 µs | 31.38 µs |
| 64 | 41.88 µs | 34.86 µs | 47.99 µs |

The [four-rank test](tests/test_fabric.py) checked both IDs and the gap for 167 rows on each Spark, including ties across ranks. The [state test](replay.blood) also checks both paths against one-token steps, including the final rolling state before a rollback. Removing the physical row translation in either the short or long attention path caused the comparison to fail, even when the greedy ID alone agreed.

### Reading short prompts and additions to a cached prompt

For short prompts, the GPU can spend much of its time on a partially filled block. We screened 46 candidate layouts across 16 input lengths and nine projection shapes, skipping layouts outside their target range. Each Spark compared 3,544,394,752 BF16 results against the reference, including the activation function where applicable.

The [selected path](cuda/bc_dense.cu) adjusts how many prompt rows and output columns a block covers. It runs on aligned FP8 projections with BF16 output when both matrix dimensions divide evenly by 128. It uses the same sequence of 16-input matrix operations as cold prefill. The ordinary one-token decoder has a separate path.

| New rows | Rows × outputs per block | Inputs per step |
| --- | ---: | ---: |
| 1–32 | 16 × 32 | 128 |
| 33–96 | 32 × 64 | 128 |
| 97–128 | 128 × 64 | 128 |
| 129–192 | 64 × 128 | 128 |
| 257–352, 385–480, 513–608 | 128 × 128 | 64 |
| All other sizes | Existing dispatch | |

We ran 97 lengths with an empty history and the same 97 with 3,072 tokens already cached. For each length and starting state, we ran the reference, the selected layout and a simpler version six times each in balanced order. The simpler version used just three new layouts, changing at 64 and 192 rows and using the 128 × 128 block throughout 257–512.

| Starting state | Reference (s) | Three layouts (s) | Selected (s) | Selected gain | Cases faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty | 18.423 | 17.953 | 17.875 | +3.06% | 90/97 |
| 3,072 cached | 19.544 | 19.075 | 18.957 | +3.10% | 92/97 |
| Combined | 37.967 | 37.028 | 36.833 | +3.08% | 182/194 |

These times sum per-case medians of complete prefill, including checkpoint work. The selected policy gained **3.08%** over the reference and **0.53%** over the simpler version. The table below keeps the two starting states together when resampling lengths 40,000 times. The 95% intervals describe this set of prompts. Ranges include only tested lengths. Rows where the kernel stayed the same show the size of timing variation.

| New tokens | Cases | Reference (ms) | Selected (ms) | Speedup | 95% interval | Cases faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8 | 10 | 410.74 | 408.95 | +0.44% | +0.05% to +0.96% | 5 |
| 9–32 | 20 | 1,557.76 | 1,480.98 | +5.18% | +4.06% to +6.58% | 20 |
| 33–64 | 16 | 1,651.58 | 1,599.32 | +3.27% | +2.61% to +3.88% | 16 |
| 65–96 | 16 | 2,148.19 | 2,011.23 | +6.81% | +5.19% to +8.58% | 16 |
| 97–128 | 16 | 2,330.10 | 2,247.61 | +3.67% | +3.32% to +4.03% | 16 |
| 129–192 | 22 | 3,807.12 | 3,677.69 | +3.52% | +2.40% to +4.80% | 22 |
| 193–256 | 12 | 2,420.93 | 2,406.23 | +0.61% | +0.29% to +0.94% | 10 |
| 257–352 | 18 | 4,286.39 | 4,023.07 | +6.55% | +4.68% to +8.45% | 18 |
| 353–384 | 6 | 1,468.99 | 1,444.45 | +1.70% | +1.32% to +2.14% | 6 |
| 385–480 | 18 | 5,109.23 | 4,897.78 | +4.32% | +2.65% to +6.14% | 18 |
| 481–512 | 8 | 2,302.74 | 2,286.56 | +0.71% | +0.28% to +1.21% | 7 |
| 513–608 | 18 | 5,750.79 | 5,641.63 | +1.94% | +1.19% to +2.64% | 17 |
| 609–640 | 8 | 2,618.10 | 2,612.02 | +0.23% | +0.05% to +0.43% | 6 |
| 641–705 | 6 | 2,104.35 | 2,095.08 | +0.44% | +0.37% to +0.52% | 5 |
| 1–192 | 100 | 11,905.48 | 11,425.78 | +4.20% | +3.57% to +4.87% | 95 |
| 257–640 | 76 | 21,536.25 | 20,905.51 | +3.02% | +2.18% to +3.97% | 72 |
| 1–705 | 194 | 37,967.01 | 36,832.59 | +3.08% | +2.51% to +3.70% | 182 |

All 3,492 passes matched the reference for their length and starting state on the next ID, final hidden row, live model state and checkpoint positions, seeds and contents. The build passed 2,503 [dense tests](tests/test_exact.py). These include output guards, partial tiles, short suffixes and fallback dimensions. Separate builds with a low bit flipped at 17, 97 or 352 rows each failed the comparison. Normalized machine code was unchanged in all 237 existing GPU functions. The build added eleven.

### Grouping expert work for prefill

A token selects ten routed experts. In the same prompt some experts receive hundreds of assignments while others receive only a handful. From 3,072 input rows, [the dispatcher](cuda/bc_moe.cu) now splits each expert's list into segments of up to 128 assignments. Segments of 65–128 use the larger tile. A second launch processes only the shorter segments, including the tail of each long list. Each assignment still lands in its original slot for the final sum.

These are median times for a full target pass on the four Sparks. Each width ran six times per method with the order rotated. We checked the chosen token, hidden rows, convolution and recurrent state, attention cache and index bytes across methods. The control used one tile size for each whole prompt. The experiment tried two or three sizes as early as 1,024 rows.

| Prompt rows | One size (ms) | 64 and 128 (ms) | 32, 64 and 128 (ms) |
| ---: | ---: | ---: | ---: |
| 1,024 | 424.391 | 427.970 | 428.004 |
| 1,281 | 529.109 | 529.970 | 533.014 |
| 2,048 | 717.868 | 719.060 | 719.575 |
| 2,061 | 776.188 | 774.898 | 775.630 |
| 3,072 | 1,023.152 | 1,015.093 | 1,016.416 |
| 4,096 | 1,319.532 | 1,301.471 | 1,303.622 |
| 5,137 | 1,676.644 | 1,651.608 | 1,653.359 |
| 6,144 | 1,929.522 | 1,893.381 | 1,894.424 |
| 6,840 | 2,147.372 | 2,105.745 | 2,099.771 |
| 8,192 | 2,520.522 | 2,477.728 | 2,477.246 |
| 12,288 | 3,693.814 | 3,663.532 | 3,663.159 |
| 16,384 | 4,872.247 | 4,842.953 | 4,846.320 |

The two-size version saved 42.8 ms at 8,192 rows. Using a third launch for the smallest segments gave little additional benefit. The engine keeps the original dispatch below 3,072 rows.

### Writing more expert columns per block

For packed expert groups of 64 or 128 rows, the down projection now writes 128 columns per thread block and steps through 64 inputs at a time. The up projection and narrow slices keep their existing layouts. A split projection can still start at column 64.

We tried 21 layouts across the two group sizes. The isolated tests used seeded data and routing lists from the model. Each GPU checked 154,226,350,080 bytes in 440 comparisons. At 6,841 rows, reshaping the large groups alone gained 28.27% in the down projection. At 16,384 it gained 30.95%. Those are averages of four per-device median speedups and exclude the rest of the model.

The table measures **complete prefill** in milliseconds with both new shapes enabled. A single model load alternated the order of the two paths. Each row averages eight passes per path. The last column counts how often the new path finished first. The 1,023-token control uses the same kernels on both paths.

| New tokens | Previous ms | Wider writes ms | Speedup | 95% interval | Wins |
|---:|---:|---:|---:|---:|---:|
| 1,023 | 420.613 | 419.466 | +0.27% | -0.67% to +1.19% | 4/8 |
| 1,024 | 416.117 | 410.983 | +1.25% | +0.25% to +2.24% | 7/8 |
| 1,280 | 501.232 | 492.047 | +1.87% | +1.36% to +2.61% | 8/8 |
| 1,536 | 567.618 | 556.091 | +2.07% | +1.77% to +2.31% | 8/8 |
| 2,048 | 698.228 | 683.279 | +2.19% | +1.52% to +2.70% | 8/8 |
| 2,171 | 779.361 | 761.029 | +2.41% | +1.73% to +3.06% | 8/8 |
| 2,897 | 952.327 | 933.011 | +2.07% | +1.81% to +2.27% | 8/8 |
| 3,071 | 990.141 | 969.571 | +2.12% | +1.62% to +2.77% | 8/8 |
| 3,072 | 987.217 | 960.255 | +2.81% | +2.40% to +3.16% | 8/8 |
| 3,073 | 1,016.878 | 993.296 | +2.37% | +1.80% to +2.87% | 8/8 |
| 4,096 | 1,267.469 | 1,228.193 | +3.20% | +2.65% to +3.65% | 8/8 |
| 5,300 | 1,639.543 | 1,591.691 | +3.01% | +2.75% to +3.34% | 8/8 |
| 6,841 | 2,047.525 | 1,985.683 | +3.11% | +2.92% to +3.29% | 8/8 |
| 8,192 | 2,394.667 | 2,316.422 | +3.38% | +3.26% to +3.52% | 8/8 |
| 12,289 | 3,535.069 | 3,420.171 | +3.36% | +3.31% to +3.43% | 8/8 |
| 16,384 | 4,638.586 | 4,480.951 | +3.52% | +3.46% to +3.57% | 8/8 |
| 1,024–3,071 | 4,905.025 | 4,806.009 | +2.06% | +1.84% to +2.28% | 55/56 |
| 3,072–16,384 | 17,526.955 | 16,976.662 | +3.24% | +3.17% to +3.31% | 64/64 |
| 1,024–16,384 | 22,431.980 | 21,782.671 | +2.98% | +2.91% to +3.05% | 119/120 |

The grouped rows sum the means at the listed sizes. Intervals resample opposite-order pairs within each size 50,000 times, so they describe repeatability on these inputs. All 256 passes agreed with the first reference at their size on the next ID, last hidden row, live state and checkpoint contents. The [exact tests](tests/test_exact.py) also compare unsplit projections with mixed 64- and 128-column slices. Deliberately flipping one low bit in either new output path tripped the comparison. The compiled build added three GPU functions and left all 234 existing functions unchanged in normalized disassembly.

### Sharing activations across output channels

For FP8 matrix-vector operations with at least 1,024 output channels, one warp can reuse the same input values across several channels. The [dense kernel](cuda/bc_dense.cu) preserves the multiply and add order for each output. The first experiment paired channels for eight-row groups. These are median target pass times for 18 passes per method and width, with the order rotated. Both methods used the same four Sparks and the same weight load.

| Target rows | One channel (ms) | Two channels (ms) |
| ---: | ---: | ---: |
| 8 | 52.323 | 51.581 |
| 16 | 73.517 | 70.068 |
| 24 | 97.048 | 88.294 |
| 32 | 119.915 | 107.619 |
| 48 | 163.899 | 145.351 |
| 64 | 203.908 | 178.833 |

The second experiment handled the partial group in the same launch. It checked all six methods at each width, rotating their order over twelve passes. The table compares the first experiment’s eight-row grouping with a four-row, four-channel group that can guard its last stores. The eight-row method still used the older single-channel path below eight rows and launched a separate kernel for any remainder.

| Target rows | Eight rows plus remainder (ms) | Four rows per group (ms) |
| ---: | ---: | ---: |
| 4 | 43.101 | 41.638 |
| 5 | 46.291 | 45.849 |
| 6 | 49.240 | 48.581 |
| 7 | 51.786 | 51.292 |
| 8 | 53.623 | 53.834 |
| 9 | 74.527 | 59.347 |
| 10 | 77.606 | 61.937 |
| 11 | 79.866 | 64.239 |
| 12 | 81.836 | 66.065 |
| 13 | 83.146 | 68.466 |
| 14 | 86.403 | 70.679 |
| 15 | 88.179 | 72.695 |
| 16 | 72.724 | 74.203 |
| 17 | 92.175 | 76.653 |
| 20 | 98.732 | 84.744 |
| 23 | 103.980 | 90.454 |
| 27 | 115.590 | 99.335 |
| 31 | 122.718 | 109.725 |
| 37 | 137.367 | 124.806 |
| 47 | 160.293 | 145.976 |
| 51 | 171.994 | 154.953 |
| 63 | 195.697 | 179.322 |

This version kept two channels per warp for whole groups of eight rows and four channels per warp for other batches of at least four rows. Both require compatible channel counts and aligned inputs. The timings are for a complete target pass, including all layers. The checks compared the chosen IDs, hidden rows, recurrent and convolution state, attention keys and indices on each rank.

#### Five through eight candidate rows

The current FP8 vector path gives each warp four channels for exactly five, six, seven or eight candidate rows. It applies to aligned inputs with at least 1,024 outputs in multiples of eight. Five through seven rows previously read the weights twice in groups of four. Eight already fit in one read. Sharing each activation across four outputs instead of two also helped at that width.

Both runs alternated the implementation on the same inputs with a single weight load. They used 128, 6,840, 32,640 and 121,846 prior tokens. Each row below has 192 pairs per run, with new input positions in the second run. These are mean milliseconds for the entire target call and the corresponding throughput change.

| Rows | First run, ms | Gain | Second run, ms | Gain |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 43.488 → 41.874 | 3.85% | 42.818 → 41.807 | 2.42% |
| 6 | 45.342 → 44.325 | 2.29% | 45.914 → 44.402 | 3.40% |
| 7 | 48.220 → 47.398 | 1.73% | 48.614 → 47.690 | 1.94% |
| 8 | 50.057 → 49.465 | 1.20% | 50.490 → 49.708 | 1.57% |

Across all eight widths, the 3,072 pairs agreed on token IDs, final hidden rows, recurrent state, new attention and index rows, and recurrent state after rollback. In the experiments, two- and three-row calls also tried different channel counts. Two rows showed no consistent gain. We used fresh generation to decide whether to include three.

We ran 24 prompts with no prefix hits, six times apiece. Each of the three configurations ran twice per prompt, in opposite order. All 27,648 generated token IDs matched. Each configuration used 1,650 verification rounds in a pass through the 24 prompts. The table sums the two-run mean decode times for those prompts. The intervals resample whole prompts 80,000 times. They describe variation across this set of prompts.

| Rows changed | Seconds | Throughput change | 95% interval | Faster prompts |
| --- | ---: | ---: | ---: | ---: |
| None | 65.858 | — | — | — |
| Three and five through eight | 65.600 | +0.39% | +0.20 to +0.59% | 17/24 |
| Five through eight | 65.411 | **+0.68%** | +0.46 to +0.92% | 22/24 |

The [dense tests](tests/test_exact.py) compared 2,671 results to the previous library. The [standalone test](tests/test_kernels.py) checks 96 vector shapes and output types against a single-channel path, including a guard row after the output. Both checks rejected a corrupted value at five rows. The four builds added 12 GPU functions each and kept the machine instructions of the previous 249 functions identical.

An Nsight Systems trace on one rank of the HTTP server recorded all four new sizes. It counted 16,923 calls at five rows, 9,124 at six, 3,233 at seven and 846 at eight. All 48 replies in the traced rotation matched their saved references. Timings above were collected without tracing.

#### Unpacking low-precision weights

The [conversion test](tests/test_unpack.cu) compares all 65,536 packed FP8 pairs and 536,870,912 MXFP4 values against independent formulas. It also checks four deliberately wrong results. Both CUDA 13.0 and 13.2.1 passed on all four Sparks. A separate experiment with newer conversion instructions gave no consistent speed advantage on the whole model.

### Expert verification

On GB10 the decoder can unpack pairs of four-bit expert weights directly. We tried sharing that work over groups of five expert assignments. The extra logic slowed several small batches, so only verification batches with at least 24 rows use the grouped version. Here are the medians of 18 interleaved runs per width. Each run compared selected tokens, final hidden rows, recurrent state and attention data. These timings measure a single target pass over a fixed token sequence.

| Target rows | Original unpack (ms) | Direct unpack (ms) | Direct and grouped (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 29.998 | **29.673** | 29.840 |
| 2 | 35.295 | **35.276** | 35.563 |
| 3 | 39.146 | **39.096** | 39.353 |
| 4 | **42.295** | 42.368 | 42.841 |
| 5 | **45.740** | 45.761 | 46.163 |
| 6 | 48.510 | **48.431** | 49.146 |
| 7 | **51.171** | 51.359 | 51.572 |
| 8 | 54.765 | **54.343** | 55.063 |
| 12 | 82.380 | **82.132** | 82.774 |
| 16 | 76.857 | **76.070** | 76.671 |
| 24 | 101.661 | 100.356 | **99.337** |
| 32 | 126.238 | 125.028 | **122.656** |
| 48 | 174.097 | 172.072 | **166.094** |
| 64 | 218.520 | 214.952 | **206.238** |

With a single token both new versions take the same path. Differences that small are within run-to-run variation.

### Sharing weights within one expert

During verification, several tokens can choose the same expert. The [down projection](cuda/bc_moe_tp4.cuh) now loads and decodes each needed group of weights once for two assignments. If one assignment remains, the whole block switches to a one-row dot product. Previously, two to five input rows went through the expert one assignment at a time. Larger inputs sent pairs through together but repeated the last assignment of every odd-sized group. The single-token path and large prompt kernels are unchanged.

We checked raw FP32 output slots against the previous implementation, including nonconsecutive assignments, positive and negative zeros, sparse inputs, nonfinite values and guard regions. Across all variants the synthetic weight tests compared 2,429,952,000 bytes per Spark and detected all 2,470 planted changes per Spark. A deliberately incorrect arithmetic variant also failed. The public [projection test](tests/test_sparse_down.cu) independently computes expected values and tries every split of 11 assignments.

For the timing check, the model stayed loaded. We ran both versions on each input, switching order and comparing next ID, hidden output, live attention and recurrent state after each pair. All **2,432 pairs** agreed. The prefixes were 128, 6,840, 32,640 and 121,846 tokens. The table shows mean time for a target pass and the change in throughput. Intervals resample adjacent opposite-order trials within each prefix. They describe these inputs and this hardware.

| Rows | Pairs | Before, ms | After, ms | Change | 95% interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 192 | 29.708 | 29.607 | +0.34% | -0.25% to +0.92% |
| 2 | 192 | 33.183 | 32.875 | +0.94% | +0.34% to +1.54% |
| 3 | 192 | 36.166 | 35.602 | +1.58% | +1.03% to +2.15% |
| 4 | 192 | 38.836 | 38.058 | +2.04% | +1.54% to +2.56% |
| 5 | 192 | 42.104 | 40.936 | +2.85% | +2.30% to +3.39% |
| 6 | 192 | 44.115 | 43.548 | +1.30% | +0.76% to +1.82% |
| 7 | 192 | 47.396 | 46.596 | +1.72% | +1.25% to +2.17% |
| 8 | 192 | 49.825 | 48.856 | +1.98% | +1.54% to +2.44% |
| 9 | 112 | 55.363 | 54.761 | +1.10% | +0.43% to +1.80% |
| 11 | 112 | 60.133 | 59.59 | +0.91% | +0.26% to +1.60% |
| 13 | 112 | 65.783 | 65.035 | +1.15% | +0.58% to +1.71% |
| 16 | 112 | 70.697 | 70.016 | +0.97% | +0.48% to +1.47% |
| 24 | 112 | 90.841 | 90.707 | +0.15% | -0.34% to +0.62% |
| 31 | 112 | 109.987 | 108.918 | +0.98% | +0.39% to +1.54% |
| 32 | 112 | 112.346 | 111.255 | +0.98% | +0.63% to +1.34% |
| 64 | 112 | 192.246 | 190.979 | +0.66% | +0.21% to +1.09% |

A separate test tried changing the order in which blocks visit experts. At 32 rows it lost 0.59% inside the model, even though it looked faster in an isolated projection test. The release keeps the original order.

We also tried three variants twice each over 24 prompts, reversing their order on the second pass. All 27,648 output IDs in the 144 measured replies agreed with the saved references. With the new projection, aggregate decode throughput changed by +1.74% (95% interval +1.61% to +1.86%), using the median decode duration per prompt and variant.

#### Timing the same change over HTTP

The [streaming benchmark](tests/serve_bench.py) uses [24 fixed prompts](tests/fresh_prompts.json) with a 192-token output budget. Start a fresh server before **each** command, using the same current client for both builds. We used eight active histories and a 4,096 MiB pool on each Spark. For the first set, run the [previous build](https://github.com/TrickRiggin/bloodchonk/tree/58129d9) first and last, and [the new build](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e) for the two middle passes.

```bash
python3 tests/serve_bench.py --fresh-replies forward > /tmp/bc-before.jsonl
python3 tests/serve_bench.py --fresh-replies forward --reference /tmp/bc-before.jsonl > /tmp/bc-after.jsonl
python3 tests/serve_bench.py --fresh-replies reverse --reference /tmp/bc-before.jsonl > /tmp/bc-after-rev.jsonl
python3 tests/serve_bench.py --fresh-replies reverse --reference /tmp/bc-before.jsonl > /tmp/bc-before-rev.jsonl
```

Each load starts with a 96-token warmup, excluded from timing. The first two pairs of loads showed quite different throughput gains, +0.05% in forward order and +3.14% in reverse order. To measure that variation, we ran all four commands three more times with separate output files, keeping the original reference. In sets two and three we swapped the builds within each pair of commands. The fourth set repeated the first.

All 384 measured responses were cache misses. Every stream and finish reason matched across all 16 loads. All 24 prompts were still generating reasoning at the 192-token cutoff. These are throughput samples. They do not measure time to an answer. Total client time for the 24 prompts averaged **67.973 s before and 67.055 s after**, including prefill. That is +1.37% in aggregate throughput. The 95% paired bootstrap interval resampling both load pairs and prompts was +0.63% to +2.07%. The server's decode time alone fell from 65.439 to 64.521 seconds.

| Pair | First build | Prompts | Previous, s | New, s | Client throughput change |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | Previous | Forward | 67.732 | 67.696 | +0.05% |
| 2 | New | Reverse | 68.859 | 66.760 | +3.14% |
| 3 | New | Forward | 67.729 | 67.953 | -0.33% |
| 4 | Previous | Reverse | 67.930 | 66.731 | +1.80% |
| 5 | New | Forward | 67.799 | 66.721 | +1.62% |
| 6 | Previous | Reverse | 67.893 | 66.846 | +1.57% |
| 7 | Previous | Forward | 67.921 | 66.839 | +1.62% |
| 8 | New | Reverse | 67.924 | 66.896 | +1.54% |

### Skipping zero groups in expert projections

The four-way loader now reorders each expert down matrix and its scales in GPU memory. Groups of 32 neighboring outputs store the same four consecutive input weights together. If every one of those four inputs is zero for the rows being evaluated, a warp can skip that read. The partial sums, scale multiplications, and final sum across ten experts use the same order. The original files and the raw tensor API keep their existing layout.

This table measures one complete target pass in milliseconds, excluding proposal generation. Each width ran eight times per variant in rotating order within one model load. The experiments kept two layouts at once for the comparison. The deployed layout is built in place. The one-row and two-row columns count routed assignments processed together, including repeated assignments to the same expert.

| Rows | Before (ms) | One assignment | One, more unrolling | Two assignments |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 29.595 | 28.589 | 28.626 | 29.067 |
| 2 | 35.474 | 33.939 | 33.997 | 34.064 |
| 3 | 39.179 | 37.510 | 37.198 | 37.482 |
| 4 | 42.754 | 40.388 | 40.421 | 40.205 |
| 5 | 45.754 | 43.844 | 43.669 | 44.325 |
| 6 | 48.763 | 46.839 | 46.522 | 46.392 |
| 7 | 51.257 | 49.424 | 49.244 | 49.091 |
| 8 | 54.164 | 51.268 | 51.639 | 50.707 |

We kept one assignment through five rows and two for larger batches. At width three, this reduced the median from 39.18 to 37.51 ms. At width eight, it fell from 54.16 to 50.71 ms. The final single-token path also avoids the experimental version's extra grouping step. These are component timings. Fresh generation rates include the draft and rejected tokens.

Prompt processing still uses tensor cores. For this separate six-run comparison the new arrangement delivered broadly similar times at long lengths. Exchanging weight words between lanes or sorting intermediate activations cost time at 8,192 and 16,384 rows, so the engine keeps the activations in their original slot order.

| Prompt rows | Original layout (ms) | Reordered (ms) | Reordered with lane exchange (ms) |
| ---: | ---: | ---: | ---: |
| 9 | 66.446 | 64.892 | 64.968 |
| 32 | 97.403 | 94.629 | 95.360 |
| 64 | 123.295 | 122.114 | 121.129 |
| 256 | 201.065 | 198.608 | 198.401 |
| 1,024 | 430.550 | 428.978 | 429.444 |
| 2,048 | 724.534 | 728.536 | 724.594 |
| 4,096 | 1,314.172 | 1,304.634 | 1,324.459 |
| 6,840 | 2,106.462 | 2,092.854 | 2,132.658 |
| 8,192 | 2,475.745 | 2,467.170 | 2,510.421 |
| 16,384 | 4,812.501 | 4,819.470 | 4,903.390 |

The [CPU comparison](tests/test_sparse_down.cu) checks signed zeros, sparse and dense inputs, uneven group lengths, scale bytes 0 through 254, all three kernel variants and the untouched gaps between rows. It found six deliberately injected differences. CUDA memory, synchronization, race and initialization checks were clean. The [differential tests](tests/test_exact.py) also compare every byte of a 748,683,264-byte weight and scale pair against an independent transpose. They check the intermediate activations, FP32 contributions before the weighted sum, the final BF16 values and caller-owned buffer bounds.

The combined build passed 3,442 exact fixtures, 67 state comparisons and 20 active-history tests. A GPU trace of live requests confirmed all three sparse kernel variants ran. Ten initial document questions, ten follow-ups, ten edits and ten retries produced identical streams against the previous reference. The shuffled eight-document sequence retained all 48 hits.

### Skipping zero inputs on short prompts

A follow-up can add just a few tokens. That leaves many experts with one or two assigned rows. On the four-Spark layout, each expert now records one bit per four inputs, using the unused end of the routing workspace. If all rows in a small group have zeros there, the down projection skips that weight load. In the first experiment, more than four assignments made the mask all ones. The current cutoff is eight. Extreme scale bytes above 250 retain the original load because a weight can round to infinity. Multiplying infinity by zero can produce a NaN.

The table gives median milliseconds for a full target pass. Each of five variants ran ten times per width in rotating order in one weight load. Widths below nine use the same arithmetic as a short addition to an existing prompt. These are controlled GPU and network measurements, excluding the restore, model drafting, tokenization and client transport.

| New rows | No mask | Up to 2 rows | Up to 4, check scale first | Up to 4, reload extreme scales | Single row, decide in each warp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40.578 | 40.524 | 40.325 | 39.946 | 40.406 |
| 2 | 45.979 | 44.526 | 45.088 | 44.891 | 45.087 |
| 4 | 52.381 | 50.953 | 50.639 | 51.193 | 52.158 |
| 7 | 59.649 | 57.790 | 58.066 | 57.611 | 58.701 |
| 8 | 61.868 | 60.049 | 58.974 | 59.602 | 60.428 |
| 9 | 63.951 | 62.263 | 62.131 | 61.443 | 61.931 |
| 12 | 68.477 | 65.976 | 64.816 | 65.870 | 67.116 |
| 15 | 73.773 | 70.684 | 69.531 | 70.003 | 71.200 |
| 16 | 75.383 | 71.503 | 71.682 | 71.357 | 72.226 |
| 17 | 77.283 | 73.126 | 73.645 | 72.445 | 74.724 |
| 23 | 82.892 | 79.448 | 79.008 | 78.610 | 80.215 |
| 32 | 94.501 | 89.949 | 89.016 | 88.717 | 91.098 |
| 48 | 108.808 | 103.586 | 102.488 | 102.994 | 105.144 |
| 64 | 119.946 | 114.973 | 114.347 | 113.244 | 116.565 |
| 96 | 143.328 | 138.704 | 136.550 | 136.777 | 141.132 |
| 128 | 154.737 | 150.654 | 149.767 | 149.657 | 152.404 |
| 194 | 196.726 | 190.392 | 189.040 | 189.543 | 190.921 |
| 256 | 199.857 | 192.935 | 191.149 | 193.608 | 194.894 |
| 384 | 239.279 | 235.926 | 234.130 | 236.164 | 236.664 |
| 512 | 277.835 | 275.894 | 273.530 | 274.530 | 276.644 |
| 768 | 353.143 | 350.977 | 348.979 | 352.121 | 353.381 |
| 1023 | 429.422 | 427.684 | 427.530 | 429.634 | 432.010 |

The first version used **up to four rows with a reload for extreme scales**, through 512 new rows. At 17 rows it reduced the median from 77.283 to 72.445 ms. Past 512 the extra work bought less than 1% at either width measured for this variant. The selected kernel stores its bits next to the routing data. The experiment used separate scratch space.

All 1,100 passes matched the control for the selected token, hidden rows, recurrent state, convolution, attention cache and index bytes. [The small GPU test](tests/test_sparse_down.cu) also checks the mask against a CPU calculation, compares the FP32 results with unmasked loads, checks the untouched gaps and deliberately clears the masks in two cases. Both planted errors were caught. CUDA memory, race, initialization and synchronization checks were clean.

The combined build passed 3,451 exact fixtures and five checks against real model layers. A GPU trace confirmed the mask ran on the HTTP path. All 48 streamed responses from 12 sheets matched the saved reference, including reasoning and answer text. A separate test returned to eight chats in shuffled order. All 56 replies matched and all 48 returns reused the cache.

#### Reusing the mask for wider writes

A block working on 128 output channels can use half as many input values per step. Each step reads the [lower or upper half of a mask](cuda/bc_moe.cu) covering 128 inputs. Either half must keep the original weights for extreme scales, where a zero times an infinite weight produces a NaN. The [mask](cuda/bc_moe_tp4.cuh) now covers groups of up to **eight** assignments and runs on prompt batches through 1,023 tokens. A slice that is only 64 columns wide retains the original block shape.

We screened 26 layouts with the model's routing lists and seeded activations. Each GPU checked 29,396,459,520 bytes in 1,944 comparisons. The up projection kept its original layout. We then timed complete prefill on four Sparks with one model load and a fresh history for every pass. These tests isolate the down projection change from the separate FP8 experiment above.

Four methods ran six times apiece per length in rotated order. The last alternative checked extreme scales before loading weights through 512 rows, then switched to a 64-input block without masks for longer batches. The table sums per-length medians in milliseconds. Speedup compares the eight-assignment policy with the original through-512 mask. Intervals resample paired lengths 50,000 times.

| New tokens | Lengths | Previous | Wider, up to 4 | Wider, up to 8 | Alternative | Gain | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9–64 | 12 | 1,002.8 | 965.4 | 961.6 | 979.9 | +4.28% | +3.21% to +5.71% |
| 65–192 | 7 | 1,072.1 | 1,028.4 | 1,023.3 | 1,044.4 | +4.77% | +4.13% to +5.35% |
| 193–384 | 9 | 1,949.8 | 1,883.4 | 1,867.0 | 1,894.4 | +4.43% | +4.13% to +4.75% |
| 385–512 | 3 | 825.7 | 794.8 | 797.6 | 805.9 | +3.52% | +3.19% to +3.69% |
| 513–768 | 7 | 2,264.6 | 2,201.6 | 2,198.8 | 2,261.7 | +2.99% | +2.23% to +3.64% |
| 769–1023 | 5 | 2,015.7 | 1,963.4 | 1,959.1 | 2,005.2 | +2.89% | +2.39% to +3.42% |
| 9–512 | 31 | 4,850.3 | 4,672.0 | 4,649.5 | 4,724.6 | +4.32% | +3.97% to +4.72% |
| 513–1023 | 12 | 4,280.3 | 4,165.1 | 4,157.9 | 4,267.0 | +2.94% | +2.49% to +3.38% |
| 9–1023 | 43 | 9,130.7 | 8,837.1 | 8,807.4 | 8,991.5 | +3.67% | +3.31% to +4.07% |

The new path won at all 43 affected lengths. Extending the group limit from four to eight added 0.34% (0.11–0.57%). All 1,056 passes including the eight-row control agreed on the next ID, last hidden row, live model state and checkpoint data. The [GPU test](tests/test_sparse_down.cu) checks both layouts against an unmasked projection, including sparse groups on both sides of the cutoff. It also checks untouched output gaps. Deliberately reading the lower mask twice instead of the upper half failed both the small test and the full expert comparison.

### Removing extra copies on four ranks

These were separate comparisons inside the running model. Each row reports the median elapsed time in milliseconds across all 52 blocks, including the network exchanges. The first two columns time the target forward pass. The third includes prompt checkpoints and the shifted draft-model rows. The baseline in each column is the corresponding build with that change disabled. Each variant ran eight times per size with the order rotated and reversed. The savings overlap, so use the combined replay above for end-to-end performance.

| Input tokens | Direct latent write, ms | Expert order, ms | Pipelined recurrence, ms |
| ---: | ---: | ---: | ---: |
| 4,096 | 1,291.433 → 1,285.539 | 1,288.732 → 1,269.021 | 1,297.223 → 1,275.858 |
| 6,840 | 2,089.996 → 2,074.323 | 2,084.762 → 2,055.362 | 2,099.177 → 2,064.581 |
| 8,192 | 2,460.355 → 2,438.991 | 2,461.505 → 2,418.946 | 2,453.406 → 2,420.611 |
| 16,384 | 4,794.320 → 4,750.458 | 4,777.526 → 4,706.390 | 4,768.105 → 4,697.973 |

- [TP4 exchange](cuda/bc_fabric.cu) writes the remaining 768 latent columns directly into the other registered send buffer during the shared projection reduction. The reduction still adds the four ranks in order and rounds once.
- [Expert projections](cuda/bc_moe.cu) keep their intermediate activations in expert order from 1,024 rows. The down projection reads them in place and scatters the FP32 results back to the original token and expert slots.
- [Recurrent scan](cuda/bc_gdp.cu) prepares 256 rows ahead in the same launch as the current tile. Two groups of blocks use separate storage. A kernel boundary separates each pair of tiles. Two rows of state share one warp while preserving the 32-lane dot product order.

We compared the next token, live attention and recurrent state and hidden rows against the control on every rank. The first two sweeps covered 288 and 256 forward passes. The 1,120 full prefills in the third sweep also checked every retained checkpoint and the draft-model cache. The scan sweep included the rows immediately before and after tile boundaries.

The [small projections](cuda/bc_dense.cu) used during decode and speculation also write into the send buffer. Eight warps group neighboring channels into contiguous stores. We selected four-byte stores to keep the original FP32 alignment contract. All 1,536 forward passes across the control and three store widths produced matching target IDs and state.

| Target rows | Staged, ms | Direct, ms |
| ---: | ---: | ---: |
| 1 | 27.069 | 26.817 |
| 2 | 31.710 | 31.449 |
| 3 | 35.441 | 35.014 |
| 4 | 37.926 | 37.790 |
| 5 | 41.612 | 41.385 |
| 6 | 44.165 | 43.456 |
| 7 | 46.112 | 45.832 |
| 8 | 48.261 | 48.085 |

Each median covers 48 runs. The table times just the target step. Draft generation, repair and streaming are separate costs. The [buffer tests](tests/test_exact.py) compare all four naturally aligned offsets modulo 16, check the neighboring bytes and exercise the recurrent scratch space without extra padding. The combined GPU build passed 3,506 exact fixtures against the frozen baseline, the real-weight layer tests and the four-rank reduction tests. All 180 kernels outside the four modified families kept the same machine instructions on all four nodes.

### Sending short projections directly

A short FP8 decode can write the output projection into a registered send buffer. Writing individual values there slowed down the first prototype. The [kernel](cuda/bc_dense.cu) now collects 16 adjacent values per row in shared memory and writes two aligned vectors. The dot products and order of the four-way sum stay the same. The receiver writes the result into ordinary device memory. [Slot checks](cuda/bc_fabric.cu) keep pending transfers on the same stream and reject overlapping buffers.

We measured the complete target step on one to eight rows at four prefix lengths. Each combination ran on 24 inputs, with both paths timed twice on the same data. Trials alternated ABBA and BAAB to cancel the effect of going first. The total was 3,072 target passes. Each prefix contributes equally to the combined result. Widths have weights of 31, 103, 170, 134, 90, 54, 20 and 13 from a separate server trace. These timings exclude the draft model, tokenization and HTTP.

| Prefix length | Staged (ms) | Direct (ms) | Estimated speed change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 128 | 36.956 | 36.521 | +1.19% | +0.69% to +1.70% |
| 6,840 | 38.44 | 38.124 | +0.82% | +0.38% to +1.32% |
| 32,640 | 39.067 | 38.741 | +0.84% | +0.44% to +1.22% |
| 121,846 | 40.317 | 40.1 | +0.54% | +0.08% to +1.04% |
| Combined | 38.695 | 38.371 | +0.84% | +0.61% to +1.07% |

For each estimate we resampled 6,000 times, drawing complete repeats within each context and keeping the widths paired. The speed change is the median ratio of weighted step times minus one. Intervals are the 2.5th and 97.5th percentiles. Small changes at an individual length can fall within measurement noise.

Every pair agreed on token IDs, all final hidden rows, convolution and recurrent state, every new attention and index row, and the state after rolling back to a selected row. The [network test](tests/test_fabric.py) also checked 24 pipelined decode reductions on the four machines. All 32 projection comparisons passed under each of Compute Sanitizer's memory, synchronization and race checks. The build added eight GPU functions and retained the normalized instructions of all 222 preexisting kernels.

### Computing the small local projection in the same launch

The shortcut reads the previous block's output. The GDP decay and beta projection (40 columns) or the indexer's keys and weights (136 columns) read the current normalized input. Both inputs are ready at the beginning of a short decode step. Separate blocks in [one GPU launch](cuda/bc_dense.cu) now handle these two jobs. Only the shortcut output crosses the network.

We compared the complete target step with the previous direct-send path. Each of 32 combinations of context length and batch width ran on 12 inputs, once in each order. All 768 pairs matched on token IDs, hidden vectors, recurrent state and newly written attention and index rows. The [kernel checks](tests/test_exact.py) also compare both local projections with separate calls and check guard bytes at four output alignments.

| Prefix tokens | Separate launches, ms | Combined, ms |
| ---: | ---: | ---: |
| 128 | 37.019 | 36.498 |
| 6,840 | 38.667 | 38.020 |
| 32,640 | 39.290 | 38.819 |
| 121,846 | 40.447 | 40.046 |
| Equal mix of contexts | 38.855 | 38.345 |

Using the same observed width mix as the direct-send measurement, target throughput improved **1.33%** (paired bootstrap 95% interval **0.99–1.67%**, resampling both orders together within each context). The test excludes drafting and text streaming. The build replaced the eight shortcut kernels and preserved the normalized instructions of all 222 other kernels.

### Sharing attention rows across heads

[The attention kernel](cuda/bc_attn.cu) loads each group of selected key and value rows into shared memory. A warp can then reuse the same unpacked FP8 values for one, two or four query heads. Each head keeps its own running maximum, denominator and output, and consumes the values in their original order.

Here are elapsed milliseconds for a complete cold prefill on four Sparks. The headings give the heads per warp and key rows per tile. Each number is the median of eight passes with rotating order. Bold marks the chosen schedule. It uses one head through 32 input rows, two through 1,024 and four above that. The two-head path also runs on short extensions of long histories. At 64 input rows with 2,048 active keys in an 8,192-row history, that kernel ran 1.14× as fast as the one-head kernel in isolation.

| Input rows | 1 head, 16 keys | 2 heads, 16 keys | 4 heads, 8 keys | 2 heads, 32 keys |
| ---: | ---: | ---: | ---: | ---: |
| 5 | **42.371** | 43.834 | 41.840 | 42.335 |
| 9 | **60.694** | 59.445 | 59.935 | 59.769 |
| 13 | **65.404** | 66.374 | 66.376 | 65.602 |
| 17 | **72.671** | 70.662 | 71.399 | 72.177 |
| 33 | 89.485 | **90.086** | 90.466 | 89.687 |
| 64 | 112.084 | **112.833** | 112.609 | 112.485 |
| 128 | 148.403 | **148.571** | 148.671 | 148.296 |
| 193 | 189.868 | **191.599** | 189.549 | 189.317 |
| 256 | 190.937 | **191.018** | 190.781 | 191.101 |
| 511 | 275.136 | **274.999** | 274.859 | 274.773 |
| 1,024 | 422.674 | **417.954** | 419.859 | 418.988 |
| 1,536 | 576.820 | 572.808 | **571.490** | 576.295 |
| 2,048 | 711.495 | 705.947 | **704.130** | 719.396 |
| 2,049 | 742.462 | 737.222 | **736.948** | 747.131 |
| 3,073 | 1,039.996 | 1,030.092 | **1,025.288** | 1,040.595 |
| 4,096 | 1,304.996 | 1,276.061 | **1,282.432** | 1,310.106 |
| 6,840 | 2,121.102 | 2,077.975 | **2,066.087** | 2,132.925 |
| 8,192 | 2,488.677 | 2,432.978 | **2,424.923** | 2,511.945 |
| 16,384 | 4,855.319 | 4,738.245 | **4,708.016** | 4,891.702 |

All 608 passes matched the control on the next token, last hidden row, recurrent state, target and draft attention caches, checkpoint locations, saved seeds and saved tensors. The build also passed 3,526 exact GPU fixtures, including nonfinite inputs, empty and partially masked groups, partial head counts and guards around output memory. The memory, synchronization and race checks were clean on the focused attention, shortcut and recurrent tests. All 219 other GPU kernels retained the same machine instructions across the four ranks.

## What was checked

The target is the original model's greedy path with the same precision and weights. Exact comparisons below are against that engine. The independent FP64 and PyTorch checks use numerical tolerances where the formats differ.

### Latest four-Spark build

The [build script](scripts/sparks.sh) compiles the seven CUDA sources in parallel and links their object files in a fixed order, matching the benchmark. The previous single-command build produced identical GPU code but different host code. After rebuilding on all four machines, the Blood executables matched byte for byte. The CUDA libraries matched after excluding linker build IDs and temporary compiler file names.

- All four machines built the [same engine](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e). All 259 unchanged GPU functions matched the [previous release](https://github.com/TrickRiggin/bloodchonk/tree/58129d9) instruction for instruction. The new expert kernel matched the one used in the isolated comparison. A trace of the 48-request rotation on one rank confirmed that the [five through eight row kernels](#five-through-eight-candidate-rows) ran 30,973 times in total and the new expert kernel ran 25,812 times. Every stream matched the reference.
- [Direct comparisons](tests/test_exact.py) passed 5,643 exact fixtures against the original CUDA library. Five real-weight checks passed against PyTorch, with cosine similarity at least 0.9994 where measured, and exact router choices. The fabric and reduction checks passed on all four ranks. The tokenizer matched 39,993 token IDs including edits.
- The state comparisons passed 67 cases at 131,072 positions with FP8 and drafting, and 51 cases each with BF16 plus drafting and FP8 without drafting at 5,000 positions. These include uneven final chunks. Each configuration passed 156 short-system and 50 archived checkpoint cases. A stress test restored [all eight full-window prompts](docs/cache.md#at-the-last-position) without reading any part of the prompt again.
- All five replay workloads passed. The release checks also covered the last eight positions of the longest prompt. Another 848 HTTP requests covered 384 shared headers, 296 first-piece and retry checks, 80 pickup-code requests with 48 in-place corrections, 40 restore and trim requests, and 48 writing revisions and topic changes. All expected streams matched. The [cache guide](docs/cache.md) describes which changes forced a full read.

### First release checks

- The four initial release builds produced matching machine instructions for 175 GPU functions. The compiler reported zero spill stores and loads. Relative to the baseline, 38 matching functions had identical instructions, nine changed, 21 older specializations disappeared and 128 appeared.
- [The independent kernel suite](tests/test_kernels.py) passed 51 checks with planted faults. [The draft test](tests/test_draft.py) exercised 13 cases, including the exact rescore of 1,024 shortlisted logits per rank. Proposal errors can reduce acceptance. The final choice always comes from target verification.
- [Raw GPU differential tests](tests/test_exact.py) passed 2,609 comparisons with a frozen CUDA library, covering awkward dimensions, causal boundaries, invalid slots, nonfinite inputs, exact reductions and large prompt tiles. The independent negative controls rejected single-bit changes.
- [Real-weight tests](tests/test_real_layers.py) passed five layer checks against PyTorch using checkpoint shards 1 and 13. Cosine similarity was at least 0.9994 and all ten router IDs agreed. [Tokenizer tests](tests/test_tokenizer.py) matched 39,993 IDs, including long numbers, punctuation and multilingual text.
- [Ring tests](tests/test_fabric.py) passed 122 comparisons on **each** Spark, including split reductions, index exchange, shortcut projections, partitioned residuals and uneven final rows.
- A separate replay with the original target and **all speculation disabled** matched 5,432 measured token IDs across 20 prompts, plus 384 warmup IDs. This includes the 120-token response at 130,944 input tokens. The baseline replay driver exposes the original fabric initializer, prefill and decode functions and leaves the CUDA library unchanged.
- Full-state comparisons checked the hidden row, recurrent state and live attention keys and values against cold 1,024-row chunks. The FP8 run with speculation passed 67 cases. BF16 with speculation and FP8 with speculation off each passed 51. All five deliberately wrong drafts were rejected and repaired. The prompt lookup tests passed 1,920 cases.
- The [HTTP suite](tests/test_serving.py) checked edits, retries, eviction, streaming and non-streaming equality, invalid requests and recovery. It filled all eight histories to exactly 131,072 tokens, rewound one prompt and confirmed all eight complete histories were still reusable. A CUDA trace on the serving rank recorded 446,301 kernel launches, including both large expert variants and the 256 × 128 dense projection.

### Reloading shared tiles

While testing a two-iteration unroll in the expert projection, we found the compiler could reuse a matrix loaded in the previous iteration. The same shared address held different weights by then. The [tile load](cuda/bc_common.cuh) now explicitly declares that it reads memory.

A [two-iteration test](tests/test_unpack.cu) writes a new pattern to the same tile and compares all 4,096 pairs of BF16 elements. Before the change, CUDA 13.0 and 13.2.1 each returned 2,048 stale pairs on the test GPU. After the change both toolkits passed on all four GPUs and detected the single planted error. Memory, synchronization and race checks were clean. The shipping loops had different unrolling. All 212 GPU functions in the serving library retained identical instructions on the four devices with the release compiler.

### HTTP responsiveness

A separate deployment check found an occasional delay before generation began. The first HTTP implementation waited on one connection from accept through the end of generation. A health check issued during a 4.56 s stream waited 4.56 s. An idle socket also caused a four-second timeout. The revised [HTTP reader](http.blood) handles status requests and incomplete reads on a separate Blood task.

On an isolated four-Spark run through a loopback SSH forward, [the same client test](tests/test_responsiveness.py) completed 111 metadata requests with a 3.65 ms median and 5.47 ms maximum, including checks during a 16K prefill and decode. Two queued chats finished in order and matched their serial answers. A partial POST ending early caused no generation. The eight-history full-context and streaming checks also passed. Queueing behind another generation still adds to a chat's latency.

## Memory and limits

At 131,072 positions the latest build used **76.24 GiB per Spark** with eight active histories after the dispatch rotation and **80.24 GiB** with the extra 4 GiB pool in the 400-chat test. The original engine used 61.61 GiB with one history. These are model process readings from the GPU driver on the same four machines. Cold loading time is excluded from the performance numbers.

The first eight-history test at 131,072 tokens used eight resident histories, 96 recurrent checkpoints per history, and a separate rewind workspace. Each resident history in that build used approximately 2.40 GiB per Spark for attention and recurrent state at this capacity. The rewind workspace adds approximately 1.09 GiB. The model, including the draft index, uses 58.65 GiB per Spark. After the same dispatch tests, `nvidia-smi` reported **89,347 MiB (87.25 GiB)** for the server on each Spark, up from 63,091 MiB (61.61 GiB). This includes weights, caches, work buffers, communication storage and the CUDA runtime.

The original rollout kept one history and 64 checkpoints. With shared scratch and 2,048 MiB of compact storage, the 32-chat test used **89,081 MiB per rank**, down 266 MiB from the earlier eight-history server. The sixth argument of the serve wrapper sets active histories. Its optional seventh argument sets compact storage in MiB per rank and defaults to zero.

The 32-chat build stored a full copy of the replicated attention rows on every rank. The current TP4 layout divides those rows evenly across the four ranks. Each Spark now stores one 14,808,064-byte checkpoint plus 2,145 bytes per prompt token with speculation enabled, less 165 bytes for the missing first shifted row. The corresponding row costs used to be 8,580 and 660 bytes. A second checkpoint costs another 14,808,064 bytes and can be reclaimed when space runs low. Each record rounds up to a whole MiB. The allocator reuses gaps, even when a record needs more than one gap. Actual capacity depends on prompt length and the presence of earlier checkpoints.

The [smaller active histories](docs/cache.md) use about **1.61 GiB each** per Spark at 131,072 positions. In the earlier layout experiment, with eight histories and a 4,096 MiB compact pool, memory after loading fell from 88,586–88,588 to 82,165 MiB per rank. A long chat can use a free part of the compact pool to avoid a transfer between machines. Reclaiming the space for an evicted prompt takes priority. See the [long switch timings](docs/cache.md#switching-between-long-documents) and [shuffled chat test](docs/cache.md#returning-in-a-different-order).

In a separate restore test, we saved two prefixes across the four Sparks, cleared the destination buffers and compared the restored state with an independent prefill. The 16,384-token record occupied 49,951,579 bytes per rank and took about 10 ms to restore. The 131,072-token record occupied 295,957,339 bytes per rank and took about 60 ms. Both used one checkpoint. Each live byte and the next token matched. These figures exclude request handling and response generation.

The model still generates one response at a time. It caches exact prefixes in GPU memory across requests and discards them at shutdown. Decoded rows that would change cold prefill arithmetic are never substituted for prompt rows.

These are measurements on one four-node ring. They do not characterize concurrent throughput, sampled decoding, other checkpoints or the model's full architectural context limit.

## Reproduce

Use the [setup instructions](README.md#run-it). Run the offline commands with the HTTP server stopped. `replay` arguments are output budget, passes, plain-greedy cross-check, dense format, context, fabric port and suite. Only the retry suite retains history between passes. Warmup always requests 96 tokens.

```bash
./scripts/sparks.sh test-kernels
./scripts/sparks.sh fabric-test
./scripts/sparks.sh test-reductions
./scripts/sparks.sh prefill fp8 1 131072
./scripts/sparks.sh state-test fp8 1 131072
./scripts/sparks.sh state-test bf16 1 5000
./scripts/sparks.sh state-test fp8 0 5000
```

The original engine needed a test driver to invoke its existing prefill and decode functions and emit token IDs. The HTTP tests work directly with the original and current servers.

### Check against the original target

[The replay checker](tests/check_replay.py) holds a digest of each original plain greedy sequence. Each digest covers the comma-separated decimal token IDs, starting with the prefill seed. The check includes all repeats, warmups, generation lengths and cache use. It works offline and only needs Python 3.9 or later. It is specific to this checkpoint, tokenization, precision and prompt set.

These commands run the benchmarks and check the results. Insert `tee /tmp/run.log` before the checker to save the timings from one run. Both long commands select the engine’s `long` suite. The checker takes `long` for a 120-token budget and `long128` for a 128-token budget. To reproduce the timing table, take the first six rows from the 128-token run and the final row from the 120-token run.

```bash
set -eo pipefail
./scripts/sparks.sh replay 256 3 1 fp8 131072 29559 standard | python3 tests/check_replay.py standard
./scripts/sparks.sh replay 320 1 1 fp8 131072 29559 work     | python3 tests/check_replay.py work
./scripts/sparks.sh replay 512 1 1 fp8 131072 29559 reuse    | python3 tests/check_replay.py reuse
./scripts/sparks.sh replay 256 3 0 fp8 131072 29559 retry    | python3 tests/check_replay.py retry
./scripts/sparks.sh replay 120 1 0 fp8 131072 29559 long     | python3 tests/check_replay.py long
./scripts/sparks.sh replay 128 1 1 fp8 131072 29559 long     | python3 tests/check_replay.py long128
```

You can also pass a saved rank 0 log as the second argument to the checker.

### Lower-level checks

For the raw GPU and tokenizer comparisons, retain the original binary and shared library in their original directory layout on one Spark. Run the following there, using a Python interpreter with NumPy. Set `OLD` to the directory containing the original executable.

```bash
export LD_LIBRARY_PATH="$PWD/cuda/build:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
python3 tests/test_exact.py "$OLD/cuda/build/libbloodchonk_cuda.so" --full
python3 tests/test_tokenizer.py "$OLD/bloodchonk_bin" "$HOME/model-lab-data/models/nemochonk-tp4/tekken.json"
```

For the real layer comparisons run `python3 tests/test_real_layers.py` on the rank with the original checkpoint, with the same library path, NumPy and PyTorch. The default directory is the one in the setup instructions. Set `NEMOCHONK_DIR` to use a different path.

### Streaming clients

Use the **same current client** for both builds. Run it on rank 0 or forward that host’s loopback port. For timing, start with a fresh server. The default workload repeats three short prompts. Use the first occurrence for fresh writing. The client reports time to each type of text and a digest of the ordered, nonempty stream deltas.

Each of the 22 default requests reaches its token budget while the model is still reasoning. The original server always reported `stop`, even at the budget. The tuned server reports `length` for these requests. The [prefill checker](tests/check_prefill.py) requires the correct label for each build and compares both sets of streams to the same original digests. For requests that finish naturally, the commands below use `--reference` to compare finish reasons, budgets, piece counts and digests directly.

`--isolate-prefill` sends extra short prompts to evict earlier inputs before each prompt-length test. Set `--histories` and `--overflow-mib` to the running server’s values. Look for zero hits on the measured prompt-length requests in the rank 0 log. For the dispatch medians, run `--orders` three times per build, clearing histories between runs. We used unrelated prompts to replace the active sheets. A server restart clears all histories.

```bash
# Original server at 47e7088, FP8 with drafting, one history.
python3 tests/serve_bench.py --isolate-prefill --histories 1 > /tmp/bloodchonk-before.jsonl
python3 tests/check_prefill.py --original-server /tmp/bloodchonk-before.jsonl
python3 tests/serve_bench.py --orders > /tmp/bloodchonk-orders-before.jsonl
python3 tests/serve_bench.py --rotate-orders > /tmp/bloodchonk-eight-before.jsonl

# Tuned server with eight active histories and zero compact storage.
python3 tests/serve_bench.py --rotate-orders 32 --edit-orders > /tmp/bloodchonk-32-before.jsonl

# Restart the tuned server with eight histories and 4,096 MiB per Spark.
python3 tests/serve_bench.py --isolate-prefill --overflow-mib 4096 > /tmp/bloodchonk-after.jsonl
python3 tests/check_prefill.py /tmp/bloodchonk-after.jsonl
python3 tests/serve_bench.py --orders --reference /tmp/bloodchonk-orders-before.jsonl
python3 tests/serve_bench.py --rotate-orders --reference /tmp/bloodchonk-eight-before.jsonl
python3 tests/serve_bench.py --rotate-orders 32 --edit-orders --reference /tmp/bloodchonk-32-before.jsonl
python3 tests/serve_bench.py --pasted-orders 16
python3 tests/test_serving.py --full-context --overflow-mib 4096
python3 tests/test_responsiveness.py
```

**TL;DR** The model reads long prompts faster, and switching between chats usually leaves just the new question to read. Measure how long it takes to start answering separately from when it starts thinking.
