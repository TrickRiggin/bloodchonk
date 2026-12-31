# Keeping chats warm on four Sparks

A cache hit means the server finds an exact token prefix and a usable model checkpoint. The reply still runs through the target model. To see how much of a prompt was reused, check `usage.prompt_tokens_details.cached_tokens` on a nonstreaming response, or `hit` on the server log line.

## Where a prompt lives

1. **Active history.** Each chat has its own attention rows, recurrent checkpoints, opening marker and prior token guesses. A request first looks for the longest usable match. An edit can fork a sibling from a saved checkpoint. A rewind to an earlier question can borrow the full workspace without displacing another history.
2. **Full workspace.** The four-way server keeps a quarter of the configured window in each history and one full window for long requests. At 131,072 positions, a request that fits in 32,768 rows can stay entirely in its own history. This decision includes the output budget. A longer request uses either the shared workspace or a full local window borrowed from free space. Its prompt rows are parked in the original history, divided across the four devices if necessary. The same owner can keep using a materialized window until another long request or rewind needs it.
3. **Compact storage.** Once the active histories fill, an optional pool retains evicted prompts. It keeps each rank’s own recurrent state and one quarter of each replicated attention array. It also keeps a checkpoint before the most recent question when possible. For a document pasted into a user message, a saved position near the end of the document can be more useful than its short system instructions.

**Borrowing spare capacity.** While there is enough contiguous free space, a long chat can keep a second, complete view of its attention rows on every Spark. Each array gets enough rows for the prompt, the requested output and an extra hidden marker, rounded up to a multiple of 4,096. The authoritative parked copy stays available. Compact storage can always reclaim a borrowed window before placing a record. When there is no free space, the shared workspace still handles the same context lengths.

The four ranks make the same placement decisions using the prompt IDs, checkpoint positions and request sequence. A verified opening marker has its own extra row in the active histories. It is regenerated after compact storage restores a prompt. Generated attention rows never substitute for a cold prompt pass.

## Why a few prompt tokens may be reread

A checkpoint records the convolution and recurrent tensors, the final hidden row and a seed when one is available. The attention rows up to that point are already present. Very short final chunks use a different reduction order than a longer prompt. A checkpoint from the first nine positions of a 1,024-row block is therefore eligible only when the request ends at that exact position. This also protects the one-row shift in the draft model.

An exact retry can propose previously verified token IDs to the target. For an edit, the server can also search the previous response after the new continuation has matched at least four tokens. It first asks the neural draft for up to three guesses and requires agreement before extending the proposal with a matching passage. A repeated passage in the current request takes precedence. A disagreement always ends the accepted run at the target’s first different token.

### When an archived document gets one token shorter

The server normally keeps a checkpoint at least 64 tokens before the end of a pasted message. After an older chat has been restored and edited, the checkpoint from the previous request may be the earliest one left. If that edit shortened the message by one token, the checkpoint could now be just 63 tokens from the end. The old rule dropped it. A later edit could require the entire document to be read again.

Compact storage now retains the earliest usable point in that last stride when the usual earlier point is missing. A longer match still wins. On two repeated edits this left just nine new tokens to process. These are individual requests in milliseconds, with the same tokenizer and the same 4,096 MiB compact budget per Spark.

| Prompt tokens | Reused tokens | First text before | First text after | First answer before | First answer after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,845 | 0 → 100,836 | 29,527.6 | 161.1 | 29,825.4 | 462.4 |
| 121,845 | 0 → 121,836 | 35,912.0 | 175.4 | 36,226.4 | 495.1 |

The two input documents were the English and multilingual samples used for [inline edits](../BENCHMARKS.md#editing-text-inside-one-message). We added eight more edits per document and inserted eight unrelated requests before each to force it out of the active histories. The compact hit count rose from 14/16 to 16/16. All 50 measured streams matched, including two that ended at the output limit. Those two used a malformed two-character test code and are excluded from the answer comparison above.

The [small regression test](../tests/test_archive_edits.py) uses a document that goes from 8,193 tokens to 8,192 and back to 8,193 across three visits, each with a different ending. The old version reused 8,129 tokens once and missed on the last edit. The new version reused 8,129 tokens twice. Both builds produced the same three responses. On a fresh server with eight histories and 4,096 MiB of compact storage, run `python3 tests/test_archive_edits.py` through the local port forward.

## What fits

The sizes below apply to one Spark in a four-way run. Memory for weights, communication, work buffers and the active histories is separate from the configured compact pool.

| Component | Bytes per rank |
| --- | ---: |
| Recurrent checkpoint including the hidden row | 14,808,064 |
| Replicated attention and index rows per position, draft enabled | 8,580 |
| Compact record for N tokens, draft enabled | 14,808,064 + 2,145 × N − 165 |
| Compact record for N tokens, draft disabled | 14,808,064 + 1,980 × N |
| Optional second checkpoint | 14,808,064 |

Each allocation rounds up to the next **512 KiB**. With drafting enabled, a 6,840-token prompt needs 42.5 MiB with both checkpoints or 28.5 MiB with one. A 4,096 MiB pool by itself fits 96 or 143 such records, in addition to the active histories. Real lengths and checkpoint choices vary.

## Keeping more conversations under pressure

A positive compact budget lets the pool grow inside the memory already allocated to the active histories. A zero budget disables both compact storage and these loans. The server does not reserve additional GPU memory for a loan.

- Each history has 96 edit checkpoints and a separate slot for the opening marker. Each checkpoint stores its convolution state, recurrent state and hidden row together. An outgoing history can lend up to 64 high slots, or **903.8125 MiB**. Eight histories can supply 7,230.5 MiB on top of the configured budget. Each keeps at least 32 edit slots. The marker and the rewind workspace stay private.
- The allocator first releases optional end checkpoints. If it would still lose a chat, it stages the departing state in idle prefill memory before reusing its slots. Records can span multiple free gaps. Old records lose space in order of last use when even the combined space cannot hold them. A record too large for the pool and the outgoing history's available slots cannot be saved.
- Promotion protects the incoming bytes in scratch while exchanging histories. Adjacent free runs merge. When an active history is used again, it recovers whole free slots next to its retained checkpoints. It can therefore sample edits more densely again. The log reports the selected history's occupied and available slots in `checkpoints`, the bytes reserved for older chats in `compact_bytes` and total space on loan in `lent_bytes`.
- Two consecutive misses at the same distance beyond capacity suggest a repeating scan. When keeping the missed item would displace another complete record, the server can recycle the most recent cold history and skip that save. A rolling signature and length from recently dropped prompts inform *placement only*. Every cache hit still compares actual token IDs and restores a compatible checkpoint.

### The cost of a deep edit

The tradeoff is fewer places to restart when a long document changes. With 32 slots, keeping the usual number of checkpoints near the end crowded out almost all older positions. The server now scales that recent region with the available slots while still prioritizing real turn boundaries.

On a fresh server with eight histories and a **1 MiB** pool, we edited an 8,192-token prompt at 13 positions from 130 through 8,188. We then filled the cache with 512 distinct short prompts, edited a new document, and repeated the original edits. The table counts **unchanged** tokens reread in aggregate across the 13 edits. It excludes the initial open, the changed word and everything after it.

| Test | No loans | Fixed recent region, earlier layout | Current layout |
| --- | ---: | ---: | ---: |
| Before filling the cache | 459 | 459 | 459 |
| New document under pressure | 459 | 10,187 | 2,507 |
| Original document under pressure | 459 | 10,187 | 1,675 |

All 554 requests matched the reference run, including the 512 short inserts. A large pool with room to spare can preserve more edit positions. For a single long document with frequent edits far from the end, disabling compact storage is another option.

### Sixteen conversations in too little space

These measurements used eight active histories, 180 MiB per Spark, the same prompt order and identical response checks. Each stage has 16 requests. The first configuration used least-recently-used replacement after trimming end checkpoints. The second detected scans but could not lend slots. The third includes lending. Times are median milliseconds from request to first nonempty text, including reasoning, and to the first visible answer, after reasoning.

| Visit | Old hits | Scan detection only | With loans | First text before → after | First answer before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | 0 | 0 | 0 | 2,136.05 → 2,080.23 | 3,016.30 → 2,944.61 |
| Follow-up | 0 | 13 | 16 | 2,145.68 → 132.37 | 2,973.54 → 943.31 |
| Edited question | 0 | 13 | 16 | 2,150.16 → 114.13 | 2,903.36 → 843.22 |
| Exact retry | 0 | 13 | 16 | 2,151.21 → 114.70 | 2,905.57 → 310.90 |

All 64 streams in each run matched an independent set of reference replies. The full hit count means each return reused a checkpoint. Some reread the short tail after the last question boundary. The client still verifies the pickup code on every request.

**Regression checks.** The state test fills the free slots, overwrites unused bytes, restores every compact record and recovers every slot. A separate test puts a long edited branch in a newly freed window. The server must reclaim the destination's free checkpoints *before* copying the branch. Doing it afterward can discard the only copy before the prompt is parked. The test compares the edited branch with a clean run on all four ranks.

### Earlier 240 MiB experiment

Before checkpoint loans and the smaller allocation unit, we measured the effect of trimming complete records alone. The following results describe that earlier layout.

A full compact record can hold two checkpoints. One is at the end, the other usually just before the last question. The allocator released optional end checkpoints in order of last use before evicting an entire conversation. If needed, it also saves the incoming prompt with just the earlier checkpoint. If the history or the entire pool is too small for two checkpoints, or there is no usable earlier point, it keeps the end. Restoring a shortened record rereads the missing tail even on a retry. The server compares the full prompt IDs before reusing retry guesses, then the target verifies them.

We forced this situation with **16 dispatch sheets, eight active histories and just 240 MiB of compact storage per Spark**. The old policy fit five more complete records. The new one had room for all eight evicted chats with one checkpoint each. Both runs used the same model, memory limit and prompt order. We asked for a second code on each sheet, replaced the last question, then retried that replacement exactly. Each row below covers 16 requests. Times are client medians in milliseconds.

| Request | Old hits | New hits | Most tokens reread or added, new | First text before | First text after | First answer before | First answer after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 0 | 0 | 6,855 | 2,165.01 | 2,175.18 | 3,047.59 | 3,069.52 |
| Follow-up | 0 | 16 | 31 | 2,174.78 | 141.26 | 3,017.97 | 982.22 |
| Edited question | 0 | 16 | 13 | 2,179.94 | 120.49 | 2,934.72 | 869.75 |
| Exact retry | 0 | 16 | 13 | 2,180.19 | 122.33 | 2,942.46 | 310.35 |

All 64 responses in each run matched a separate reference, including reasoning and answer pieces. The two policies were tested before the later short-prompt optimizations. This round-robin sequence deliberately exceeds the old capacity. A workload that already fits can keep both checkpoints and avoid rereading anything on exact retries.

The [state test](../replay.blood) also splits a record across two gaps, with its first checkpoint and attention rows filling the first gap exactly. It gives back the second gap, retrieves all three chats and checks the final free space. The pressure test, 51 state comparisons and 20 active-history cases passed with a 5,000-token window in all three configurations. Those were FP8 with and without speculation, and BF16 with speculation.

## Switching between long documents

We opened four synthetic dispatch documents on an endpoint with 131,072 positions, eight active histories and a 4,096 MiB compact pool. For each we asked a new question, replaced it, repeated it and continued from the original follow-up. The smaller builds included the edit proposal and free-space allocator. The last run used free space for long attention windows as well. All three runs returned the 20 expected pickup codes. The prompt counts, hits and streamed digests matched.

| Original prompt tokens | New tokens | Full histories | Smaller histories | Smaller with borrowing | First answer text with borrowing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,430 | 17 | 82.3 ms | 82.9 ms | 82.9 ms | 1,023 ms |
| 34,007 | 17 | 86.5 ms | 106.8 ms | 86.3 ms | 1,065 ms |
| 61,155 | 16 | 85.9 ms | 114.2 ms | 83.4 ms | 1,520 ms |
| 115,484 | 17 | 87.4 ms | 145.2 ms | 86.9 ms | 1,838 ms |

The first three timing columns measure the server’s first token on a follow-up. The last column measures the streaming client’s first answer text after reasoning. Each cell is one request. Reading the longest new document took 35.60–35.63 seconds. All three original long histories and their edits could borrow space on this workload. A busy pool may still require the transfer between machines. Forking a new branch can also cost a local copy. On the longest edit the first token took 78.8 ms with borrowing and 69.3 ms with fully allocated histories.

Both smaller builds used 82,165 MiB per rank after startup, saving 6.27 GiB versus the fully allocated version at the same compact budget. A separate randomized check exercised 30,000 placements at six budgets, including 3,276 borrowed windows and 2,532 reclaims, and checked every occupied span against the independent replacement order.

**Regression check.** A short sibling can leave the parent’s full window ready to use again. In a development build this path restored the prompt but missed its hidden opening marker. The state test fills the extra row with a known pattern, overwrites it in the rewind workspace, and checks all attention and index rows at that position after switching back. The test reproduced the defect on all four ranks and passed with the fix, with and without drafting. The 45-request HTTP sequence also matched the original full histories.

## Returning in a different order

Eight documents had prompt lengths 319, 873, 1,181, 2,061, 2,651, 3,344, 4,076 and 5,832. The three active histories and a 181 MiB pool can hold all eight even if the five largest are evicted together. We opened them once, then visited each in reverse order, four shuffled orders and forward order. Each request asked for 12 tokens. Both builds used the same smaller active histories and draft policy.

| 48 repeat requests | Circular allocation | Reuse free space |
| --- | ---: | ---: |
| Full hits | 30 | 48 |
| Prompt tokens reused | 73,360 | 122,022 |
| Median complete request | 118.41 ms | 118.04 ms |
| 95th percentile complete request | 1,768.08 ms | 120.40 ms |
| Total elapsed across requests | 22.261 s | 5.377 s |

The main gain is in the slow requests. All 56 replies matched across both runs. The times cover entire nonstreaming responses, including generation. The percentile uses linear interpolation on the sorted samples. This is a cache stress test with repeated inputs, separate from fresh decode speed.

## Reproduce

Use the [launch instructions](../README.md) and a fresh, dedicated server per test. The commands below assume access to port 8888 on rank 0. Run the server command on the controller. Stop the previous instance between setups.

| Test | Server arguments after `serve` | Client command |
| --- | --- | --- |
| Short and long state transitions | `8888 fp8 1 8192 29557 3 192` | `python3 tests/test_histories.py` |
| Sixteen chats under pressure | `8888 fp8 1 131072 29557 8 180` | `python3 tests/serve_bench.py --rotate-orders 16 --edit-orders` |
| Deep edits under pressure | `8888 fp8 1 131072 29557 8 1` | `python3 tests/test_cache_pressure.py` |
| Eight documents in changing order | `8888 fp8 1 8192 29557 3 181` | `python3 tests/test_rotation.py` |
| Long dispatch sheets | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --long-orders` |

Run `./scripts/sparks.sh state-test fp8 1 5000` on idle GPUs with serving stopped to exercise the low-level state checks. For the deep-edit test, redirect stdout to a JSONL file. Pass `--reference` with that file on the second run to compare complete choices and token counts.

To repeat only the edits immediately after the 16-chat run, use the following command in Bash. Match each client request ID with its server log entry to see how much of the prompt was reused.

```bash
python3 tests/serve_bench.py --rotate-orders 16 --edit-orders --only edit-{1..16}
```

For a paired check, redirect the first client’s standard output to a JSONL file outside the repository. Run the same client against the second build with `--reference` and the file path. The history and shuffled-document tests compare complete nonstreaming choices and token counts. Both dispatch tests check streamed text, reasoning and the expected answers. To record a shuffled-document baseline on an older allocator, add `--baseline` only to the reference run of `tests/test_rotation.py`. This allows partial hit rates while keeping the input and output checks.
