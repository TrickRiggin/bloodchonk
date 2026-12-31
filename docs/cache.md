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

## What fits

The sizes below apply to one Spark in a four-way run. Memory for weights, communication, work buffers and the active histories is separate from the configured compact pool.

| Component | Bytes per rank |
| --- | ---: |
| Recurrent checkpoint including the hidden row | 14,808,064 |
| Replicated attention and index rows per position, draft enabled | 8,580 |
| Compact record for N tokens, draft enabled | 14,808,064 + 2,145 × N − 165 |
| Compact record for N tokens, draft disabled | 14,808,064 + 1,980 × N |
| Optional earlier checkpoint | 14,808,064 |

Each record rounds up to the next MiB. A 6,840-token document with both checkpoints and speculation uses 43 MiB. A 4,096 MiB pool fits 95 such documents in addition to the active histories. The actual count depends on their lengths and available checkpoints. If the final checkpoint and attention rows alone exceed the pool, that prompt is dropped on eviction.

On promotion the allocator returns the winning record’s space to the free list and joins adjacent gaps. It can split a record across several gaps. Only when their combined space is insufficient does it reclaim a least recently used record. The idle prefill workspace protects the promoted bytes during this exchange.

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
| Eight documents in changing order | `8888 fp8 1 8192 29557 3 181` | `python3 tests/test_rotation.py` |
| Long dispatch sheets | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --long-orders` |

For a paired check, redirect the first client’s standard output to a JSONL file outside the repository. Run the same client against the second build with `--reference` and the file path. The first two tests compare complete nonstreaming choices and token counts. The dispatch test checks streamed text, reasoning and the expected answers. To record a rotation baseline on an older allocator, add `--baseline` only on the reference run. This allows partial hit rates while keeping the input and output checks.
