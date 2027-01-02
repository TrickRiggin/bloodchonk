# Keeping chats warm on four Sparks

A cache hit means the server finds an exact token prefix and a usable model checkpoint. The reply still runs through the target model. To see how much of a prompt was reused, check `usage.prompt_tokens_details.cached_tokens` on a nonstreaming response, or `hit` on the server log line.

The [current 400-chat measurements](four-sparks.md#returning-to-400-conversations) use the settings in the README. The earlier experiments below, including the [prior rotation](#four-hundred-conversations), describe individual policies through [the previous release](https://github.com/TrickRiggin/bloodchonk/tree/d162c77).

### Returning to short questions

When a saved question and the opening marker fit into half of a recurrent checkpoint, the server can preserve the inputs that produced those states. To restore an edited question, it can advance the saved boundary through only the matching part. The same representation can restore a full retry without reading the prompt again. Two such records fit in a spare checkpoint slot. Reassigning that slot invalidates both records.

On this model, a record can hold up to 14 question tokens plus the marker. The limit is on this representation, with longer questions or data that packs poorly using the full checkpoints and earlier boundaries below. See [how the lossless record works](four-sparks.md#saving-short-questions-between-visits).

## Where a prompt lives

1. **Active history.** Each chat has its own attention rows, recurrent checkpoints, opening marker and prior token guesses. A request first looks for the longest usable match. An edit can fork a sibling from a saved checkpoint. A rewind to an earlier question can borrow the full workspace without displacing another history.
2. **Full workspace.** The four-way server keeps a quarter of the configured window in each history and one full window for long requests. At 131,072 positions, a request that fits in 32,768 rows can stay entirely in its own history. This decision includes the output budget. A longer request uses either the shared workspace or a full local window borrowed from free space. Its prompt rows are parked in the original history, divided across the four devices if necessary. The same owner can keep using a materialized window until another long request or rewind needs it.
3. **Compact storage.** Once the active histories fill, an optional pool retains evicted prompts. It keeps each rank’s own recurrent state and one quarter of each replicated attention array. It also keeps a checkpoint before the most recent question when possible. For a document pasted into a user message, a saved position near the end of the document can be more useful than its short system instructions.

**Borrowing spare capacity.** While there is enough contiguous free space, a long chat can keep a second, complete view of its attention rows on every Spark. Each array gets enough rows for the prompt, the requested output and an extra hidden marker, rounded up to a multiple of 4,096. The authoritative parked copy stays available. Compact storage can always reclaim a borrowed window before placing a record. When there is no free space, the shared workspace still handles the same context lengths.

The four ranks make the same placement decisions using the prompt IDs, checkpoint positions and request sequence. A verified opening marker has its own checkpoint in each active history. The [archived retry path](#saving-the-start-of-a-reply) can also preserve it. When the marker is missing, the model recomputes it. Generated attention rows never substitute for a cold prompt pass.

## Why a few prompt tokens may be reread

A checkpoint records the convolution and recurrent tensors, the final hidden row and a seed when one is available. The attention rows up to that point are already present. Very short final chunks use a different reduction order than a longer prompt. A checkpoint from a short final chunk ending within the first nine positions of a 1,024-row block is eligible only when the new request ends at that exact position. This also protects the one-row shift in the draft model.

An exact retry can propose previously verified token IDs to the target. For an edit, the server can also search the previous response after the new continuation has matched at least four tokens. It first asks the neural draft for up to three guesses and requires agreement before extending the proposal with a matching passage. A repeated passage in the current request takes precedence. A disagreement always ends the accepted run at the target’s first different token.

### A short system message shared by different questions

A header such as “Write in French.” can end inside the first nine positions. A full prompt of ten or more tokens uses the wide projection there. The server now labels a saved system boundary with this information and, when present, also saves the following user opener. A new question can use the point only if the prompt is wide too. A fork preserves this distinction. The compact pool skips the special early cuts because its optional edit positions do not carry that information.

The state test varies the system boundary from four to nine, with and without the shared opener. It compares the model tensors with a fresh pass after length changes, including a switch to a short prompt. Merely getting the next token right would miss some errors.

The client tested 96 different short instructions, each with four questions. Prompts had 11–27 tokens. The two-token limit allowed the reasoning marker and one visible piece. These times measure the start of reasoning. The client did not wait for an answer. FP8 and speculation were enabled with 8,192 positions, eight histories and 512 MiB per rank. Run each pass on a fresh server.

| Shared prefix | Hits on 288 returns | Median first text | 95th percentile |
| --- | ---: | ---: | ---: |
| Existing checkpoints only | 13 | 106.11 ms | 121.11 ms |
| Also save the system boundary | 288 | 92.07 ms | 104.05 ms |
| Include the following user opener | 288 | 89.66 ms | 101.24 ms |

All 384 streamed pieces matched. The last version was faster on 282 of 288 returns against the first and 239 against the second. The 13 original hits came from an existing checkpoint at position ten. The 96 cold opens took 106.31 and 105.65 ms on the first and last builds.

```sh
python3 tests/serve_bench.py --short-systems > /tmp/bloodchonk-headers.jsonl
python3 tests/serve_bench.py --short-systems --reference /tmp/bloodchonk-headers.jsonl
```

### When an archived document gets one token shorter

The server normally keeps a checkpoint at least 64 tokens before the end of a pasted message. After an older chat has been restored and edited, the checkpoint from the previous request may be the earliest one left. If that edit shortened the message by one token, the checkpoint could now be just 63 tokens from the end. The old rule dropped it. A later edit could require the entire document to be read again.

Compact storage now retains the earliest usable point in that last stride when the usual earlier point is missing. A longer match still wins. On two repeated edits this left just nine new tokens to process. These are individual requests in milliseconds, with the same tokenizer and the same 4,096 MiB compact budget per Spark.

| Prompt tokens | Reused tokens | First text before | First text after | First answer before | First answer after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,845 | 0 → 100,836 | 29,527.6 | 161.1 | 29,825.4 | 462.4 |
| 121,845 | 0 → 121,836 | 35,912.0 | 175.4 | 36,226.4 | 495.1 |

The two input documents were the English and multilingual samples used for [inline edits](../BENCHMARKS.md#editing-text-inside-one-message). We added eight more edits per document and inserted eight unrelated requests before each to force it out of the active histories. The compact hit count rose from 14/16 to 16/16. All 50 measured streams matched, including two that ended at the output limit. Those two used a malformed two-character test code and are excluded from the answer comparison above.

The [small regression test](../tests/test_archive_edits.py) uses a document that goes from 8,193 tokens to 8,192 and back to 8,193 across three visits, each with a different ending. The old version reused 8,129 tokens once and missed on the last edit. The new version reused 8,129 tokens twice. Both builds produced the same three responses. On a fresh server with eight histories and 4,096 MiB of compact storage, run `python3 tests/test_archive_edits.py` through the local port forward.

### Editing a document after it leaves the active histories

A packed record keeps the attention rows for the whole prompt. Earlier checkpoints in a bank can still be useful until another request writes to the same slots. Each reference records a physical bank, slot and version. Reusing a slot, even temporarily for compact storage, changes its version. A stale reference misses. A live one still has to pass the input token comparison through that position.

For a long prompt the server can also store extra checkpoints in unused slots of other banks. It starts when the uncached input exceeds the bank's slot count times the 64-token stride. The extra samples fall halfway between stride boundaries. It distributes them across banks so replacing one chat leaves samples throughout the document. New long documents can take a share when the spare space fills.

Archived documents of at least 16,384 tokens receive some preference for checkpoints more than 2,048 tokens from the end. When a bank is reused, it can skip up to half its slots to preserve these earlier edits. It keeps at least 32 working slots in the standard configuration. These references never prevent a compact record from reclaiming space. The request stages the selected checkpoint and matching attention rows before any exchange that could overwrite them.

**Editing one sheet at a time.** We opened each sheet, changed its length nine times, then returned to the full sheet before moving to the next. Each request supplied a fresh copy of the document. The earlier build used the active bank's standard checkpoints. The new build could also borrow idle slots and recover earlier edits after displacement. All 33 pickup codes were correct and all reasoning and answer digests matched.

| Original length | Tokens read across nine edits | Median first text | Median first answer |
| ---: | ---: | ---: | ---: |
| 115,490 | 11,270 → 934 | 609 → 215 ms | 1.95 → 1.53 s |
| 40,767 | 2,885 → 869 | 293 → 193 ms | 1.28 → 1.11 s |
| 13,644 | 790 → 342 | 151 → 150 ms | 1.03 → 1.04 s |

**Test with intervening conversations.** Each sheet was opened, shortened to nine different lengths, then reopened in full. Eight unrelated short chats separated every pair of requests, for 256 other chats per build. The two builds had eight active histories and a 4,096 MiB compact pool per Spark. The earlier build could restore packed prompts and opening markers. The next build also used surviving edit points. The times below are medians over the shortened versions only.

| Original length | Edits hitting a checkpoint | Tokens reread, total | First streamed text | First answer after reasoning |
| ---: | ---: | ---: | ---: | ---: |
| 115,490 | 0 → 9 | 722,950 → 934 | 25.54 s → 266 ms | 26.88 s → 1.58 s |
| 40,767 | 0 → 9 | 255,109 → 421 | 9.00 s → 175 ms | 9.96 s → 1.09 s |
| 13,644 | 0 → 9 | 85,398 → 310 | 3.12 s → 156 ms | 4.21 s → 1.03 s |
| All three | 0 → 27 | 1,063,457 → 1,665 | 7.82 s → 175 ms | 8.96 s → 1.21 s |

All 33 sheet requests produced the expected pickup codes. The reasoning and answer streams matched the earlier build, including on all three reopenings. The test measures reuse of identical text up to the first edit. A change near the start of a document can still require reading almost all of it again.

### Editing twelve documents in rotation

The earlier build could already restore older edit points, but one new document could overwrite nearly all of them. We alternated among 12 sheets of roughly 21,000 to 35,000 tokens each. After opening all 12, we shortened each sheet, expanded it, made a different edit, and then returned to the original. Both runs used eight active histories and 4,096 MiB of compact storage per Spark. Times are medians across each set of 12 visits. Tokens read are totals.

| Visit | Hits before → after | Tokens read before → after | First text | First answer |
| --- | ---: | ---: | ---: | ---: |
| Open | 0 → 0 | 333,905 → 333,905 | 8.06 → 8.06 s | 9.30 → 9.28 s |
| Shorten | 0 → 12 | 133,607 → 6,631 | 3.24 s → 356 ms | 4.26 → 1.28 s |
| Expand | 0 → 12 | 285,868 → 4,268 | 6.93 s → 304 ms | 8.14 → 1.27 s |
| Change again | 0 → 12 | 207,762 → 4,242 | 4.96 s → 277 ms | 5.83 → 1.22 s |
| Original | 12 → 12 | 0 → 0 | 50 → 48 ms | 314 → 325 ms |

Across the 36 changes, median time to first text fell from **5.00 seconds to 306 ms**. The first answer arrived in **1.26 seconds**, down from 5.85. The server read 15,141 of 627,237 prompt tokens. Returning to the original already worked in both builds. All 60 answer codes, stream lengths and digests of ordered reasoning and answer fragments matched.

An exact truncation can also end after the saved question boundary. Two state tests ended at positions 3,104 and 3,808 with the last question starting at 2,255. Both restored directly at the end of the shortened input. The same test overwrote an older checkpoint at position 2,016 and confirmed that the cache rejected it.

### Saving the start of a reply

A saved opening marker contains the state immediately after the reasoning-start token, including the extra attention rows and the one-row shift of the draft model. It also records the target model's greedy ID for the following token. An exact retry with a complete marker can restore that decision without scoring the entire vocabulary again. A shortened record, a changed prompt or a missing part of the marker cannot use the saved ID. The remaining guesses still go through target verification. The [state check](../replay.blood) spoils the first draft token and compares the restored decision and live state against fresh computation with drafting both enabled and disabled.

With free capacity the compact pool can hold this state in an unreserved gap. An outgoing bank can also lend two slots for a prompt's terminal checkpoint and the post-marker checkpoint. The marker's attention rows fit in unused record padding or a third slot. When the pool has dropped the terminal checkpoint and the remaining slots are scarce, the bank can preserve only the terminal checkpoint. This trades one new marker step for avoiding a reread of the last question in more chats.

In a 16-sheet test on four Sparks, each sheet returned for a follow-up, an edit and a retry. Both builds had eight active histories and a 4,096 MiB pool. Before adding the marker to unreserved gaps, all 16 retries regenerated it. Afterward all 16 reused it. Median time to first streamed text fell from 39.7 to 11.5 ms and time to first answer from 236.4 to 206.6 ms. All 64 complete streams matched. This test had room to spare and does not predict the hit rate of a full archive.

#### Measuring time to the first piece

Eight active sheets were retried in a shuffled order for 32 rounds. Each retry asked for the hidden marker and one visible piece. With the saved ID, median time from the client request to that piece fell from **7.70 to 5.89 ms**. The 95th percentile fell from 8.75 to 6.85 ms. All 256 pieces matched the first piece of their original streams.

The test also opens eight more sheets and checks complete answers on all 16. This distinguishes active retries from returns under memory pressure. All 296 streams agreed across the two builds. For the eight complete active retries the median time to the end was 246.42 and 246.37 ms respectively. This optimization helps first text. It does little for full reply time.

```sh
python3 tests/serve_bench.py --retry-starts > /tmp/bloodchonk-starts.jsonl
python3 tests/serve_bench.py --retry-starts --reference /tmp/bloodchonk-starts.jsonl
```

## What fits

The sizes below apply to one Spark in a four-way run. Memory for weights, communication, work buffers and the active histories is separate from the configured compact pool.

| Component | Bytes per rank |
| --- | ---: |
| Recurrent checkpoint including the hidden row | 14,808,064 |
| Replicated attention and index rows per position, draft enabled | 8,580 |
| Compact record for N tokens, draft enabled | 14,808,064 + 2,145 × N − 165 |
| Compact record for N tokens, draft disabled | 14,808,064 + 1,980 × N |
| Optional second checkpoint | 14,808,064 |

Each compact record rounds up to a **256 KiB** boundary. With drafting enabled, a 6,840-token prompt needs 42.25 MiB with both checkpoints or 28.25 MiB with one. A 4,096 MiB pool by itself fits 96 or 144 such records, in addition to the active histories. Real lengths and checkpoint choices vary.

## Keeping more conversations under pressure

A positive compact budget lets the pool grow inside the memory already allocated to the active histories. A zero budget disables both compact storage and these loans. The server does not reserve additional GPU memory for a loan.

- Each history has 96 edit checkpoints and a separate slot for the opening marker. Each checkpoint stores its convolution state, recurrent state and hidden row together. An outgoing history can lend up to 64 high slots, or **903.8125 MiB**. Eight histories can supply 7,230.5 MiB on top of the configured budget. Each keeps at least 32 edit slots. The marker and the rewind workspace stay private.
- The allocator first releases optional end checkpoints. If it would still lose a chat, it stages the departing state in idle prefill memory before reusing its slots. Records can span multiple free gaps. Old records lose space in order of last use when even the combined space cannot hold them. A record too large for the pool and the outgoing history's available slots cannot be saved.
- Promotion protects the incoming bytes in scratch while exchanging histories. Adjacent free runs merge. When an active history is used again, it recovers whole free slots next to its retained checkpoints. It can therefore sample edits more densely again. The log reports the selected history's occupied and available slots in `checkpoints`, the bytes reserved for older chats in `compact_bytes` and total space on loan in `lent_bytes`.
- Two consecutive misses at the same distance beyond capacity suggest a repeating scan. When keeping the missed item would displace another complete record, the server can recycle the most recent cold history and skip that save. A rolling signature and length from recently dropped prompts inform *placement only*. Every cache hit still compares actual token IDs and restores a compatible checkpoint.

### The cost of a deep edit

The tradeoff is fewer places to restart when a long document changes. With 32 slots, keeping the usual number of checkpoints near the end crowded out almost all older positions. The server now scales that recent region with the available slots while still prioritizing real turn boundaries.

On a fresh server with eight histories and a **1 MiB** pool, we edited an 8,192-token prompt at 13 positions from 130 through 8,188. We then filled the cache with 512 distinct short prompts, edited a new document, and repeated the original edits. The table counts **unchanged** tokens reread in aggregate across the 13 edits. It excludes the initial open, the changed word and everything after it.

| Test | No loans | Fixed recent region | Adaptive spacing | With spare edit points |
| --- | ---: | ---: | ---: | ---: |
| Before filling the cache | 459 | 459 | 459 | 299 |
| New document under pressure | 459 | 10,187 | 2,507 | 1,227 |
| Original document under pressure | 459 | 10,187 | 1,675 | 1,291 |

All 554 requests matched the reference run, including the 512 short inserts. A large pool with room to spare can preserve more edit positions. For a single long document with frequent edits far from the end, disabling compact storage is another option.

### Sixteen conversations in too little space

These measurements used eight active histories, 180 MiB per Spark, the same prompt order and identical response checks. Each stage has 16 requests. The first configuration used least-recently-used replacement after trimming end checkpoints. The second detected scans but could not lend slots. The third includes lending. This first comparison predates the saved opening marker in compact storage. Times are median milliseconds from request to first nonempty text, including reasoning, and to the first visible answer, after reasoning.

| Visit | Old hits | Scan detection only | With loans | First text before → after | First answer before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | 0 | 0 | 0 | 2,136.05 → 2,080.23 | 3,016.30 → 2,944.61 |
| Follow-up | 0 | 13 | 16 | 2,145.68 → 132.37 | 2,973.54 → 943.31 |
| Edited question | 0 | 13 | 16 | 2,150.16 → 114.13 | 2,903.36 → 843.22 |
| Exact retry | 0 | 13 | 16 | 2,151.21 → 114.70 | 2,905.57 → 310.90 |

All 64 streams in each run matched an independent set of reference replies. The full hit count means each return reused a checkpoint. Some reread the short tail after the last question boundary. The client still verifies the pickup code on every request.

In the same 180 MiB test with saved checkpoints in the unoccupied slots, all 16 retries restored the complete prompt and opening marker. The previous version reread 208 tokens across those retries. All 64 reasoning and answer streams matched.

| Visit | First text with loans | First text with saved markers | First answer with loans | First answer with saved markers |
| --- | ---: | ---: | ---: | ---: |
| Open | 2,080.23 | 2,086.32 | 2,944.61 | 2,944.99 |
| Follow-up | 132.37 | 133.81 | 943.31 | 948.38 |
| Edited question | 114.13 | 115.06 | 843.22 | 839.77 |
| Exact retry | 114.70 | 10.99 | 310.90 | 209.72 |

The change mostly benefits retries. A follow-up or a different question still needs a fresh answer. The test includes other engine changes between these builds. The [larger 4,096 MiB comparison](#saving-the-start-of-a-reply) isolates the marker in a free gap.

**Regression checks.** The state test fills the free slots, overwrites unused bytes, restores every compact record and recovers every slot. A separate test puts a long edited branch in a newly freed window. The server must reclaim the destination's free checkpoints *before* copying the branch. Doing it afterward can discard the only copy before the prompt is parked. The test compares the edited branch with a clean run on all four ranks.

The marker checks cover free gaps, borrowed windows, unused padding and one-, two- and three-slot backups. Each runs with drafting on and off. To check that the tests can distinguish a bad restore, we deliberately skipped the version check separately on the single-slot and third-slot paths. Both attempts reused a stale checkpoint. A third change copied the wrong attention row while moving the record. The first token still matched, but the stored bytes differed. The tests rejected all three.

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

## Returning to a revised sheet

### Correcting a pickup code inside an archived list

The client opened 16 sheets, then changed one code in every sheet in three rounds, asking for the new value each time. In the final round it retried the previous request. Both versions used eight histories, 8,192 positions and 180 MiB per Spark. The first run already saved the first generated ID on an active retry.

| Visit | Hits out of 16, before → after | New tokens, before → after | First text, ms | First answer, ms |
| --- | ---: | ---: | ---: | ---: |
| Open | 0 → 0 | 109,431 → 109,431 | 2,029.73 → 2,024.83 | 2,896.97 → 2,889.16 |
| Change rows 151–154 | 0 → 16 | 109,437 → 3,302 | 2,025.69 → 230.68 | 2,848.72 → 951.47 |
| Change rows 111–136 | 0 → 16 | 109,436 → 25,596 | 2,025.36 → 712.05 | 2,910.72 → 1,442.91 |
| Change rows 25–91 | 0 → 8 | 109,441 → 87,681 | 2,031.07 → 1,808.25 | 2,915.84 → 2,606.93 |
| Retry | 16 → 16 | 208 → 169 | 110.68 → 111.59 | 311.97 → 311.99 |

Row numbers start at zero. Across the **48 corrections**, prompt work fell from 328,314 to **116,579 tokens**. Median time to the first text fell from 2,027.61 to 712.05 ms. Time to the first answer fell from 2,896.50 to 1,442.91 ms. Eight edits in the body required a full read. All 80 replies, including their reasoning, matched the reference. The client also checked the requested pickup codes.

An unchanged sheet can behave differently from the same sheet after three edits. In the [retry test](#measuring-time-to-the-first-piece), the new allocation preserved **16 of 16** archived opening markers at this budget, up from zero. Those 16 retries needed no new prompt rows, down from 208. Median first text went from 110.90 to **9.78 ms**, first answer from 323.02 to 211.04 ms and completion from 350.28 to 246.24 ms. All 296 replies, including the short starts, matched. The retry row in the table above shows the cost when repeated edits left no saved markers.

Reproduce on a fresh server per sequence. Run the first command on the reference build, restart on the other build and repeat with the same client and the saved file.

```sh
python3 tests/serve_bench.py --amend-orders > /tmp/bloodchonk-amend.jsonl
python3 tests/serve_bench.py --amend-orders --reference /tmp/bloodchonk-amend.jsonl
```

### Keeping useful points across more than one restore

A compact record owns its packed rows. References to other checkpoints are optional. They name a particular slot and its write version. Opening a compact record now carries surviving references back to the active chat. A second eviction can preserve them again. The next lookup drops overwritten positions, and an edit drops everything that followed its chosen restart point. A live address alone is never sufficient. The prompt IDs have to match too.

On a fresh prompt that fits comfortably, the allocator leaves room for the next full retry and any earlier retry copies in the same bank. It also limits borrowing from the high half of other banks when a checkpoint every two strides would fit locally. An input longer than one prefill chunk still gets priority over spare points from shorter prompts. Shorter prompts share the available edit slots across the archived chats. This changes which intermediate states survive within the existing allocation.

In the [state test](../replay.blood), a 4,705-token document leaves three active histories twice. Both times, after bringing back the original, a shortened copy uses an earlier checkpoint. On the last visit the test retires the slot without changing its data. Even though the token prediction would still agree, using that stale reference fails the test. Removing the earlier points during the second eviction also fails.

### Shortening a restored sheet

Eight sheets left the active histories, returned unmodified, then each lost a section from the end twice. The question changed to ask about a retained order each time. Both builds used 8,192 positions, eight active histories and 512 MiB of compact space per rank. The control included the new allocation policy but discarded the original edit points when reopening a saved sheet.

| Visit | Hits out of 8 | New tokens in all eight | Median first text, ms | Median first answer, ms |
| --- | ---: | ---: | ---: | ---: |
| Reopen | 8 → 8 | 0 → 0 | 9.88 → 9.80 | 209.80 → 217.26 |
| First trim | 0 → 8 | 43,574 → 886 | 1,672.78 → 175.66 | 2,551.43 → 938.92 |
| Second trim | 8 → 8 | 478 → 542 | 159.38 → 170.78 | 896.44 → 896.51 |

The second round read 64 extra tokens. Across all 16 trims, the saved references reduced prompt work by **96.8%**, from 44,052 to 1,428 tokens. All 40 responses matched, including the eight short requests used to force turnover. Run each command against a fresh instance of the corresponding build.

```sh
python3 tests/serve_bench.py --restore-orders > /tmp/bloodchonk-restore.jsonl
python3 tests/serve_bench.py --restore-orders --reference /tmp/bloodchonk-restore.jsonl
```

### Simulated edit traffic

These are token counts from the Blood cache code with a simulated memory backend. The backend tags each write and checks restored rows and positions. This lets us examine more request sequences than the timed four-Spark runs. It does not measure GPU time or answer quality.

The mixed trace varied document length, edit position, order of return and memory pressure. It included 1–144 simultaneous histories and 24,808 return visits. Across those visits, rereading fell from **116,809,583 to 89,417,537 tokens**. The new policy saved work on 4,956 visits and read more on 402. Within that trace, shortening a sheet with at most eight chats active went from 47 complete misses to seven in 154 attempts.

In a separate set of nine rounds of edits to roughly 6,840-token sheets, the tradeoff was clearest when the same few active chats were repeatedly changed a little earlier in the message. A suffix starting 513–2,312 tokens from the end cost an extra 47 tokens per active edit on average. The same pattern across more chats was substantially cheaper.

| Edit position | Chats | Returns | Reread before | Reread after | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Across the sheet | 1–8 | 162 | 862,255 | 611,695 | −29.06% |
| Across the sheet | 12–144 | 3,807 | 26,037,333 | 23,440,341 | −9.97% |
| Near the end | 1–8 | 162 | 19,340 | 14,831 | −23.31% |
| Near the end | 12–144 | 3,807 | 26,037,333 | 15,838,946 | −39.17% |
| 513–2,312 from the end | 1–8 | 162 | 139,343 | 147,023 | +5.51% |
| 513–2,312 from the end | 12–144 | 3,807 | 26,037,333 | 19,758,101 | −24.12% |

A second, independently generated trace randomly mixed appends, trims, revisions, restores and retries across 4–191 chats, with 33,096 return visits. The policy was fixed before this trace ran. Token rereads fell **3.09%** overall, from 122,813,649 to 119,019,611. Complete misses fell from 13,224 to 12,342. Rereads declined for all nine tested chat counts, from a 20.32% reduction at eight chats to 0.58% at 191. Appends and repeat requests each had one additional complete miss. Opening markers were available on 1,576 of 6,578 repeats, up from 1,429.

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
| Nine trims per document | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --trim-orders` |
| Same edits after displacement | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --trim-orders --between-visits` |
| Twelve competing sheets | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --alternate-orders` |
| Long dispatch sheets | `8888 fp8 1 131072 29557 8 4096` | `python3 tests/serve_bench.py --long-orders` |

Run `./scripts/sparks.sh state-test fp8 1 5000` on idle GPUs with serving stopped to exercise the low-level state checks. For the deep-edit test, redirect stdout to a JSONL file. Pass `--reference` with that file on the second run to compare complete choices and token counts.

To repeat only the edits immediately after the 16-chat run, use the following command in Bash. Match each client request ID with its server log entry to see how much of the prompt was reused.

```bash
python3 tests/serve_bench.py --rotate-orders 16 --edit-orders --only edit-{1..16}
```

For a paired check, redirect the first client’s standard output to a JSONL file outside the repository. Run the same client against the second build with `--reference` and the file path. The history and shuffled-document tests compare complete nonstreaming choices and token counts. Both dispatch tests check streamed text, reasoning and the expected answers. To record a shuffled-document baseline on an older allocator, add `--baseline` only to the reference run of `tests/test_rotation.py`. This allows partial hit rates while keeping the input and output checks.

## Four hundred conversations

This section records the earlier experiment before compact question records. The [new run](four-sparks.md#returning-to-400-conversations) uses the same four stages.

We opened 400 different dispatch sheets, asked a second question about each one, then replaced that question and asked about a different order. The last pass repeated the edited prompts exactly. That makes **1,600 requests**, sent one at a time. Each opening prompt held 156 orders and 6,827–7,011 tokens. Each response had to contain only the expected six-letter pickup code in the answer field.

### What changed under pressure

Both 400-chat servers kept eight active histories at a 131,072-token limit and reserved **4 GiB per Spark** for older conversations. The tuned engine also borrowed unused checkpoint slots inside the memory it had already allocated. The earlier engine lost the next chat it needed on each pass. In the tuned run, all 800 changed questions reused part of the prompt. An exact retry can still require a few tokens of prefill if its terminal snapshot has been released.

The changed questions shared **5,532,392 of 5,550,384 input tokens** (99.68%). The most space on loan at any one time was 7,032.79 MiB per Spark. The compact records occupied up to 11,126.00 MiB per Spark. Longer documents and deeper edits change how much fits.

### First text and first answer

All times below are **milliseconds from the streaming client**. Each row shows medians, with the 95th percentile of the tuned answer start in the last column. First text can be reasoning. First answer measures when the pickup code starts appearing.

| Chats | Pass | Earlier first text | Tuned first text | Earlier first answer | Tuned first answer | Tuned answer p95 |
|---:|---|---:|---:|---:|---:|---:|
| 100 | Open | 2,322.5 | 2,026.7 | 3,219.8 | 2,869.5 | 2,957.5 |
| 100 | Follow-up | 2,337.3 | 119.8 | 3,222.5 | 936.1 | 1,546.3 |
| 100 | Edit | 2,328.5 | 111.6 | 3,211.9 | 788.4 | 1,350.5 |
| 100 | Retry | – | 8.8 | – | 207.2 | 326.9 |
| 144 | Open | 2,162.4 | 2,025.4 | 3,039.6 | 2,866.3 | 2,952.8 |
| 144 | Follow-up | 2,167.1 | 119.3 | 3,016.3 | 932.0 | 1,555.4 |
| 144 | Edit | 2,164.0 | 110.0 | 3,019.7 | 785.5 | 1,285.8 |
| 144 | Retry | – | 9.5 | – | 208.9 | 361.0 |
| 400 | Open | 2,198.4 | 2,059.3 | 3,073.5 | 2,888.9 | 3,105.2 |
| 400 | Follow-up | 2,204.6 | 128.0 | 3,078.1 | 948.4 | 1,490.4 |
| 400 | Edit | 2,201.3 | 109.7 | 3,066.8 | 799.2 | 1,395.1 |
| 400 | Retry | – | 42.2 | – | 284.4 | 428.9 |

The earlier runs each had three passes. They missed every returning chat. We checked the tuned retry pass against each earlier edit. A dash means there was no timed earlier retry. A full hit below means zero prompt rows were read. The last column counts hits that also restored the state after the reasoning marker.

| Chats | Pass | Hits | Tokens reused | New tokens in pass | Most new in one request | Full hits | Marker hits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | Follow-up | 100 | 99.747% | 1,737 | 18 | 0 | 0 |
| 100 | Edit | 100 | 99.810% | 1,300 | 13 | 0 | 0 |
| 100 | Retry | 100 | 100.000% | 0 | 0 | 100 | 100 |
| 144 | Follow-up | 144 | 99.704% | 2,921 | 31 | 0 | 0 |
| 144 | Edit | 144 | 99.810% | 1,872 | 13 | 0 | 0 |
| 144 | Retry | 144 | 99.967% | 325 | 13 | 119 | 119 |
| 400 | Follow-up | 400 | 99.546% | 12,586 | 33 | 0 | 0 |
| 400 | Edit | 400 | 99.805% | 5,406 | 14 | 0 | 0 |
| 400 | Retry | 400 | 99.910% | 2,502 | 14 | 221 | 0 |

Every one of the **2,576 tuned requests** matched the expected answer and earlier stream, including the reasoning pieces, generated length and finish reason. All three runs used FP8, four ranks, drafting enabled and the model's default reasoning setting. The earlier 100-chat run used [eight active histories](https://github.com/TrickRiggin/bloodchonk/commit/a778534) with no compact pool. The 144-chat and 400-chat references used the earlier [full-record](https://github.com/TrickRiggin/bloodchonk/commit/70eb333) and [optional terminal](https://github.com/TrickRiggin/bloodchonk/commit/fdbe350) policies respectively, each with the same 4 GiB per Spark as the tuned run. These comparisons include changes to prefill and decode. Compare rows **within** a chat count.

Run one size at a time on a fresh server. The second command below repeats only the edited questions.

```sh
python3 tests/serve_bench.py --rotate-orders 400 --edit-orders > /tmp/sheets.jsonl
python3 tests/serve_bench.py --rotate-orders 400 --edit-orders --reference /tmp/sheets.jsonl \
  --only $(seq -f 'edit-%.0f' 1 400)
```

### At the last position

With a full 131,072-token input, the model can return its first prediction but has no room to process a hidden opening marker. One stress test exposed a missed opportunity. After enough history turnover the previous build could return to a complete prompt and still reread its last eight tokens. A saved edit boundary was intact, but the exact end state was missing.

The [updated engine](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e) can keep the end state in a single free checkpoint. If there is no spare slot, it can still refer to the existing end state while that slot’s version matches. An overwrite or a loan invalidates the reference. The edit boundary remains usable even after that happens. This uses the existing allocation.

The [server test](../tests/test_serving.py) filled eight distinct branches to the context limit, pushed one out, and rotated through all eight again. All eight came from compact storage. Each reused **131,072 of 131,072 tokens** and returned the same single prediction. The calls took 79.4–85.9 ms at the client. A separate [state test](../replay.blood) checks the version guard after a deliberate overwrite. Full reuse depends on the saved slot still being available.

### Repeatability of exact retries

We ran all three rotations before and after the full-window fix and the final expert change. All 2,576 responses matched between builds. This table isolates the final pass of each rotation, repeating the last question without changes. Each cell gives the [previous build](https://github.com/TrickRiggin/bloodchonk/tree/aaaba57) and the [updated build](https://github.com/TrickRiggin/bloodchonk/tree/9861d5e) in that order. The timing columns are medians from separate runs. Small differences include normal run variation.

| Chats | Skipped all prompt work | Most tokens reread | First text | First answer |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 100 → 100 | 0 → 0 | 9.4 → 8.8 ms | 207.5 → 207.2 ms |
| 144 | 119 → 119 | 13 → 13 | 10.0 → 9.5 ms | 212.1 → 208.9 ms |
| 400 | 220 → 221 | 14 → 14 | 42.2 → 42.2 ms | 287.3 → 284.4 ms |

### Doubling the compact pool

This is a separate comparison on [the same build before the final expert change](https://github.com/TrickRiggin/bloodchonk/tree/58129d9). Each budget started with an empty server. We used eight active histories and the same 400 synthetic chats in the same order. We changed only the compact pool from 4,096 to 8,192 MiB per Spark. All 1,600 streamed replies matched between the two runs. The memory row is the total reported for the model process, including the pool.

| Measure | 4 GiB pool | 8 GiB pool |
| --- | ---: | ---: |
| Process memory per Spark | 80.24 GiB | 84.24 GiB |
| Exact retries skipping prefill | 221 of 400 | 400 of 400 |
| Exact retries with opening marker | 0 of 400 | 0 of 400 |
| Follow-up, tokens reread over 400 requests | 12,586 | 12,037 |
| Follow-up, first text, median / p95 | 127.4 ms / 132.3 ms | 129.0 ms / 134.8 ms |
| Follow-up, first answer, median / p95 | 962.9 ms / 1,511.3 ms | 967.3 ms / 1,509.1 ms |
| Edit, tokens reread over 400 requests | 5,406 | 5,406 |
| Edit, first text, median / p95 | 109.6 ms / 114.6 ms | 111.2 ms / 116.1 ms |
| Edit, first answer, median / p95 | 814.4 ms / 1,406.6 ms | 823.8 ms / 1,419.1 ms |
| Exact retry, tokens reread over 400 requests | 2,502 | 0 |
| Exact retry, first text, median / p95 | 42.2 ms / 113.8 ms | 41.3 ms / 42.9 ms |
| Exact retry, first answer, median / p95 | 286.1 ms / 429.3 ms | 241.3 ms / 389.0 ms |

This was a single run at each budget. Both budgets reused earlier work for all 800 follow-ups and edits. With 4 GiB, the 179 partial retries read at most 14 tokens each. Going to 8 GiB helped the slowest retries. Their 95th percentile for first text fell from 113.8 ms to 42.9 ms.

**TL;DR** Start with 4 GiB per Spark for older chats. Doubling that space helped when repeating hundreds of identical questions, but it didn’t shorten the typical wait for an answer to a new or edited question.
