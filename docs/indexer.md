# Exact key selection during long prefill

A sparse attention row needs the same 2,048 key IDs in the same order as the original engine. That order matters because the subsequent softmax accumulates values in sequence. The [engine](../engine.blood) only consumes IDs and valid counts. Both existing [score APIs](../cuda/bc_attn.cu) still produce the full FP32 score rectangle, including future positions.

The [new route](../cuda/bc_index_bounds.cuh) first bounds each score, then runs the original FP32 scoring code on the keys that could still win. The integer matrix products on the first pass never enter the attention sum. This page explains why the first pass may keep too many keys but cannot discard a winner.

## Bounding one dot product

A finite E4M3 operand is an integer multiple of 1/512 in the range from −448 through 448. For each operand `x`, form

```text
r = round_to_nearest_even(64 x)
a = floor((r + 128) / 256)
b = r − 256 a
x' = r / 64 = 4 a + b / 64
```

Here `a` ranges from −112 to 112 and `b` from −128 to 127. Both fit in signed bytes. Measure the sum of absolute reconstruction errors `E(x) = Σ |x − x'|` for each 128-element vector. It is at most 1, and computing it in units of 1/512 is exact. Since both original and rounded magnitudes are at most 448,

```text
|q ⋅ k − q' ⋅ k'| ≤ 448 (E(q) + E(k)).
```

Three [integer matrix products](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k32) give the leading terms. Subscripts indicate which vector contributed the digits.

```text
center = 16 (a_q ⋅ a_k) + (a_q ⋅ b_k + b_q ⋅ a_k) / 16
```

The omitted term is `(b_q ⋅ b_k) / 4096`. Each low digit divided by 64 has magnitude at most 2. A bound for the omitted term is therefore `2 min(Σ |b_q / 64|, Σ |b_k / 64|)`. All partial integer sums fit in 32 bits and are representable in FP32. Even the two cross products together have magnitude at most `2 × 128³ = 4,194,304`.

### Covering floating-point rounding

The comparison is against the engine's original reduction, including its roundoff. With [round-to-nearest FP32 and fused multiply-add](https://docs.nvidia.com/cuda/floating-point/index.html), the product of two finite E4M3 values is exact. Each term in the original dot sees at most three further fused operations within a group of four and five rounded tree additions. With `u = 2⁻²⁴` the absolute error is bounded by

```text
((1 + u)^8 − 1) × 128 × 448² < 12.251.
```

All nonzero intermediate sums here are normal. The center and its endpoints stay below 2²⁵ in magnitude. The center has one rounded addition and each endpoint has one, each costing at most 1. The error terms are exactly representable multiples of 1/32. A cushion of **16** covers these rounding errors and the original dot's rounding error together.

## Keeping the winners

1. Add the two error bounds and the 16-unit cushion. Apply ReLU to both endpoints, reversing which endpoint feeds the lower sum for a negative head weight. Use the original ordered fused head sum and final positive key scale. These operations are monotone in the relevant direction.
2. Bin each endpoint with the same monotone mapping used for full scores. Include both signed zeros at zero. Give nonfinite inputs, invalid scales and nonfinite endpoints the whole bin range. Such keys always survive.
3. Use the 2,048th largest **lower** bin as a cutoff. It cannot exceed the 2,048th true bin. Keep every key whose **upper** bin reaches the cutoff. This includes every possible tie.
4. Store survivors in original key order and rescore them with the same FP32 tile and reduction order as the full path. Select with the original 32-bit ordered radix threshold, including its tie rule. If the IDs and scores cannot coexist in the scratch row, rescore the complete causal row.

The first pass uses two bytes per key in the existing four-byte score row. Once those bounds are consumed, the front holds exact scores and the back holds 32-bit IDs. A compact list can use at most half of a row. The packed queries, packed keys and error measurements reuse an idle activation buffer. An undersized or misaligned long-prefill workspace takes the existing full-score path.

## Reproducing the checks

From the repository root on an idle Spark, run

```bash
nvcc -O3 -std=c++17 -arch=sm_121a tests/test_index_bounds.cu -o /tmp/test-bounds
/tmp/test-bounds
for tool in memcheck synccheck racecheck
do
    compute-sanitizer --tool "$tool" --error-exitcode 1 /tmp/test-bounds --small || exit 1
done
```

The [standalone test](../tests/test_index_bounds.cu) checks every causal interval against a host binning of the full score. It includes discarded keys, future slots, extreme magnitudes, cancellation, half steps and nonfinite inputs. It also checks the final ordered IDs and counts. The [frozen-library comparison](../tests/test_exact.py) separately covers original FP32 scores, query preparation, both sides of the storage cutoff, guard bytes and workspace fallbacks. For the serving path, see the [token replay instructions](../BENCHMARKS.md).
