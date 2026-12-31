#!/usr/bin/env python3
"""Replay eight independent histories in different orders.

Run with a fresh 8,192 context, three active histories and an overflow budget of 181 MiB
for compact records. The five largest records fit together, including branch state.
"""

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from test_serving import post, user


def documents():
    names = ["north", "east", "road", "south", "west", "city", "tree", "book"]
    for key, n in zip(names, [319, 873, 1181, 2061, 2651, 3344, 4076, 5832]):
        yield key, n, [user((" " + key) * (n - 3))]


def schedule():
    count = len(list(documents()))
    yield "open", list(range(count))
    yield "reverse", list(reversed(range(count)))
    rng = random.Random(2205)
    for k in range(4):
        yield f"shuffle{k + 1}", rng.sample(range(count), count)
    yield "forward", list(range(count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="record the older allocation policy, which may have fewer hits",
    )
    args = parser.parse_args()
    reference = [json.loads(s) for s in args.reference.read_text().splitlines()] if args.reference else None
    docs = list(documents())
    ids = {}
    i = total = 0
    for phase, order in schedule():
        times = []
        hits = 0
        for j in order:
            key, n, rows = docs[j]
            start = time.perf_counter()
            body = post(urlsplit(args.url), rows, 12)
            ms = (time.perf_counter() - start) * 1000
            usage = body["usage"]
            assert usage["prompt_tokens"] == n, (key, n, usage)
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert cached in (0, n), (key, n, cached)
            if phase == "open":
                assert cached == 0, (key, n, cached)
            elif not args.baseline:
                assert cached == n, (phase, key, cached, n)
            digest = hashlib.sha256(json.dumps(body["choices"], sort_keys=True).encode()).hexdigest()
            if key in ids:
                assert ids[key] == digest, (key, phase)
            else:
                ids[key] = digest
            row = {
                "phase": phase,
                "key": key,
                "n": n,
                "completion": usage["completion_tokens"],
                "sha256": digest,
            }
            if reference is not None:
                assert all(reference[i][k] == v for k, v in row.items()), (row, reference[i])
            i += 1
            hits += int(cached == n)
            times.append(ms)
            print(json.dumps(dict(**row, cached=cached, ms=round(ms, 3))), flush=True)
        total += hits
        print(f"{phase} {hits}/{len(order)} hit, median {statistics.median(times):.2f} ms", file=sys.stderr)
    assert len(ids) == 8 and i == 56
    assert reference is None or len(reference) == i
    print(f"PASS {i} replies, {total}/48 hits", file=sys.stderr)


if __name__ == "__main__":
    main()
