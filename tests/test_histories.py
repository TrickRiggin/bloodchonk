#!/usr/bin/env python3
"""Compare complete replies and cache accounting during short and long chat switches.

Run against a clean server, e.g. 8192 context, 3 histories and 192 MiB overflow.
Pass the first run's JSONL back with --reference on the next build.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from test_serving import post, user


def requests(context, histories):
    # The repeated words encode to one token each, plus three template IDs.
    split = (context + 3) // 4

    def initial(word, n):
        return [user((" " + word) * (n - 3))]

    def extend(rows, word, n):
        return [*rows, user((" " + word) * (n - 2))]

    short = initial("north", split - 32)
    exact = initial("road", split)
    odd = initial("south", split + 1)
    long = initial("city", split + 97)
    another = initial("east", split + 174)
    full = initial("west", context)
    # Vary output budget while holding the actual prompt fixed. Every
    # result is checked against the regular server with this same budget.
    for label, rows, n in (("short", short, split - 32), ("boundary", exact, split)):
        for j, count in enumerate([1, 2, 32, 80, 1, 32, 35, 9]):
            yield f"{label}-{j}", rows, count, n, 0 if not j else n
    for label, rows, n in (
        ("odd", odd, split + 1),
        ("long", long, split + 97),
        ("other", another, split + 174),
    ):
        yield label, rows, 23, n, 0
        yield f"retry-{label}", rows, 23, n, n
    for label, rows, n in (
        ("odd", odd, split + 1),
        ("long", long, split + 97),
        ("other", another, split + 174),
    ):
        yield f"switch-{label}", rows, 37, n, n
    # Multiple markers across a full-buffer swap, a smaller child,
    # a sibling edit and a rewind to an exact saved ancestor.
    branch = extend(long, "road", 19)
    change = extend(long, "bridge", 23)
    yield "extend-long", branch, 27, split + 116, split + 97
    yield "rewind", long, 19, split + 97, split + 97
    yield "rewind-retry", long, 19, split + 97, split + 97
    yield "long-edit", change, 23, split + 120, split + 97
    yield "back-to-long", branch, 27, split + 116, split + 116
    yield "back-to-sibling", change, 55, split + 120, split + 120
    root = initial("water", split - 117)
    large = extend(root, "work", 154)
    left = extend(root, "north", 20)
    yield "mixed", large, 29, split + 37, 0
    yield "rewind-short", root, 24, split - 117, split - 117
    yield "cross-edit", left, 16, split - 97, split - 117
    yield "stay-short", left, 20, split - 97, split - 97
    yield "return-long", large, 21, split + 37, split + 37
    yield "last-row", full, 34, context, 0
    yield "last-retry", full, 34, context, context
    yield "next-long", large, 63, split + 37, split + 37
    for i in range(histories):
        yield f"displace-{i}", [user(f"{i} Separate conversation " + " tree" * 37)], 2, None, 0
    yield "restore-full", full, 3, context, None
    yield "restore-long", large, 31, split + 37, None
    yield "after-restore", large, 31, split + 37, split + 37


def run(args):
    gold = None
    if args.reference:
        gold = [json.loads(line) for line in args.reference.read_text().splitlines()]
    seen = {}
    count = 0
    for label, rows, budget, expected, hit in requests(args.context, args.histories):
        start = time.monotonic()
        body = post(urlsplit(args.url), rows, budget)
        elapsed = (time.monotonic() - start) * 1000
        usage = body["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        n = usage["prompt_tokens"]
        assert expected is None or n == expected, (label, n, expected)
        assert hit is None or cached == hit, (label, cached, hit)
        assert 0 <= cached <= n and 1 <= usage["completion_tokens"] <= min(budget, args.context - n + 1)
        digest = hashlib.sha256(json.dumps(body["choices"], sort_keys=True).encode()).hexdigest()
        result = {"label": label, "budget": budget, "usage": usage, "sha256": digest}
        key = (json.dumps(rows, sort_keys=True), budget)
        assert key not in seen or seen[key] == digest, label
        seen[key] = digest
        if gold is not None:
            for k, v in result.items():
                assert gold[count][k] == v, (label, k, gold[count][k], v)
        count += 1
        print(json.dumps(dict(**result, id=body["id"], ms=elapsed)), flush=True)
    assert gold is None or count == len(gold)
    print(f"PASS {count} requests, {count - len(seen)} identical retries", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--context", default=8192, type=int)
    parser.add_argument("--histories", default=3, type=int)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.histories < 3 or args.context < 2048:
        parser.error("this fixture needs three active histories and at least 2048 positions")
    run(args)
