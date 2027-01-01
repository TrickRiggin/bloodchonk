#!/usr/bin/env python3
"""Verify the default 22 streamed requests from serve_bench.py, including prefill."""
import argparse
import json
import math
import sys
from pathlib import Path

from serve_bench import cases

# Digests of the ordered nonempty (field, text) deltas on 47e7088.
# Several short prompts produce the same seven reasoning pieces.
DIGESTS = {
    "warmup": "5fd1b3d69d6ffe7bb68af81072aa7847be9d7b3e11a51c7121c72de91f28973e",
    "prose-1": "f156529fc2b849e5410078d1e761ff7efb955e425ddb343420f4f4011a14ba31",
    "code-1": "6a6035db4761fe466a282c21801ea1aac0434447505e4779f6abb1ca2d462e93",
    "math-1": "1d56b00412688fa4c4e3ee2c21518ea8ab8d32abac77c3e3483a9ca721d45913",
    "prose-2": "f156529fc2b849e5410078d1e761ff7efb955e425ddb343420f4f4011a14ba31",
    "code-2": "6a6035db4761fe466a282c21801ea1aac0434447505e4779f6abb1ca2d462e93",
    "math-2": "1d56b00412688fa4c4e3ee2c21518ea8ab8d32abac77c3e3483a9ca721d45913",
    "prose-3": "f156529fc2b849e5410078d1e761ff7efb955e425ddb343420f4f4011a14ba31",
    "code-3": "6a6035db4761fe466a282c21801ea1aac0434447505e4779f6abb1ca2d462e93",
    "math-3": "1d56b00412688fa4c4e3ee2c21518ea8ab8d32abac77c3e3483a9ca721d45913",
    "pp128": "8f385fdae742f7daa53c481dccf91fb44c785c901724e0ca7a76b44bb0d51a0c",
    "pp512": "9dcb7a461ed55abeb975db6d804ff07f2d9b21bb93b8769f5dbab55c76b2d3ed",
    "pp1024": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "pp2048": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "pp4096": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "pp8192": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "a": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "a+32": "b186d22b11c19e2378e3825015de3c9dd56e20bce0a11357b07ea7ab5e77c8ed",
    "repeat": "b186d22b11c19e2378e3825015de3c9dd56e20bce0a11357b07ea7ab5e77c8ed",
    "edit": "443e9cffa5cd51897e95ce2310339cf375c70002ddde9efa6ad0202b8947ce49",
    "b": "af4e8cc1b0dc3edd660f2424e763d7ccf3d0391fcaa7d70bebb9df86c7e82fa3",
    "a-again": "b186d22b11c19e2378e3825015de3c9dd56e20bce0a11357b07ea7ab5e77c8ed",
}


def check(rows, original_server):
    expected = list(cases())
    if [row["case"] for row in rows] != [name for name, _, _ in expected]:
        raise ValueError("Expected all default cases in order, including prefill and prefix reuse")
    if len({row["req_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate request ID")
    # All cases reach the token limit with one hidden opening marker. Only
    # the original server labels these as natural stops.
    finish = "stop" if original_server else "length"
    for row, (name, _, count) in zip(rows, expected):
        if row["max_tokens"] != count or row.get("reasoning_effort") is not None:
            raise ValueError(f"{name} needs the default budget and no reasoning_effort")
        if row["finish"] != finish or row["pieces"] != count - 1:
            raise ValueError(f"{name} expected {count-1} pieces and finish reason {finish}")
        if row["sha256"] != DIGESTS[name]:
            raise ValueError(f"{name} differs from the original streamed reply")
        first, end = row["first_ms"], row["total_ms"]
        if first != row["first_reasoning_ms"] or not 0 < first <= end or not math.isfinite(end):
            raise ValueError(f"{name} has invalid stream timing")
        if row["first_answer_ms"] is not None:
            raise ValueError(f"{name} unexpectedly reached the answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="serve_bench JSONL (default stdin)")
    parser.add_argument("--original-server", action="store_true",
                        help="require the original 47e7088 stop labels on all capped requests")
    args = parser.parse_args()
    text = args.log.read_text(encoding="utf-8") if args.log else sys.stdin.read()
    rows = [json.loads(line) for line in text.splitlines()]
    check(rows, args.original_server)
    print(f"PASS all {len(rows)} capped streams match the original output")
    for row in rows:
        if row["case"].startswith("pp") or row["case"] in ("a", "a+32", "repeat", "edit", "b", "a-again"):
            print(f"{row['case']:8} first text {row['first_ms']:.2f} ms")


if __name__ == "__main__":
    main()
