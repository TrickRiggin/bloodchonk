#!/usr/bin/env python3
"""Measure the cost of editing a long message while older chats occupy spare slots.

Start a fresh TP4 server with eight active histories, context 131072, MTP and
1 MiB of compact storage. Write stdout to JSONL. For a paired test, use the
first run's file as --reference on the second server.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from test_serving import post, user

EDITS = (130, 1024, 1803, 2900, 3500, 5100, 6528, 6850, 7120, 7936, 8064, 8160, 8188)


def run(url, reference):
    gold = None
    if reference:
        gold = [json.loads(line) for line in reference.read_text().splitlines()]
    previous = {}
    count = 0

    def check(label, prompt, budget, common):
        nonlocal count
        start = time.perf_counter()
        reply = post(url, [user(prompt)], budget)
        elapsed = round(1000 * (time.perf_counter() - start), 3)
        usage = reply["usage"]
        n = usage["prompt_tokens"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        assert 0 < usage["completion_tokens"] <= budget
        if budget == 1:
            assert hit == 0, (label, hit)
        else:
            assert n == 8192 and (0 < hit <= common if common else hit == 0), (label, n, hit)
        row = dict(case=label, choices=reply["choices"], prompt=n, generated=usage["completion_tokens"])
        if gold is not None:
            for field, value in row.items():
                assert gold[count][field] == value, (label, field)
        print(json.dumps(dict(**row, cached=hit, wall_ms=elapsed)), flush=True)
        count += 1
        return common - hit, row["choices"]

    def document(group, first):
        replay = 0
        for position in (0, *EDITS):
            # BOS, opening marker, first word, 8188 more words, closing marker.
            # Moving forward ensures each edit shares the longer prefix with
            # the original document.
            words = [" north"] * 8188
            if position:
                words[position - 3] = " south"
            extra, choices = check(f"{group}-{position}", first + "".join(words), 24, position)
            replay += extra
            if group == "repeat":
                assert choices == previous[position], position
            elif group == "free":
                previous[position] = choices
        print(f"{group} reread {replay} unchanged tokens across {len(EDITS)} edits", file=sys.stderr)

    document("free", " east")
    # This exceeds the combined capacity of the pool and all eight lenders.
    for i in range(512):
        check(f"fill-{i}", f"{i} w", 1, 0)
    document("busy", " west")
    document("repeat", " east")
    assert gold is None or count == len(gold)
    print(f"PASS {count} requests, including the same edits before and after turnover", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    run(urlsplit(args.url), args.reference)
