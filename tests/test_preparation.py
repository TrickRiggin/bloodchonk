#!/usr/bin/env python3
"""Check optional reply preparation on a dedicated server.

Use eight histories, 131072 context and a fresh server for each pass. Capture
the first pass with preparation disabled, then pass its JSONL as --reference
with the server's wait time in --idle-ms. No generated token is a cache key
until the client sends it as a normal assistant message.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

from test_serving import post, user


def run(args):
    base = urlsplit(args.url)
    gold = None
    if args.reference:
        gold = [json.loads(line) for line in args.reference.read_text().splitlines()]
    count = 0
    wait = args.idle_ms / 1000

    def ask(label, messages, budget=128):
        nonlocal count
        start = time.perf_counter()
        reply = post(base, messages, budget, reasoning_effort="low")
        ms = round((time.perf_counter() - start) * 1000, 3)
        choice = reply["choices"][0]
        usage = reply["usage"]
        assert choice["finish_reason"] == "stop" and choice["message"]["content"], (label, choice["finish_reason"])
        n = usage["prompt_tokens"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        assert 0 <= hit <= n and 0 < usage["completion_tokens"] <= budget
        digest = hashlib.sha256(json.dumps(choice, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        row = dict(case=label, sha256=digest, prompt=n, generated=usage["completion_tokens"])
        if gold is not None:
            for k, value in row.items():
                assert gold[count][k] == value, (label, k)
        count += 1
        print(json.dumps(dict(**row, cached=hit, elapsed_ms=ms)), flush=True)
        return n, hit, dict(role="assistant", content=choice["message"]["content"])

    samples = [("quiet", 12, 0), ("change", 5, 0), ("queued", 11, 0), ("interrupt", 11, 0),
               ("unrelated", 6, 0), ("long", 8, 32875)]
    if args.large_replies:
        samples += [("multi", 44, 0), ("partial", 46, 0)]
    for j, (name, lines, notes) in enumerate(samples):
        rows = [f"Order T-{80100 + 100*j+i} is assigned to Crew {i % 5 + 1} for the inspection of valve "
                f"{i*5+132} on Oak Avenue. Arrive at {i%8+8}:00 and park by the west gate." for i in range(lines)]
        if name == "unrelated":
            rows = [f"{i} 工程隊 🇯🇵 mañana Śø Łódź　山川! Ζεύς" for i in range(lines)]
        request = "Return the following text verbatim. Do not explain, summarize, abbreviate, or add any other text.\n\n"
        initial = [dict(role="system", content=f"You are a careful assistant. Project {310+j}." + " note" * notes),
                   user(request + "\n".join(rows))]
        n, hit, answer = ask(f"{name}-open", initial, 2400 if lines > 30 else 1000)
        assert hit == 0, (name, hit)
        if name == "interrupt":
            time.sleep(wait + 0.025)
        elif name == "partial":
            time.sleep(wait + 0.465)
        elif name != "queued":
            time.sleep(wait + args.settle)
        if name == "change":
            answer["content"] = "EDIT. " + answer["content"]
        if name == "unrelated":
            ask("detour", [user("Answer only with XT")])
        history = initial + [answer]
        follow = history + [user("Return the word TEAL in uppercase and nothing else.")]
        length, reused, response = ask(f"{name}-follow", follow)
        assert response["content"].strip() == "TEAL"
        if lines > 30:
            assert length - n > 1037, (name, "reply did not exercise two batches")
        if name in ("quiet", "long", "multi") and args.idle_ms:
            assert n < reused <= length - 1 and 0 < length - reused <= 22, (name, n, reused, length)
        elif name in ("change", "unrelated") or not args.idle_ms:
            assert reused <= n, (name, n, reused)
        edited = history + [user("Return the word LIME in uppercase and nothing else.")]
        _, _, green = ask(f"{name}-edit", edited)
        assert green["content"].strip() == "LIME"
        _, hit, same = ask(f"{name}-retry", follow)
        assert same == response and hit == length, (name, hit, length)
    assert gold is None or len(gold) == count
    print(f"PASS {count} completions", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--idle-ms", type=int, default=0)
    parser.add_argument("--settle", type=float, default=2.0, help="seconds after the idle interval for GPU work")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--large-replies", action="store_true", help="also generate two replies over 1,024 tokens")
    run(parser.parse_args())
