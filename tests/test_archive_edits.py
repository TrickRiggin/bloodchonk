#!/usr/bin/env python3
"""Check that a packed document survives an edit that shrinks it by one token.

Use a dedicated TP4 server at 131072 context with eight active histories,
MTP on and 4096 MiB of compact storage. The three long prompts have the
same prefix. Each visit evicts the last one from the active histories.
"""
import argparse
import json
import sys
from urllib.parse import urlsplit

from test_serving import post, user


def run(url):
    for step, n in enumerate((8193, 8192, 8193)):
        if step:
            for i in range(8):
                pad = user(f"{i} small unrelated chat {step}")
                reply = post(url, [pad], 1)
                assert reply["usage"]["completion_tokens"] == 1
        words = [" north"] * (n - 4)
        if step:
            words[8168 + step] = " south"
        reply = post(url, [user("River" + "".join(words))], 24)
        usage = reply["usage"]
        hit = usage["prompt_tokens_details"]["cached_tokens"]
        print(json.dumps(dict(step=step, cached=hit, usage=usage, choices=reply["choices"])), flush=True)
        assert usage["prompt_tokens"] == n, (step, usage)
        assert usage["completion_tokens"] > 0
        if step:
            # The first boundary is 64 tokens from the end of the
            # original prompt. It is 63 tokens from the end on visit 2.
            assert 8129 <= hit <= 8172, (step, hit)
        else:
            assert hit == 0
    print("PASS both promotions reused the document", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    run(urlsplit(parser.parse_args().url))
