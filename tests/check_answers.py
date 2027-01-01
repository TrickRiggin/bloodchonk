#!/usr/bin/env python3
"""Check --fresh-replies with --fresh-tokens 8192, default effort and FP8."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

# Captured from 47e7088 with speculation off. Each value is the number of
# nonempty SSE pieces and the digest of ordered (field, text) pairs, including
# reasoning. See read_stream in serve_bench.py. Pieces can span token boundaries.
REFERENCE = {
    "warmup": (95, "e2e300b293c7e436b292e497907cbf9e7578d99b4c8a79e70a6964fefc31ed7b"),
    "handoff": (1531, "573546293dc4182c814ce7e275068ec4101e69b7c185426ec837cc354255a96c"),
    "pipe": (602, "c24475d25d4812ee885405e982104fcde75ed53f3dc8fb86287eda408f06d94a"),
    "layout": (3287, "02e40bef841800b0d6e7dd68a0508faa888226f5da50685eb56acad79e30c1c1"),
    "queries": (3424, "0cd0649dfb7848795df4fa02034af94ecbb737a2afdc06e3d0510eda2e69ab0f"),
    "travel": (2767, "c3a13532a40a793b4b83990321e1623b620eeaeff13c170dd9ddef4489982cf3"),
    "grocery": (3408, "f6009fe22ee9718c24edef8e420fcfd8b0da5f5c2006afe4c5ceac1d113e4485"),
    "friend": (583, "8d49c95a0d1f94482398967dd2ac770ebe137f361cabf7581eab2be682e070c0"),
    "es": (3746, "f5f673ee8cf6e54209787aa33ffaec075faa7f87ab76548a495f8b5066aaf7bd"),
    "zh": (3448, "90ed9a24b060124335395b93b5db7b1ffbaa9ef04c38b6999435d22711703c51"),
    "rust": (2868, "febe6644a9dca1625d8c552d1c82dda5ab24349917c82b2e87ef8316b835cd0f"),
    "quantities": (1224, "c1fe22ad93c5617c40a86ceb41bfa6007849b77b183f2b6ffcd3c61c5948eb96"),
    "ocean": (1258, "67d3380bffe8dc102137be9b57ea2adb2b4e3e2aa263af3455bac4f859541dad"),
    "python": (5569, "1c3d3ae840843a2c033d49399d40c703aeee09b24619a44cb83119628c29c923"),
    "mapping": (1432, "f47c59f56e32244c5534bf5531b0b471ed4ed530000f2dfc196f171af5b0fdb6"),
    "fr": (3297, "f990a4b378cbbb1ee14ea0a40d18df40ca961600e0c34cd38f1623c483960d71"),
    "ratio": (1675, "bbff8aa7c7b6e61e8e1ab7dcc197a679ac5508324a9e2bf2bbb715026481333e"),
    "sort": (3341, "1592d607e4cf6fc4b13cc6537907330232040ae55575358f555ee7d9c5aedb29"),
    "receipt": (4455, "32335cf6ef03b9677fef4161c3193e24b0049fe1a15d06e832ac9eb2617b5c20"),
    "garden": (1506, "d1a7af2853ddee080d6f5dbd32b13173c16b67ee2c3bdb33b122c7be89b1af10"),
    "iterator": (3238, "c89e1af443b11c6ab115320bd631e7be6b6141b2460427b9e40f3d2778f619f5"),
    "water": (7513, "50f44a8a8a333f6735d2441fe99c1399a85d6115f5fccdad04a880a3367e3893"),
    "jp": (3499, "354ff0dc49f4506cc47a40db2f46783f5f45351d623103c2481598a9bb02316d"),
    "balance": (924, "36b22d8ab631de368fa4535fcc291a3657bf85ef55622f84d4ed8a98efc9f99a"),
    "reconcile": (4142, "d460b4bd2e8cb9073f590159a3867396441fe54fa382f917e112de01ac07906f"),
}


def check(rows, original_server=False):
    forward = list(REFERENCE)
    reverse = forward[:1] + forward[:0:-1]
    if [r["case"] for r in rows] not in (forward, reverse):
        raise ValueError("Expected the warmup and all 24 prompts in forward or reverse order")
    if len({r["req_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate request ID")
    for row in rows:
        name = row["case"]
        warmup = name == "warmup"
        if row["max_tokens"] != (96 if warmup else 8192) or row.get("reasoning_effort") is not None:
            raise ValueError(f"{name} needs the standard budget and no reasoning_effort")
        # 47e7088 reported stop even when the warmup hit its 96-token limit.
        expected = "length" if warmup and not original_server else "stop"
        if row["finish"] != expected:
            raise ValueError(f"{name} expected {expected}, got {row['finish']}")
        if (row["pieces"], row["sha256"]) != REFERENCE[name]:
            raise ValueError(f"{name} differs from the original plain greedy stream")
        first, answer, end = row["first_ms"], row["first_answer_ms"], row["total_ms"]
        if first != row["first_reasoning_ms"] or not 0 < first <= end or not math.isfinite(end):
            raise ValueError(f"{name} has invalid stream timing")
        if warmup:
            if answer is not None:
                raise ValueError("Unexpected answer text in the warmup")
        elif answer is None or not first <= answer <= end:
            raise ValueError(f"{name} has no timed answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="serve_bench JSONL (default stdin)")
    parser.add_argument("--original-server", action="store_true",
                        help="require the old stop label on the capped warmup only")
    args = parser.parse_args()
    text = args.log.read_text(encoding="utf-8") if args.log else sys.stdin.read()
    rows = [json.loads(line) for line in text.splitlines()]
    check(rows, args.original_server)
    print("PASS warmup and 24 complete replies match the original plain greedy streams")
    for key in ("first_ms", "first_answer_ms", "total_ms"):
        print(f"{key} median {statistics.median(row[key] for row in rows[1:]):.2f}")


if __name__ == "__main__":
    main()
