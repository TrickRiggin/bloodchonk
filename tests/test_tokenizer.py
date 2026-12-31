#!/usr/bin/env python3
"""Compare native Tekken IDs against a frozen engine, including long BPE pieces."""
import argparse
import os
from pathlib import Path
import random
import subprocess


def fixtures():
    # Leading whitespace, upper/lower case, numbers and punctuation exercise
    # pre-tokenization. Very long unbroken segments exercise adjacent merges.
    yield "prefix and punctuation", "ABc GET: /v1.0/ HTTP/2\nI'm from TŌKYŌ.  \n\t  "
    yield "digits", " ".join("1234567890" * i for i in range(1, 41)) + "\n" + "12547" * 2048
    yield "equal ranks", "\n".join(t * n for t in ("a", "x", "AB", "!", "/", "  ", "β", "火") for n in (
        3, 7, 8, 9, 15, 16, 17, 30, 31, 32, 33, 34, 63, 64, 65, 127, 128, 129, 231, 252))
    yield "mixed UTF-8", ("¡Mañana!🌲 Привет aБВ 今日は水道… Ελληνικάمرحبا日本語\n" * 20)
    yield "unbroken UTF-8", "工事の予定と信号について。" * 512
    yield "unbroken ASCII", "z" * 8192 + "1" + "/" * 7777 + " aa" * 412
    rng = random.Random(62721)
    for group, alphabet in enumerate(("aristotlexv", "AaBbQQRRtt", ".,!@#$%^[]+:", " β🛠好か水ë", "Aza7\n   \t$É吧🎐")):
        text = "\n".join("".join(rng.choices(alphabet, k=k))
                         for k in [*range(1, 74), 127, 256, 511, 1023, 2048])
        yield f"random {group}", text


def encode(binary, tokenizer, text):
    exe = binary.resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(exe.parent / "cuda" / "build"), os.environ.get("LD_LIBRARY_PATH", "")]
    )
    raw = subprocess.check_output([exe, "tokenize", tokenizer, text], env=env)
    first, rest = raw.split(b"\n", 1)
    assert first.startswith(b"IDS=") and rest.startswith(b"DECODE=")
    return [int(token) for token in first[4:].split(b",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path("./bloodchonk_bin"))
    args = parser.parse_args()
    total = 0
    for label, text in fixtures():
        gold = encode(args.reference, args.tokenizer, text)
        ids = encode(args.candidate, args.tokenizer, text)
        assert len(gold) == len(ids), (label, len(gold), len(ids))
        for i, (a, b) in enumerate(zip(gold, ids)):
            assert a == b, (label, i, a, b)
        print(f"{label} {len(ids)} IDs", flush=True)
        total += len(ids)
    print(f"PASS {total} matching token IDs")


if __name__ == "__main__":
    main()
