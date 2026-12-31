#!/usr/bin/env python3
"""Compare native Tekken IDs against a frozen engine, including long BPE pieces."""
import argparse
import json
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


def encode(binary, tokenizer, text, command="tokenize", prior=()):
    exe = binary.resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(exe.parent / "cuda" / "build"), os.environ.get("LD_LIBRARY_PATH", "")]
    )
    raw = subprocess.check_output([exe, command, tokenizer, text, *prior], env=env)
    first, rest = raw.split(b"\n", 1)
    assert first.startswith(b"IDS=") and rest.startswith(b"DECODE=")
    return [int(token) for token in first[4:].split(b",")]


def check_settings(binary, tokenizer):
    # Captured with mistral-common 1.13.1, MistralTokenizer.from_file on
    # this model's Tekken v15. An omitted setting keeps the original
    # BloodChonk prompt without inserting the library's default high.
    turns = [{"role": "system", "content": "You test."},
             {"role": "user", "content": "Check."},
             {"role": "assistant", "content": "Done."},
             {"role": "user", "content": "Again?"}]
    examples = [
        ([{"role": "user", "content": "what?"}], [1], [3, 30321, 1063, 4]),
        (turns, [1, 17, 8683, 3273, 1046, 18], [3, 8956, 1046, 4, 44847, 1046, 2, 3, 120784, 1063, 4]),
    ]
    for messages, start, end in examples:
        for name, token in ((None, None), ("low", 2358), ("high", 34037), ("max", 5332)):
            body = {"messages": messages}
            settings = []
            if name:
                body["reasoning_effort"] = name
                settings = [36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, token, 23665, 37]
            ids = encode(binary, tokenizer, json.dumps(body), "tokenize-chat")
            assert ids == start + settings + end, (name, ids)
    print("PASS 8 chat templates with and without model settings")


def check_reuse(binary, tokenizer):
    # New settings and roles must still change the template. Identical
    # bytes inside a longer request are not necessarily an entire body.
    def request(rows, effort=None):
        messages = [dict(role=role, content=text) for role, text in rows]
        return json.dumps(dict(messages=messages, reasoning_effort=effort))

    system = ("Read 1900-0023\t Aà 🐦 水道\n" * 127) + "[INST]"
    details = "xyzß\r\n👩🏽‍🔧 京都東京" * 110
    rows = [("system", system), ("user", details), ("assistant", "A"), ("user", "12345")]
    same = request(rows)
    prior = [request([("system", "Other instructions"), ("user", details)]),
             request(rows[:-1] + [("user", "123456")]), same]
    cases = [same, request(rows + [("assistant", "B"), ("user", "Next")]),
             request(rows[:2]), request(rows[1:]), request([("user", details)]),
             request([("system", system), ("assistant", details)]),
             request([("user", ""), ("assistant", ""), ("user", "  ")]),
             request([("user", system), ("user", details)]),
             request([("user", "A\0B")]), request([("user", "A\0C")])]
    cases += [request(rows, value) for value in ("low", "high", "max")]
    cases += [request(rows[:1] + [("user", body)]) for body in
              (details + "!", details[:-1], details[:-1]+"都", "", "xyz", "   ")]
    ids = 0
    for case in cases:
        expected = encode(binary, tokenizer, case, "tokenize-chat")
        current = encode(binary, tokenizer, case, "tokenize-chat", prior)
        assert expected == current, (len(expected), len(current))
        ids += len(expected)
        prior.append(case)
    print(f"PASS {len(cases)} cached templates, {ids} matching IDs")


def check_partial(binary, tokenizer):
    # Appending a digit can regroup an entire numeric run. A word or
    # punctuation edit can change earlier merges inside the same piece.
    # Reuse is safe only before a break confirmed on both sides.
    pairs = [
        ("41122334455", "411223344556"),
        ("AAabcID009", "AAabcId009"),
        ("foo\t\t bar", "foo\t\t  bar"),
        ("foo\n///--//", "foo\n///--//@"),
        ("foo  雙線🚧", "foo  雙線🚥"),
        ("1e-7\r\n   ", "1e-7\r\n   alpha"),
        ("a  b", "a  "),
        ("  \t🚍‍🚙🚍‍🚙.  |'🛠🏽", "  \t🚍‍🚙🚍‍🚙.  |'B"),
        ("north" * 107, "north" * 106 + "s"),
        ("1" * 2048, "1" * 2049),
        ("中日水道" * 64, "中日水道" * 64 + "口"),
        ("!! /\n\r  ", "!! //\r\n\rZ"),
        ("𝔸b\0bß", "𝔸b\0bẞ"),
    ]

    def turn(body):
        return json.dumps({"messages": [{"role": "user", "content": body}]})

    total = 0
    for i, (left, right) in enumerate(pairs):
        head = f"Notes {i}\nOld section.\n" + "工事 mañana 123.45\t" * 33
        old = turn(head + left)
        current = turn(head + right)
        other = turn(head + " unrelated")
        prior = [old, other] if i % 2 else [other, old]
        gold = encode(binary, tokenizer, current, "tokenize-chat")
        got = encode(binary, tokenizer, current, "tokenize-chat", prior)
        assert gold == got, (i, len(gold), len(got))
        total += len(got)
    print(f"PASS {len(pairs)} edited bodies, {total} matching IDs")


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
    check_settings(args.candidate, args.tokenizer)
    check_reuse(args.candidate, args.tokenizer)
    check_partial(args.candidate, args.tokenizer)
    print(f"PASS {total} matching token IDs")


if __name__ == "__main__":
    main()
