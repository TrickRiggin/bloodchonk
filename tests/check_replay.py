#!/usr/bin/env python3
"""Check complete greedy output from a BloodChonk FP8 replay against the old target."""
import argparse
import hashlib
import sys
from pathlib import Path

# Captured from 47e7088 with speculation disabled. Each digest covers one
# comma-separated list of decimal token IDs, including the seed, no trailing
# comma or newline. All warmups generate 96 tokens. For "long", use 120 on
# every measured case. Use "long128" here to check a 128-token long run.
REFERENCE = {
    "standard": {
        "warmup": (96, "5872dac3cd83a9258cf2ba36a3a8bce3e62bd467af27a4551c2d49017df57729"),
        "prose": (256, "f1194b8cd79fe2b90c7142c9a20533205ba9ec66a062c11d55ac7aab223b5690"),
        "code": (256, "1a020d38a5b4f769369c3dea0f9926c9448d8f6193fffe0dc9c815a5f28ecf23"),
        "math": (256, "d1ae9862ff895afad72835d5cd1cb4d442c7b38ccdd35a92bf252976a3b1a5d6"),
    },
    "work": {
        "warmup": (96, "d7c8a4b4e53678798c371820206add9afcdc6c4790e53921170fd488cc65c8be"),
        "schedule": (320, "a3195d939475c53801ff461ddba4ead87295814f7b139f997618bce95af0eac8"),
        "customer": (320, "cb711eb87a6404c65b0a56db043ce2c7f0df78028e3822fc7aeadeda489d20be"),
        "python": (320, "1305d71e58c8e2db523cd49f119e864b94c47b89563c50d287f5393e3861ac61"),
        "tickets": (320, "f6f289a196c27a38dc5198181bbad01aa83c2dbe71b02804afc1c7204c53f914"),
        "spanish": (320, "3ba6529ab9df77523f6b4e358cb267dd1ff6652d23606aaca3af3708529fa101"),
        "japanese": (320, "22c19adf966f8cb6e3b95a36e4b0ca28fd12ed53fd022e8c27388a75cb18c460"),
        "json": (320, "6bc432fdcfeb39c6001e631f1dbb7cc3092b08337ddf6237ec4eb7f45cbaa406"),
    },
    "reuse": {
        "warmup": (96, "d7c8a4b4e53678798c371820206add9afcdc6c4790e53921170fd488cc65c8be"),
        "copy": (512, "c577885ba25288a915e89aa9401e991f5de29c53a4a45a2e9a0281d5056f760c"),
        "edit": (512, "e500c456ede3923afe504b7fe52e223cb82cddaf6c0926e3dd94a22f8b1566bf"),
        "list": (512, "4a7322f54fab8ef693f39a7ce1ea9bba1d5bacf8c2dc54b7250d47f030e00bda"),
    },
    "long": {
        "ctx64": (96, "bab550dd5cc1c8dbe31ee74f7786ac8ebddb8152e4cca9040e1abc65593de7ba"),
        "ctx1021": (120, "fae68213d280ea26484710c5b42221bdf410d2f07ec8b55c2da39e7ec9460d34"),
        "ctx1025": (120, "404221959690856240fc86bc5746a23180df0539b6e48173c206707e6ef66984"),
        "ctx4096": (120, "4995a7432c34db842336cc7aeb4252812e08200fa531f1a0d7044a29591bd7e1"),
        "ctx16384": (120, "3f6be9e9225dcf57694c8f9c029ae08ddddb79fdf8dd95a4852271b96839ee97"),
        "ctx32768": (120, "da3f8002cc98b48f138975be33a77d7df256202d912eea3f3dd0162ca3ad699d"),
        "ctx65536": (120, "fb2eb304510fba867fd3b2aedf0a55a6090221f72be4dd564cf99cbb36fdccdf"),
        "ctx130944": (120, "350f889aab3b81a9dfd68802e0d13617902a5e0bd4b6bcf584c8192354b23d1f"),
    },
}


# Same original, plain greedy target. For the last case only, allocate
# 132,096 places on the reference side to keep its eight spare positions.
# The engine under test uses 131,072 for the whole suite.
REFERENCE["long128"] = {
    "ctx64": REFERENCE["long"]["ctx64"],
    "ctx1021": (128, "1629535811b67507d7cc067bf50f900f296b293b2fa556e172afeeae1995f62c"),
    "ctx1025": (128, "09020ec9ee305bcc5f595149ae49d2d079c0ea74d000f2565e2533b93482fc2c"),
    "ctx4096": (128, "0abbc36426c964c37d0a78847b51874beaecf1d66f02819a80a1aed41307b276"),
    "ctx16384": (128, "4529683f8416b265c5b1cef775a58d7143fd204fb020d47ea3ca9f47e128428c"),
    "ctx32768": (128, "d1aa86feb5b8fe9973fd9c635d51538c80ac5d6030187d318939e3d948ffdfda"),
    "ctx65536": (128, "e910e09b6d4671aa350c6bb19b74e964058b9116c41c7c0185f33d2f950afd84"),
    "ctx130944": (128, "73bf22db9d15dd4106d4a4c668f7ddc195362e5bc1b4f6f8caa4f52345e39a62"),
}


def check(suite, lines):
    """Check every pass and reject missing cases, mismatches and duplicate rows."""
    expected = REFERENCE["standard" if suite == "retry" else suite]
    measured = set()
    seen = set()
    passes = {}
    for line in lines:
        if line.startswith("TUNE "):
            _, name, *fields = line.split()
            metrics = dict(x.split("=", 1) for x in fields)
            count = int(metrics["pass"])
            draft = metrics["draft"]
            key = name, count, draft
            if name not in expected or key in measured:
                raise ValueError(f"unexpected timing record {key}")
            if not ((draft == "true" and count > 0) or (draft == "false" and count == 0)):
                raise ValueError(f"invalid decode mode {key}")
            measured.add(key)
            retry = suite == "retry" and count > 1
            prompt = int(metrics["prompt"])
            if name.startswith("ctx") and prompt != int(name[3:]):
                raise ValueError(f"unexpected prompt length for {key}")
            hit = prompt if retry else 0
            if int(metrics["hit"]) != hit or (int(metrics["retry_rounds"]) > 0) != retry:
                raise ValueError(f"unexpected cache behavior for {key}")
            if int(metrics["gen"]) + 1 != expected[name][0]:
                raise ValueError(f"wrong generation length for {key}")
        elif line.startswith("IDS "):
            _, name, index, draft, data = line.split()
            key = name, int(index), draft
            if key not in measured or key in seen:
                raise ValueError(f"unexpected ID record {key}")
            seen.add(key)
            ids = data.removesuffix(",")
            size, digest = expected[name]
            if len(ids.split(",")) != size or hashlib.sha256(ids.encode("ascii")).hexdigest() != digest:
                raise ValueError(f"{key} differs from the {size}-token reference")
            if draft == "true":
                passes.setdefault(name, set()).add(int(index))
    if measured != seen:
        raise ValueError(f"missing token IDs for {sorted(measured - seen)}")
    if missing := expected.keys() - passes.keys():
        raise ValueError(f"missing speculative output for {sorted(missing)}")
    warmup = "ctx64" if suite in ("long", "long128") else "warmup"
    if passes[warmup] != {1}:
        raise ValueError("expected one warmup")
    plain = {key[0] for key in seen if key[2] == "false"}
    if plain and plain != expected.keys() - {warmup}:
        raise ValueError("incomplete plain decode comparison")
    for name in passes.keys() - {warmup}:
        if max(passes[name]) != len(passes[name]):
            raise ValueError(f"missing or invalid pass number for {name}")
    if len({len(passes[name]) for name in passes if name != warmup}) != 1:
        raise ValueError("inconsistent pass counts across prompts")
    if suite == "retry" and any(len(v) < 2 for k, v in passes.items() if k != warmup):
        raise ValueError("the retry test needs at least two passes")
    print(f"PASS {suite}: {len(expected)} prompts, {len(seen)} sequences match original greedy token IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=[*REFERENCE, "retry"])
    parser.add_argument("log", type=Path, nargs="?", help="rank 0 replay log (default stdin)")
    args = parser.parse_args()
    try:
        if args.log:
            with args.log.open() as f:
                check(args.suite, f)
        else:
            check(args.suite, sys.stdin)
    except (ValueError, KeyError) as error:
        parser.error(str(error))
