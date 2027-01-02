#!/usr/bin/env python3
"""Check --fresh-replies with --fresh-tokens 8192, default or low effort and FP8."""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

# Captured from 47e7088 with speculation off. Each value gives generated tokens
# including the first one, nonempty SSE pieces and a digest of ordered
# (field, text) pairs with reasoning. See read_stream in serve_bench.py.
# Pieces can span token boundaries.
REFERENCE = {
    "warmup": (96, 95, "e2e300b293c7e436b292e497907cbf9e7578d99b4c8a79e70a6964fefc31ed7b"),
    "handoff": (1534, 1531, "573546293dc4182c814ce7e275068ec4101e69b7c185426ec837cc354255a96c"),
    "pipe": (605, 602, "c24475d25d4812ee885405e982104fcde75ed53f3dc8fb86287eda408f06d94a"),
    "layout": (3290, 3287, "02e40bef841800b0d6e7dd68a0508faa888226f5da50685eb56acad79e30c1c1"),
    "queries": (3427, 3424, "0cd0649dfb7848795df4fa02034af94ecbb737a2afdc06e3d0510eda2e69ab0f"),
    "travel": (2770, 2767, "c3a13532a40a793b4b83990321e1623b620eeaeff13c170dd9ddef4489982cf3"),
    "grocery": (3411, 3408, "f6009fe22ee9718c24edef8e420fcfd8b0da5f5c2006afe4c5ceac1d113e4485"),
    "friend": (586, 583, "8d49c95a0d1f94482398967dd2ac770ebe137f361cabf7581eab2be682e070c0"),
    "es": (3749, 3746, "f5f673ee8cf6e54209787aa33ffaec075faa7f87ab76548a495f8b5066aaf7bd"),
    "zh": (3556, 3448, "90ed9a24b060124335395b93b5db7b1ffbaa9ef04c38b6999435d22711703c51"),
    "rust": (2871, 2868, "febe6644a9dca1625d8c552d1c82dda5ab24349917c82b2e87ef8316b835cd0f"),
    "quantities": (1227, 1224, "c1fe22ad93c5617c40a86ceb41bfa6007849b77b183f2b6ffcd3c61c5948eb96"),
    "ocean": (1261, 1258, "67d3380bffe8dc102137be9b57ea2adb2b4e3e2aa263af3455bac4f859541dad"),
    "python": (5572, 5569, "1c3d3ae840843a2c033d49399d40c703aeee09b24619a44cb83119628c29c923"),
    "mapping": (1435, 1432, "f47c59f56e32244c5534bf5531b0b471ed4ed530000f2dfc196f171af5b0fdb6"),
    "fr": (3300, 3297, "f990a4b378cbbb1ee14ea0a40d18df40ca961600e0c34cd38f1623c483960d71"),
    "ratio": (1678, 1675, "bbff8aa7c7b6e61e8e1ab7dcc197a679ac5508324a9e2bf2bbb715026481333e"),
    "sort": (3344, 3341, "1592d607e4cf6fc4b13cc6537907330232040ae55575358f555ee7d9c5aedb29"),
    "receipt": (4458, 4455, "32335cf6ef03b9677fef4161c3193e24b0049fe1a15d06e832ac9eb2617b5c20"),
    "garden": (1509, 1506, "d1a7af2853ddee080d6f5dbd32b13173c16b67ee2c3bdb33b122c7be89b1af10"),
    "iterator": (3241, 3238, "c89e1af443b11c6ab115320bd631e7be6b6141b2460427b9e40f3d2778f619f5"),
    "water": (7589, 7513, "50f44a8a8a333f6735d2441fe99c1399a85d6115f5fccdad04a880a3367e3893"),
    "jp": (3572, 3499, "354ff0dc49f4506cc47a40db2f46783f5f45351d623103c2481598a9bb02316d"),
    "balance": (927, 924, "36b22d8ab631de368fa4535fcc291a3657bf85ef55622f84d4ed8a98efc9f99a"),
    "reconcile": (4145, 4142, "d460b4bd2e8cb9073f590159a3867396441fe54fa382f917e112de01ac07906f"),
}


# Two opposite-order runs on the previous tuned FP8 engine, using low
# reasoning effort. This is a distinct set of replies from default effort.
LOW = {
    "warmup": (96, 95, "4e938c2f62a3f388bc9e72b27d8b96d086ccba1faa700198735cace224a4e740"),
    "handoff": (1167, 1164, "6bde9f1bc7025a39a9ed185b7c5801fe4a6a218200f06bb3b353b039bc8f20f0"),
    "pipe": (377, 374, "4e2f53a1e55243c85fe802b1847c6c2b4e7a3022e35bba1dfb2f53cb99472716"),
    "layout": (2922, 2919, "59b2cbd305da22404efb78a68e10a4a9b5bcc6341432bd1974290c3f5f699110"),
    "queries": (2007, 2004, "c41162e6f3e1fafe047d3ec2ec6f10304949a17100e81150845b5de40fcfa2c0"),
    "travel": (1283, 1280, "0574e456c1993e94fc0afb8f7196cdba33f27f02b915428bc1e6fae23148384d"),
    "grocery": (2042, 2039, "5828e81168e772f8d8f3ae200901ac23131461ee93a6e904291fc43fd7780fb8"),
    "friend": (317, 314, "42eae88e8e7ea0f7440ade3c23e3cb0cf8efedab1f2e2cb226dd6178aec344fb"),
    "es": (1845, 1842, "745ea4a9cfcf5bba0652ba29de971be677bb433678eab65efbe817f63b33adff"),
    "zh": (1207, 1166, "603dff72ed330318e96826e2ca8dda627afa5f8cdc4f5c599d0e5caeb4c423b4"),
    "rust": (1712, 1709, "2a8af1c23a02dfe774234b018f3b4040afc1aeee55251bae79d1bc1caccfcc40"),
    "quantities": (413, 410, "bf59061516cea346dd9cd1d0be1613a03ae7fa6188b713ba4ce6c4ae23dcce39"),
    "ocean": (889, 886, "706f27b82c393c3f5a26fc99c872d33261f7d452044f64b7892ee92a47fe44ff"),
    "python": (2068, 2065, "e4875994166f7ede964e2ae0fbe901fd15190c617d40f04ecaec82d91e96fff4"),
    "mapping": (986, 983, "c3294768daad915e20e3b8ca256d07195ca8360b2ebc35345dbc7e50deb5f8ec"),
    "fr": (1815, 1812, "7e485f974913778da93c56025ae4c14d7cfc205c0c3c4f885f55ee2cc24858a0"),
    "ratio": (998, 995, "5b8280b95b42cea3358e86fdc7d848f782dc12d28239410a439392ab0c5f536c"),
    "sort": (693, 690, "7221c719d1195fe59953008bc211d975f6caba7066820ac3f2a2670daae9ff34"),
    "receipt": (2283, 2280, "0f8e9977809416a60f218f91861f36b5472a5f7509faa673cbad4d0d77661786"),
    "garden": (1230, 1227, "d7163db2a898e0ddea0ebe952ff1dbfe1da07afb5be207c284bb68d3554a374f"),
    "iterator": (1225, 1222, "a2c3dc668d8c9e70628e041dd8ecfe8bb460696c0d3dc74144442cc0b2a3e99c"),
    "water": (5266, 5230, "1cd2d9f3d79af1c4b70d8e3d7eaf9afdee37f97b6c0c96f2e445f22c306a907e"),
    "jp": (3030, 2957, "06c2605dd2e260957ecf558b1935b9eb8136f80bd9847cb4c21a1f50e8d0bde5"),
    "balance": (651, 648, "684940a15da9a206b978cef6f2e49cea9c6ae1246d8a6f16eca55ae0a51fa52d"),
    "reconcile": (1029, 1026, "20527c67d8b4fef049b73bd0dc08d12daa41a50a08cb0c3cfbdaa1cdc1b79d76"),
}


def check(rows, original_server=False, low=False):
    reference = LOW if low else REFERENCE
    effort = "low" if low else None
    forward = list(REFERENCE)
    reverse = forward[:1] + forward[:0:-1]
    if [r["case"] for r in rows] not in (forward, reverse):
        raise ValueError("Expected the warmup and all 24 prompts in forward or reverse order")
    if len({r["req_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate request ID")
    for row in rows:
        name = row["case"]
        warmup = name == "warmup"
        if row["max_tokens"] != (96 if warmup else 8192) or row.get("reasoning_effort") != effort:
            raise ValueError(f"{name} needs the standard budget and reasoning_effort={effort!r}")
        # 47e7088 reported stop even when the warmup hit its 96-token limit.
        expected = "length" if warmup and not original_server else "stop"
        if row["finish"] != expected:
            raise ValueError(f"{name} expected {expected}, got {row['finish']}")
        if (row["pieces"], row["sha256"]) != reference[name][1:]:
            raise ValueError(f"{name} differs from the reference stream")
        first, answer, end = row["first_ms"], row["first_answer_ms"], row["total_ms"]
        if first != row["first_reasoning_ms"] or not 0 < first <= end or not math.isfinite(end):
            raise ValueError(f"{name} has invalid stream timing")
        if warmup:
            if answer is not None:
                raise ValueError("Unexpected answer text in the warmup")
        elif answer is None or not first <= answer <= end:
            raise ValueError(f"{name} has no timed answer")


def speed(rows, log, original_server=False):
    """Aggregate only timed decode tokens. Exclude warmup and first predictions."""
    reference = LOW if rows[0].get("reasoning_effort") == "low" else REFERENCE
    lines = [line for line in log.splitlines() if line.startswith("[bloodchonk] #")]
    if len(lines) != len(rows):
        raise ValueError("Expected the rank-zero log for this pass alone")
    tokens, seconds = 0, 0.
    for i, (row, line) in enumerate(zip(rows, lines), 1):
        if not line.startswith(f"[bloodchonk] #{i} ") or row["req_id"] != f"bc-{i}":
            raise ValueError(f"Request ID mismatch at {row['case']}")
        fields = dict(re.findall(r"(\w+)=([^ )\s]+)", line))
        prompt, hit, new, gen = (int(fields[k]) for k in ("prompt", "hit", "new", "gen"))
        if (min(new, hit) < 0 or prompt != new + hit or prompt < 1
                or gen != reference[row["case"]][0]
                or fields.get("stream") != (None if original_server else "true")
                or not fields["dec"].endswith("tok/s")):
            raise ValueError(f"Invalid counters at {row['case']}")
        rate = float(fields["dec"].removesuffix("tok/s"))
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"Invalid decode speed at {row['case']}")
        if i > 1:
            tokens += gen - 1
            seconds += (gen - 1) / rate
    return tokens, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="serve_bench JSONL (default stdin)")
    parser.add_argument("--server", type=Path, help="also compute speed from the matching rank-zero log")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--low", action="store_true",
                      help="check the tuned low reasoning effort reference")
    mode.add_argument("--original-server", action="store_true",
                      help="require the old stop label on the capped warmup only")
    args = parser.parse_args()
    text = args.log.read_text(encoding="utf-8") if args.log else sys.stdin.read()
    rows = [json.loads(line) for line in text.splitlines()]
    check(rows, args.original_server, args.low)
    if args.server:
        tokens, seconds = speed(rows, args.server.read_text(encoding="utf-8"), args.original_server)
        print(f"{tokens} timed tokens in {seconds:.3f} s, {tokens / seconds:.2f} tokens/s")
    ref = "low effort" if args.low else "original plain greedy"
    print(f"PASS warmup and 24 complete replies match the {ref} streams")
    for key in ("first_ms", "first_answer_ms", "total_ms"):
        print(f"{key} median {statistics.median(row[key] for row in rows[1:]):.2f}")


if __name__ == "__main__":
    main()
