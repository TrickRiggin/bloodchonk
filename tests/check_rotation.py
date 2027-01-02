#!/usr/bin/env python3
"""Check a complete open/follow/edit/retry rotation on a fresh server."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


PHASES = ("open", "follow", "edit", "retry")


def check(visits, retries, log, n):
    """Join each client record to the corresponding request on rank zero."""
    if n < 1 or (len(visits), len(retries), len(log)) != (3*n, n, 4*n):
        raise ValueError(f"Expected {3*n} visits, {n} retries and {4*n} server records, "
                         f"got {len(visits)}, {len(retries)}, {len(log)}")
    groups = {phase: [] for phase in PHASES}
    for i, (row, line) in enumerate(zip(visits + retries, log)):
        phase = PHASES[i // n]
        case = f"{'edit' if phase == 'retry' else phase}-{i % n + 1}"
        if (row["case"] != case or row["req_id"] != f"bc-{i+1}" or
                not line.startswith(f"[bloodchonk] #{i+1} ")):
            raise ValueError(f"Expected {case} and server request #{i+1} in {phase}")
        times = [row[k] for k in ("first_ms", "first_answer_ms", "total_ms")]
        if (not all(t is not None and math.isfinite(t) and t > 0 for t in times)
                or times != sorted(times)):
            raise ValueError(f"Missing or out-of-order times on {case} in {phase}")
        if (row["finish"] != "stop" or row["max_tokens"] != 1024 or row["pieces"] < 1
                or not re.fullmatch("[a-f0-9]{64}", row["sha256"])):
            raise ValueError(f"Incomplete response on {case} in {phase}")
        fields = dict(re.findall(r"(\w+)=([^ )\s]+)", line))
        prompt, hit, new, gen = (int(fields[k]) for k in ("prompt", "hit", "new", "gen"))
        if (min(new, hit) < 0 or prompt != new + hit or prompt < 1
                or not 0 < gen <= row["max_tokens"] or fields["stream"] != "true"
                or fields["marker_hit"] not in ("true", "false")):
            raise ValueError(f"Invalid server counters on {case} in {phase}")
        result = dict(row, new=new, prompt=prompt, marker=fields["marker_hit"] == "true", gen=gen)
        if phase == "retry":
            edit = groups["edit"][i % n]
            for key in ("prompt", "gen", "pieces", "sha256"):
                if result[key] != edit[key]:
                    raise ValueError(f"Retry of {case} changed {key}")
        groups[phase].append(result)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("visits", type=Path, help="serve_bench --rotate-orders N --edit-orders JSONL")
    parser.add_argument("retries", type=Path, help="second pass restricted to edit-1 through edit-N")
    parser.add_argument("server", type=Path, help="rank zero log from this run alone")
    parser.add_argument("--sheets", type=int, default=400)
    args = parser.parse_args()

    def load(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    log = [line for line in args.server.read_text(encoding="utf-8").splitlines()
           if line.startswith("[bloodchonk] #")]
    groups = check(load(args.visits), load(args.retries), log, args.sheets)
    print("phase requests new_tokens full_hits marker_hits median_first_ms median_answer_ms")
    for phase, rows in groups.items():
        print(phase, len(rows), sum(r["new"] for r in rows), sum(r["new"] == 0 for r in rows),
              sum(r["marker"] for r in rows), f'{median(r["first_ms"] for r in rows):.3f}',
              f'{median(r["first_answer_ms"] for r in rows):.3f}')
    print(f"PASS {4*args.sheets} requests and {args.sheets} matching retries")


if __name__ == "__main__":
    main()
