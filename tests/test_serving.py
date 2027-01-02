#!/usr/bin/env python3
"""Black-box cache and stream checks. Run on an idle, dedicated BloodChonk endpoint.

Issues serial synthetic chat completions, including deliberate LRU eviction.
No server-side reset or diagnostic endpoint is needed.
"""
import argparse
import http.client
import json
import time
from urllib.parse import urlsplit

from serve_bench import turnover_count

MODEL = "nemochonk-flash-422b"


def user(text):
    return {"role": "user", "content": text}


def post(url, messages, count, stream=False, status=200, **settings):
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = cls(url.netloc, timeout=600)
    data = json.dumps(dict(model=MODEL, messages=messages, max_tokens=count, stream=stream, temperature=0, **settings))
    try:
        conn.request("POST", url.path.rstrip("/") + "/chat/completions", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != status:
            raise AssertionError((response.status, response.read()[:512]))
        if stream:
            assert response.getheader("Content-Type", "").startswith("text/event-stream")
            return read_stream(response)
        return json.load(response)
    finally:
        conn.close()


def read_stream(response):
    meta = None
    text = {}
    finished = None
    first = True
    for line in response:
        if not line.strip():
            continue
        assert line.startswith(b"data: "), line[:120]
        if line.strip() == b"data: [DONE]":
            assert not first and finished in ("stop", "length")
            return text, finished
        assert not finished
        event = json.loads(line[6:])
        assert event["object"] == "chat.completion.chunk" and event["model"] == MODEL
        current = event["id"], event["created"]
        if first:
            meta = current
            assert abs(time.time() - event["created"]) < 600
        assert current == meta
        choice = event["choices"][0]
        if first:
            assert choice["delta"]["role"] == "assistant"
            first = False
        for k, value in choice["delta"].items():
            if k == "role":
                text[k] = value
            else:
                text[k] = text.get(k, "") + value
        finished = choice["finish_reason"]
    raise AssertionError("stream ended without [DONE]")


def check_settings(url):
    rows = [user("What is 126 times 9?")]
    plain = post(url, rows, 8)
    n = plain["usage"]["prompt_tokens"]
    assert post(url, rows, 8, reasoning_effort=None)["choices"] == plain["choices"]
    for mode in ("low", "high", "max"):
        first = post(url, rows, 8, reasoning_effort=mode)
        # The setting changes token 11. Only the earlier prefix can match.
        assert first["usage"]["prompt_tokens"] == n + 12
        assert first["usage"]["prompt_tokens_details"]["cached_tokens"] <= 10
        again = post(url, rows, 8, reasoning_effort=mode)
        assert again["usage"]["prompt_tokens_details"]["cached_tokens"] == n + 12
        assert again["choices"] == first["choices"]
    for bad in ("medium", "none", "", [], 1, True):
        assert "error" in post(url, rows, 1, status=400, reasoning_effort=bad)
    assert post(url, rows, 8)["choices"] == plain["choices"]
    print("PASS reasoning settings, cache isolation and invalid values")


def exercise(url, context, histories, full_context, overflow_mib=0):
    def chat(label, rows, hit=None, length=None, count=12):
        t0 = time.perf_counter()
        body = post(url, rows, count)
        assert body["object"] == "chat.completion" and body["model"] == MODEL
        assert abs(time.time() - body["created"]) < 600
        usage = body["usage"]
        prompt = usage["prompt_tokens"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        done = usage["completion_tokens"]
        choice = body["choices"][0]
        assert 0 <= cached <= prompt and 0 < done <= count
        assert usage["total_tokens"] == prompt + done
        if hit is not None:
            assert cached == hit, (label, cached, hit)
        if length is not None:
            assert prompt == length, (label, prompt, length)
        if choice["finish_reason"] == "length":
            assert done == min(count, context - prompt + 1)
        else:
            assert choice["finish_reason"] == "stop"
        print(label, body["id"], f"hit={cached}/{prompt}", f"generated={done}",
              f"wall_ms={(time.perf_counter()-t0)*1000:.2f}", flush=True)
        return choice

    def flush(group):
        sequence = time.time_ns()
        for n in range(turnover_count(histories, overflow_mib)):
            chat(f"fill-{group}-{n}", [user(f"{n} {group} {sequence}")], count=1)

    flush("first")
    original = [user(" north" * 1021)]
    grow = original + [user(" road" * 30)]
    change = original + [user(" bridge" * 30)]
    chat("cold", original, 0, 1024)
    answer = chat("next-turn", grow, 1024, 1056)
    assert chat("retry", grow, 1056) == answer
    edit = chat("replace-question", change, 1024, 1056)
    chat("unrelated", [user(" south" * 253)], 0, 256)
    assert chat("return", grow, 1056) == answer
    assert chat("return-to-sibling", change, 1056) == edit
    flush("second")
    assert chat("cold-sibling", change, 0) == edit
    assert chat("cold-original", grow, 1024) == answer
    append = [user(" north" * 1053)]
    late_edit = [user(" north" * 1018 + " west north north")]
    chat("earlier-prompt", original, 1024, 1024)
    # The first delivery of this transcript included later turns. Rewind
    # to its initial question and edit that question in place.
    previous = [user(" valley" * 984)]
    transcript = previous + [{"role": "assistant", "content": " road" * 40},
                             user(" south" * 73), user(" west" * 70)]
    chat("whole-transcript", transcript, 0)
    chat("revisit-first-question", previous, 987, 987)
    previous_edit = [user(" valley" * 984 + " road" * 31)]
    previous_answer = chat("amend-first-question", previous_edit, 986, 1018)
    flush("transcript")
    assert chat("fresh-first-edit", previous_edit, 0, 1018) == previous_answer
    chat("edit-source", original, 0, 1024)
    extended = chat("append-within-message", append, 1023, 1056)
    late = chat("late-edit", late_edit, 1020, 1024)
    flush("third")
    assert chat("fresh-extended", append, 0, 1056) == extended
    # The first token of each new turn is [INST]. On TP4 the compact
    # pool enables reuse of that row on a short edit, up to, but never
    # including, the changed digit. Check an actual multi-token reply,
    # since the exact context limit only has room for a single prediction.
    opener = int(overflow_mib > 0 and histories > 1)
    parent = [user(" south" * 1005)]
    changed = parent + [user("1 plus two is what?")]
    chat("short-parent", parent, 0, 1008, count=1)
    chat("short-first", parent + [user("0 plus two is what?")], 1008, 1016, count=1)
    sibling = chat("short-sibling", changed, 1008 + opener, 1016, count=32)
    message = sibling["message"]
    assert message.get("reasoning_content") or message.get("content")
    assert chat("short-repeat", changed, 1016, 1016, count=32) == sibling
    flush("fourth")
    assert chat("fresh-edited", late_edit, 0, 1024) == late
    assert chat("fresh-sibling", changed, 0, 1016, count=32) == sibling

    # Touch the first history before admitting another. The second history
    # should be evicted even though the first was populated earlier.
    pool = [[user(f"{i} service order detail " + " note" * 20)] for i in range(histories+1)]
    for rows in pool[:-1]:
        chat("lru-insert", rows, 0, count=1)
    first = post(url, pool[0], 1)["usage"]
    assert first["prompt_tokens_details"]["cached_tokens"] == first["prompt_tokens"]
    chat("lru-replace", pool[-1], 0, count=1)
    chat("lru-survives", pool[0], first["prompt_tokens"], count=1)
    # Even a small enabled pool can borrow space for this short prompt.
    # Re-reading an evicted chat should restore its terminal state when possible.
    victim = first["prompt_tokens"] if overflow_mib else 0
    chat("lru-evicted", pool[1], victim, count=1)

    # A request ending at a previous turn must preserve every extended
    # history, including when the LRU is already full.
    starts = [[user(f"{i}" + " north"*508)] for i in range(histories)]
    lengths = []
    for rows in starts:
        usage = post(url, rows, 1)["usage"]
        lengths.append(usage["prompt_tokens"])
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
    followups = [rows + [user(" road"*14)] for rows in starts]
    answers = [chat("extend-each", rows, n, n+16, count=12)
               for rows, n in zip(followups, lengths)]
    for rows, n in zip(starts, lengths):
        chat("earlier-turn", rows, n, n, count=12)
    for rows, n, answer in zip(followups, lengths, answers):
        assert chat("preserved-continuation", rows, n+16, n+16, count=12) == answer

    # The hidden opening token consumes budget. A truncated response and a
    # full answer must agree between SSE and ordinary JSON.
    question = [user("What is 17 plus 25? Reply with just the number.")]
    for count in (1, 9, 1024):
        choice = chat("stream-reference", question, count=count)
        streamed, finish = post(url, question, count, stream=True)
        assert finish == choice["finish_reason"]
        streamed.setdefault("content", "")
        assert streamed == choice["message"], (count, "SSE text changed")
        if count == 1024:
            assert finish == "stop" and choice["message"]["content"].strip()
    if full_context:
        # The final input row can produce a token without committing
        # another KV row. A retry still has the full generation budget.
        flush("capacity")
        # Leave eight rows for the new turn. If that would end the
        # parent in the first nine rows of a 1,024-row chunk, move it
        # back to the chunk boundary. Otherwise a longer prompt can
        # require different projection math at that position.
        base = context - 8
        if 1 <= base % 1024 <= 9:
            base -= base % 1024
        near = [user(" north" * (base - 3))]
        part = chat("near-limit-first", near, 0, base, count=16)
        assert part["finish_reason"] == "length"
        assert chat("near-limit-retry", near, base, base, count=16) == part
        # One number plus the two template delimiters and enough
        # single-token words to reach the final position exactly.
        words = context - base - 3
        branches = [near + [user(str(i) + " road" * words)] for i in range(histories)]
        choices = []
        # A regular checkpoint every 64 rows can already include [INST].
        # Otherwise the short question has to fit a single wide chunk.
        stride = (base + 1) % 64 == 0
        wide = base % 1024 > 9 and not 1 <= context % 1024 <= 8
        shared = int(stride or (opener and wide))
        for i, full in enumerate(branches):
            expected = base + (shared if i else 0)
            final = chat("at-limit", full, expected, context, count=16)
            assert final["finish_reason"] == "length"
            choices.append(final)
        assert chat("near-limit-rewind", near, base, base, count=16) == part
        for full, final in zip(branches, choices):
            assert chat("at-limit-retry", full, context, context, count=16) == final

        # Push out the oldest full branch. Restoring it displaces the
        # next one, so one packed record suffices for a complete rotation.
        # None of these prompts had space for a post-marker checkpoint.
        # Require a full hit and compare the actual answer on every turn.
        packed = 14_808_064 + 165 * (13 * context - 1)
        if overflow_mib * 2**20 >= packed:
            chat("push-full-out", [user("Make room for a new conversation.")], 0, count=1)
            for i, full in enumerate(branches):
                assert chat("restore-full", full, context, context, count=16) == choices[i]
    post(url, question, 0, status=400)
    invalid = post(url, [user(" north" * (context-2))], 1, status=400)
    assert str(context+1) in invalid["error"]["message"]
    chat("after-invalid", question, count=2)
    check_settings(url)
    print("PASS chat cache, eviction, context limit, stream and non-stream parity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--context", type=int, default=131072, help="context configured on the tested server")
    parser.add_argument("--histories", type=int, default=8, help="server's configured prefix bank count")
    parser.add_argument("--overflow-mib", type=int, default=0,
                        help="server's configured compact prefix memory in MiB")
    parser.add_argument("--full-context", action="store_true",
                        help="also prefill to capacity and verify retries on the final KV row")
    args = parser.parse_args()
    if args.overflow_mib < 0 or args.histories < 1:
        parser.error("set a positive count of histories and a nonnegative overflow capacity")
    exercise(urlsplit(args.url), args.context, args.histories, args.full_context, args.overflow_mib)
