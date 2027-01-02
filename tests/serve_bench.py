#!/usr/bin/env python3
"""Serial, repeatable SSE workloads. Record wall clock independently of server timing."""
import argparse
import hashlib
import http.client
import json
import random
import string
import time
import urllib.parse
from contextlib import closing, contextmanager
from pathlib import Path


def fresh_replies(order, budget=192):
    """Use a newly loaded server for each pass. The warmup always runs first."""
    prompts = json.loads(Path(__file__).with_name("fresh_prompts.json").read_text(encoding="utf-8"))
    yield "warmup", [{"role": "user", "content": prompts.pop("warmup")}], 96, None
    names = reversed(prompts) if order == "reverse" else prompts
    for name in names:
        yield name, [{"role": "user", "content": prompts[name]}], budget, None


def turnover_count(histories, overflow_mib):
    # At TP4 each compact chat takes over 14 MiB, even for one token.
    # A bank can lend 64 checkpoints of 14,808,064 bytes apiece.
    # Include the largest possible loan so a cold run cannot hit one.
    if overflow_mib == 0:
        return histories
    budget = (overflow_mib << 20) + 64 * 14_808_064 * histories
    return histories + budget // (14 << 20) + 1


def cases(long=True):
    def swap(text, count):
        return [{"role": "user", "content": text}], count

    yield "warmup", *swap("Explain rainfall in the Pacific Northwest.", 96)
    for i in range(3):
        for label, prompt in (
            ("prose", "Explain how cities keep water flowing during power outages. Give at least five detailed examples with tradeoffs."),
            ("code", "Write a complete Rust implementation of an LRU cache with generics and unit tests. Explain the complexity."),
            ("math", "How many subsets of {1,2,...,20} have a sum divisible by 5? Give a rigorous proof with two methods."),
        ):
            yield f"{label}-{i+1}", *swap(prompt, 256)
    if not long:
        return
    for n in (128, 512, 1024, 2048, 4096, 8192):
        text = (" east" if n.bit_length() % 2 else " west") * (n - 3)
        yield f"pp{n}", *swap(text, 8)
    a = [{"role": "user", "content": " north" * 8189}]
    b = [{"role": "user", "content": " south" * 8189}]
    q = [{"role": "user", "content": " road" * 30}]
    yield "a", a, 8
    yield "a+32", a + q, 64
    yield "repeat", a + q, 64
    yield "edit", a + [{"role": "user", "content": " bridge" * 30}], 64
    yield "b", b, 8
    yield "a-again", a + q, 64


def order_sheet(base):
    """A synthetic pick list. A stable identifier maps to an arbitrary code."""
    lines = [("The following list is the entire dispatch sheet for today. Use the requested order only. "
              "Return just its six-letter pickup code in uppercase, without other words or formatting.")]
    codes = {}
    for i in range(156):
        number = base + i * 7
        value = (number * 178919177 + 43798125) % 26**6
        code = "".join(string.ascii_uppercase[(value // 26**j) % 26] for j in range(6))
        codes[number] = code
        lines.append(f"Service order {number} at {102 + i*2} Route {10 + i%8}. The assigned crew is {2 + i%5}. "
                     f"The pickup code for this order is {code}. Collect the transformer from bay {1 + i%9} "
                     "and sign the release sheet.")
    return {"role": "system", "content": "\n".join(lines)}, codes


def ask_order(number):
    return {"role": "user", "content": f"Which pickup code goes with service order {number}?"}


def service_orders():
    a, codes_a = order_sheet(10800)
    b, codes_b = order_sheet(23100)
    first, second, other = 10800 + 87*7, 10800 + 33*7, 23100 + 115*7
    start = [a, ask_order(first)]
    follow = start + [{"role": "assistant", "content": codes_a[first]}, ask_order(second)]
    yield "open", start, 1024, codes_a[first]
    yield "followup", follow, 1024, codes_a[second]
    yield "other", [b, ask_order(other)], 1024, codes_b[other]
    yield "return", follow, 1024, codes_a[second]
    yield "retry", follow, 1024, codes_a[second]
    # A previous response cannot answer either of these new questions.
    # Separate a cold switch, an identical retry and a useful shared prefix.
    new_b, new_a = 23100 + 48*7, 10800 + 129*7
    b_next = [b, ask_order(other), {"role": "assistant", "content": codes_b[other]}, ask_order(new_b)]
    yield "switch-followup", b_next, 1024, codes_b[new_b]
    yield "switch-edit", follow[:-1] + [ask_order(new_a)], 1024, codes_a[new_a]


def rotated_orders(sheets=8, edit=False, first_sheet=0):
    """Return to each distinct conversation with a new question."""
    for label in (("open", "follow", "edit") if edit else ("open", "follow")):
        for i in range(first_sheet, first_sheet + sheets):
            base = 32000 + 5000 * i
            sheet, codes = order_sheet(base)
            first_row = (17 * i + 29) % len(codes)
            second_row = (140 - 16 * i) % len(codes)
            if first_row == second_row:
                second_row = (second_row + 1) % len(codes)
            first = base + first_row * 7
            target = first
            messages = [sheet, ask_order(first)]
            if label != "open":
                row = second_row
                if label == "edit":
                    row = (53 * i + 81) % len(codes)
                    while row in (first_row, second_row):
                        row = (row + 1) % len(codes)
                target = base + row * 7
                messages += [{"role": "assistant", "content": codes[first]}, ask_order(target)]
            yield f"{label}-{i+1}", messages, 1024, codes[target]


def immediate_edits(sheets):
    """Open, follow up, change the last question, undo it and restore the change."""
    for i in range(sheets):
        start, follow, edit = rotated_orders(1, True, i)
        yield start
        yield follow
        yield edit
        yield f"undo-{i + 1}", *follow[1:]
        yield f"redo-{i + 1}", *edit[1:]


def long_orders():
    """Switch among four unrelated documents spanning both memory layouts."""
    docs = []
    for i, sections in enumerate((3, 5, 9, 17)):
        lines = []
        codes = {}
        for section in range(sections):
            part, keys = order_sheet(102000 + i * 100000 + section * 1600)
            # Keep one instruction header and all the service orders.
            lines.extend(part["content"].splitlines()[1 if section else 0:])
            codes.update(keys)
        assert len(codes) == len(set(codes.values())) == 156 * sections
        sheet = {"role": "system", "content": "\n".join(lines)}
        keys = list(codes)
        a, b, c, d = [keys[int(len(keys) * pos) + i] for pos in (.75, .23, .49, .91)]
        start = [sheet, ask_order(a)]
        follow = start + [{"role": "assistant", "content": codes[a]}, ask_order(b)]
        edit = follow[:-1] + [ask_order(c)]
        extend = follow + [{"role": "assistant", "content": codes[b]}, ask_order(d)]
        docs.append(((start, codes[a]), (follow, codes[b]), (edit, codes[c]),
                     (edit, codes[c]), (extend, codes[d])))
    for turn, label in enumerate(("open", "follow", "edit", "retry", "extend")):
        for i, doc in enumerate(docs):
            messages, expected = doc[turn]
            yield f"{label}-{i}", messages, 1024, expected


def pasted_orders(sheets=16):
    """Replace a question at the end of a long single user message."""
    for label in ("original", "edited"):
        for i in range(sheets):
            base = 860000 + 5000 * i
            doc, codes = order_sheet(base)
            k = (37 * i + 31 + (93 if label == "edited" else 0)) % len(codes)
            order = base + 7 * k
            messages = []
            if i % 2:
                messages.append({"role": "system", "content":
                                 "You are helping a dispatcher with material releases. "
                                 "Check the service order carefully. Always return just its six-letter pickup code."})
            msg = f"Release file {base}.\n" + doc["content"] + "\n\n" + ask_order(order)["content"]
            messages.append({"role": "user", "content": msg})
            yield f"{label}-{i + 1}", messages, 1024, codes[order]


def trimmed_orders():
    """Edit the middle of a long sheet and later recover the entire original."""
    case = 0
    for size in (17, 6, 2):
        lines, codes = [], {}
        for j in range(size):
            block, keys = order_sheet(300000 + size * 30000 + j * 1711)
            header, *section = block["content"].splitlines()
            lines.extend(section)
            codes.update(keys)
        numbers = list(codes)
        for percent in (100, 21, 38, 52, 64, 75, 86, 94, 97, 99, 100):
            end = len(numbers) * percent // 100
            number = numbers[end - 7]
            body = "\n".join([header, *lines[:end]])
            sheet = {"role": "system", "content": body}
            yield f"doc{size}-{case}", [sheet, ask_order(number)], 512, codes[number]
            case += 1


def alternating_sheets():
    """Reopen and edit twelve large sheets across eight active histories."""
    docs = []
    for i in range(12):
        codes, rows = {}, []
        for j in range(3 + i % 3):
            sheet, section = order_sheet(1100000 + i * 18000 + j * 1800)
            heading, *entries = sheet["content"].splitlines()
            rows.extend(entries)
            codes.update(section)
        docs.append((heading, rows, codes))
    for cycle, name in enumerate(("open", "cut", "expand", "edit", "restore")):
        for i, (heading, rows, codes) in enumerate(docs):
            percent = (100, 28 + 7 * (i % 5), 80 + i, 52 + (13 * i % 21), 100)[cycle]
            end = len(rows) * percent // 100
            number = list(codes)[end - 4 - i % 4]
            body = "\n".join([heading, *rows[:end]])
            yield f"{name}-{i+1}", [{"role": "system", "content": body}, ask_order(number)], 512, codes[number]


def short_systems():
    """Sixteen headers per template boundary from four to nine Tekken tokens."""
    langs = ["French", "English", "German", "Spanish", "Italian", "Japanese", "Chinese", "Korean",
             "Polish", "Danish", "Dutch", "Russian", "Arabic", "Hindi", "Swedish", "Turkish"]
    short = "French English German Spanish Italian Japanese Chinese Dutch Russian Hindi Latin Thai Direct Simple Brief Short"
    five = "French. English. German. Spanish. Italian. Japanese. Chinese. Korean Polish Danish Dutch. Russian. Arabic Hindi. Turkish Greek"
    headers = [(4, short.split()), (5, five.split())]
    six = []
    for lang in langs[:12]:
        if lang in ("Korean", "Polish", "Danish"):
            six.append(f"{lang}.")
        six.append(f"Use {lang}.")
    headers.append((6, six + ["Arabic."]))
    headers.append((7, [f"Write in {lang}." for lang in langs[:14]] + ["Swedish.", "Write in Swedish."]))
    headers.append((8, [f"Write only in {lang}." for lang in langs]))
    forms = ("Always reply only in {}.", "Use plain and simple {}.", "Use {} for each answer.")
    headers.append((9, [form.format(lang) for lang in langs[:6] for form in forms][:16]))
    questions = [
        "Describe why a kite can fly.", "Explain the tides in one sentence.",
        "Summarize this for a child: a flashing blue light means wait.",
        "What is the first month of spring in the southern hemisphere?",
        "Give me three good names for a coffee shop.", "Translate the word apple.",
        "Can I paint a plastic box?", "Why do we hear thunder after lightning?",
        "Write a polite email explaining that your train is late.",
        "Compare mountains and hills in a few words.", "Name one example of a renewable material.",
        "Tell me why a plane looks so small when it is up in the sky.",
    ]
    rng = random.Random(577)
    pairs = [(cut, system) for cut, group in headers for system in group]
    rng.shuffle(pairs)
    for i, (cut, system) in enumerate(pairs, 1):
        for turn, question in enumerate(rng.sample(questions, 4)):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
            yield f"header-{cut}-{i}-{turn}", messages, 2, None


def amended_orders(sheets=16):
    """Correct actual pickup codes at different places in the same lists."""
    records = []
    for i in range(sheets):
        base = 32000 + 5000 * i
        sheet, codes = order_sheet(base)
        records.append((base, sheet["content"].splitlines(), codes))
    for label in ("open", "tail", "middle", "body", "retry"):
        for i, (base, lines, codes) in enumerate(records):
            row = {"open": (17 * i + 29) % len(codes), "tail": 154 - i % 4,
                   "middle": 111 + (i * 7) % 26, "body": 25 + (i * 13) % 77,
                   "retry": 25 + (i * 13) % 77}[label]
            number = base + 7 * row
            if label not in ("open", "retry"):
                old = codes[number]
                new = old[1:] + old[0]
                if new == old:
                    new = ("A" if old[0] != "A" else "B") + old[1:]
                assert lines[row + 1].count(old) == 1
                lines[row + 1] = lines[row + 1].replace(old, new)
                codes[number] = new
            system = {"role": "system", "content": "\n".join(lines)}
            yield f"{label}-{i+1}", [system, ask_order(number)], 1024, codes[number]


def restored_orders():
    """Bring eight archived sheets back and shorten the restored copies."""
    jobs = list(rotated_orders(8))[:8]
    for phase in ("open", "away", "restore", "trim", "shorten"):
        for i, (_, messages, limit, expected) in enumerate(jobs):
            name = f"{phase}-{i+1}"
            if phase == "away":
                yield name, [{"role": "user", "content": f"{i} archive turnover probe"}], 4, None
            elif phase in ("open", "restore"):
                yield name, messages, limit, expected
            else:
                base = 32000 + 5000 * i
                sheet, codes = order_sheet(base)
                end = (145 - 6 * i) if phase == "trim" else (45 + 7 * i)
                sheet["content"] = "\n".join(sheet["content"].splitlines()[:end+1])
                number = base + 7 * (end - 7)
                yield name, [sheet, ask_order(number)], 1024, codes[number]


def retry_starts():
    """Measure one visible piece after the hidden marker, then complete the same replies."""
    sheets = list(rotated_orders(16))[:16]

    def visit(phase, i, partial=False):
        _, messages, budget, code = sheets[i]
        return f"{phase}-{i+1}", messages, 2 if partial else budget, None if partial else code

    for i in range(8):
        yield visit("open", i)
    rng = random.Random(570)
    for trial in range(32):
        indices = list(range(8))
        rng.shuffle(indices)
        for i in indices:
            yield visit(f"start-{trial+1}", i, partial=True)
    for i in range(8):
        yield visit("active", i)
    for i in range(8, 16):
        yield visit("open", i)
    for i in range(16):
        yield visit("return", i)


def revisions():
    """Two visits per system prompt. Include both small edits and unrelated follow-ups."""
    edits = [
        ("notice", "You write concise building notices.",
         "Announce a freight elevator closure on {} for maintenance. Offer one practical tip.",
         "Tuesday", "Friday"),
        ("pickup", "You confirm orders for a bakery.",
         "Write a two-sentence pickup reminder for {}. The order is two lemon tarts and a rye loaf.",
         "Yoko", "Cristina"),
        ("chairs", "You plan event seating.",
         "There are 18 chairs per full row. For {} guests, how many rows do I need and how many seats are empty?",
         "145", "154"),
        ("round", "You write unit tests.",
         "Give two edge cases for {} in Python. Include the exact expected results.",
         "math.ceil", "math.floor"),
        ("trail", "You help a family get organized.",
         "Write a packing list of exactly five items for {} in the rain. Give a short reason for each item.",
         "a day hike", "a bicycle commute"),
        ("plan", "You coordinate a small moving crew.",
         "We need to move {} identical boxes. The lift takes twelve at a time. Plan the trips and state the last load.",
         "82", "97"),
        ("sort", "You coach someone learning the command line.",
         "Show the steps to order a text file by the {} field with a stable sort. Assume tab-separated input.",
         "third", "second"),
        ("french", "Tu aides à rédiger des invitations.",
         "Écris un court message pour inviter {} à un pique-nique dimanche. Demande si elle apporte un dessert.",
         "Élodie", "Léa"),
        ("tea", "あなたはお店のスタッフです。",
         "{}の入荷を知らせる短いメッセージを作ってください。試飲のお誘いも入れてください。",
         "ほうじ茶", "緑茶"),
        ("time", "You help travelers follow a schedule.",
         "The train leaves at {} and arrives one hour and 49 minutes later. What is the arrival time?",
         "09:16", "23:41"),
        ("spanish", "Responde en español y evita la jerga.",
         "Explícale a un niño de siete años cómo funciona {} en tres frases.",
         "un reloj de arena", "una brújula"),
        ("table", "You keep an inventory for a bicycle workshop.",
         "Return a two-column Markdown table of item and count. We received 4 tires, {} tubes, and 12 lights.",
         "seven", "eleven"),
        ("type", "You review TypeScript interfaces.",
         "Define a generic {} type for a successful parse or a failure with an error message. Show both values.",
         "ReadResult", "ParseOutcome"),
        ("slogan", "You help a volunteer sign painter.",
         "Suggest three signs, each seven words or fewer, for {}. Include a gentle joke.",
         "a library book swap", "a neighborhood plant exchange"),
        ("place", "You design puzzles for a magazine.",
         "Write a one-line clue leading to the word {}. Keep the answer out of your clue.",
         "umbrella", "lantern"),
        ("split", "You manage a team calendar.",
         "Split a 90-minute meeting into {} equal sessions with one five-minute break between sessions. Show the timing.",
         "two", "three"),
    ]
    switches = [
        ("style", "You are a copy editor.",
         "Rewrite 'We are experiencing delays' in plain language.",
         "Give me a numbered checklist for proofreading tables in a report."),
        ("lesson", "You tutor arithmetic.",
         "Explain the denominator of a fraction with a pizza example.",
         "What is the smallest positive multiple of 6, 9 and 10? Show the steps."),
        ("route", "You help visitors get around a campus.",
         "Give directions from the entrance to the cafe, two doors down on the right.",
         "Draft a short message about lost keys with a green tag."),
        ("meter", "You help me write songs using original lyrics.",
         "Make a two-line rhyme about a red wheelbarrow.",
         "Explain iambic meter and give a new example."),
        ("garden", "You edit a gardening newsletter.",
         "Suggest three headlines for an article about compost.",
         "Translate 'Our garden is open on Sundays' into German."),
        ("format", "You support a classroom.",
         "List three animals that hatch from eggs.",
         "Return the numbers one to four as a JSON array of number words."),
        ("code", "You help with small programming tasks.",
         "Implement string reversal by character in Rust.",
         "Give a SQLite query counting books grouped by author in a books table."),
        ("invoice", "You handle customer messages for a fictional print shop.",
         "Write a short thank you for ordering a poster.",
         "We have a new address. Write a brief change of address notice with a placeholder for it."),
    ]
    for name, system, pattern, old, new in edits:
        for stage, value in (("open", old), ("edit", new)):
            yield (f"{stage}-{name}", [{"role": "system", "content": system},
                                        {"role": "user", "content": pattern.format(value)}], 384, None)
    for name, system, old, new in switches:
        for stage, question in (("open", old), ("switch", new)):
            yield (f"{stage}-{name}", [{"role": "system", "content": system},
                                        {"role": "user", "content": question}], 384, None)


def message_reuse(inline=False):
    """Keep the notes fixed. Change the last question in this message or the next."""
    samples = [
        "W-1234 San Juan #212-42 cable [OH-A1-6] 12.3 KV \n",
        "海賊王に俺はなる 🏴‍☠️ mañana piñata e\u0301 - 20311292031.   \n\t",
    ]
    for idx, text in enumerate(samples):
        notes = ("Reference notes:\n" + text * 4200 +
                 "\nEnd of notes. Reply with only the two uppercase letters in the question. No punctuation.")
        keys = ["AB"] * 9 + ["CL", "DM", "EN", "FO", "GP", "HQ", "IR", "JS"]
        for i, key in enumerate(keys):
            group = "open" if i == 0 else "retry" if i <= 8 else "edit"
            rows = [{"role": "system", "content": notes},
                    {"role": "user", "content": f"Repeat the code {key} and nothing else."}]
            if inline:
                rows = [{"role": "user", "content": notes + " " + rows[-1]["content"]}]
            yield f"{idx}-{group}-{i}", rows, 96, None


@contextmanager
def open_chat(url, body):
    parsed = urllib.parse.urlsplit(url)
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    data = json.dumps(body)
    with closing(cls(parsed.netloc, timeout=600)) as conn:
        t0 = time.perf_counter()
        conn.request("POST", parsed.path + "/chat/completions", data, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError((response.status, response.read()[:512]))
            yield response, t0


def turnover(url, text):
    # A one-token request can end on a hidden reasoning marker. Read
    # non-streaming usage so a valid empty piece cannot mask a failed run.
    body = {"model": "nemochonk-flash-422b", "messages": [{"role": "user", "content": text}],
            "stream": False, "max_tokens": 1, "temperature": 0}
    with open_chat(url, body) as (response, _):
        data = json.load(response)
    if data["usage"]["completion_tokens"] != 1 or data["choices"][0]["finish_reason"] not in ("stop", "length"):
        raise RuntimeError("incomplete turnover request")


def request(url, messages, count, expected=None, effort=None):
    body = {"model": "nemochonk-flash-422b", "messages": messages, "stream": True,
            "max_tokens": count, "temperature": 0}
    if effort is not None:
        body["reasoning_effort"] = effort
    with open_chat(url, body) as (response, t0):
        return read_stream(response, t0, count, expected)


def read_stream(response, t0, count, expected):
    first = {}
    metadata = None
    finish = None
    pieces = []
    done = False
    for raw in response:
        if not raw.startswith(b"data: "):
            continue
        if raw.strip() == b"data: [DONE]":
            done = True
            break
        event = json.loads(raw[6:])
        event_key = event["id"], event["created"], event["model"]
        if metadata is None:
            metadata = event_key
        if metadata != event_key:
            raise ValueError("Request ID, creation time or model changed during stream")
        req_id = event["id"]
        choice = event["choices"][0]
        if choice.get("finish_reason"):
            finish = choice["finish_reason"]
        delta = choice["delta"]
        # The role event and the implicit [THINK] marker are not text.
        for field in ("reasoning_content", "content"):
            if delta.get(field):
                if field not in first:
                    first[field] = round(1000 * (time.perf_counter() - t0), 3)
                pieces.append([field, delta[field]])
    end = time.perf_counter()
    if not done or not pieces or finish not in ("stop", "length"):
        raise RuntimeError("No visible tokens or incomplete SSE stream")
    if expected is not None:
        answer = "".join(text for field, text in pieces if field == "content")
        if answer != expected or finish != "stop":
            raise AssertionError(f"{req_id} expected {expected!r}, got {answer!r} ({finish})")
    return {
        "req_id": req_id,
        "finish": finish,
        "max_tokens": count,
        "first_ms": min(first.values()),
        "first_reasoning_ms": first.get("reasoning_content"),
        "first_answer_ms": first.get("content"),
        "total_ms": round(1000 * (end - t0), 3),
        "pieces": len(pieces),
        "first_sha256": hashlib.sha256(json.dumps(pieces[:1], ensure_ascii=False).encode()).hexdigest(),
        "sha256": hashlib.sha256(json.dumps(pieces, ensure_ascii=False).encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--decode-only", action="store_true")
    suite.add_argument("--fresh-replies", choices=("forward", "reverse"),
                       help="warm up once, then stream 24 distinct prompts on a fresh server")
    parser.add_argument("--fresh-tokens", type=int,
                        help="output budget after the warmup for --fresh-replies (default 192)")
    suite.add_argument("--orders", action="store_true",
                       help="time first answer text on two synthetic dispatch sheets and check the pickup codes")
    suite.add_argument("--immediate-edits", type=int, metavar="N",
                       help="edit and undo a follow-up before leaving each of N orders")
    suite.add_argument("--rotate-orders", type=int, nargs="?", const=8, metavar="SHEETS",
                       help="open dispatch sheets (default 8) and return for a different code on each")
    suite.add_argument("--short-systems", action="store_true",
                       help="send four different questions under each of 96 short system messages")
    suite.add_argument("--amend-orders", type=int, nargs="?", const=16, metavar="SHEETS",
                       help="correct codes near the end, middle and earlier in each sheet, then retry")
    suite.add_argument("--restore-orders", action="store_true",
                       help="reopen eight archived sheets, then shorten each restored copy twice")
    suite.add_argument("--retry-starts", action="store_true",
                       help="retry 8 prompts through first text and verify complete responses across 16 sheets")
    suite.add_argument("--revisions", action="store_true",
                       help="compare 16 small edits and 8 changed tasks with the same system message")
    suite.add_argument("--message-reuse", action="store_true",
                       help="retry and edit prompts with unchanged English and multilingual bodies (131072 context)")
    suite.add_argument("--alternate-orders", action="store_true",
                       help="trim and reopen twelve long documents across eight active chats")
    suite.add_argument("--trim-orders", action="store_true",
                       help="cut and reopen 13K, 41K and 115K dispatch sheets (131072 context)")
    parser.add_argument("--between-visits", action="store_true",
                        help="with --trim-orders, insert one new short chat per active history before each return")
    suite.add_argument("--inline-edits", action="store_true",
                       help="retry and edit the question inside a single 100K or 121K user message")
    suite.add_argument("--long-orders", action="store_true",
                       help="switch among four 20K–116K documents, edit, retry and extend (131072 context)")
    suite.add_argument("--pasted-orders", type=int, nargs="?", const=16, metavar="SHEETS",
                       help="paste each sheet and question together, evict active histories and edit the question")
    parser.add_argument("--edit-orders", action="store_true",
                        help="with --rotate-orders, replace each final question on a third pass")
    parser.add_argument("--reasoning-effort", choices=("low", "high", "max"))
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--reference", type=Path, help="compare all streamed pieces with a previous JSONL run")
    parser.add_argument("--histories", type=int, default=8, help="active histories for prefill and archive experiments")
    parser.add_argument("--overflow-mib", type=int, default=0,
                        help="server's compact prefix memory in MiB for --isolate-prefill")
    parser.add_argument("--isolate-prefill", action="store_true",
                        help="evict all histories with unique short prompts before each pp case")
    args = parser.parse_args()
    if args.fresh_tokens is not None and (not args.fresh_replies or args.fresh_tokens < 1):
        parser.error("--fresh-tokens needs --fresh-replies and a positive output budget")
    if args.between_visits and not args.trim_orders:
        parser.error("--between-visits requires --trim-orders")
    if args.edit_orders and args.rotate_orders is None:
        parser.error("--edit-orders requires --rotate-orders")
    if args.overflow_mib < 0 or args.histories < 1:
        parser.error("set a positive count of histories and a nonnegative overflow capacity")
    reference = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            row = json.loads(line)
            reference[row["case"]] = row
    seen = set()
    if args.immediate_edits is not None:
        if args.immediate_edits < 1:
            parser.error("--immediate-edits needs at least one order")
        rows = immediate_edits(args.immediate_edits)
    elif args.rotate_orders is not None:
        if args.rotate_orders < 1:
            parser.error("--rotate-orders needs at least one sheet")
        rows = rotated_orders(args.rotate_orders, args.edit_orders)
    elif args.pasted_orders is not None:
        if args.pasted_orders < 1:
            parser.error("--pasted-orders needs at least one sheet")
        rows = pasted_orders(args.pasted_orders)
    elif args.amend_orders is not None:
        if args.amend_orders < 1:
            parser.error("--amend-orders needs at least one sheet")
        rows = amended_orders(args.amend_orders)
    elif args.restore_orders:
        rows = restored_orders()
    elif args.short_systems:
        rows = short_systems()
    elif args.retry_starts:
        rows = retry_starts()
    elif args.revisions:
        rows = revisions()
    elif args.trim_orders:
        rows = trimmed_orders()
    elif args.alternate_orders:
        rows = alternating_sheets()
    elif args.message_reuse or args.inline_edits:
        rows = message_reuse(args.inline_edits)
    elif args.long_orders:
        rows = long_orders()
    elif args.fresh_replies:
        rows = fresh_replies(args.fresh_replies, args.fresh_tokens or 192)
    elif args.orders:
        rows = service_orders()
    else:
        rows = (row + (None,) for row in cases(not args.decode_only))
    body_checks = {}
    evict_pasted = args.pasted_orders is not None
    for name, messages, count, expected in rows:
        if not args.only or name in args.only:
            if args.between_visits and seen:
                for i in range(args.histories):
                    turnover(args.url, f"{i} shelf for {name}")
            if evict_pasted and name.startswith("edited-"):
                # A shared system message can keep an early conversation
                # active. Make every edited sheet exercise compact storage.
                for i in range(args.histories):
                    request(args.url, [{"role": "user", "content": f"{i} archive turnover probe"}], 4)
                evict_pasted = False
            if name.startswith("pp") and args.isolate_prefill:
                # A new set of distinct prompts avoids the repeated-scan
                # policy retaining warm samples across benchmark runs.
                sequence = time.time_ns()
                for i in range(turnover_count(args.histories, args.overflow_mib)):
                    turnover(args.url, f"{i} {name} {sequence}")
            if args.reference and reference[name].get("reasoning_effort") != args.reasoning_effort:
                raise ValueError(f"{name} uses a different reasoning effort")
            result = dict(case=name, **request(args.url, messages, count, expected, args.reasoning_effort))
            if args.reasoning_effort:
                result["reasoning_effort"] = args.reasoning_effort
            if args.immediate_edits is not None:
                label, key = name.split("-")
                original = {"undo": "follow", "redo": "edit"}.get(label)
                if original is None:
                    body_checks[name] = result["sha256"]
                elif original + "-" + key in body_checks and result["sha256"] != body_checks[original + "-" + key]:
                    raise AssertionError(f"{name} changed the complete response")
            if args.retry_starts:
                key = name.rsplit("-", 1)[1]
                if name.startswith("open-"):
                    body_checks[key] = result
                elif name.startswith("start-"):
                    if result["pieces"] != 1 or result["finish"] != "length":
                        raise AssertionError(f"{name} expected one visible piece after the reasoning marker")
                    if key in body_checks and result["sha256"] != body_checks[key]["first_sha256"]:
                        raise AssertionError(f"{name} changed the first visible piece")
                elif key in body_checks and result["sha256"] != body_checks[key]["sha256"]:
                    raise AssertionError(f"{name} changed the complete response")
            if args.short_systems and (result["pieces"] != 1 or result["finish"] != "length"):
                raise AssertionError(f"{name} expected one visible piece after the reasoning marker")
            if (args.trim_orders or args.alternate_orders or args.amend_orders
                    or (args.restore_orders and not name.startswith("away-"))):
                # Reopening the full sheet must reproduce the complete stream,
                # including the reasoning preceding the six-letter answer.
                key = messages[0]["content"], messages[1]["content"]
                if body_checks.setdefault(key, result["sha256"]) != result["sha256"]:
                    raise AssertionError(f"{name} changed after editing and restoring a sheet")
            if args.message_reuse or args.inline_edits:
                doc, group, _ = name.split("-")
                if group == "open":
                    body_checks[doc] = result["sha256"]
                elif group == "retry" and doc in body_checks and result["sha256"] != body_checks[doc]:
                    raise AssertionError(f"{name} changed the response on an identical retry")
            print(json.dumps(result), flush=True)
            seen.add(name)
            if args.reference:
                for field in ("finish", "max_tokens", "pieces", "sha256"):
                    if result[field] != reference[name][field]:
                        raise AssertionError(f"{name} changed {field}")
    if args.only and set(args.only) != seen:
        raise ValueError(f"unknown or skipped cases: {set(args.only) - seen}")
