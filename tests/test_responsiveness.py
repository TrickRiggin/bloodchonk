#!/usr/bin/env python3
"""Exercise HTTP readiness on a dedicated BloodChonk server, including during inference.

Run against the raw loopback port (a local forward also works). The four-second
deadline here is the monitoring client's timeout, never a server-side limit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import http.client
import json
import socket
import statistics
import time
from urllib.parse import urlsplit

from test_serving import MODEL, post, read_stream, user


def request_data(message, count, stream=False):
    return json.dumps(dict(model=MODEL, messages=[user(message)], max_tokens=count,
                           stream=stream, temperature=0)).encode()


def raw_post(body):
    return (b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body)


def response(sock):
    with http.client.HTTPResponse(sock) as r:
        r.begin()
        assert r.status == 200, (r.status, r.read()[:256])
        return json.load(r)


def exercise(url):
    assert url.scheme == "http" and url.path.rstrip("/") == "/v1"
    addr = url.hostname, url.port or 80
    timings = []

    def probe(path="/health", method="GET", expected=200):
        start = time.perf_counter()
        with closing(http.client.HTTPConnection(*addr, timeout=4)) as client:
            client.request(method, path)
            r = client.getresponse()
            result = json.load(r)
            assert r.status == expected, (path, r.status, result)
        timings.append(1000 * (time.perf_counter() - start))
        if path == "/health":
            assert result["status"] == "ok" and result["engine"] == "bloodchonk"
            assert result["model"] == MODEL
        if path == "/v1/models":
            assert result["data"][0]["id"] == MODEL
        return result

    def wait_for(total):
        deadline = time.monotonic() + 4
        while True:
            current = probe()
            if current["outstanding"] == total:
                return current["progress"]
            assert time.monotonic() < deadline, (total, current)
            time.sleep(.01)

    def connect(stack):
        return stack.enter_context(socket.create_connection(addr, timeout=120))

    # An idle preconnect and two incomplete requests must not block any peer.
    with ExitStack() as stack:
        idle, header, body = (connect(stack) for _ in range(3))
        header.sendall(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r")
        payload = raw_post(request_data("Give a short explanation of parallelism.", 12))
        body.sendall(payload[:-3])
        probe()
        probe("/v1/models")
        probe("/metrics", expected=404)
        probe("/v1/chat/completions", method="OPTIONS")
        before = wait_for(0)
        idle.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert response(idle)["outstanding"] == 0
        header.sendall(b"\n")
        assert response(header)["data"][0]["id"] == MODEL
        body.sendall(payload[-3:])
        first = response(body)
        assert first["usage"]["completion_tokens"] == 12 and wait_for(0) > before

    # A truncated body must never reach the engine, even if the bytes already
    # received look like a full JSON request.
    before = wait_for(0)
    with socket.create_connection(addr, timeout=4) as peer:
        peer.sendall(raw_post(request_data("Only respond with Z.", 7) + b"  ")[:-2])
        peer.shutdown(socket.SHUT_WR)
        assert peer.recv(1) == b""
    assert wait_for(0) == before

    # A unique prefix keeps repeated runs cold. Wait for the stream header so
    # both follow-ups have to queue behind a real in-flight generation.
    question = (f"Batch {time.time_ns()}." + " box" * 16384
                + " Describe a staging plan for eight crews in at least 500 words.")
    prompts = ("Name the largest ocean on Earth.", "Give the first five prime numbers.")
    with ExitStack() as stack, ThreadPoolExecutor(1) as pool:
        conn = stack.enter_context(closing(http.client.HTTPConnection(*addr, timeout=180)))
        conn.request("POST", "/v1/chat/completions", request_data(question, 256, True),
                     {"Content-Type": "application/json"})
        stream = conn.getresponse()
        assert stream.status == 200
        reading = pool.submit(read_stream, stream)
        start = wait_for(1)
        pending = []
        for i, text in enumerate(prompts):
            sock = connect(stack)
            sock.sendall(raw_post(request_data(text, 48)))
            pending.append(sock)
            wait_for(i + 2)
        assert not reading.done()
        probe("/v1/models")
        probe("/metrics", expected=404)
        busy = probe()
        assert busy["outstanding"] == 3 and not reading.done(), busy
        # Check again during decode, after the initial prefill and at least one round.
        deadline = time.monotonic() + 120
        while busy["progress"] < start + 2:
            assert not reading.done() and time.monotonic() < deadline, busy
            time.sleep(.05)
            busy = probe()
        assert busy["outstanding"] == 3 and not reading.done(), busy
        probe("/v1/models")
        text, finish = reading.result(timeout=120)
        assert text.get("content") or text.get("reasoning_content")
        assert finish in ("length", "stop")
        queued = [response(sock) for sock in pending]
        assert int(queued[0]["id"].split("-")[-1]) + 1 == int(queued[1]["id"].split("-")[-1])
        assert wait_for(0) > busy["progress"]
    for prompt, reply in zip(prompts, queued, strict=True):
        serial = post(url, [user(prompt)], 48)
        assert serial["choices"] == reply["choices"]
        assert serial["usage"]["completion_tokens"] == reply["usage"]["completion_tokens"]
    post(url, [], 4, status=400)
    wait_for(0)
    print(f"PASS partial reads, busy prefill and decode, FIFO replies, recovery. "
          f"{len(timings)} metadata probes, median {statistics.median(timings):.2f} ms, "
          f"max {max(timings):.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8888/v1")
    exercise(urlsplit(parser.parse_args().url))
