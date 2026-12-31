#!/usr/bin/env python3
"""
Fast zero-encryption 200GbE TCP file transfer over the 4-Spark RoCE ring (10.200-10.203.x).
Supports single files or multiple files in one session with exact byte-size framing.
"""
import argparse
import os
import socket
import struct
import sys
import time

def recv_all(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("peer closed early")
        buf.extend(chunk)
    return bytes(buf)

def run_recv(bind_ip: str, port: int, out_dir: str, count: int):
    os.makedirs(out_dir, exist_ok=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_ip, port))
    srv.listen(4)
    print(f"[ring_cp] listening on {bind_ip}:{port} for {count} file(s)", flush=True)
    for _ in range(count):
        c, _ = srv.accept()
        c.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
        name_len, fsize = struct.unpack("<IQ", recv_all(c, 12))
        fname = recv_all(c, name_len).decode("utf-8")
        out_path = os.path.join(out_dir, fname)
        t0 = time.time()
        got = 0
        since_flush = 0
        with open(out_path, "wb") as f:
            fd = f.fileno()
            while got < fsize:
                chunk = c.recv(min(8 * 1024 * 1024, fsize - got))
                if not chunk:
                    raise EOFError(f"truncated {fname}: {got}/{fsize}")
                f.write(chunk)
                got += len(chunk)
                since_flush += len(chunk)
                if since_flush >= 512 * 1024 * 1024:
                    f.flush()
                    os.fdatasync(fd)
                    try:
                        os.posix_fadvise(fd, 0, got, os.POSIX_FADV_DONTNEED)
                    except (AttributeError, OSError):
                        pass
                    since_flush = 0
            f.flush()
            os.fdatasync(fd)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        c.sendall(b"OK")
        c.close()
        dt = max(time.time() - t0, 1e-6)
        print(f"[ring_cp] RECV {fname} ({got / (1024**3):.2f} GiB) in {dt:.2f}s ({got / (dt * 1e9):.2f} GB/s)", flush=True)
    srv.close()

def run_send(dst_ip: str, port: int, files: list):
    for p in files:
        fname = os.path.basename(p).encode("utf-8")
        fsize = os.path.getsize(p)
        c = None
        for _ in range(100):
            try:
                c = socket.create_connection((dst_ip, port), timeout=5)
                break
            except OSError:
                time.sleep(0.1)
        if c is None:
            raise RuntimeError(f"failed connecting to {dst_ip}:{port}")
        c.settimeout(None)
        c.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
        c.sendall(struct.pack("<IQ", len(fname), fsize) + fname)
        t0 = time.time()
        with open(p, "rb") as f:
            sent = c.sendfile(f)
        assert sent == fsize, f"short sendfile {sent}/{fsize}"
        ack = recv_all(c, 2)
        assert ack == b"OK"
        c.close()
        dt = max(time.time() - t0, 1e-6)
        print(f"[ring_cp] SENT {os.path.basename(p)} ({fsize / (1024**3):.2f} GiB) in {dt:.2f}s ({fsize / (dt * 1e9):.2f} GB/s)", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recv", action="store_true")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--ip", required=True)
    ap.add_argument("--port", type=int, default=29610)
    ap.add_argument("--out-dir", default="/tmp")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    if args.recv:
        run_recv(args.ip, args.port, args.out_dir, args.count)
    elif args.send:
        run_send(args.ip, args.port, args.files)
    else:
        sys.exit(2)
