#!/usr/bin/env python3
"""
BloodChonk Streaming TP4 Weight Sharder & Pre-Packer.

Streams through the 13 consolidated safetensors shards of
mistralai/NemoChonk-Flash-422B-A24B-Preview (258.3 GB) ONE SHARD AT A TIME
with < 512 MB peak RAM, writing 4 contiguous rank packs:
  <out_dir>/rank{0,1,2,3}.bcw   (~65 GB each, 256-byte aligned)
  <out_dir>/rank{0,1,2,3}.json  (manifest: tensor name -> {offset, bytes, dtype, shape})

Also supports `--tp 1` for single-GPU single-layer golden parity packs!
"""

import argparse
import ctypes
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ALIGN = 256

_COL_LIB = None

def _get_col_lib():
    global _COL_LIB
    if _COL_LIB is not None:
        return _COL_LIB
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        return None
    src = r'''
#include <stdint.h>
#include <string.h>
void col_slice_copy(const uint8_t* src, uint8_t* dst, int64_t rows, int64_t row_bytes, int64_t col_off, int64_t cbytes) {
    for (int64_t r = 0; r < rows; ++r) {
        memcpy(dst + r * cbytes, src + r * row_bytes + col_off, (size_t)cbytes);
    }
}
'''
    so_path = os.path.join(tempfile.gettempdir(), f"bc_colslice_{os.getpid()}.so")
    c_path = so_path + ".c"
    with open(c_path, "w") as f:
        f.write(src)
    subprocess.check_call([cc, "-O3", "-shared", "-fPIC", c_path, "-o", so_path])
    os.unlink(c_path)
    lib = ctypes.CDLL(so_path)
    lib.col_slice_copy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.col_slice_copy.restype = None
    _COL_LIB = lib
    return lib

def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)

def parse_pattern(params: dict):
    pat = params["hybrid_layer_pattern"]
    blocks = []
    b = -1
    for i, ch in enumerate(pat):
        if ch in "M*":
            b += 1
            blocks.append({
                "block": b,
                "mixer_sub": i,
                "mixer": "gdp" if ch == "M" else "dsa",
                "ffn_sub": -1,
                "ffn": "none",
            })
        else:
            blocks[-1]["ffn_sub"] = i
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
    return blocks

def bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    n = len(raw) // 2
    vals = struct.unpack(f"<{n}H", raw)
    return struct.pack(f"<{n}I", *(v << 16 for v in vals))

def to_f32_bytes(raw: memoryview, dtype: str) -> bytes:
    if dtype == "F32":
        return bytes(raw)
    if dtype == "BF16":
        return bf16_bytes_to_f32_bytes(bytes(raw))
    raise ValueError(f"Expected F32 or BF16 tensor, got {dtype}")

def build_manifest(blocks: list, tp: int):
    """Deterministic offset layout for one rank pack."""
    H = 5632
    VOCAB = 262144
    VOCAB_L = VOCAB // tp
    GDP_HEADS_L = 40 // tp
    DSA_HEADS_L = 32 // tp
    DENSE_INTER_L = 22528 // tp
    MOE_INTER_L = 7168 // tp
    MOE_LAT = 1536
    MOE_E = 512

    entries = {}
    cursor = 0

    def add(name: str, dtype: str, shape: list, elem_bytes: int):
        nonlocal cursor
        cursor = align_up(cursor)
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * elem_bytes
        entries[name] = {
            "offset": cursor,
            "bytes": nbytes,
            "dtype": dtype,
            "shape": shape,
        }
        cursor += nbytes

    # Globals
    add("tok_embeddings",     "BF16", [VOCAB, H], 2)
    add("wide_readout_logit", "F32",  [3], 4)
    add("final_norm",         "BF16", [H], 2)
    add("lm_head",            "BF16", [VOCAB_L, H], 2)

    # 52 Decoder Blocks
    for blk in blocks:
        b = blk["block"]
        p = f"b{b}"
        add(f"{p}.attn_read_logit",  "F32",  [3], 4)
        add(f"{p}.attn_write_logit", "F32",  [3], 4)
        add(f"{p}.attn_ret_logit",   "F32",  [3], 4)
        add(f"{p}.attn_norm",        "BF16", [H], 2)

        if blk["mixer"] == "gdp":
            q_l = GDP_HEADS_L * 128
            k_l = GDP_HEADS_L * 3 * 128
            v_l = GDP_HEADS_L * 3 * 64
            g_l = GDP_HEADS_L * 64
            add(f"{p}.gdp_wqkv_gate",    "BF16", [q_l + k_l + v_l + g_l, H], 2)
            add(f"{p}.gdp_w_decay_beta", "BF16", [GDP_HEADS_L * 4, H], 2)
            add(f"{p}.gdp_conv1d",       "BF16", [q_l + k_l + v_l, 4], 2)
            add(f"{p}.gdp_a_log",        "F32",  [GDP_HEADS_L], 4)
            add(f"{p}.gdp_dt_bias",      "F32",  [GDP_HEADS_L], 4)
            add(f"{p}.gdp_o_norm",       "BF16", [g_l], 2)
            add(f"{p}.gdp_wo",           "BF16", [H, g_l], 2)
        else:
            q_l = DSA_HEADS_L * 256
            add(f"{p}.dsa_qkv",        "BF16", [q_l + 256 + 256, H], 2)
            add(f"{p}.dsa_wo",         "BF16", [H, q_l], 2)
            add(f"{p}.idx_q_norm_w",   "BF16", [H], 2)
            add(f"{p}.idx_q_norm_b",   "BF16", [H], 2)
            add(f"{p}.idx_wq_b",       "BF16", [1024, H], 2)
            add(f"{p}.idx_wk_weights", "BF16", [128 + 8, H], 2)
            add(f"{p}.idx_k_norm_w",   "BF16", [128], 2)
            add(f"{p}.idx_k_norm_b",   "BF16", [128], 2)

        if blk["ffn"] == "dense":
            add(f"{p}.ffn_read_logit",  "F32",  [3], 4)
            add(f"{p}.ffn_write_logit", "F32",  [3], 4)
            add(f"{p}.ffn_ret_logit",   "F32",  [3], 4)
            add(f"{p}.ffn_norm",        "BF16", [H], 2)
            add(f"{p}.dense_w1",        "BF16", [DENSE_INTER_L, H], 2)
            add(f"{p}.dense_w2",        "BF16", [H, DENSE_INTER_L], 2)
        elif blk["ffn"] == "moe":
            add(f"{p}.ffn_read_logit",  "F32",  [3], 4)
            add(f"{p}.ffn_write_logit", "F32",  [3], 4)
            add(f"{p}.ffn_ret_logit",   "F32",  [3], 4)
            add(f"{p}.ffn_norm",        "BF16", [H], 2)
            add(f"{p}.sc_read_logit",   "F32",  [3], 4)
            add(f"{p}.sc_norm",         "BF16", [H], 2)
            add(f"{p}.gate_w",          "BF16", [MOE_E, H], 2)
            add(f"{p}.router_bias",     "F32",  [MOE_E], 4)
            add(f"{p}.down_proj",       "BF16", [MOE_LAT, H], 2)
            add(f"{p}.latent_norm",     "BF16", [MOE_LAT], 2)
            add(f"{p}.up_proj",         "BF16", [H, MOE_LAT], 2)
            add(f"{p}.sh_w1",           "BF16", [MOE_INTER_L, H], 2)
            add(f"{p}.sh_w2",           "BF16", [H, MOE_INTER_L], 2)
            add(f"{p}.exp_w1_u8",       "U8",   [MOE_E, MOE_INTER_L, MOE_LAT // 2], 1)
            add(f"{p}.exp_w1_sf",       "U8",   [MOE_E, MOE_INTER_L, MOE_LAT // 32], 1)
            add(f"{p}.exp_w2_u8",       "U8",   [MOE_E, MOE_LAT, MOE_INTER_L // 2], 1)
            add(f"{p}.exp_w2_sf",       "U8",   [MOE_E, MOE_LAT, MOE_INTER_L // 32], 1)

    # Built-in MTP-3 Sequential Drafter (1 SparseMQA + Latent MXFP4 MoE layer)
    q_l = DSA_HEADS_L * 256
    add("mtp.norm_e",         "BF16", [H], 2)
    add("mtp.norm_h",         "BF16", [H], 2)
    add("mtp.norm",           "BF16", [H], 2)
    add("mtp.linear",         "BF16", [H, (2 * H) // tp], 2)
    add("mtp.attn_norm",      "BF16", [H], 2)
    add("mtp.dsa_qkv",        "BF16", [q_l + 256 + 256, H], 2)
    add("mtp.dsa_wo",         "BF16", [H, q_l], 2)
    add("mtp.idx_q_norm_w",   "BF16", [H], 2)
    add("mtp.idx_q_norm_b",   "BF16", [H], 2)
    add("mtp.idx_wq_b",       "BF16", [1024, H], 2)
    add("mtp.idx_wk_weights", "BF16", [128 + 8, H], 2)
    add("mtp.idx_k_norm_w",   "BF16", [128], 2)
    add("mtp.idx_k_norm_b",   "BF16", [128], 2)
    add("mtp.ffn_norm",       "BF16", [H], 2)
    add("mtp.gate_w",         "BF16", [MOE_E, H], 2)
    add("mtp.router_bias",    "F32",  [MOE_E], 4)
    add("mtp.down_proj",      "BF16", [MOE_LAT, H], 2)
    add("mtp.latent_norm",    "BF16", [MOE_LAT], 2)
    add("mtp.up_proj",        "BF16", [H, MOE_LAT], 2)
    add("mtp.sh_w1",          "BF16", [MOE_INTER_L, H], 2)
    add("mtp.sh_w2",          "BF16", [H, MOE_INTER_L], 2)
    add("mtp.exp_w1_u8",      "U8",   [MOE_E, MOE_INTER_L, MOE_LAT // 2], 1)
    add("mtp.exp_w1_sf",      "U8",   [MOE_E, MOE_INTER_L, MOE_LAT // 32], 1)
    add("mtp.exp_w2_u8",      "U8",   [MOE_E, MOE_LAT, MOE_INTER_L // 2], 1)
    add("mtp.exp_w2_sf",      "U8",   [MOE_E, MOE_LAT, MOE_INTER_L // 32], 1)

    return entries, align_up(cursor)


def shard_all(model_dir: str, out_dir: str, tp: int, only_shard: str = ""):
    os.makedirs(out_dir, exist_ok=True)
    params = json.load(open(os.path.join(model_dir, "params.json")))
    index = json.load(open(os.path.join(model_dir, "consolidated.safetensors.index.json")))
    blocks = parse_pattern(params)
    manifest, total_bytes = build_manifest(blocks, tp)

    print(f"TP={tp}: {len(manifest)} packed tensors/rank, {total_bytes / (1024**3):.2f} GiB per rank")

    # Lookup maps from HF sublayer -> (block_idx, kind)
    sub_mixer = {blk["mixer_sub"]: blk for blk in blocks}
    sub_dense = {blk["ffn_sub"]: blk for blk in blocks if blk["ffn"] == "dense"}

    # Pre-create (or open existing for --only-shard) output files (thread-safe os.pwrite)
    fds = []
    for r in range(tp):
        p = os.path.join(out_dir, f"rank{r}.bcw")
        if only_shard:
            fd = os.open(p, os.O_RDWR)
            assert os.fstat(fd).st_size == total_bytes, f"size mismatch on {p}"
        else:
            fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            os.ftruncate(fd, total_bytes)
        fds.append(fd)
        mp = os.path.join(out_dir, f"rank{r}.json")
        with open(mp, "w") as mf:
            json.dump({"tp": tp, "rank": r, "total_bytes": total_bytes, "tensors": manifest}, mf)

    col_lib = _get_col_lib()
    print(f"Column-slice accelerator: {'native C (-O3)' if col_lib else 'pure Python'}", flush=True)

    def pwrite_all(fd: int, data, offset: int):
        mv_d = memoryview(data).cast("B")
        total = len(mv_d)
        sent = 0
        while sent < total:
            n = os.pwrite(fd, mv_d[sent:], offset + sent)
            if n <= 0:
                raise OSError("short pwrite")
            sent += n

    def write_all_ranks(name: str, sub_off: int, data):
        base = manifest[name]["offset"] + sub_off
        for r in range(tp):
            pwrite_all(fds[r], data, base)

    def write_rank(r: int, name: str, sub_off: int, data):
        base = manifest[name]["offset"] + sub_off
        pwrite_all(fds[r], data, base)

    def write_row_sharded(name: str, sub_off: int, raw: memoryview, total_rows: int, row_bytes: int):
        assert total_rows % tp == 0
        per = total_rows // tp
        chunk_bytes = per * row_bytes
        for r in range(tp):
            s = r * chunk_bytes
            write_rank(r, name, sub_off, raw[s : s + chunk_bytes])

    def write_col_sharded(name: str, sub_off: int, raw: memoryview, rows: int, total_cols: int, elem_bytes: int):
        assert total_cols % tp == 0
        row_b = total_cols * elem_bytes
        cbytes = (total_cols // tp) * elem_bytes
        if col_lib is not None:
            src_ptr = ctypes.addressof(ctypes.c_char.from_buffer(raw))
            buf = (ctypes.c_char * (rows * cbytes))()
            dst_ptr = ctypes.addressof(buf)
            for r in range(tp):
                col_lib.col_slice_copy(src_ptr, dst_ptr, rows, row_b, r * cbytes, cbytes)
                write_rank(r, name, sub_off, buf)
        else:
            for r in range(tp):
                col_off = r * cbytes
                buf = bytearray(rows * cbytes)
                mv_out = memoryview(buf)
                for row_i in range(rows):
                    src_pos = row_i * row_b + col_off
                    dst_pos = row_i * cbytes
                    mv_out[dst_pos : dst_pos + cbytes] = raw[src_pos : src_pos + cbytes]
                write_rank(r, name, sub_off, mv_out)

    # Group HF keys by safetensors shard
    by_shard = {}
    for k, sh in index["weight_map"].items():
        by_shard.setdefault(sh, []).append(k)

    re_layer = re.compile(r"^layers\.(\d+)\.(.+)$")
    re_exp = re.compile(r"^experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
    re_mtp_exp = re.compile(r"^mtp_layers\.0\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")

    H = 5632
    GDP_HEADS_L = 40 // tp
    DSA_HEADS_L = 32 // tp
    MOE_INTER_L = 7168 // tp
    MOE_LAT = 1536

    t_start = time.time()

    def process_shard(item):
        sh_idx, sh_name = item
        sh_path = os.path.join(model_dir, sh_name)
        t0 = time.time()
        local_written = 0
        local_skipped = 0
        with open(sh_path, "rb") as sf:
            sfd = sf.fileno()
            hdr_len = struct.unpack("<Q", sf.read(8))[0]
            hdr = json.loads(sf.read(hdr_len))
            data_base = 8 + hdr_len

            # Sort keys by file offset for sequential NVMe read throughput!
            keys = sorted(by_shard[sh_name], key=lambda k: hdr[k]["data_offsets"][0])

            for key in keys:
                if key.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.", "mm_embeddings.")):
                    local_skipped += 1
                    continue

                meta = hdr[key]
                o0, o1 = meta["data_offsets"]
                nbytes = o1 - o0
                sf.seek(data_base + o0)
                buf_in = bytearray(nbytes)
                got = sf.readinto(buf_in)
                if got != nbytes:
                    raise OSError(f"Short read for {key} in {sh_name}: {got}/{nbytes}")
                raw = memoryview(buf_in)
                dtype = meta["dtype"]
                shape = meta["shape"]

                # --- Globals ---
                if key == "tok_embeddings.weight":
                    write_all_ranks("tok_embeddings", 0, raw)
                elif key == "wide_residual_readout.read_logit":
                    write_all_ranks("wide_readout_logit", 0, to_f32_bytes(raw, dtype))
                elif key == "norm.weight":
                    write_all_ranks("final_norm", 0, raw)
                elif key == "output.weight":
                    write_row_sharded("lm_head", 0, raw, shape[0], shape[1] * 2)

                # --- MTP weights ---
                elif key == "mtp_norm_e.weight":
                    write_all_ranks("mtp.norm_e", 0, raw)
                elif key == "mtp_norm_h.weight":
                    write_all_ranks("mtp.norm_h", 0, raw)
                elif key == "mtp_norm.weight":
                    write_all_ranks("mtp.norm", 0, raw)
                elif key == "mtp_linear.weight":
                    write_col_sharded("mtp.linear", 0, raw, H, 2 * H, 2)
                elif key.startswith("mtp_layers.0."):
                    m_me = re_mtp_exp.match(key)
                    if m_me:
                        eid = int(m_me.group(1))
                        which, kind = m_me.group(2), m_me.group(3)
                        if which == "w1" and kind == "weight":
                            stride = MOE_INTER_L * (MOE_LAT // 2)
                            write_row_sharded("mtp.exp_w1_u8", eid * stride, raw, 7168, MOE_LAT // 2)
                        elif which == "w1" and kind == "weight_scale":
                            stride = MOE_INTER_L * (MOE_LAT // 32)
                            write_row_sharded("mtp.exp_w1_sf", eid * stride, raw, 7168, MOE_LAT // 32)
                        elif which == "w2" and kind == "weight":
                            stride = MOE_LAT * (MOE_INTER_L // 2)
                            write_col_sharded("mtp.exp_w2_u8", eid * stride, raw, MOE_LAT, 7168 // 2, 1)
                        elif which == "w2" and kind == "weight_scale":
                            stride = MOE_LAT * (MOE_INTER_L // 32)
                            write_col_sharded("mtp.exp_w2_sf", eid * stride, raw, MOE_LAT, 7168 // 32, 1)
                    else:
                        rest = key[len("mtp_layers.0."):]
                        q_l = DSA_HEADS_L * 256
                        if rest == "attention_norm.weight": write_all_ranks("mtp.attn_norm", 0, raw)
                        elif rest == "ffn_norm.weight": write_all_ranks("mtp.ffn_norm", 0, raw)
                        elif rest == "attention.wq.weight": write_row_sharded("mtp.dsa_qkv", 0, raw, 8192, H * 2)
                        elif rest == "attention.wk.weight": write_all_ranks("mtp.dsa_qkv", q_l * H * 2, raw)
                        elif rest == "attention.wv.weight": write_all_ranks("mtp.dsa_qkv", (q_l + 256) * H * 2, raw)
                        elif rest == "attention.wo.weight": write_col_sharded("mtp.dsa_wo", 0, raw, H, 8192, 2)
                        elif rest == "attention.indexer.q_input_norm.weight": write_all_ranks("mtp.idx_q_norm_w", 0, raw)
                        elif rest == "attention.indexer.q_input_norm.bias": write_all_ranks("mtp.idx_q_norm_b", 0, raw)
                        elif rest == "attention.indexer.wq_b.weight": write_all_ranks("mtp.idx_wq_b", 0, raw)
                        elif rest == "attention.indexer.wk.weight": write_all_ranks("mtp.idx_wk_weights", 0, raw)
                        elif rest == "attention.indexer.weights_proj.weight": write_all_ranks("mtp.idx_wk_weights", 128 * H * 2, raw)
                        elif rest == "attention.indexer.k_norm.weight": write_all_ranks("mtp.idx_k_norm_w", 0, raw)
                        elif rest == "attention.indexer.k_norm.bias": write_all_ranks("mtp.idx_k_norm_b", 0, raw)
                        elif rest == "gate.weight": write_all_ranks("mtp.gate_w", 0, raw)
                        elif rest == "router_biases": write_all_ranks("mtp.router_bias", 0, to_f32_bytes(raw, dtype))
                        elif rest == "routed_expert_down_proj.weight": write_all_ranks("mtp.down_proj", 0, raw)
                        elif rest == "routed_expert_norm.weight": write_all_ranks("mtp.latent_norm", 0, raw)
                        elif rest == "routed_expert_up_proj.weight": write_all_ranks("mtp.up_proj", 0, raw)
                        elif rest == "shared_experts.w1.weight": write_row_sharded("mtp.sh_w1", 0, raw, 7168, H * 2)
                        elif rest == "shared_experts.w2.weight": write_col_sharded("mtp.sh_w2", 0, raw, H, 7168, 2)
                        else:
                            raise ValueError(f"Unhandled MTP key: {key}")

                # --- Decoder Block weights ---
                else:
                    ml = re_layer.match(key)
                    if not ml:
                        raise ValueError(f"Unexpected key: {key}")
                    sub = int(ml.group(1))
                    rest = ml.group(2)

                    if sub in sub_dense:
                        b = sub_dense[sub]["block"]
                        p = f"b{b}"
                        if rest == "ffn_connection.reader.read_logit":
                            write_all_ranks(f"{p}.ffn_read_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_connection.writer.write_logit":
                            write_all_ranks(f"{p}.ffn_write_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_connection.writer.discount.retention_logit":
                            write_all_ranks(f"{p}.ffn_ret_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_norm.weight":
                            write_all_ranks(f"{p}.ffn_norm", 0, raw)
                        elif rest == "ffn.ffn.w1.weight":
                            write_row_sharded(f"{p}.dense_w1", 0, raw, 22528, H * 2)
                        elif rest == "ffn.ffn.w2.weight":
                            write_col_sharded(f"{p}.dense_w2", 0, raw, H, 22528, 2)
                        else:
                            raise ValueError(f"Unhandled dense key: {key}")
                    else:
                        blk = sub_mixer[sub]
                        b = blk["block"]
                        p = f"b{b}"
                        me = re_exp.match(rest)
                        if me:
                            eid = int(me.group(1))
                            which, kind = me.group(2), me.group(3)
                            if which == "w1" and kind == "weight":
                                stride = MOE_INTER_L * (MOE_LAT // 2)
                                write_row_sharded(f"{p}.exp_w1_u8", eid * stride, raw, 7168, MOE_LAT // 2)
                            elif which == "w1" and kind == "weight_scale":
                                stride = MOE_INTER_L * (MOE_LAT // 32)
                                write_row_sharded(f"{p}.exp_w1_sf", eid * stride, raw, 7168, MOE_LAT // 32)
                            elif which == "w2" and kind == "weight":
                                stride = MOE_LAT * (MOE_INTER_L // 2)
                                write_col_sharded(f"{p}.exp_w2_u8", eid * stride, raw, MOE_LAT, 7168 // 2, 1)
                            elif which == "w2" and kind == "weight_scale":
                                stride = MOE_LAT * (MOE_INTER_L // 32)
                                write_col_sharded(f"{p}.exp_w2_sf", eid * stride, raw, MOE_LAT, 7168 // 32, 1)
                        elif rest == "attention_connection.reader.read_logit":
                            write_all_ranks(f"{p}.attn_read_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "attention_connection.writer.write_logit":
                            write_all_ranks(f"{p}.attn_write_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "attention_connection.writer.discount.retention_logit":
                            write_all_ranks(f"{p}.attn_ret_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "attention_norm.weight":
                            write_all_ranks(f"{p}.attn_norm", 0, raw)
                        elif blk["mixer"] == "gdp" and rest.startswith("attention."):
                            q_l = GDP_HEADS_L * 128
                            k_l = GDP_HEADS_L * 3 * 128
                            v_l = GDP_HEADS_L * 3 * 64
                            g_l = GDP_HEADS_L * 64
                            if rest == "attention.wq.weight":
                                write_row_sharded(f"{p}.gdp_wqkv_gate", 0, raw, 5120, H * 2)
                            elif rest == "attention.wk.weight":
                                write_row_sharded(f"{p}.gdp_wqkv_gate", q_l * H * 2, raw, 15360, H * 2)
                            elif rest == "attention.wv.weight":
                                write_row_sharded(f"{p}.gdp_wqkv_gate", (q_l + k_l) * H * 2, raw, 7680, H * 2)
                            elif rest == "attention.wo_gate.weight":
                                write_row_sharded(f"{p}.gdp_wqkv_gate", (q_l + k_l + v_l) * H * 2, raw, 2560, H * 2)
                            elif rest == "attention.w_decay.weight":
                                write_row_sharded(f"{p}.gdp_w_decay_beta", 0, raw, 40, H * 2)
                            elif rest == "attention.w_beta.weight":
                                write_row_sharded(f"{p}.gdp_w_decay_beta", GDP_HEADS_L * H * 2, raw, 120, H * 2)
                            elif rest == "attention.q_conv1d.weight":
                                write_row_sharded(f"{p}.gdp_conv1d", 0, raw, 5120, 4 * 2)
                            elif rest == "attention.k_conv1d.weight":
                                write_row_sharded(f"{p}.gdp_conv1d", q_l * 4 * 2, raw, 15360, 4 * 2)
                            elif rest == "attention.v_conv1d.weight":
                                write_row_sharded(f"{p}.gdp_conv1d", (q_l + k_l) * 4 * 2, raw, 7680, 4 * 2)
                            elif rest == "attention.decay.A_log":
                                f32 = memoryview(to_f32_bytes(raw, dtype))
                                write_row_sharded(f"{p}.gdp_a_log", 0, f32, 40, 4)
                            elif rest == "attention.decay.dt_bias":
                                f32 = memoryview(to_f32_bytes(raw, dtype))
                                write_row_sharded(f"{p}.gdp_dt_bias", 0, f32, 40, 4)
                            elif rest == "attention.o_norm.weight":
                                write_row_sharded(f"{p}.gdp_o_norm", 0, raw, 2560, 2)
                            elif rest == "attention.wo.weight":
                                write_col_sharded(f"{p}.gdp_wo", 0, raw, H, 2560, 2)
                            else:
                                raise ValueError(f"Unhandled GDP key: {key}")
                        elif blk["mixer"] == "dsa" and rest.startswith("attention."):
                            q_l = DSA_HEADS_L * 256
                            if rest == "attention.wq.weight":
                                write_row_sharded(f"{p}.dsa_qkv", 0, raw, 8192, H * 2)
                            elif rest == "attention.wk.weight":
                                write_all_ranks(f"{p}.dsa_qkv", q_l * H * 2, raw)
                            elif rest == "attention.wv.weight":
                                write_all_ranks(f"{p}.dsa_qkv", (q_l + 256) * H * 2, raw)
                            elif rest == "attention.wo.weight":
                                write_col_sharded(f"{p}.dsa_wo", 0, raw, H, 8192, 2)
                            elif rest == "attention.indexer.q_input_norm.weight":
                                write_all_ranks(f"{p}.idx_q_norm_w", 0, raw)
                            elif rest == "attention.indexer.q_input_norm.bias":
                                write_all_ranks(f"{p}.idx_q_norm_b", 0, raw)
                            elif rest == "attention.indexer.wq_b.weight":
                                write_all_ranks(f"{p}.idx_wq_b", 0, raw)
                            elif rest == "attention.indexer.wk.weight":
                                write_all_ranks(f"{p}.idx_wk_weights", 0, raw)
                            elif rest == "attention.indexer.weights_proj.weight":
                                write_all_ranks(f"{p}.idx_wk_weights", 128 * H * 2, raw)
                            elif rest == "attention.indexer.k_norm.weight":
                                write_all_ranks(f"{p}.idx_k_norm_w", 0, raw)
                            elif rest == "attention.indexer.k_norm.bias":
                                write_all_ranks(f"{p}.idx_k_norm_b", 0, raw)
                            else:
                                raise ValueError(f"Unhandled DSA key: {key}")
                        elif rest == "ffn_connection.reader.read_logit":
                            write_all_ranks(f"{p}.ffn_read_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_connection.writer.write_logit":
                            write_all_ranks(f"{p}.ffn_write_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_connection.writer.discount.retention_logit":
                            write_all_ranks(f"{p}.ffn_ret_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "ffn_norm.weight":
                            write_all_ranks(f"{p}.ffn_norm", 0, raw)
                        elif rest == "shortcut_moe_reader.read_logit":
                            write_all_ranks(f"{p}.sc_read_logit", 0, to_f32_bytes(raw, dtype))
                        elif rest == "shortcut_moe_pre_norm.weight":
                            write_all_ranks(f"{p}.sc_norm", 0, raw)
                        elif rest == "gate.weight":
                            write_all_ranks(f"{p}.gate_w", 0, raw)
                        elif rest == "router_biases":
                            write_all_ranks(f"{p}.router_bias", 0, to_f32_bytes(raw, dtype))
                        elif rest == "routed_expert_down_proj.weight":
                            write_all_ranks(f"{p}.down_proj", 0, raw)
                        elif rest == "routed_expert_norm.weight":
                            write_all_ranks(f"{p}.latent_norm", 0, raw)
                        elif rest == "routed_expert_up_proj.weight":
                            write_all_ranks(f"{p}.up_proj", 0, raw)
                        elif rest == "shared_experts.w1.weight":
                            write_row_sharded(f"{p}.sh_w1", 0, raw, 7168, H * 2)
                        elif rest == "shared_experts.w2.weight":
                            write_col_sharded(f"{p}.sh_w2", 0, raw, H, 7168, 2)
                        else:
                            raise ValueError(f"Unhandled block {b} key: {key}")

                raw.release()
                local_written += 1

            try:
                os.posix_fadvise(sfd, 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        print(f"  [{sh_idx:2d}/13] {sh_name} done in {time.time() - t0:.1f}s (written={local_written}, skipped_vision={local_skipped})", flush=True)
        return local_written, local_skipped

    shards = list(enumerate(sorted(by_shard.keys()), 1))
    if only_shard:
        shards = [x for x in shards if x[1] == only_shard]
        assert shards, f"Shard not found: {only_shard}"
    total_written = 0
    total_skipped = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for w_cnt, s_cnt in pool.map(process_shard, shards):
            total_written += w_cnt
            total_skipped += s_cnt

    for fd in fds:
        os.fsync(fd)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        os.close(fd)
    print(f"SHARD_TP{tp}_COMPLETE in {time.time() - t_start:.1f}s (written={total_written}, skipped_vision={total_skipped}): {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--only-shard", default="")
    args = ap.parse_args()
    shard_all(args.model_dir, args.out_dir, args.tp, only_shard=args.only_shard)
