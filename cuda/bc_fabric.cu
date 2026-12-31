// BloodChonk — Zero-NCCL 4-Spark Dual-Rail RoCEv2 RDMA Fabric (GB10 sm_121a + libibverbs)
// Switchless ring topology: rank 0=willow, 1=magnolia, 2=cypress, 3=maple.
// Uses 2-hop bidirectional AllGather + canonical rank-order FP32 reduction for
// bit-identical TP4 AllReduce across all 4 ranks.

#include <arpa/inet.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static constexpr int BC_WORLD = 4;
static constexpr int BC_NUM_BUFS = 2; // Double-buffered RDMA arena: prevents back-to-back collective overwrite race!
static constexpr size_t BC_SLOT_BYTES = 16ULL * 1024ULL * 1024ULL; // 16 MB per rank slot
static constexpr size_t BC_ARENA_BYTES = BC_WORLD * BC_SLOT_BYTES; // 64 MB per buffer (128 MB total)
static constexpr int BC_RECV_DEPTH = 64;
static constexpr int BC_SEND_DEPTH = 64;
static constexpr size_t BC_INLINE_MAX = 256;

struct RailSpec {
    const char* dev;
    const char* ip;
};

struct RankTopo {
    int prev_rank;
    int next_rank;
    RailSpec prev_rails[2];
    RailSpec next_rails[2];
};

// Verified live via show_gids on willow, magnolia, cypress, maple (2026-12-30).
// Note rank 3 (maple): f1 connects to cypress (prev), f0 connects to willow (next).
static const RankTopo SPARK4_TOPO[BC_WORLD] = {
    // Rank 0: willow
    { 3, 1,
      { {"rocep1s0f0",   "10.200.0.2"}, {"roceP2p1s0f0", "10.200.0.6"} },
      { {"rocep1s0f1",   "10.201.0.1"}, {"roceP2p1s0f1", "10.201.0.5"} } },
    // Rank 1: magnolia
    { 0, 2,
      { {"rocep1s0f0",   "10.201.0.2"}, {"roceP2p1s0f0", "10.201.0.6"} },
      { {"rocep1s0f1",   "10.202.0.2"}, {"roceP2p1s0f1", "10.202.0.6"} } },
    // Rank 2: cypress
    { 1, 3,
      { {"rocep1s0f0",   "10.202.0.1"}, {"roceP2p1s0f0", "10.202.0.5"} },
      { {"rocep1s0f1",   "10.203.0.1"}, {"roceP2p1s0f1", "10.203.0.5"} } },
    // Rank 3: maple
    { 2, 0,
      { {"rocep1s0f1",   "10.203.0.2"}, {"roceP2p1s0f1", "10.203.0.6"} },
      { {"rocep1s0f0",   "10.200.0.1"}, {"roceP2p1s0f0", "10.200.0.5"} } },
};

struct QpInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint32_t pad;
    uint64_t addr;
    uint8_t  gid[16];
};

struct RankHello {
    int32_t rank;
    int32_t pad;
    QpInfo  prev_qp[2];
    QpInfo  next_qp[2];
};

struct PeerBundle {
    QpInfo prev_peer[2]; // peer's next_qp (connected to our prev_qp)
    QpInfo next_peer[2]; // peer's prev_qp (connected to our next_qp)
};

struct RdmaRail {
    struct ibv_context* ctx = nullptr;
    struct ibv_pd*      pd  = nullptr;
    struct ibv_cq*      scq = nullptr;
    struct ibv_cq*      rcq = nullptr;
    struct ibv_qp*      qp  = nullptr;
    struct ibv_mr*      mr  = nullptr;
    int                 gid_index = -1;
    enum ibv_mtu        mtu = IBV_MTU_4096;
    uint32_t            local_psn = 0;
    union ibv_gid       local_gid = {};
    uint64_t            remote_addr = 0;
    uint32_t            remote_rkey = 0;
};

struct FabricState {
    bool      initialized = false;
    int       rank = 0;
    int       world = 1;
    int       prev_rank = 0;
    int       next_rank = 0;
    int       opp_rank  = 0;
    uint32_t  seq = 1;
    uint32_t  call_idx = 0;
    uint64_t  prof_ar_calls = 0;
    uint64_t  prof_ar_sync_ns = 0;
    uint64_t  prof_ar_rdma_ns = 0;
    uint8_t*  host_arena = nullptr; // [BC_NUM_BUFS * BC_ARENA_BYTES]
    uint8_t*  dev_arena  = nullptr;
    RdmaRail  prev[2];
    RdmaRail  next[2];
    cudaStream_t copy_stream = nullptr;
};

static FabricState g_fab;

static uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int send_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        ssize_t r = send(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int recv_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int find_rocev2_gid(struct ibv_context* ctx, const char* ip_str, int gid_tbl_len, union ibv_gid* out_gid) {
    struct in_addr ip4;
    if (inet_pton(AF_INET, ip_str, &ip4) != 1) return -1;
    uint8_t want[4];
    memcpy(want, &ip4.s_addr, 4);

    for (int i = 0; i < gid_tbl_len; ++i) {
        struct ibv_gid_entry entry;
        memset(&entry, 0, sizeof(entry));
        if (ibv_query_gid_ex(ctx, 1, (uint32_t)i, &entry, 0) != 0) continue;
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
        if (entry.gid.raw[10] == 0xff && entry.gid.raw[11] == 0xff &&
            memcmp(&entry.gid.raw[12], want, 4) == 0) {
            *out_gid = entry.gid;
            return i;
        }
    }
    return -1;
}

static int open_rail(RdmaRail& R, const char* devname, const char* local_ip, uint32_t psn) {
    int num_devs = 0;
    struct ibv_device** list = ibv_get_device_list(&num_devs);
    if (!list) {
        fprintf(stderr, "[bc_fabric] ibv_get_device_list failed\n");
        return -1;
    }
    struct ibv_device* found = nullptr;
    for (int i = 0; i < num_devs; ++i) {
        if (strcmp(ibv_get_device_name(list[i]), devname) == 0) {
            found = list[i];
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "[bc_fabric] HCA device %s not found\n", devname);
        ibv_free_device_list(list);
        return -1;
    }
    R.ctx = ibv_open_device(found);
    ibv_free_device_list(list);
    if (!R.ctx) {
        fprintf(stderr, "[bc_fabric] ibv_open_device(%s) failed\n", devname);
        return -1;
    }

    struct ibv_port_attr pa;
    if (ibv_query_port(R.ctx, 1, &pa) != 0) {
        fprintf(stderr, "[bc_fabric] ibv_query_port(%s) failed\n", devname);
        return -1;
    }
    if (pa.state != IBV_PORT_ACTIVE) {
        fprintf(stderr, "[bc_fabric] %s port 1 not ACTIVE (state=%d)\n", devname, pa.state);
        return -1;
    }
    R.mtu = pa.active_mtu;
    R.gid_index = find_rocev2_gid(R.ctx, local_ip, pa.gid_tbl_len, &R.local_gid);
    if (R.gid_index < 0) {
        fprintf(stderr, "[bc_fabric] %s: RoCEv2 GID for IP %s not found\n", devname, local_ip);
        return -1;
    }

    R.pd = ibv_alloc_pd(R.ctx);
    if (!R.pd) return -1;
    R.scq = ibv_create_cq(R.ctx, BC_SEND_DEPTH * 2, nullptr, nullptr, 0);
    R.rcq = ibv_create_cq(R.ctx, BC_RECV_DEPTH * 2, nullptr, nullptr, 0);
    if (!R.scq || !R.rcq) return -1;

    R.mr = ibv_reg_mr(R.pd, g_fab.host_arena, BC_NUM_BUFS * BC_ARENA_BYTES,
                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
    if (!R.mr) {
        fprintf(stderr, "[bc_fabric] ibv_reg_mr failed on %s: %s\n", devname, strerror(errno));
        return -1;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = R.scq;
    qia.recv_cq = R.rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.sq_sig_all = 0;
    qia.cap.max_send_wr = BC_SEND_DEPTH;
    qia.cap.max_recv_wr = BC_RECV_DEPTH;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = BC_INLINE_MAX;
    R.qp = ibv_create_qp(R.pd, &qia);
    if (!R.qp) {
        fprintf(stderr, "[bc_fabric] ibv_create_qp failed on %s: %s\n", devname, strerror(errno));
        return -1;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(R.qp, &attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "[bc_fabric] QP -> INIT failed on %s: %s\n", devname, strerror(errno));
        return -1;
    }
    R.local_psn = psn;
    return 0;
}

static int post_one_recv(RdmaRail& R, uint64_t wr_id) {
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = nullptr;
    wr.num_sge = 0;
    struct ibv_recv_wr* bad = nullptr;
    return ibv_post_recv(R.qp, &wr, &bad);
}

static int connect_rail(RdmaRail& R, const QpInfo& peer, const char* label) {
    // Pre-post recv WRs before RTR so peer never hits RNR
    for (int i = 0; i < BC_RECV_DEPTH; ++i) {
        if (post_one_recv(R, (uint64_t)i) != 0) {
            fprintf(stderr, "[bc_fabric] pre-post recv failed on %s\n", label);
            return -1;
        }
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = R.mtu;
    attr.dest_qp_num = peer.qpn;
    attr.rq_psn = peer.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)R.gid_index;
    attr.ah_attr.grh.hop_limit = 1;
    attr.ah_attr.grh.traffic_class = 0;
    attr.ah_attr.port_num = 1;
    if (ibv_modify_qp(R.qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        fprintf(stderr, "[bc_fabric] QP -> RTR failed on %s: %s\n", label, strerror(errno));
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = R.local_psn;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(R.qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        fprintf(stderr, "[bc_fabric] QP -> RTS failed on %s: %s\n", label, strerror(errno));
        return -1;
    }
    R.remote_addr = peer.addr;
    R.remote_rkey = peer.rkey;
    return 0;
}

static int post_rdma_write_imm(RdmaRail& R, size_t arena_offset, size_t nbytes, uint32_t imm_seq) {
    struct ibv_sge sge;
    sge.addr   = (uint64_t)(g_fab.host_arena + arena_offset);
    sge.length = (uint32_t)nbytes;
    sge.lkey   = R.mr->lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = (uint64_t)imm_seq;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.imm_data = htonl(imm_seq);
    wr.send_flags = IBV_SEND_SIGNALED | (nbytes > 0 && nbytes <= BC_INLINE_MAX ? IBV_SEND_INLINE : 0);
    wr.sg_list = nbytes > 0 ? &sge : nullptr;
    wr.num_sge = nbytes > 0 ? 1 : 0;
    wr.wr.rdma.remote_addr = R.remote_addr + arena_offset;
    wr.wr.rdma.rkey = R.remote_rkey;

    struct ibv_send_wr* bad = nullptr;
    int rc = ibv_post_send(R.qp, &wr, &bad);
    if (rc != 0) {
        fprintf(stderr, "[bc_fabric] rank %d ibv_post_send failed rc=%d (%s)\n", g_fab.rank, rc, strerror(rc));
        return -1;
    }
    return 0;
}

static int wait_send_cqe(RdmaRail& R, const char* tag, size_t nbytes) {
    struct ibv_wc wc;
    uint64_t t0 = now_ns();
    bool warned = false;
    while (true) {
        int n = ibv_poll_cq(R.scq, 1, &wc);
        if (n < 0) return -1;
        if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[bc_fabric] rank %d send WC error on %s: %d (%s)\n",
                        g_fab.rank, tag, wc.status, ibv_wc_status_str(wc.status));
                return -1;
            }
            return 0;
        }
        if (!warned && (now_ns() - t0) > 30000000000ULL) {
            fprintf(stderr, "[bc_fabric] WARN rank %d stalled >30s in wait_send_cqe(%s, seq=%u, nbytes=%zu)\n",
                    g_fab.rank, tag, g_fab.seq, nbytes);
            warned = true;
        }
    }
}

static int wait_recv_cqe(RdmaRail& R, uint32_t expected_seq, const char* tag, size_t nbytes) {
    struct ibv_wc wc;
    uint64_t t0 = now_ns();
    bool warned = false;
    while (true) {
        int n = ibv_poll_cq(R.rcq, 1, &wc);
        if (n < 0) return -1;
        if (n == 1) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[bc_fabric] rank %d recv WC error on %s: %d (%s)\n",
                        g_fab.rank, tag, wc.status, ibv_wc_status_str(wc.status));
                return -1;
            }
            uint32_t got = ntohl(wc.imm_data);
            if (post_one_recv(R, wc.wr_id) != 0) return -1;
            if (got != expected_seq) {
                fprintf(stderr, "[bc_fabric] rank %d recv seq mismatch on %s: got %u expected %u (nbytes=%zu)\n",
                        g_fab.rank, tag, got, expected_seq, nbytes);
                return -1;
            }
            return 0;
        }
        if (!warned && (now_ns() - t0) > 30000000000ULL) {
            fprintf(stderr, "[bc_fabric] WARN rank %d stalled >30s in wait_recv_cqe(%s, expect_seq=%u, nbytes=%zu)\n",
                    g_fab.rank, tag, expected_seq, nbytes);
            warned = true;
        }
    }
}

// 2-hop bidirectional dual-rail AllGather across 4 Sparks on arena buffer `buf_idx` (0 or 1).
// Precondition: host_arena[buf_base + rank * SLOT + 0 .. nbytes) contains this rank's payload.
// Postcondition: host_arena[buf_base + r * SLOT + 0 .. nbytes) contains rank r's payload for ALL r in 0..3.
static int fabric_allgather_arena(size_t nbytes, int buf_idx) {
    const int r = g_fab.rank;
    const int prev = g_fab.prev_rank;
    const int next = g_fab.next_rank;
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    const size_t my_off   = buf_base + (size_t)r * BC_SLOT_BYTES;
    const size_t prev_off = buf_base + (size_t)prev * BC_SLOT_BYTES;
    const size_t next_off = buf_base + (size_t)next * BC_SLOT_BYTES;

    // Ensure CPU/GPU writes are globally visible to NIC before doorbell
    __sync_synchronize();

    // --- HOP 1: send our slot[rank] to both next and prev simultaneously ---
    const uint32_t seq1 = g_fab.seq++;
    const bool dual1 = (nbytes >= 4096);
    if (!dual1) {
        if (post_rdma_write_imm(g_fab.next[0], my_off, nbytes, seq1) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[0], my_off, nbytes, seq1) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[0], seq1, "h1.prev0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[0], seq1, "h1.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[0], "h1.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[0], "h1.prev0", nbytes) != 0) return -1;
    } else {
        const size_t h1 = (nbytes / 2) & ~63ULL;
        const size_t h2 = nbytes - h1;
        if (post_rdma_write_imm(g_fab.next[0], my_off,      h1, seq1) != 0) return -1;
        if (post_rdma_write_imm(g_fab.next[1], my_off + h1, h2, seq1) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[0], my_off,      h1, seq1) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[1], my_off + h1, h2, seq1) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[0], seq1, "h1.prev0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[1], seq1, "h1.prev1", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[0], seq1, "h1.next0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[1], seq1, "h1.next1", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[0], "h1.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[1], "h1.next1", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[0], "h1.prev0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[1], "h1.prev1", nbytes) != 0) return -1;
    }

    // --- HOP 2: forward opposite chunks in parallel across both directions ---
    // Our prev's data is our next's opposite rank; our next's data is our prev's opposite rank.
    const uint32_t seq2 = g_fab.seq++;
    if (nbytes <= 256) {
        // Tiny payload: single clockwise hop of slot[prev] -> next
        if (post_rdma_write_imm(g_fab.next[0], prev_off, nbytes, seq2) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[0], seq2, "h2.prev0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[0], "h2.next0", nbytes) != 0) return -1;
    } else if (nbytes < 8192) {
        // Medium decode payload: first half clockwise via next[0], second half CCW via prev[0]
        const size_t h1 = (nbytes / 2) & ~63ULL;
        const size_t h2 = nbytes - h1;
        if (post_rdma_write_imm(g_fab.next[0], prev_off,      h1, seq2) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[0], next_off + h1, h2, seq2) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[0], seq2, "h2.prev0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[0], seq2, "h2.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[0], "h2.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[0], "h2.prev0", nbytes) != 0) return -1;
    } else {
        // Large payload (11 KB decode & multi-MB prefill): split across all 4 rails simultaneously!
        const size_t q1 = (nbytes / 4) & ~63ULL;
        const size_t q2 = (nbytes / 2) & ~63ULL;
        const size_t q3 = ((nbytes * 3) / 4) & ~63ULL;
        if (post_rdma_write_imm(g_fab.next[0], prev_off,      q1,          seq2) != 0) return -1;
        if (post_rdma_write_imm(g_fab.next[1], prev_off + q1, q2 - q1,     seq2) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[0], next_off + q2, q3 - q2,     seq2) != 0) return -1;
        if (post_rdma_write_imm(g_fab.prev[1], next_off + q3, nbytes - q3, seq2) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[0], seq2, "h2.prev0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.prev[1], seq2, "h2.prev1", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[0], seq2, "h2.next0", nbytes) != 0) return -1;
        if (wait_recv_cqe(g_fab.next[1], seq2, "h2.next1", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[0], "h2.next0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.next[1], "h2.next1", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[0], "h2.prev0", nbytes) != 0) return -1;
        if (wait_send_cqe(g_fab.prev[1], "h2.prev1", nbytes) != 0) return -1;
    }

    __sync_synchronize();
    return 0;
}

// ============================================================================
// CUDA kernels for zero-copy unified-memory staging & canonical rank-order sum
// ============================================================================

__global__ void bc_copy_to_slot_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, int64_t n_vec4) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vec4) dst[i] = src[i];
}

__global__ void bc_sum4_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3,
    int64_t n
) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(s0 + idx);
        __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(s0 + idx + 2);
        __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(s1 + idx);
        __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(s1 + idx + 2);
        __nv_bfloat162 c0 = *reinterpret_cast<const __nv_bfloat162*>(s2 + idx);
        __nv_bfloat162 c1 = *reinterpret_cast<const __nv_bfloat162*>(s2 + idx + 2);
        __nv_bfloat162 d0 = *reinterpret_cast<const __nv_bfloat162*>(s3 + idx);
        __nv_bfloat162 d1 = *reinterpret_cast<const __nv_bfloat162*>(s3 + idx + 2);

        float2 fa0 = __bfloat1622float2(a0), fb0 = __bfloat1622float2(b0);
        float2 fc0 = __bfloat1622float2(c0), fd0 = __bfloat1622float2(d0);
        float2 fa1 = __bfloat1622float2(a1), fb1 = __bfloat1622float2(b1);
        float2 fc1 = __bfloat1622float2(c1), fd1 = __bfloat1622float2(d1);

        // Strict canonical rank order ((s0 + s1) + s2) + s3 -> bit-identical on all 4 Sparks
        float2 r0 = make_float2(((fa0.x + fb0.x) + fc0.x) + fd0.x, ((fa0.y + fb0.y) + fc0.y) + fd0.y);
        float2 r1 = make_float2(((fa1.x + fb1.x) + fc1.x) + fd1.x, ((fa1.y + fb1.y) + fc1.y) + fd1.y);
        *reinterpret_cast<__nv_bfloat162*>(out + idx)     = __float22bfloat162_rn(r0);
        *reinterpret_cast<__nv_bfloat162*>(out + idx + 2) = __float22bfloat162_rn(r1);
    } else {
        for (int64_t j = idx; j < n; ++j) {
            float v = ((__bfloat162float(s0[j]) + __bfloat162float(s1[j])) + __bfloat162float(s2[j])) + __bfloat162float(s3[j]);
            out[j] = __float2bfloat16_rn(v);
        }
    }
}

__global__ void bc_pack2_to_slot_kernel(
    __nv_bfloat16* __restrict__ slot,
    const __nv_bfloat16* __restrict__ a, int64_t n_a,
    const __nv_bfloat16* __restrict__ b, int64_t n_b, int64_t off_b_elems
) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n_a) {
        *reinterpret_cast<uint2*>(slot + idx) = *reinterpret_cast<const uint2*>(a + idx);
    } else if (idx < n_a) {
        for (int64_t k = idx; k < n_a; ++k) slot[k] = a[k];
    } else {
        int64_t n_a_pad = (n_a + 3) & ~3LL;
        int64_t j = idx - n_a_pad;
        if (j + 3 < n_b) {
            *reinterpret_cast<uint2*>(slot + off_b_elems + j) = *reinterpret_cast<const uint2*>(b + j);
        } else if (j >= 0 && j < n_b) {
            for (int64_t k = j; k < n_b; ++k) slot[off_b_elems + k] = b[k];
        }
    }
}

__global__ void bc_sum4_2_bf16_kernel(
    __nv_bfloat16* __restrict__ out_a, int64_t n_a,
    __nv_bfloat16* __restrict__ out_b, int64_t n_b, int64_t off_b_elems,
    const __nv_bfloat16* __restrict__ s0,
    const __nv_bfloat16* __restrict__ s1,
    const __nv_bfloat16* __restrict__ s2,
    const __nv_bfloat16* __restrict__ s3
) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    auto reduce4 = [&](__nv_bfloat16* dst, int64_t doff, int64_t soff) {
        float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s0 + soff));
        float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s1 + soff));
        float2 fc0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s2 + soff));
        float2 fd0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s3 + soff));
        float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s0 + soff + 2));
        float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s1 + soff + 2));
        float2 fc1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s2 + soff + 2));
        float2 fd1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s3 + soff + 2));
        float2 r0 = make_float2(((fa0.x + fb0.x) + fc0.x) + fd0.x, ((fa0.y + fb0.y) + fc0.y) + fd0.y);
        float2 r1 = make_float2(((fa1.x + fb1.x) + fc1.x) + fd1.x, ((fa1.y + fb1.y) + fc1.y) + fd1.y);
        *reinterpret_cast<__nv_bfloat162*>(dst + doff)     = __float22bfloat162_rn(r0);
        *reinterpret_cast<__nv_bfloat162*>(dst + doff + 2) = __float22bfloat162_rn(r1);
    };
    if (idx + 3 < n_a) {
        reduce4(out_a, idx, idx);
    } else if (idx < n_a) {
        for (int64_t k = idx; k < n_a; ++k) {
            float v = ((__bfloat162float(s0[k]) + __bfloat162float(s1[k])) + __bfloat162float(s2[k])) + __bfloat162float(s3[k]);
            out_a[k] = __float2bfloat16_rn(v);
        }
    } else {
        int64_t n_a_pad = (n_a + 3) & ~3LL;
        int64_t j = idx - n_a_pad;
        if (j + 3 < n_b) {
            reduce4(out_b, j, off_b_elems + j);
        } else if (j >= 0 && j < n_b) {
            for (int64_t k = j; k < n_b; ++k) {
                int64_t p = off_b_elems + k;
                float v = ((__bfloat162float(s0[p]) + __bfloat162float(s1[p])) + __bfloat162float(s2[p])) + __bfloat162float(s3[p]);
                out_b[k] = __float2bfloat16_rn(v);
            }
        }
    }
}

__global__ void bc_sum4_f32_kernel(
    float* __restrict__ out,
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    const float* __restrict__ s3,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ((s0[i] + s1[i]) + s2[i]) + s3[i];
    }
}

// ============================================================================
// C API exported to Blood 0.0.28 (`extern service BlFabric`)
// ============================================================================

extern "C" {

int32_t bc_fabric_init(int32_t rank, int32_t world_size, const char* master_ip, int32_t port) {
    if (g_fab.initialized) return 0;
    if (world_size == 1) {
        g_fab.rank = 0;
        g_fab.world = 1;
        g_fab.initialized = true;
        return 0;
    }
    if (world_size != BC_WORLD || rank < 0 || rank >= BC_WORLD) {
        fprintf(stderr, "[bc_fabric] unsupported rank=%d world=%d\n", rank, world_size);
        return -1;
    }
    g_fab.rank = rank;
    g_fab.world = world_size;
    g_fab.prev_rank = SPARK4_TOPO[rank].prev_rank;
    g_fab.next_rank = SPARK4_TOPO[rank].next_rank;
    g_fab.opp_rank  = (rank + 2) % BC_WORLD;
    g_fab.seq = 1;
    g_fab.call_idx = 0;

    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] cudaSetDevice(0) failed: %s\n", cudaGetErrorString(ce));
        return -1;
    }
    ce = cudaHostAlloc(&g_fab.host_arena, BC_NUM_BUFS * BC_ARENA_BYTES, cudaHostAllocMapped);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] cudaHostAlloc(128MB) failed: %s\n", cudaGetErrorString(ce));
        return -1;
    }
    memset(g_fab.host_arena, 0, BC_NUM_BUFS * BC_ARENA_BYTES);
    ce = cudaHostGetDevicePointer(&g_fab.dev_arena, g_fab.host_arena, 0);
    if (ce != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] cudaHostGetDevicePointer failed: %s\n", cudaGetErrorString(ce));
        return -1;
    }
    ce = cudaStreamCreateWithFlags(&g_fab.copy_stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) return -1;

    const RankTopo& T = SPARK4_TOPO[rank];
    uint32_t psn_base = (uint32_t)(0x1000 + rank * 0x100);
    for (int d = 0; d < 2; ++d) {
        if (open_rail(g_fab.prev[d], T.prev_rails[d].dev, T.prev_rails[d].ip, psn_base + d) != 0) return -1;
        if (open_rail(g_fab.next[d], T.next_rails[d].dev, T.next_rails[d].ip, psn_base + 16 + d) != 0) return -1;
    }

    RankHello my_hello;
    memset(&my_hello, 0, sizeof(my_hello));
    my_hello.rank = rank;
    for (int d = 0; d < 2; ++d) {
        my_hello.prev_qp[d].qpn  = g_fab.prev[d].qp->qp_num;
        my_hello.prev_qp[d].psn  = g_fab.prev[d].local_psn;
        my_hello.prev_qp[d].rkey = g_fab.prev[d].mr->rkey;
        my_hello.prev_qp[d].addr = (uint64_t)g_fab.host_arena;
        memcpy(my_hello.prev_qp[d].gid, g_fab.prev[d].local_gid.raw, 16);

        my_hello.next_qp[d].qpn  = g_fab.next[d].qp->qp_num;
        my_hello.next_qp[d].psn  = g_fab.next[d].local_psn;
        my_hello.next_qp[d].rkey = g_fab.next[d].mr->rkey;
        my_hello.next_qp[d].addr = (uint64_t)g_fab.host_arena;
        memcpy(my_hello.next_qp[d].gid, g_fab.next[d].local_gid.raw, 16);
    }

    PeerBundle my_peers;
    memset(&my_peers, 0, sizeof(my_peers));

    // TCP bootstrap exchange via rank 0
    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) return -1;
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_addr.s_addr = INADDR_ANY;
        sa.sin_port = htons((uint16_t)port);
        if (bind(srv, (struct sockaddr*)&sa, sizeof(sa)) != 0) {
            fprintf(stderr, "[bc_fabric] rank 0 bind(:%d) failed: %s\n", port, strerror(errno));
            close(srv);
            return -1;
        }
        if (listen(srv, 16) != 0) { close(srv); return -1; }

        RankHello all[BC_WORLD];
        int fds[BC_WORLD] = {-1, -1, -1, -1};
        all[0] = my_hello;

        for (int c = 1; c < BC_WORLD; ++c) {
            int cfd = accept(srv, nullptr, nullptr);
            if (cfd < 0) { close(srv); return -1; }
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            RankHello h;
            if (recv_all(cfd, &h, sizeof(h)) != 0 || h.rank <= 0 || h.rank >= BC_WORLD || fds[h.rank] >= 0) {
                fprintf(stderr, "[bc_fabric] rank 0 bad hello\n");
                close(cfd); close(srv); return -1;
            }
            all[h.rank] = h;
            fds[h.rank] = cfd;
        }

        // Distribute each rank's prev & next peer QP descriptors
        for (int r = 0; r < BC_WORLD; ++r) {
            PeerBundle pb;
            int pr = SPARK4_TOPO[r].prev_rank;
            int nr = SPARK4_TOPO[r].next_rank;
            for (int d = 0; d < 2; ++d) {
                pb.prev_peer[d] = all[pr].next_qp[d];
                pb.next_peer[d] = all[nr].prev_qp[d];
            }
            if (r == 0) {
                my_peers = pb;
            } else {
                if (send_all(fds[r], &pb, sizeof(pb)) != 0) { close(srv); return -1; }
            }
        }

        // Transition our QPs to RTS before releasing TCP ready barrier
        for (int d = 0; d < 2; ++d) {
            if (connect_rail(g_fab.prev[d], my_peers.prev_peer[d], "prev") != 0) return -1;
            if (connect_rail(g_fab.next[d], my_peers.next_peer[d], "next") != 0) return -1;
        }

        // Wait for ranks 1..3 to confirm RTS, then send GO
        uint32_t ack = 0;
        for (int r = 1; r < BC_WORLD; ++r) {
            if (recv_all(fds[r], &ack, sizeof(ack)) != 0 || ack != 0xB100DC01U) return -1;
        }
        uint32_t go = 0xB100DC02U;
        for (int r = 1; r < BC_WORLD; ++r) {
            if (send_all(fds[r], &go, sizeof(go)) != 0) return -1;
            close(fds[r]);
        }
        close(srv);
    } else {
        int cfd = -1;
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, master_ip, &sa.sin_addr) != 1) {
            fprintf(stderr, "[bc_fabric] bad master_ip: %s\n", master_ip);
            return -1;
        }
        // Retry connect up to 15 seconds while rank 0 starts
        for (int attempt = 0; attempt < 300; ++attempt) {
            cfd = socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) return -1;
            int one = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            if (connect(cfd, (struct sockaddr*)&sa, sizeof(sa)) == 0) break;
            close(cfd);
            cfd = -1;
            usleep(50000);
        }
        if (cfd < 0) {
            fprintf(stderr, "[bc_fabric] rank %d failed to connect to %s:%d\n", rank, master_ip, port);
            return -1;
        }
        if (send_all(cfd, &my_hello, sizeof(my_hello)) != 0) { close(cfd); return -1; }
        if (recv_all(cfd, &my_peers, sizeof(my_peers)) != 0) { close(cfd); return -1; }

        for (int d = 0; d < 2; ++d) {
            if (connect_rail(g_fab.prev[d], my_peers.prev_peer[d], "prev") != 0) { close(cfd); return -1; }
            if (connect_rail(g_fab.next[d], my_peers.next_peer[d], "next") != 0) { close(cfd); return -1; }
        }

        uint32_t ack = 0xB100DC01U, go = 0;
        if (send_all(cfd, &ack, sizeof(ack)) != 0) { close(cfd); return -1; }
        if (recv_all(cfd, &go, sizeof(go)) != 0 || go != 0xB100DC02U) { close(cfd); return -1; }
        close(cfd);
    }

    g_fab.initialized = true;
    fprintf(stderr, "[bc_fabric] rank %d/%d READY (dual-rail 200GbE RoCEv2, MTU=%d, arena=64MB)\n",
            rank, world_size, 128 << (int)g_fab.next[0].mtu);
    return 0;
}

int32_t bc_fabric_close() {
    if (!g_fab.initialized) return 0;
    if (g_fab.world > 1) {
        auto teardown = [](RdmaRail& R) {
            if (R.qp)  ibv_destroy_qp(R.qp);
            if (R.mr)  ibv_dereg_mr(R.mr);
            if (R.scq) ibv_destroy_cq(R.scq);
            if (R.rcq) ibv_destroy_cq(R.rcq);
            if (R.pd)  ibv_dealloc_pd(R.pd);
            if (R.ctx) ibv_close_device(R.ctx);
            R = RdmaRail{};
        };
        for (int d = 0; d < 2; ++d) {
            teardown(g_fab.prev[d]);
            teardown(g_fab.next[d]);
        }
        if (g_fab.copy_stream) cudaStreamDestroy(g_fab.copy_stream);
        if (g_fab.host_arena)  cudaFreeHost(g_fab.host_arena);
        g_fab.copy_stream = nullptr;
        g_fab.host_arena = nullptr;
        g_fab.dev_arena = nullptr;
    }
    g_fab.initialized = false;
    return 0;
}

int32_t bc_fabric_prof_reset() {
    g_fab.prof_ar_calls = 0;
    g_fab.prof_ar_sync_ns = 0;
    g_fab.prof_ar_rdma_ns = 0;
    return 0;
}

int32_t bc_fabric_prof_dump(const char* label) {
    if (g_fab.rank == 0 && g_fab.prof_ar_calls > 0) {
        fprintf(stderr, "[prof %s] ar_calls=%llu sync_total=%.2fms (avg=%.1fus) rdma_total=%.2fms (avg=%.1fus)\n",
                label,
                (unsigned long long)g_fab.prof_ar_calls,
                (double)g_fab.prof_ar_sync_ns / 1e6,
                (double)g_fab.prof_ar_sync_ns / (1e3 * (double)g_fab.prof_ar_calls),
                (double)g_fab.prof_ar_rdma_ns / 1e6,
                (double)g_fab.prof_ar_rdma_ns / (1e3 * (double)g_fab.prof_ar_calls));
    }
    return 0;
}

int32_t bc_fabric_barrier() {
    if (!g_fab.initialized || g_fab.world == 1) return 0;
    int buf_idx = (int)(g_fab.call_idx++ & 1u);
    return fabric_allgather_arena(0, buf_idx);
}

int32_t bc_fabric_allreduce_bf16(uint64_t d_buf, int64_t n_elems, uint64_t stream_handle) {
    if (!g_fab.initialized || g_fab.world == 1 || n_elems <= 0) return 0;
    const size_t nbytes = (size_t)n_elems * sizeof(__nv_bfloat16);
    if (nbytes > BC_SLOT_BYTES) {
        fprintf(stderr, "[bc_fabric] allreduce_bf16 overflow: %zu > %zu\n", nbytes, BC_SLOT_BYTES);
        return -1;
    }
    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    cudaStream_t st = (cudaStream_t)stream_handle;
    uint8_t* my_dev_slot = g_fab.dev_arena + buf_base + (size_t)g_fab.rank * BC_SLOT_BYTES;

    // Stage local GPU buffer -> coherent unified arena slot[rank]
    if ((nbytes & 15ULL) == 0 && (d_buf & 15ULL) == 0) {
        int64_t nvec = (int64_t)(nbytes >> 4);
        int blocks = (int)((nvec + 255) / 256);
        bc_copy_to_slot_kernel<<<blocks, 256, 0, st>>>(
            reinterpret_cast<uint4*>(my_dev_slot),
            reinterpret_cast<const uint4*>(d_buf),
            nvec);
    } else {
        cudaMemcpyAsync(my_dev_slot, (const void*)d_buf, nbytes, cudaMemcpyDeviceToDevice, st);
    }
    uint64_t ts0 = now_ns();
    cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d cudaStreamSynchronize failed: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }
    uint64_t ts1 = now_ns();

    // 2-hop RoCEv2 AllGather
    if (fabric_allgather_arena(nbytes, buf_idx) != 0) return -1;
    uint64_t ts2 = now_ns();
    g_fab.prof_ar_calls++;
    g_fab.prof_ar_sync_ns += (ts1 - ts0);
    g_fab.prof_ar_rdma_ns += (ts2 - ts1);

    // Canonical order FP32 sum directly back into d_buf on GPU (zero H2D copy!)
    int64_t threads_needed = (n_elems + 3) / 4;
    int blocks = (int)((threads_needed + 255) / 256);
    bc_sum4_bf16_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(d_buf),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 0 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 1 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 2 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 3 * BC_SLOT_BYTES),
        n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// Fused dual-tensor BF16 AllReduce (e.g. MoE shared_out + lat_out in ONE RoCEv2 exchange!)
int32_t bc_fabric_allreduce2_bf16(uint64_t d_a, int64_t n_a, uint64_t d_b, int64_t n_b, uint64_t stream_handle) {
    if (!g_fab.initialized || g_fab.world == 1 || (n_a <= 0 && n_b <= 0)) return 0;
    const int64_t off_b_elems = (n_a + 7) & ~7LL; // 16-byte aligned
    const size_t nbytes = (size_t)(off_b_elems + n_b) * sizeof(__nv_bfloat16);
    if (nbytes > BC_SLOT_BYTES) {
        fprintf(stderr, "[bc_fabric] allreduce2_bf16 overflow: %zu > %zu\n", nbytes, BC_SLOT_BYTES);
        return -1;
    }
    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    cudaStream_t st = (cudaStream_t)stream_handle;
    __nv_bfloat16* my_dev_slot = reinterpret_cast<__nv_bfloat16*>(g_fab.dev_arena + buf_base + (size_t)g_fab.rank * BC_SLOT_BYTES);

    int64_t total_vec = ((n_a + 3) / 4) + ((n_b + 3) / 4);
    int blocks = (int)((total_vec + 255) / 256);
    bc_pack2_to_slot_kernel<<<blocks, 256, 0, st>>>(
        my_dev_slot,
        reinterpret_cast<const __nv_bfloat16*>(d_a), n_a,
        reinterpret_cast<const __nv_bfloat16*>(d_b), n_b, off_b_elems);

    uint64_t ts0 = now_ns();
    cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d cudaStreamSynchronize failed in ar2: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }
    uint64_t ts1 = now_ns();
    if (fabric_allgather_arena(nbytes, buf_idx) != 0) return -1;
    uint64_t ts2 = now_ns();
    g_fab.prof_ar_calls++;
    g_fab.prof_ar_sync_ns += (ts1 - ts0);
    g_fab.prof_ar_rdma_ns += (ts2 - ts1);

    bc_sum4_2_bf16_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(d_a), n_a,
        reinterpret_cast<__nv_bfloat16*>(d_b), n_b, off_b_elems,
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 0 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 1 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 2 * BC_SLOT_BYTES),
        reinterpret_cast<const __nv_bfloat16*>(g_fab.dev_arena + buf_base + 3 * BC_SLOT_BYTES));
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_fabric_allreduce_f32(uint64_t d_buf, int64_t n_elems, uint64_t stream_handle) {
    if (!g_fab.initialized || g_fab.world == 1 || n_elems <= 0) return 0;
    const size_t nbytes = (size_t)n_elems * sizeof(float);
    if (nbytes > BC_SLOT_BYTES) return -1;
    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    cudaStream_t st = (cudaStream_t)stream_handle;
    uint8_t* my_dev_slot = g_fab.dev_arena + buf_base + (size_t)g_fab.rank * BC_SLOT_BYTES;

    if ((nbytes & 15ULL) == 0 && (d_buf & 15ULL) == 0) {
        int64_t nvec = (int64_t)(nbytes >> 4);
        int blocks = (int)((nvec + 255) / 256);
        bc_copy_to_slot_kernel<<<blocks, 256, 0, st>>>(
            reinterpret_cast<uint4*>(my_dev_slot),
            reinterpret_cast<const uint4*>(d_buf),
            nvec);
    } else {
        cudaMemcpyAsync(my_dev_slot, (const void*)d_buf, nbytes, cudaMemcpyDeviceToDevice, st);
    }
    cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d cudaStreamSynchronize failed: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }

    if (fabric_allgather_arena(nbytes, buf_idx) != 0) return -1;

    int blocks = (int)((n_elems + 255) / 256);
    bc_sum4_f32_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<float*>(d_buf),
        reinterpret_cast<const float*>(g_fab.dev_arena + buf_base + 0 * BC_SLOT_BYTES),
        reinterpret_cast<const float*>(g_fab.dev_arena + buf_base + 1 * BC_SLOT_BYTES),
        reinterpret_cast<const float*>(g_fab.dev_arena + buf_base + 2 * BC_SLOT_BYTES),
        reinterpret_cast<const float*>(g_fab.dev_arena + buf_base + 3 * BC_SLOT_BYTES),
        n_elems);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_fabric_bcast_i32(int32_t* host_buf, int64_t count, int32_t root) {
    if (!g_fab.initialized || g_fab.world == 1 || count <= 0) return 0;
    const size_t nbytes = (size_t)count * sizeof(int32_t);
    if (nbytes > BC_SLOT_BYTES) return -1;
    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    if (g_fab.rank == root) {
        memcpy(g_fab.host_arena + buf_base + (size_t)root * BC_SLOT_BYTES, host_buf, nbytes);
    }
    if (fabric_allgather_arena(nbytes, buf_idx) != 0) return -1;
    if (g_fab.rank != root) {
        memcpy(host_buf, g_fab.host_arena + buf_base + (size_t)root * BC_SLOT_BYTES, nbytes);
    }
    return 0;
}

// Distributed TP4 global argmax for vocab-sharded lm_head (8 bytes per token per rank -> ~10 us!)
struct ArgmaxPair {
    float   val;
    int32_t id;
};

int32_t bc_fabric_allgather_argmax(uint64_t d_local_val_f32, uint64_t d_local_id_i32, int32_t m, int32_t* out_global_ids, uint64_t stream_handle) {
    if (m <= 0) return 0;
    cudaStream_t st = (cudaStream_t)stream_handle;
    float vals[64];
    int32_t ids[64];
    if (m > 64) return -1;
    cudaMemcpyAsync(vals, (const void*)d_local_val_f32, (size_t)m * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(ids,  (const void*)d_local_id_i32,  (size_t)m * 4, cudaMemcpyDeviceToHost, st);
    cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d cudaStreamSynchronize failed: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }

    if (!g_fab.initialized || g_fab.world == 1) {
        for (int i = 0; i < m; ++i) out_global_ids[i] = ids[i];
        return 0;
    }

    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    ArgmaxPair* my_slot = reinterpret_cast<ArgmaxPair*>(g_fab.host_arena + buf_base + (size_t)g_fab.rank * BC_SLOT_BYTES);
    for (int i = 0; i < m; ++i) {
        my_slot[i].val = vals[i];
        my_slot[i].id  = ids[i];
    }
    if (fabric_allgather_arena((size_t)m * sizeof(ArgmaxPair), buf_idx) != 0) return -1;

    for (int i = 0; i < m; ++i) {
        float best_v = -1e38f;
        int32_t best_id = 0;
        for (int r = 0; r < BC_WORLD; ++r) {
            const ArgmaxPair* p = reinterpret_cast<const ArgmaxPair*>(g_fab.host_arena + buf_base + (size_t)r * BC_SLOT_BYTES);
            if (r == 0 || p[i].val > best_v || (p[i].val == best_v && p[i].id < best_id)) {
                best_v = p[i].val;
                best_id = p[i].id;
            }
        }
        out_global_ids[i] = best_id;
    }
    return 0;
}

// Gather full-vocab FP32 logits [M, world * local_vocab] onto host_out (used on rank 0 when temperature > 0)
int32_t bc_fabric_gather_logits_f32(uint64_t d_local_f32, int32_t local_vocab, float* host_out_full, uint64_t stream_handle) {
    cudaStream_t st = (cudaStream_t)stream_handle;
    size_t nbytes = (size_t)local_vocab * sizeof(float);
    if (!g_fab.initialized || g_fab.world == 1) {
        cudaMemcpyAsync(host_out_full, (const void*)d_local_f32, nbytes, cudaMemcpyDeviceToHost, st);
        return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : -1;
    }
    if (nbytes > BC_SLOT_BYTES) return -1;
    const int buf_idx = (int)(g_fab.call_idx++ & 1u);
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    uint8_t* my_dev_slot = g_fab.dev_arena + buf_base + (size_t)g_fab.rank * BC_SLOT_BYTES;
    cudaMemcpyAsync(my_dev_slot, (const void*)d_local_f32, nbytes, cudaMemcpyDeviceToDevice, st);
    cudaError_t se = cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d cudaStreamSynchronize failed: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }
    if (fabric_allgather_arena(nbytes, buf_idx) != 0) return -1;
    if (host_out_full != nullptr) {
        for (int r = 0; r < BC_WORLD; ++r) {
            memcpy(host_out_full + (size_t)r * local_vocab,
                   g_fab.host_arena + buf_base + (size_t)r * BC_SLOT_BYTES,
                   nbytes);
        }
    }
    return 0;
}

// End-to-end GPU-to-GPU AllReduce correctness + latency self-test callable from Blood
int32_t bc_fabric_bench_bf16(int64_t n_elems, int32_t warmup, int32_t iters, double* out_avg_us, double* out_max_err) {
    if (!g_fab.initialized) return -1;
    const size_t nbytes = (size_t)n_elems * sizeof(__nv_bfloat16);
    __nv_bfloat16* d_buf = nullptr;
    if (cudaMalloc(&d_buf, nbytes) != cudaSuccess) return -1;

    // Distinct per-rank, per-element pattern whose sum across ranks 0..3 is exact in BF16!
    // rank r contributes (r + 1) * 0.25 + ((i % 16) * 0.0625)
    // Sum over r=0..3: (1+2+3+4)*0.25 + 4*(i%16)*0.0625 = 2.5 + (i%16)*0.25 (exact in BF16!)
    __nv_bfloat16* h_init = (__nv_bfloat16*)malloc(nbytes);
    __nv_bfloat16* h_out  = (__nv_bfloat16*)malloc(nbytes);
    for (int64_t i = 0; i < n_elems; ++i) {
        float val = (float)(g_fab.rank + 1) * 0.25f + (float)(i & 15) * 0.0625f;
        h_init[i] = __float2bfloat16_rn(val);
    }
    cudaMemcpy(d_buf, h_init, nbytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // Correctness check first
    if (bc_fabric_barrier() != 0) return -1;
    if (bc_fabric_allreduce_bf16((uint64_t)d_buf, n_elems, 0) != 0) return -1;
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_buf, nbytes, cudaMemcpyDeviceToHost);

    double max_err = 0.0;
    for (int64_t i = 0; i < n_elems; ++i) {
        double expect = 2.5 + (double)(i & 15) * 0.25;
        double got = (double)__bfloat162float(h_out[i]);
        double err = got > expect ? (got - expect) : (expect - got);
        if (err > max_err) max_err = err;
    }

    // Warmup
    for (int i = 0; i < warmup; ++i) {
        if (bc_fabric_allreduce_bf16((uint64_t)d_buf, n_elems, 0) != 0) return -1;
    }
    cudaDeviceSynchronize();
    if (bc_fabric_barrier() != 0) return -1;

    uint64_t t0 = now_ns();
    for (int i = 0; i < iters; ++i) {
        if (bc_fabric_allreduce_bf16((uint64_t)d_buf, n_elems, 0) != 0) return -1;
    }
    cudaDeviceSynchronize();
    uint64_t t1 = now_ns();

    *out_avg_us  = (double)(t1 - t0) / (1000.0 * (double)iters);
    *out_max_err = max_err;
    free(h_init);
    free(h_out);
    cudaFree(d_buf);
    return 0;
}

} // extern "C"
