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
static constexpr size_t BC_SLOT_BYTES = 256ULL * 1024ULL * 1024ULL; // 16384 rows of H + latent per rank
static constexpr size_t BC_ARENA_BYTES = (BC_WORLD + 1) * BC_SLOT_BYTES; // four input slots and one packed result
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
    cudaEvent_t stage_ready = nullptr;
    int pending_buf = -1;
    int projection_rows = 0; // actual, before rounding up for a four-way exchange
    bool pending_shortcut = false;
    int pending_topk = 0;
    uint64_t pending_rows = 0;
    int pending_row_count = 0;
    bool neighbors_ready = false;
    int64_t pending_elems = 0;
    uint64_t pending_dst = 0;
    cudaStream_t pending_stream = nullptr;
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

// The same two hops support fixed input slots and densely packed results.
static int fabric_neighbors(size_t nbytes, size_t buf_base, size_t stride) {
    const size_t my_off   = buf_base + (size_t)g_fab.rank * stride;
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

    __sync_synchronize();
    return 0;
}

static int fabric_opposite(size_t nbytes, size_t buf_base, size_t stride) {
    const size_t prev_off = buf_base + (size_t)g_fab.prev_rank * stride;
    const size_t next_off = buf_base + (size_t)g_fab.next_rank * stride;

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

static int fabric_allgather_slots(size_t nbytes, size_t buf_base, size_t stride) {
    if (fabric_neighbors(nbytes, buf_base, stride)) return -1;
    return fabric_opposite(nbytes, buf_base, stride);
}

static int fabric_allgather_arena(size_t nbytes, int buf_idx) {
    return fabric_allgather_slots(nbytes, (size_t)buf_idx * BC_ARENA_BYTES, BC_SLOT_BYTES);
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
        fprintf(stderr, "[bc_fabric] cudaHostAlloc(%zu MiB) failed: %s\n", (BC_NUM_BUFS * BC_ARENA_BYTES) >> 20, cudaGetErrorString(ce));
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

    if (cudaEventCreateWithFlags(&g_fab.stage_ready, cudaEventDisableTiming) != cudaSuccess) return -1;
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
    fprintf(stderr, "[bc_fabric] rank %d/%d READY (dual-rail 200GbE RoCEv2, MTU=%d, slot=%zu MiB, total=%zu MiB)\n",
            rank, world_size, 128 << (int)g_fab.next[0].mtu, BC_SLOT_BYTES >> 20, (BC_NUM_BUFS * BC_ARENA_BYTES) >> 20);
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
        if (g_fab.stage_ready) cudaEventDestroy(g_fab.stage_ready);
        g_fab.stage_ready = nullptr;
        g_fab.pending_buf = -1;
        g_fab.projection_rows = 0;
        g_fab.pending_topk = 0;
        g_fab.pending_rows = 0;
        g_fab.pending_row_count = 0;
        g_fab.neighbors_ready = false;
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

// The routed shortcut starts from the pre-attention residual. Each rank
// projects 128 FP32 router scores and 384 BF16 latent channels per row,
// writing both matrices directly into the next registered send slot.
// Exchange them while the GPU works on the independent attention mixer.
static constexpr int BC_GATE_VECS = 128 * sizeof(float) / sizeof(uint4);
static constexpr int BC_LATENT_VECS = 384 * sizeof(__nv_bfloat16) / sizeof(uint4);
static constexpr size_t BC_SHORTCUT_BYTES = (BC_GATE_VECS + BC_LATENT_VECS) * sizeof(uint4);

uint64_t bc_fabric_shortcut_slot(int32_t m) {
    if (!g_fab.initialized || g_fab.world != 4 || g_fab.pending_buf >= 0 ||
        m <= 0 || m * BC_SHORTCUT_BYTES > BC_SLOT_BYTES) return 0;
    // While the previous input gather is being staged, the new shortcut
    // can already write to the next arena. Exchange the inputs first.
    const uint32_t idx = g_fab.call_idx + (g_fab.pending_rows != 0);
    return (uint64_t)(g_fab.dev_arena + (idx & 1u) * BC_ARENA_BYTES +
                      (size_t)g_fab.rank * BC_SLOT_BYTES);
}

int32_t bc_fabric_begin_shortcut(uint64_t slot, int32_t m, uint64_t stream_handle) {
    if (g_fab.pending_rows || !slot || slot != bc_fabric_shortcut_slot(m)) return -1;
    g_fab.pending_buf = (int)(g_fab.call_idx++ & 1u);
    g_fab.pending_shortcut = true;
    g_fab.pending_elems = m;
    g_fab.pending_stream = (cudaStream_t)stream_handle;
    return cudaEventRecord(g_fab.stage_ready, g_fab.pending_stream) == cudaSuccess ? 0 : -1;
}

__global__ void bc_collect_shortcut(const uint8_t* arena, uint4* gate, uint4* latent, int m, bool rows) {
    int peer = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* src = reinterpret_cast<const uint4*>(arena + (size_t)peer * BC_SLOT_BYTES);
    if (i < m * BC_GATE_VECS) {
        int dst = rows ? peer * m * BC_GATE_VECS + i :
                         (i / BC_GATE_VECS * 4 + peer) * BC_GATE_VECS + i % BC_GATE_VECS;
        gate[dst] = src[i];
    } else if (i < m * (BC_GATE_VECS + BC_LATENT_VECS)) {
        int j = i - m * BC_GATE_VECS;
        int dst = rows ? peer * m * BC_LATENT_VECS + j :
                         (j / BC_LATENT_VECS * 4 + peer) * BC_LATENT_VECS + j % BC_LATENT_VECS;
        latent[dst] = src[i];
    }
}

int32_t bc_fabric_finish_shortcut(uint64_t gate, uint64_t latent, int32_t rows) {
    if (!g_fab.pending_shortcut || g_fab.pending_buf < 0) return -1;
    const int slot = g_fab.pending_buf;
    const int m = (int)g_fab.pending_elems;
    auto st = g_fab.pending_stream;
    if (cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return -1;
    if (fabric_allgather_arena(m * BC_SHORTCUT_BYTES, slot)) return -1;
    g_fab.pending_shortcut = false;
    g_fab.pending_buf = -1;
    const auto* arena = g_fab.dev_arena + (size_t)slot * BC_ARENA_BYTES;
    dim3 grid((m * (BC_GATE_VECS + BC_LATENT_VECS) + 127) / 128, 4);
    bc_collect_shortcut<<<grid, 128, 0, st>>>(arena, (uint4*)gate, (uint4*)latent, m, rows != 0);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// The indexer is replicated. During long prefill, assign contiguous query
// rows to peers and exchange only the selected indices. Reconstruct each
// row's deterministic causal length locally, including the uneven last row.
__global__ void bc_collect_indices(
    const uint8_t* __restrict__ arena, uint4* __restrict__ rows,
    int32_t* __restrict__ valid, int m, int topk, int pos0, int rank
) {
    const int peer = blockIdx.y;
    const int begin = m * peer / 4, end = m * (peer + 1) / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < end - begin) valid[begin + i] = min(pos0 + begin + i + 1, topk);
    if (peer == rank || i >= (end - begin) * (topk / 4)) return;
    const uint4* src = reinterpret_cast<const uint4*>(arena + (size_t)peer * BC_SLOT_BYTES);
    rows[begin * (topk / 4) + i] = src[i];
}

int32_t bc_fabric_stage_indices(uint64_t ids, int32_t m, int32_t topk, uint64_t stream_handle) {
    if (g_fab.world == 1) return 0;
    if (!g_fab.initialized || g_fab.world != 4 || g_fab.pending_buf >= 0 ||
        g_fab.pending_rows || !ids || m < 1 || topk <= 0 || topk % 4) return -1;
    const int max_rows = (m + 3) / 4;
    const size_t row_bytes = (size_t)topk * sizeof(int32_t);
    if (max_rows * row_bytes > BC_SLOT_BYTES) return -1;
    const int r = g_fab.rank;
    const int begin = m * r / 4, end = m * (r + 1) / 4;
    const int slot = (int)(g_fab.call_idx++ & 1u);
    uint8_t* arena = g_fab.dev_arena + (size_t)slot * BC_ARENA_BYTES;
    uint8_t* local = arena + (size_t)r * BC_SLOT_BYTES;
    auto st = (cudaStream_t)stream_handle;
    const int nvec = (end - begin) * (topk / 4);
    if (nvec) {
        bc_copy_to_slot_kernel<<<(nvec + 255) / 256, 256, 0, st>>>(
            (uint4*)local, (const uint4*)(ids + begin * row_bytes), nvec);
    }
    if (end - begin < max_rows &&
        cudaMemsetAsync(local + (end - begin) * row_bytes, 0, row_bytes, st) != cudaSuccess) return -1;
    g_fab.pending_buf = slot;
    g_fab.pending_dst = ids;
    g_fab.pending_elems = m;
    g_fab.pending_topk = topk;
    g_fab.pending_stream = st;
    return cudaGetLastError() == cudaSuccess &&
        cudaEventRecord(g_fab.stage_ready, st) == cudaSuccess ? 0 : -1;
}

int32_t bc_fabric_collect_indices(uint64_t valid, int32_t pos0) {
    if (g_fab.world == 1) return 0;
    if (!g_fab.initialized || g_fab.pending_buf < 0 || !g_fab.pending_topk || !valid) return -1;
    const int slot = g_fab.pending_buf, r = g_fab.rank;
    int m = (int)g_fab.pending_elems, topk = g_fab.pending_topk;
    uint64_t ids = g_fab.pending_dst;
    uint8_t* arena = g_fab.dev_arena + (size_t)slot * BC_ARENA_BYTES;
    auto st = g_fab.pending_stream;
    const int max_rows = (m + 3) / 4;
    const size_t row_bytes = (size_t)topk * sizeof(int32_t);
    g_fab.pending_buf = -1;
    g_fab.pending_topk = 0;
    if (cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return -1;
    if (fabric_allgather_arena(max_rows * row_bytes, slot) != 0) return -1;
    dim3 grid((max_rows * (topk / 4) + 255) / 256, 4);
    bc_collect_indices<<<grid, 256, 0, st>>>(arena, (uint4*)ids, (int32_t*)valid, m, topk, pos0, r);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int32_t bc_fabric_gather_indices(uint64_t ids, uint64_t valid, int32_t m, int32_t topk,
                                 int32_t pos0, uint64_t stream_handle) {
    if (bc_fabric_stage_indices(ids, m, topk, stream_handle)) return -1;
    return bc_fabric_collect_indices(valid, pos0);
}

// Prefill reduction. Exchange one quarter with each neighbor and route
// the opposite quarter in two halves. Its owner now has all four original
// inputs, so the usual rank-ordered FP32 sum produces exactly the same BF16
// bytes. Only those reduced quarters travel in the final all-gather.
// Including forwarding, each rank sends 1.75 payloads instead of three.
static int exchange4(size_t next_off, size_t prev_off, size_t bytes) {
    uint32_t seq = g_fab.seq++;
    size_t rail = bytes / 2;
    for (int i = 0; i < 2; ++i) {
        if (post_rdma_write_imm(g_fab.next[i], next_off + i * rail, rail, seq) ||
            post_rdma_write_imm(g_fab.prev[i], prev_off + i * rail, rail, seq)) return -1;
    }
    for (int i = 0; i < 2; ++i) {
        if (wait_recv_cqe(g_fab.prev[i], seq, "scatter.prev", rail) ||
            wait_recv_cqe(g_fab.next[i], seq, "scatter.next", rail) ||
            wait_send_cqe(g_fab.next[i], "scatter.next", rail) ||
            wait_send_cqe(g_fab.prev[i], "scatter.prev", rail)) return -1;
    }
    return 0;
}

static bool use_scatter(size_t bytes) {
    // Every rank gets a whole number of 16-byte vectors. The small-message
    // path avoids both extra network hops and a stream synchronization.
    return bytes >= (1u << 20) && bytes % 64 == 0;
}

static int scatter_inputs(size_t base, size_t q) {
    size_t me = base + g_fab.rank * BC_SLOT_BYTES;
    size_t next = base + g_fab.next_rank * BC_SLOT_BYTES;
    size_t prev = base + g_fab.prev_rank * BC_SLOT_BYTES;
    size_t opp_q = me + g_fab.opp_rank * q;
    size_t next_q = g_fab.next_rank * q;
    size_t prev_q = g_fab.prev_rank * q;
    __sync_synchronize();
    if (exchange4(me + next_q, me + prev_q, q) ||
        exchange4(opp_q, opp_q + q/2, q/2) ||
        exchange4(prev + next_q, next + prev_q + q/2, q/2)) return -1;
    __sync_synchronize();

    return 0;
}

static int scatter_reduce(size_t bytes, int buf, cudaStream_t st, uint64_t dst_a,
                          size_t bytes_a, uint64_t dst_b = 0) {
    size_t q = bytes / BC_WORLD;
    size_t base = buf * BC_ARENA_BYTES;
    if (scatter_inputs(base, q)) return -1;
    // Keep received reductions separate from all four input slots. A peer
    // can finish its own sum before this GPU has consumed its last input.
    size_t packed = base + BC_WORLD * BC_SLOT_BYTES;
    auto* gpu = g_fab.dev_arena;
    auto* part = gpu + base + g_fab.rank * q;
    size_t elems = q / sizeof(__nv_bfloat16);
    bc_sum4_bf16_kernel<<<(elems + 1023) / 1024, 256, 0, st>>>(
        (__nv_bfloat16*)(gpu + packed + g_fab.rank * q),
        (const __nv_bfloat16*)(part + 0 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 1 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 2 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 3 * BC_SLOT_BYTES), elems);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess ||
        fabric_allgather_slots(q, packed, q)) return -1;

    auto unpack = [&](uint64_t dst, size_t offset, size_t len) {
        size_t vecs = len / sizeof(uint4);
        bc_copy_to_slot_kernel<<<(vecs + 255) / 256, 256, 0, st>>>(
            (uint4*)dst, (const uint4*)(gpu + packed + offset), vecs);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    };
    if (unpack(dst_a, 0, bytes_a)) return -1;
    if (bytes_a != bytes && unpack(dst_b, bytes_a, bytes - bytes_a)) return -1;
    return 0;
}

// With long prompts keep one contiguous quarter of the residual streams on
// each rank. Reduce in exactly the original order. Only the normalized input
// to the next TP projection needs to be gathered on every rank.
constexpr int BC_H = 5632;
constexpr int BC_LATENT = 1536;

// During decode the next matrix can be computed before the previous
// exchange finishes. Never alias the pending arena. The shortcut, the
// attention reduction and the latent reduction are the only possible
// predecessors. A row exchange or an index transfer has its own protocol.
uint64_t bc_fabric_decode_slot(int32_t m, uint64_t stream) {
    if (!g_fab.initialized || g_fab.world != 4 || m < 1 || m > 32 ||
        g_fab.pending_rows || g_fab.pending_topk || g_fab.projection_rows) return 0;
    const int next = g_fab.call_idx & 1u;
    if (g_fab.pending_buf >= 0) {
        if (g_fab.pending_buf == next || g_fab.pending_stream != (cudaStream_t)stream) return 0;
        if (g_fab.pending_shortcut) {
            if (g_fab.pending_elems != m) return 0;
        } else if (g_fab.pending_elems != m * BC_LATENT && g_fab.pending_elems != m * BC_H) return 0;
    }
    return (uint64_t)(g_fab.dev_arena + size_t(next) * BC_ARENA_BYTES + g_fab.rank * BC_SLOT_BYTES);
}

int32_t bc_fabric_begin_decode(uint64_t slot, uint64_t dst, int32_t m, int32_t n, uint64_t stream) {
    if (!slot || !dst || (n != BC_LATENT && n != BC_H) || g_fab.pending_buf >= 0 ||
        slot != bc_fabric_decode_slot(m, stream)) return -1;
    uint64_t base = (uint64_t)g_fab.dev_arena;
    uint64_t bytes = uint64_t(m) * n * sizeof(__nv_bfloat16);
    if (dst > UINT64_MAX - bytes || (dst < base + BC_NUM_BUFS * BC_ARENA_BYTES && dst + bytes > base)) return -1;
    // Record the fallback destination for a standalone sum. A fused
    // consumer can instead borrow all four registered planes.
    g_fab.pending_buf = (int)(g_fab.call_idx++ & 1u);
    g_fab.pending_elems = m * n;
    g_fab.pending_dst = dst;
    g_fab.pending_stream = (cudaStream_t)stream;
    return cudaEventRecord(g_fab.stage_ready, g_fab.pending_stream) == cudaSuccess ? 0 : -1;
}

// For a large projection, write the local matrix directly to the next
// registered input slot. A pending shortcut owns the *previous* arena.
// It must finish before we record this projection's completion event.
uint64_t bc_fabric_projection_slot(int32_t m) {
    if (!g_fab.initialized || g_fab.world != 4 || g_fab.pending_rows ||
        (g_fab.pending_buf >= 0 && !g_fab.pending_shortcut) ||
        m <= 0 || (((size_t)m + 3) & ~size_t(3)) * BC_H * 2 > BC_SLOT_BYTES) return 0;
    return (uint64_t)(g_fab.dev_arena + (size_t)(g_fab.call_idx & 1u) * BC_ARENA_BYTES +
                      (size_t)g_fab.rank * BC_SLOT_BYTES);
}

int32_t bc_fabric_begin_projection(uint64_t slot, uint64_t dst, int32_t m, uint64_t stream) {
    if (!dst || !slot || g_fab.pending_buf >= 0 || slot != bc_fabric_projection_slot(m)) return -1;
    const int rows = (m + 3) & ~3;
    auto st = (cudaStream_t)stream;
    if (rows != m && cudaMemsetAsync((__nv_bfloat16*)slot + (size_t)m * BC_H, 0,
                                    (rows - m) * BC_H * 2, st) != cudaSuccess) return -1;
    g_fab.pending_buf = (int)(g_fab.call_idx++ & 1u);
    g_fab.projection_rows = m;
    g_fab.pending_elems = (int64_t)rows * BC_H;
    g_fab.pending_dst = dst;
    g_fab.pending_stream = st;
    return cudaEventRecord(g_fab.stage_ready, st) == cudaSuccess ? 0 : -1;
}

// A non-routed recurrent block has no expert pass to hide a wide
// reduction. Send 640 BF16 inputs instead of 5632 projected values.
// Read the mapped receive buffer once into the existing GPU workspace
// before the four matrix multiplies reuse each input many times.
int32_t bc_fabric_gdp_rows(uint64_t slot, uint64_t dst, int32_t m, uint64_t stream) {
    if (!slot || !dst || g_fab.pending_buf >= 0 || slot != bc_fabric_projection_slot(m)) return -1;
    constexpr int width = 640;
    const size_t rows = (m + 3) & ~size_t(3);
    const size_t bytes = (rows / 4) * width * sizeof(__nv_bfloat16);
    auto st = (cudaStream_t)stream;
    auto* tail = (__nv_bfloat16*)slot + (size_t)m * width;
    if (rows != m && cudaMemsetAsync(tail, 0, (rows - m) * width * 2, st) != cudaSuccess) return -1;
    size_t base = (g_fab.call_idx++ & 1u) * BC_ARENA_BYTES;
    if (cudaStreamSynchronize(st) != cudaSuccess || scatter_inputs(base, bytes)) return -1;
    auto* local = g_fab.dev_arena + base + g_fab.rank * bytes;
    for (int r = 0; r < 4; ++r) {
        if (cudaMemcpyAsync((uint8_t*)dst + r * bytes, local + (size_t)r * BC_SLOT_BYTES,
                            bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
    }
    return 0;
}

static int sum_local_rows(size_t base, size_t n, uint64_t a, cudaStream_t st) {
    const size_t bytes = n * sizeof(__nv_bfloat16);
    if (scatter_inputs(base, bytes)) return -1;
    auto* part = g_fab.dev_arena + base + g_fab.rank * bytes;
    bc_sum4_bf16_kernel<<<(n + 1023) / 1024, 256, 0, st>>>(
        (__nv_bfloat16*)a,
        (const __nv_bfloat16*)(part + 0 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 1 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 2 * BC_SLOT_BYTES),
        (const __nv_bfloat16*)(part + 3 * BC_SLOT_BYTES), n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Complete the staged reduction on one quarter of the rows. Both the
// latent and shared matrices can now overlap independent projections.
int32_t bc_fabric_reduce_rows(uint64_t a, int32_t cols, int32_t m, uint64_t stream) {
    if (!g_fab.initialized || g_fab.world != 4 || m <= 0 || m % 4 || !a ||
        (cols != BC_H && cols != BC_LATENT) || g_fab.pending_shortcut || g_fab.pending_topk) return -1;
    const size_t n = (size_t)m * cols / 4;
    const size_t bytes = n * sizeof(__nv_bfloat16);
    auto st = (cudaStream_t)stream;
    if (4 * bytes > BC_SLOT_BYTES || g_fab.pending_buf < 0 || g_fab.pending_stream != st ||
        g_fab.pending_dst != a || g_fab.pending_elems != (int64_t)n * 4) return -1;
    size_t base = (size_t)g_fab.pending_buf * BC_ARENA_BYTES;
    g_fab.pending_buf = -1;
    g_fab.projection_rows = 0;
    if (cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return -1;
    return sum_local_rows(base, n, a, st);
}

// The shared projection in one arena is waiting for its row reduction.
// Write the routed result directly into this rank's slot in the other
// arena. Its previous owner precedes this write on the same GPU stream.
uint64_t bc_fabric_routed_slot(uint64_t shared, int32_t m, uint64_t stream) {
    if (!g_fab.initialized || g_fab.world != 4 || !shared || m <= 0 ||
        g_fab.pending_buf < 0 || g_fab.pending_shortcut || g_fab.pending_topk ||
        g_fab.pending_rows || g_fab.pending_dst != shared || g_fab.projection_rows != m ||
        g_fab.pending_stream != (cudaStream_t)stream) return 0;
    size_t rows = ((size_t)m + 3) & ~size_t(3);
    int next = int(g_fab.call_idx & 1u);
    if (rows * BC_H * 2 > BC_SLOT_BYTES || next == g_fab.pending_buf ||
        g_fab.pending_elems != int64_t(rows * BC_H)) return 0;
    return (uint64_t)(g_fab.dev_arena + size_t(next) * BC_ARENA_BYTES +
                      size_t(g_fab.rank) * BC_SLOT_BYTES);
}

// Each exchange waits for the write of its own matrix. Record the
// second event before launching the first sum so the latent transfer
// can run concurrently with that sum. Rank and summation order stay
// identical to two separate reduce_rows calls.
int32_t bc_fabric_reduce_pair(uint64_t shared, uint64_t slot, uint64_t latent,
                              int32_t m, uint64_t stream) {
    if (!slot || !latent || latent == shared || latent == slot ||
        slot != bc_fabric_routed_slot(shared, m, stream)) return -1;
    size_t rows = ((size_t)m + 3) & ~size_t(3);
    auto st = (cudaStream_t)stream;
    if (rows != size_t(m) && cudaMemsetAsync((__nv_bfloat16*)slot + size_t(m) * BC_LATENT, 0,
                                             (rows - m) * BC_LATENT * 2, st) != cudaSuccess) return -1;
    size_t base = size_t(g_fab.pending_buf) * BC_ARENA_BYTES;
    size_t next = (g_fab.call_idx++ & 1u) * BC_ARENA_BYTES;
    g_fab.pending_buf = -1;
    g_fab.projection_rows = 0;
    if (cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess ||
        cudaEventRecord(g_fab.stage_ready, st) != cudaSuccess ||
        sum_local_rows(base, rows / 4 * BC_H, shared, st) ||
        cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return -1;
    return sum_local_rows(next, rows / 4 * BC_LATENT, latent, st);
}


// A row partition owns the queries for all 32 heads. Append the new
// keys and values to the existing router transfer. No peer needs the
// query or its 2,048 selected indices. All ranks retain the exact same
// history for decode and eviction. The last rank can have padding.
__global__ void bc_collect_dsa(const uint8_t* arena, uint8_t* kv, uint8_t* idx, int m, int local) {
    const int peer = blockIdx.y;
    const int start = peer * local;
    const int n = min(local, m - start);
    // A packed K/V row is 33 uint4 values. Its index key occupies
    // 33 uint32 values. A thread copies one vector from each plane.
    const auto* data = arena + (size_t)peer * BC_SLOT_BYTES + local * 4 * BC_SHORTCUT_BYTES;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 33) {
        reinterpret_cast<uint4*>(kv)[start * 33 + i] = reinterpret_cast<const uint4*>(data)[i];
        reinterpret_cast<uint32_t*>(idx)[start * 33 + i] =
            reinterpret_cast<const uint32_t*>(data + local * 528)[i];
    }
}

int32_t bc_fabric_finish_dsa(uint64_t gate, uint64_t latent, uint64_t kv, uint64_t idx, int32_t m) {
    if (!g_fab.pending_shortcut || g_fab.pending_buf < 0 || !gate || !latent ||
        !kv || !idx || m <= 0 || m > 16384 || (m + 3) / 4 * 4 != g_fab.pending_elems) return -1;
    const int slot = g_fab.pending_buf;
    const int rows = int(g_fab.pending_elems);
    const int local = rows / 4;
    const size_t bytes = rows * BC_SHORTCUT_BYTES + local * (528 + 132);
    auto st = g_fab.pending_stream;
    if (bytes > BC_SLOT_BYTES || cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess ||
        fabric_allgather_arena(bytes, slot)) return -1;
    g_fab.pending_shortcut = false;
    g_fab.pending_buf = -1;
    const auto* arena = g_fab.dev_arena + (size_t)slot * BC_ARENA_BYTES;
    dim3 grid((rows * (BC_GATE_VECS + BC_LATENT_VECS) + 127) / 128, 4);
    bc_collect_shortcut<<<grid, 128, 0, st>>>(arena, (uint4*)gate, (uint4*)latent, rows, true);
    if (cudaGetLastError() != cudaSuccess) return -1;
    bc_collect_dsa<<<dim3((local * 33 + 127) / 128, 4), 128, 0, st>>>(
        arena, (uint8_t*)kv, (uint8_t*)idx, m, local);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// The single KV head and the index keys are replicated in all TP4 packs.
// Save disjoint, equal byte ranges. On promotion, concatenate them in rank
// order without applying any numerical conversion or reduction. An index
// slice can start inside a row and have an odd byte count.
int32_t bc_fabric_prefix_bytes(uint64_t packed, uint64_t live, uint64_t bytes,
                               int32_t restore, uint64_t stream) {
    if (!g_fab.initialized || g_fab.world != BC_WORLD || !packed || !live ||
        !bytes || bytes % BC_WORLD || g_fab.pending_rows || g_fab.pending_buf >= 0) return -1;
    auto st = (cudaStream_t)stream;
    size_t part = bytes / BC_WORLD;
    auto* local = (uint8_t*)packed;
    auto* full = (uint8_t*)live;
    if (!restore) {
        auto* src = full + g_fab.rank * part;
        return cudaMemcpyAsync(local, src, part, cudaMemcpyDeviceToDevice, st) == cudaSuccess ? 0 : -1;
    }
    for (size_t off = 0; off < part; ) {
        size_t chunk = part - off < BC_SLOT_BYTES ? part - off : BC_SLOT_BYTES;
        size_t base = (g_fab.call_idx++ & 1u) * BC_ARENA_BYTES;
        auto* arena = g_fab.dev_arena + base;
        auto* self = arena + g_fab.rank * chunk;
        if (cudaMemcpyAsync(self, local + off, chunk, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess ||
            fabric_allgather_slots(chunk, base, chunk)) return -1;
        if (chunk == part) {
            if (cudaMemcpyAsync(full, arena, bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
        } else {
            for (int r = 0; r < BC_WORLD; ++r) {
                if (cudaMemcpyAsync(full + r * part + off, arena + r * chunk, chunk,
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
            }
        }
        off += chunk;
    }
    return 0;
}

// Restore the replicated KV and index arrays together. Their local
// quarters can start on odd bytes and have independent rank boundaries.
// A layer's two quarters fit in 21 MiB even at 131072 tokens. Use three
// disjoint parts of the current arena so both GPU copies can run while
// the CPU exchanges the middle group on the ring.
int32_t bc_fabric_prefix_batch(const uint64_t* saved, const uint64_t* live,
                              const uint64_t* bytes, int32_t n, uint64_t stream) {
    constexpr size_t room = BC_SLOT_BYTES / 3;
    constexpr size_t target = 768 * 1024;
    if (!g_fab.initialized || g_fab.world != BC_WORLD || !saved || !live || !bytes ||
        n <= 0 || n % 2 || g_fab.pending_rows || g_fab.pending_buf >= 0) return -1;
    for (int i = 0; i < n; i += 2) {
        for (int j = i; j < i + 2; ++j)
            if (!saved[j] || !live[j] || !bytes[j] || bytes[j] % BC_WORLD ||
                bytes[j] / BC_WORLD > room) return -1;
        if ((bytes[i] + bytes[i+1]) / BC_WORLD > room) return -1;
    }
    struct Group { int first, end; size_t base, part; };
    auto st = (cudaStream_t)stream;
    const size_t arena = (g_fab.call_idx++ & 1u) * BC_ARENA_BYTES;
    auto stage = [&](int first, int index, Group& g) {
        g = {first, first, arena + (index % 3) * room * BC_WORLD, 0};
        while (g.end < n) {
            size_t pair = (bytes[g.end] + bytes[g.end + 1]) / BC_WORLD;
            if (g.part && g.part + pair > target) break;
            g.part += pair;
            g.end += 2;
        }
        auto* dst = g_fab.dev_arena + g.base + g_fab.rank * g.part;
        for (int i = first; i < g.end; ++i) {
            const auto* src = (const uint8_t*)saved[i];
            size_t len = bytes[i] / BC_WORLD;
            while (i + 1 < g.end && saved[i+1] == (uint64_t)src + len)
                len += bytes[++i] / BC_WORLD;
            if (cudaMemcpyAsync(dst, src, len, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
            dst += len;
        }
        return 0;
    };
    auto place = [&](Group g) {
        auto* src = g_fab.dev_arena + g.base;
        for (int i = g.first; i < g.end; ++i) {
            size_t len = bytes[i] / BC_WORLD;
            if (cudaMemcpy2DAsync((void*)live[i], len, src, g.part, len, BC_WORLD,
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
            src += len;
        }
        return 0;
    };
    Group prev = {}, cur = {};
    if (stage(0, 0, cur)) return -1;
    for (int step = 1; ; ++step) {
        // Wait for the current input and drain the oldest placement
        // before reusing its region. No rank sends to its own slot.
        if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
        Group next = {};
        if (cur.end < n && stage(cur.end, step, next)) return -1;
        if (prev.part && place(prev)) return -1;
        if (fabric_allgather_slots(cur.part, cur.base, cur.part)) return -1;
        if (cur.end == n) return place(cur);
        prev = cur;
        cur = next;
    }
}

// The fifth slot packs all four row ranges contiguously. It belongs to this
// stream until the following two exchanges have been submitted.
uint64_t bc_fabric_rows_slot(int32_t m) {
    if (!g_fab.initialized || g_fab.world != 4 || g_fab.pending_buf >= 0 ||
        m <= 0 || m % 4 || (size_t)m * BC_H * 2 > BC_SLOT_BYTES) return 0;
    const size_t bytes = (size_t)m * BC_H * 2 / 4;
    return (uint64_t)(g_fab.dev_arena + (g_fab.call_idx & 1u) * BC_ARENA_BYTES +
                      4 * BC_SLOT_BYTES + g_fab.rank * bytes);
}

// Record only the rows just written. Independent expert and shortcut
// matrices queued after this event can run during the two network hops.
int32_t bc_fabric_prepare_rows(uint64_t slot, int32_t m, uint64_t stream) {
    if (!slot || g_fab.pending_rows || slot != bc_fabric_rows_slot(m)) return -1;
    g_fab.pending_stream = (cudaStream_t)stream;
    g_fab.pending_rows = slot;
    g_fab.pending_row_count = m;
    return cudaEventRecord(g_fab.stage_ready, g_fab.pending_stream) == cudaSuccess ? 0 : -1;
}

// Return the common base only after both immediate neighbors landed.
// The caller can project those rows before the second, opposite hop.
// The current arena and call index stay reserved until gather_rows.
uint64_t bc_fabric_neighbor_rows(uint64_t slot, int32_t m, uint64_t stream) {
    if (!slot || g_fab.neighbors_ready || m != g_fab.pending_row_count || slot != g_fab.pending_rows ||
        slot != bc_fabric_rows_slot(m) || g_fab.pending_stream != (cudaStream_t)stream ||
        cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return 0;
    size_t base = (g_fab.call_idx & 1u) * BC_ARENA_BYTES + 4 * BC_SLOT_BYTES;
    size_t bytes = (size_t)m * BC_H * 2 / 4;
    if (fabric_neighbors(bytes, base, bytes)) return 0;
    g_fab.neighbors_ready = true;
    return (uint64_t)(g_fab.dev_arena + base);
}

uint64_t bc_fabric_gather_rows(uint64_t slot, int32_t m, uint64_t stream) {
    if (!slot || slot != bc_fabric_rows_slot(m)) return 0;
    size_t base = (g_fab.call_idx & 1u) * BC_ARENA_BYTES + 4 * BC_SLOT_BYTES;
    size_t bytes = (size_t)m * BC_H * 2 / 4;
    if (g_fab.pending_rows) {
        if (slot != g_fab.pending_rows || m != g_fab.pending_row_count ||
            (cudaStream_t)stream != g_fab.pending_stream) return 0;
        if (!g_fab.neighbors_ready && cudaEventSynchronize(g_fab.stage_ready) != cudaSuccess) return 0;
    } else if (cudaStreamSynchronize((cudaStream_t)stream) != cudaSuccess) return 0;
    if (g_fab.neighbors_ready) {
        if (fabric_opposite(bytes, base, bytes)) return 0;
    } else if (fabric_allgather_slots(bytes, base, bytes)) return 0;
    g_fab.pending_rows = 0;
    g_fab.pending_row_count = 0;
    g_fab.neighbors_ready = false;
    ++g_fab.call_idx;
    return (uint64_t)(g_fab.dev_arena + base);
}

static int32_t stage_bf16(uint64_t d_buf, int64_t n_elems, uint64_t stream_handle) {
    if (!g_fab.initialized || g_fab.world == 1 || n_elems <= 0) return 0;
    if (g_fab.pending_rows || g_fab.pending_buf >= 0) {
        fprintf(stderr, "[bc_fabric] previous staged reduction still pending\n");
        return -1;
    }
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
        if (cudaMemcpyAsync(my_dev_slot, (const void*)d_buf, nbytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
    }
    if (cudaGetLastError() != cudaSuccess) return -1;
    g_fab.pending_buf = buf_idx;
    g_fab.pending_elems = n_elems;
    g_fab.pending_dst = d_buf;
    g_fab.pending_stream = st;
    return 0;
}

// Queue the slot copy and mark its exact stream position. No subsequent
// collective may be submitted until finish. Only independent GPU work belongs
// between these calls. The GPU never waits on an RDMA flag or a host callback.
int32_t bc_fabric_begin_bf16(uint64_t d_buf, int64_t n_elems, uint64_t stream_handle) {
    if (stage_bf16(d_buf, n_elems, stream_handle) != 0) return -1;
    if (g_fab.pending_buf < 0) return 0;
    return cudaEventRecord(g_fab.stage_ready, g_fab.pending_stream) == cudaSuccess ? 0 : -1;
}

static int32_t finish_bf16(bool overlap, uint64_t* planes = nullptr) {
    if (!g_fab.initialized || g_fab.world == 1) return 0;
    if (g_fab.pending_buf < 0 || g_fab.pending_shortcut || g_fab.pending_topk) return -1;
    const int buf_idx = g_fab.pending_buf;
    const size_t buf_base = (size_t)buf_idx * BC_ARENA_BYTES;
    const int64_t n_elems = g_fab.pending_elems;
    const size_t nbytes = (size_t)n_elems * sizeof(__nv_bfloat16);
    const uint64_t d_buf = g_fab.pending_dst;
    cudaStream_t st = g_fab.pending_stream;
    g_fab.pending_buf = -1;
    g_fab.projection_rows = 0;
    uint64_t ts0 = now_ns();
    cudaError_t se = overlap ? cudaEventSynchronize(g_fab.stage_ready) : cudaStreamSynchronize(st);
    if (se != cudaSuccess) {
        fprintf(stderr, "[bc_fabric] rank %d stage synchronization failed: %s\n",
                g_fab.rank, cudaGetErrorString(se));
        return -1;
    }
    uint64_t ts1 = now_ns();

    // Keep the single exchange when routed experts already hide it.
    const bool scatter = !overlap && use_scatter(nbytes) && !(d_buf & 15);
    int rc = scatter ? scatter_reduce(nbytes, buf_idx, st, d_buf, nbytes)
                     : fabric_allgather_arena(nbytes, buf_idx);
    if (rc != 0) return -1;
    uint64_t ts2 = now_ns();
    g_fab.prof_ar_calls++;
    g_fab.prof_ar_sync_ns += (ts1 - ts0);
    g_fab.prof_ar_rdma_ns += (ts2 - ts1);
    if (scatter) return 0;

    if (planes) {
        *planes = (uint64_t)(g_fab.dev_arena + buf_base);
        return 0;
    }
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

int32_t bc_fabric_plane_stride() {
    return BC_SLOT_BYTES / sizeof(__nv_bfloat16);
}

// Borrow all four rank planes without copying them to another scratch
// buffer. Enqueue their last reader before recording the next event.
uint64_t bc_fabric_finish_planes(int32_t m, int32_t n, uint64_t stream) {
    if (!g_fab.initialized || g_fab.world != BC_WORLD || g_fab.pending_buf < 0 ||
        g_fab.pending_shortcut || g_fab.pending_topk || g_fab.pending_rows || g_fab.projection_rows ||
        m < 1 || m > 32 || (n != BC_H && n != BC_LATENT) || g_fab.pending_elems != m*n ||
        g_fab.pending_stream != (cudaStream_t)stream) return 0;
    uint64_t out = 0;
    return finish_bf16(true, &out) ? 0 : out;
}

int32_t bc_fabric_finish_bf16() {
    return finish_bf16(true);
}

int32_t bc_fabric_allreduce_bf16(uint64_t d_buf, int64_t n_elems, uint64_t stream_handle) {
    if (n_elems <= 0) return 0;
    if (stage_bf16(d_buf, n_elems, stream_handle) != 0) return -1;
    return finish_bf16(false);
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
    bool scatter = use_scatter(nbytes) && n_a == off_b_elems && n_a > 0 && n_b > 0 && !((d_a | d_b) & 15);
    int rc = scatter ? scatter_reduce(nbytes, buf_idx, st, d_a, n_a * 2, d_b)
                     : fabric_allgather_arena(nbytes, buf_idx);
    if (rc != 0) return -1;
    uint64_t ts2 = now_ns();
    g_fab.prof_ar_calls++;
    g_fab.prof_ar_sync_ns += (ts1 - ts0);
    g_fab.prof_ar_rdma_ns += (ts2 - ts1);
    if (scatter) return 0;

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

// Distributed TP4 top two for the vocab-sharded head.
// Reduce two disjoint sets of logits. Preserve greedy's earliest-ID tie
// rule and ignore NaNs just as the original max comparison does.
// Ordinary decoding uses the winner. The draft head also needs the
// runner-up ID, with the same lower-ID tie break across devices.
struct BestTwo {
    float best, runner;
    int32_t id, alt;
};

static __host__ __device__ inline BestTwo bc_join_logits(BestTwo a, BestTwo b) {
    if (b.best > a.best || (b.best == a.best && b.id < a.id)) {
        if (a.best > b.runner || (a.best == b.runner && a.id < b.alt)) {
            b.runner = a.best;
            b.alt = a.id;
        }
        return b;
    }
    if (b.best > a.runner || (b.best == a.runner && b.id < a.alt)) {
        a.runner = b.best;
        a.alt = b.id;
    }
    return a;
}

static constexpr int BC_MAX_LOGIT_PARTS = 32;

__global__ void bc_logit_parts_kernel(const float* __restrict__ logits, int vocab,
                                       int offset, BestTwo* __restrict__ parts) {
    const int t = blockIdx.y, part = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* row = logits + (int64_t)t * vocab;
    BestTwo local{-INFINITY, -INFINITY, offset, offset};
    for (int j = part * blockDim.x + tid; j < vocab; j += gridDim.x * blockDim.x) {
        float v = row[j];
        if (v > local.best) {
            local.runner = local.best;
            local.alt = local.id;
            local.best = v;
            local.id = j + offset;
        } else if (v > local.runner) {
            local.runner = v;
            local.alt = j + offset;
        }
    }
    __shared__ BestTwo best[8];
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        BestTwo other{__shfl_xor_sync(0xffffffffu, local.best, step),
                      __shfl_xor_sync(0xffffffffu, local.runner, step),
                      __shfl_xor_sync(0xffffffffu, local.id, step),
                      __shfl_xor_sync(0xffffffffu, local.alt, step)};
        local = bc_join_logits(local, other);
    }
    if (!lane) best[warp] = local;
    __syncthreads();
    if (!tid) {
        BestTwo out = best[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) out = bc_join_logits(out, best[w]);
        parts[t * gridDim.x + part] = out;
    }
}

uint64_t bc_logit_scratch_bytes(int32_t m) {
    return (uint64_t)m * BC_MAX_LOGIT_PARTS * sizeof(BestTwo);
}

// On TP4 write directly into this rank's mapped send slot. A batch
// with more rows needs fewer blocks per row to fill the GPU, and its
// partial results cost less to merge on the host.
int32_t bc_fabric_top_two(uint64_t logits, uint64_t scratch, int32_t m, int32_t vocab,
                         int32_t offset, int32_t* ids, float* gaps, int32_t* others, uint64_t stream_handle) {
    cudaStream_t st = (cudaStream_t)stream_handle;
    // Match the row capacity of the original gather argmax API.
    if (m < 1 || m > 64 || vocab < 1 || g_fab.pending_buf >= 0) return -1;
    const int count = m <= 4 ? BC_MAX_LOGIT_PARTS : (m < 16 ? 16 : 8);
    const bool multi = g_fab.initialized && g_fab.world != 1;
    const int slot = multi ? (int)(g_fab.call_idx++ & 1u) : 0;
    const size_t base = (size_t)slot * BC_ARENA_BYTES;
    const size_t stripe = (size_t)g_fab.rank * BC_SLOT_BYTES;
    static_assert(64 * BC_MAX_LOGIT_PARTS * sizeof(BestTwo) <= BC_SLOT_BYTES);
    BestTwo local[64 * BC_MAX_LOGIT_PARTS];
    uint8_t* arena = multi ? g_fab.host_arena + base : nullptr;
    BestTwo* mine = multi ? (BestTwo*)(arena + stripe) : local;
    BestTwo* out = multi ? (BestTwo*)(g_fab.dev_arena + base + stripe) : (BestTwo*)scratch;
    bc_logit_parts_kernel<<<dim3(count, m), 256, 0, st>>>((const float*)logits, vocab, offset, out);
    if (cudaGetLastError() != cudaSuccess) return -1;
    if (!multi && cudaMemcpyAsync(local, out, m * count * sizeof(BestTwo),
                                   cudaMemcpyDeviceToHost, st) != cudaSuccess) return -1;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1;
    // Compact in ascending row order. Only overwrite parts already read.
    for (int t = 0; t < m; ++t) {
        BestTwo top = mine[t * count];
        for (int j = 1; j < count; ++j)
            top = bc_join_logits(top, mine[t * count + j]);
        mine[t] = top;
    }
    if (multi && fabric_allgather_arena((size_t)m * sizeof(BestTwo), slot)) return -1;
    for (int t = 0; t < m; ++t) {
        BestTwo top = multi ? ((const BestTwo*)arena)[t] : mine[t];
        if (multi) {
            for (int r = 1; r < BC_WORLD; ++r)
                top = bc_join_logits(top, ((const BestTwo*)(arena + (size_t)r * BC_SLOT_BYTES))[t]);
        }
        ids[t] = top.id;
        if (others) others[t] = isfinite(top.runner) ? top.alt : -1;
        gaps[t] = top.best - top.runner;
    }
    return 0;
}

int32_t bc_fabric_greedy(uint64_t logits, uint64_t scratch, int32_t m, int32_t vocab,
                         int32_t offset, int32_t* ids, float* gaps, uint64_t stream_handle) {
    return bc_fabric_top_two(logits, scratch, m, vocab, offset, ids, gaps, nullptr, stream_handle);
}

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
