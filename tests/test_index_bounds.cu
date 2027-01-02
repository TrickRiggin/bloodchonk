// Standalone differential test for *every* interval, including discarded keys.
// nvcc -O3 -arch=sm_121a tests/test_index_bounds.cu -o /tmp/test-bounds
// With --small, run the same kernels on two short rows for compute-sanitizer.
#include "../cuda/bc_attn.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" cudaStream_t bc_get_stream() { return nullptr; }
thread_local bool bc_wide_suffix = false;
thread_local bool bc_verifying = false;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }
}

template<typename T> struct Buffer {
    T* ptr = nullptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(ptr)); }
    void upload(const std::vector<T>& data) {
        if (data.size() != count) abort();
        check(cudaMemcpy(ptr, data.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() {
        std::vector<T> v(count);
        check(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// Independent host definition. The exponent and high four mantissa bits
// form an ordered magnitude, then negative scores reverse that order.
static int host_bin(float score) {
    uint32_t bits;
    memcpy(&bits, &score, 4);
    int mag = (bits >> 19) & 4095;
    int step = std::clamp(mag - 123 * 16, 0, 127);
    return bits >> 31 ? 127 - step : 128 + step;
}

static bool contains(uint16_t interval, int score) {
    return (interval & 255) <= score && score <= (interval >> 8);
}

static long long trial(int m, int n, int kind) {
    constexpr int k = bc_bounds::topk;
    int pos = n - m;
    std::mt19937 gen(2453 + 13 * kind + n);
    auto fp8 = [&]() {
        unsigned mag = gen() % 127;
        return (uint8_t)(mag | (gen() & 128));
    };
    std::vector<uint8_t> q(m * 1024), keys(n * 132);
    std::vector<float> w(m * 8);
    for (int i = 0; i < m; ++i) {
        for (int h = 0; h < 8; ++h) {
            w[i * 8 + h] = ldexpf(int(gen() % 513) - 256, -17);
            if (kind == 1) w[i * 8 + h] = h % 2 ? -0.001f : 0.001f;
            if (kind == 2 || kind == 6) w[i * 8 + h] = 1.f;
            if (kind == 3 && h == 0 && i % 8 == 0) w[i * 8 + h] = INFINITY;
            if (kind == 4) w[i * 8 + h] = ldexpf(h % 3 ? 1.f : -1.f, 109);
            for (int j = 0; j < 128; ++j) {
                uint8_t v = fp8();
                if (kind == 1 || kind == 6) v = 0x7e;  // maximum magnitude, opposing heads
                if (kind == 2) v = 4;     // half step, exact L1 limit
                if (kind == 3 && !j && h == 0 && i % 8 == 1) v = 0xff;
                if (kind == 5) v = (i + 31 * h + j) & 255;
                q[(i * 8 + h) * 128 + j] = v;
            }
        }
    }
    for (int r = 0; r < n; ++r) {
        float scale = ldexpf(1.f, -7 - int(gen() % 6));
        if (kind == 3 && r % 29 == 0) scale = -scale;
        if (kind == 3 && r % 47 == 1) scale = NAN;
        if (kind == 6) scale = 1.f / 128;
        if (kind == 4) scale = ldexpf(1.f, int(gen() % 253) - 126);
        memcpy(&keys[r * 132 + 128], &scale, 4);
        for (int j = 0; j < 128; ++j) {
            uint8_t v = fp8();
            if (kind == 1) v = (r % 3 || j % 5) ? 0x7e : 0xfe;
            if (kind == 2) v = r & 1 ? 0x7e : 4;
            if (kind == 3 && r % 13 == 0 && j == 127) v = 0x7f;
            if (kind == 5) v = (r + j * 17) & 255;
            // The last key crosses the compact row capacity by one.
            if (kind == 6) v = (r < n / 2 || r == n - 1) ? 0x38 : 0;
            keys[r * 132 + j] = v;
        }
    }

    bc_bounds::Scratch layout(m, n);
    Buffer<uint4> arena(layout.bytes / sizeof(uint4));
    Buffer<uint8_t> Q(q.size()), K(keys.size());
    Buffer<float> W(w.size()), values(m * n), storage(m * n);
    Buffer<int> idx(m * k), valid(m), ids(m * k), counts(m);
    Q.upload(q);
    K.upload(keys);
    W.upload(w);
    check(cudaMemset(storage.ptr, 0xab, m * n * sizeof(float)));
    bc_indexer_score_kernel<<<dim3((n + 63) / 64, m), 128>>>(Q.ptr, W.ptr, K.ptr, values.ptr, m, pos, n);
    // The bounded search covers a contiguous causal sequence.
    bc_indexer_select_topk_kernel<false><<<m, 256>>>(values.ptr, idx.ptr, valid.ptr, m, pos, n, k);
    check(cudaGetLastError());
    bc_bounds::screen(layout, arena.ptr, Q.ptr, W.ptr, K.ptr, storage.ptr, m, pos, n, nullptr);
    check(cudaGetLastError());
    auto scores = values.read();
    auto bands = storage.read();
    long long tested = 0;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint16_t interval;
            memcpy(&interval, (uint8_t*)&bands[i * n] + j * 2, 2);
            if (j > pos + i) {
                if (interval != 0xabab) abort();
                continue;
            }
            int bin = host_bin(scores[i * n + j]);
            if (!contains(interval, bin) || contains(0x00ff, bin)) {
                fprintf(stderr, "Invalid interval at case=%d row=%d key=%d interval=%04x bin=%d\n",
                        kind, i, j, interval, bin);
                exit(1);
            }
            ++tested;
        }
    }
    bc_bounds::collect<<<m, 256>>>(storage.ptr, counts.ptr, pos, n);
    if (kind == 6) {
        auto sizes = counts.read();
        if (sizes[m - 2] != n / 2 || sizes[m - 1] != -n) {
            fprintf(stderr, "Expected compact / full at the storage limit, got %d / %d\n",
                    sizes[m - 2], sizes[m - 1]);
            exit(1);
        }
    }
    bc_bounds::refine<<<dim3(48, m), 128>>>(Q.ptr, W.ptr, K.ptr, storage.ptr, counts.ptr, n);
    bc_bounds::finish<<<m, 256>>>(storage.ptr, ids.ptr, counts.ptr, n);
    check(cudaGetLastError());
    if (ids.read() != idx.read() || counts.read() != valid.read()) {
        fprintf(stderr, "Selection mismatch for %d x %d case %d\n", m, n, kind);
        exit(1);
    }
    return tested;
}

int main(int argc, char** argv) {
    bool small = argc == 2 && strcmp(argv[1], "--small") == 0;
    if (argc > 1 && !small) return 2;
    long long tested = 0;
    for (int kind = 0; kind < 7; ++kind) {
        tested += small ? trial(2, kind == 6 ? 8193 : 2051, kind) : trial(129, 16385, kind);
    }
    if (!small) tested += trial(131, 131071, 0);
    printf("PASS %lld causal intervals, future slots, ordered IDs and counts\n", tested);
}
