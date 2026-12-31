// BloodChonk — Device memory, mmap streaming, per-row BF16->FP8 quant, CUDA Graphs, timers.

#include "bc_common.cuh"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static cudaStream_t g_stream = nullptr;
static bool g_mem_init = false;
thread_local bool bc_wide_suffix = false;
thread_local bool bc_verifying = false;

extern "C" int32_t bc_verify_rows(int32_t enabled) {
    bc_verifying = enabled != 0;
    return 0;
}

extern "C" int32_t bc_prefill_wide(int32_t enabled) {
    bc_wide_suffix = enabled != 0;
    return 0;
}

struct MmapHandle {
    int      fd;
    size_t   size;
    uint8_t* stage;       // 64 MB pinned host staging buffer (zero mmap page-cache bloat!)
    size_t   stage_cap;
};

__global__ void bc_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void bc_bf16_to_fp8_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    int32_t rows,
    int32_t cols
) {
    int32_t r = (int32_t)blockIdx.x * 4 + (int32_t)(threadIdx.x >> 5);
    int32_t lane = threadIdx.x & 31;
    if (r >= rows) return;

    const __nv_bfloat16* row_in = src + (int64_t)r * cols;
    uint8_t* row_out = dst_fp8 + (int64_t)r * cols;

    float amax = 0.0f;
    for (int32_t c = lane * 8; c < cols; c += 256) {
        if (c + 7 < cols) {
            uint4 v = *reinterpret_cast<const uint4*>(row_in + c);
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                amax = fmaxf(amax, fabsf(__bfloat162float(p[j])));
            }
        } else {
            for (int32_t j = c; j < cols; ++j) {
                amax = fmaxf(amax, fabsf(__bfloat162float(row_in[j])));
            }
        }
    }
    amax = bc_warp_max(amax);
    float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    float inv_scale = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) dst_scale[r] = scale;

    for (int32_t c = lane * 8; c < cols; c += 256) {
        if (c + 7 < cols) {
            uint4 v = *reinterpret_cast<const uint4*>(row_in + c);
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v);
            uint8_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q[j] = bc_f32_to_fp8_e4m3(__bfloat162float(p[j]) * inv_scale);
            }
            *reinterpret_cast<uint64_t*>(row_out + c) = *reinterpret_cast<uint64_t*>(q);
        } else {
            for (int32_t j = c; j < cols; ++j) {
                row_out[j] = bc_f32_to_fp8_e4m3(__bfloat162float(row_in[j]) * inv_scale);
            }
        }
    }
}

__global__ void bc_fill_i64_kernel(int64_t* dst, int64_t val, int64_t count) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = val;
}

__global__ void bc_fill_i32_kernel(int32_t* dst, int32_t val, int64_t count) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = val;
}

__global__ void bc_debug_sum_bf16_kernel(const __nv_bfloat16* src, int64_t n, double* out) {
    __shared__ double smem[256];
    double s = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        s += (double)__bfloat162float(src[i]);
    }
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) smem[threadIdx.x] += smem[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = smem[0];
}

__global__ void bc_debug_sum_f32_kernel(const float* src, int64_t n, double* out) {
    __shared__ double smem[256];
    double s = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        s += (double)src[i];
    }
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) smem[threadIdx.x] += smem[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = smem[0];
}

extern "C" {

cudaStream_t bc_get_stream() {
    return g_stream;
}

uint64_t bc_stream_handle() {
    return (uint64_t)g_stream;
}

int32_t bc_init(int32_t device_id) {
    if (g_mem_init) return 0;
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    if (cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    g_mem_init = true;
    return 0;
}

int32_t bc_gpu_info(int32_t* major, int32_t* minor, uint64_t* free_bytes, uint64_t* total_bytes) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -1;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return -1;
    *major = prop.major;
    *minor = prop.minor;
    *free_bytes = (uint64_t)f;
    *total_bytes = (uint64_t)t;
    return 0;
}

int32_t bc_sync() {
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 0 : -1;
}

uint64_t bc_timer_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t bc_alloc(uint64_t bytes) {
    void* p = nullptr;
    if (bytes == 0) bytes = 16;
    if (cudaMalloc(&p, (size_t)bytes) != cudaSuccess) return 0;
    return (uint64_t)p;
}

int32_t bc_free(uint64_t dptr) {
    if (dptr == 0) return 0;
    return (cudaFree((void*)dptr) == cudaSuccess) ? 0 : -1;
}

int32_t bc_zero(uint64_t dptr, uint64_t bytes) {
    if (dptr == 0 || bytes == 0) return 0;
    return (cudaMemsetAsync((void*)dptr, 0, (size_t)bytes, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_copy_d2d(uint64_t dst, uint64_t src, uint64_t bytes) {
    if (bytes == 0) return 0;
    return (cudaMemcpyAsync((void*)dst, (const void*)src, (size_t)bytes, cudaMemcpyDeviceToDevice, g_stream) == cudaSuccess) ? 0 : -1;
}

// Pack a contiguous range from each row on the inference stream (MTP input sharding).
int32_t bc_copy_columns(uint64_t dst, uint64_t src, uint64_t width, uint64_t pitch, uint64_t rows) {
    return cudaMemcpy2DAsync((void*)dst, width, (const void*)src, pitch, width, rows,
                             cudaMemcpyDeviceToDevice, g_stream) == cudaSuccess ? 0 : -1;
}

int32_t bc_fill_i64(uint64_t dptr, int64_t val, int64_t count) {
    int blocks = (int)((count + 255) / 256);
    bc_fill_i64_kernel<<<blocks, 256, 0, g_stream>>>((int64_t*)dptr, val, count);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_fill_i32(uint64_t dptr, int32_t val, int64_t count) {
    int blocks = (int)((count + 255) / 256);
    bc_fill_i32_kernel<<<blocks, 256, 0, g_stream>>>((int32_t*)dptr, val, count);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_upload_u8(uint64_t dptr, const uint8_t* src, uint64_t bytes) {
    return (cudaMemcpyAsync((void*)dptr, src, (size_t)bytes, cudaMemcpyHostToDevice, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_upload_i32(uint64_t dptr, const int32_t* src, int64_t count) {
    return (cudaMemcpyAsync((void*)dptr, src, (size_t)count * 4, cudaMemcpyHostToDevice, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_upload_i64(uint64_t dptr, const int64_t* src, int64_t count) {
    return (cudaMemcpyAsync((void*)dptr, src, (size_t)count * 8, cudaMemcpyHostToDevice, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_upload_f32(uint64_t dptr, const float* src, int64_t count) {
    return (cudaMemcpyAsync((void*)dptr, src, (size_t)count * 4, cudaMemcpyHostToDevice, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_download_u8(uint8_t* dst, uint64_t dptr, uint64_t bytes) {
    if (cudaMemcpyAsync(dst, (const void*)dptr, (size_t)bytes, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_download_f32(float* dst, uint64_t dptr, int64_t count) {
    if (cudaMemcpyAsync(dst, (const void*)dptr, (size_t)count * 4, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_download_i32(int32_t* dst, uint64_t dptr, int64_t count) {
    if (cudaMemcpyAsync(dst, (const void*)dptr, (size_t)count * 4, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_download_i64(int64_t* dst, uint64_t dptr, int64_t count) {
    if (cudaMemcpyAsync(dst, (const void*)dptr, (size_t)count * 8, cudaMemcpyDeviceToHost, g_stream) != cudaSuccess) return -1;
    return (cudaStreamSynchronize(g_stream) == cudaSuccess) ? 0 : -1;
}

uint64_t bc_mmap_open(const char* path, uint64_t* out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }
    size_t cap = (size_t)st.st_size < (64ULL << 20) ? (size_t)st.st_size : (64ULL << 20);
    if (cap < 4096) cap = 4096;
    uint8_t* stage = nullptr;
    if (cudaHostAlloc(&stage, cap, cudaHostAllocDefault) != cudaSuccess) {
        stage = (uint8_t*)malloc(cap);
        if (!stage) { close(fd); return 0; }
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    MmapHandle* h = (MmapHandle*)malloc(sizeof(MmapHandle));
    h->fd = fd;
    h->size = (size_t)st.st_size;
    h->stage = stage;
    h->stage_cap = cap;
    *out_size = (uint64_t)st.st_size;
    return (uint64_t)h;
}

int32_t bc_mmap_close(uint64_t handle) {
    if (handle == 0) return 0;
    MmapHandle* h = (MmapHandle*)handle;
    posix_fadvise(h->fd, 0, 0, POSIX_FADV_DONTNEED);
    if (h->stage) {
        if (cudaFreeHost(h->stage) != cudaSuccess) free(h->stage);
    }
    close(h->fd);
    free(h);
    return 0;
}

static int pread_exact(int fd, uint8_t* dst, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, dst + done, n - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

int32_t bc_mmap_read_bytes(uint64_t handle, uint64_t offset, uint8_t* dst, uint64_t len) {
    MmapHandle* h = (MmapHandle*)handle;
    if (!h || offset + len > h->size) return -1;
    return pread_exact(h->fd, dst, (size_t)len, offset);
}

int32_t bc_mmap_upload_raw(uint64_t handle, uint64_t file_offset, uint64_t dst_dptr, uint64_t bytes) {
    MmapHandle* h = (MmapHandle*)handle;
    if (!h || file_offset + bytes > h->size) return -1;
    uint64_t done = 0;
    while (done < bytes) {
        size_t chunk = (size_t)((bytes - done > h->stage_cap) ? h->stage_cap : (bytes - done));
        if (pread_exact(h->fd, h->stage, chunk, file_offset + done) != 0) return -1;
        if (cudaMemcpyAsync((uint8_t*)dst_dptr + done, h->stage, chunk, cudaMemcpyHostToDevice, g_stream) != cudaSuccess) return -1;
        if (cudaStreamSynchronize(g_stream) != cudaSuccess) return -1;
        done += chunk;
    }
    // Evict large tensors from Linux page cache immediately so unified RAM stays wide open!
    if (bytes >= (4ULL << 20)) {
        posix_fadvise(h->fd, (off_t)file_offset, (off_t)bytes, POSIX_FADV_DONTNEED);
    }
    return 0;
}

int32_t bc_mmap_upload_bf16_as_f32(uint64_t handle, uint64_t file_offset, uint64_t dst_f32_dptr, int64_t numel) {
    MmapHandle* h = (MmapHandle*)handle;
    uint64_t nbytes = (uint64_t)numel * 2ULL;
    if (!h || file_offset + nbytes > h->size) return -1;
    __nv_bfloat16* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t)nbytes) != cudaSuccess) return -1;
    if (bc_mmap_upload_raw(handle, file_offset, (uint64_t)tmp, nbytes) != 0) { cudaFree(tmp); return -1; }
    int blocks = (int)((numel + 255) / 256);
    bc_bf16_to_f32_kernel<<<blocks, 256, 0, g_stream>>>(tmp, (float*)dst_f32_dptr, numel);
    cudaStreamSynchronize(g_stream);
    cudaFree(tmp);
    return 0;
}

int32_t bc_bf16_to_fp8_rows(uint64_t src_bf16, uint64_t dst_fp8, uint64_t dst_scale_f32, int32_t rows, int32_t cols) {
    int blocks = (rows + 3) / 4;
    bc_bf16_to_fp8_rows_kernel<<<blocks, 128, 0, g_stream>>>(
        (const __nv_bfloat16*)src_bf16, (uint8_t*)dst_fp8, (float*)dst_scale_f32, rows, cols);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int32_t bc_graph_begin() {
    return (cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) ? 0 : -1;
}

uint64_t bc_graph_end() {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(g_stream, &graph) != cudaSuccess || !graph) return 0;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return 0;
    }
    cudaGraphDestroy(graph);
    return (uint64_t)exec;
}

int32_t bc_graph_launch(uint64_t graph_exec) {
    if (graph_exec == 0) return -1;
    return (cudaGraphLaunch((cudaGraphExec_t)graph_exec, g_stream) == cudaSuccess) ? 0 : -1;
}

int32_t bc_graph_destroy(uint64_t graph_exec) {
    if (graph_exec == 0) return 0;
    return (cudaGraphExecDestroy((cudaGraphExec_t)graph_exec) == cudaSuccess) ? 0 : -1;
}

double bc_debug_sum_bf16(uint64_t dptr, int64_t n) {
    double* d_out = nullptr;
    double h_out = 0.0;
    cudaMalloc(&d_out, sizeof(double));
    bc_debug_sum_bf16_kernel<<<1, 256, 0, g_stream>>>((const __nv_bfloat16*)dptr, n, d_out);
    cudaMemcpyAsync(&h_out, d_out, sizeof(double), cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    cudaFree(d_out);
    return h_out;
}

double bc_debug_sum_f32(uint64_t dptr, int64_t n) {
    double* d_out = nullptr;
    double h_out = 0.0;
    cudaMalloc(&d_out, sizeof(double));
    bc_debug_sum_f32_kernel<<<1, 256, 0, g_stream>>>((const float*)dptr, n, d_out);
    cudaMemcpyAsync(&h_out, d_out, sizeof(double), cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);
    cudaFree(d_out);
    return h_out;
}

} // extern "C"
