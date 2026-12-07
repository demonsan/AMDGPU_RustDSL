// Hang-safe launcher library for gfx1250 code objects, loaded with ctypes by tools/mi450/g1250_bench.py (the tensors are torch tensors; the library
// only loads a code object and launches one kernel, with the contract checks of g1250_co_meta.h and a polled-event watchdog).
//
//   build (any host / container with the ROCm headers):
//     g++ -std=c++17 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I<rocm>/include -I<repo>/tests/gpu g1250_pylaunch.cpp -L<rocm>/lib -lamdhip64 -o libg1250_pylaunch.so
//
// Rules (docs/gfx1250-hang-rules.md): a cluster kernel is launched ONLY with its cluster dims (g1250_check_cluster refuses any mismatch, a plain kernel with
// cluster dims too); the kernarg blob must cover the kernel's kernarg segment; the block must equal the work-group size the kernel was built for; every wait is
// polled against a deadline and on expiry the process exits 124 without touching the device again (never hipDeviceSynchronize / hipEventSynchronize).
#include <hip/hip_runtime.h>
#include "g1250_co_meta.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
struct Handle {
    hipModule_t mod;
    hipFunction_t fn;
    std::string co, name;
    long cluster_wgs;
    bool memset = false;   // a hipMemsetAsync node: kernarg = {u64 pointer, u64 bytes}, no code object (`g1250_pl_memset`)
};

[[noreturn]] void die(int code, const char* fmt, const char* a, const char* b = "") {
    std::fprintf(stderr, "G1250_LAUNCH_FAIL ");
    std::fprintf(stderr, fmt, a, b);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    _exit(code);
}
#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) die(2, "%s: %s", #x, hipGetErrorString(e_)); } while (0)

void wait_event(hipEvent_t e, long deadline_ms, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const hipError_t q = hipEventQuery(e);
        if (q == hipSuccess) return;
        if (q != hipErrorNotReady) die(2, "kernel error (%s): %s", what, hipGetErrorString(q));
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(deadline_ms)) {
            std::fprintf(stderr, "G1250_LAUNCH_FAIL deadline of %ld ms exceeded in %s (possible hang)\n", deadline_ms, what);
            std::fflush(stderr);
            _exit(124);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void enqueue(Handle* h, void* ka, size_t sz, const unsigned* g, const unsigned* b, const unsigned* c, unsigned dyn_lds, hipStream_t stream = nullptr) {
    if (h->memset) {
        const unsigned long* kv = static_cast<const unsigned long*>(ka);
        HC(hipMemsetAsync(reinterpret_cast<void*>(kv[0]), 0, kv[1], stream));
        return;
    }
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, ka, HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz, HIP_LAUNCH_PARAM_END};
    if (c[0] | c[1] | c[2]) {
        HIP_LAUNCH_CONFIG lc{};
        lc.gridDimX = g[0]; lc.gridDimY = g[1]; lc.gridDimZ = g[2];
        lc.blockDimX = b[0]; lc.blockDimY = b[1]; lc.blockDimZ = b[2];
        lc.sharedMemBytes = dyn_lds;
        lc.hStream = stream;
        hipLaunchAttribute at{};
        at.id = hipLaunchAttributeClusterDimension;
        at.val.clusterDim.x = c[0]; at.val.clusterDim.y = c[1]; at.val.clusterDim.z = c[2];
        lc.attrs = &at;
        lc.numAttrs = 1;
        HC(hipDrvLaunchKernelEx(&lc, h->fn, nullptr, cfg));
    } else {
        HC(hipModuleLaunchKernel(h->fn, g[0], g[1], g[2], b[0], b[1], b[2], dyn_lds, stream, nullptr, cfg));
    }
}
}  // namespace

extern "C" {

// A pseudo kernel that zeroes memory with hipMemsetAsync (a memset node inside a captured hipGraph): its kernarg blob is {u64 device pointer, u64 bytes}.
void* g1250_pl_memset() {
    auto* h = new Handle{};
    h->memset = true;
    return h;
}

void* g1250_pl_load(const char* co, const char* kn) {
    auto* h = new Handle{};
    h->co = co;
    h->name = kn;
    HC(hipModuleLoad(&h->mod, co));
    HC(hipModuleGetFunction(&h->fn, h->mod, kn));
    return h;
}

// Launches a sequence of `n` kernels (handles hs[j], kernarg blobs kas[j] of szs[j] bytes, grid g[3j..], block b[3j..], cluster c[3j..]) on the null stream, in order
// (a split-K GEMM and its reduce kernel). `kas[j]` holds `nsets` consecutive blobs (nsets > 1: sequence launch i uses blob i % nsets of every kernel, so the working set
// exceeds the caches: cold timing).
// iters == 0: one launch of the sequence, waited for (`out[0]` = us of it). iters > 0: `warm` untimed sequences, then `samples` samples of `iters` back-to-back sequences each;
// out = {median, min, max} us per sequence. Every wait has `deadline_ms`; on expiry the process exits 124.
int g1250_pl_seq(int n, void** hs, void** kas, const unsigned long* szs, int nsets, const unsigned* g, const unsigned* b, const unsigned* c, unsigned dyn_lds, long deadline_ms,
                 int iters, int warm, int samples, double* out) {
    if (deadline_ms <= 0 || deadline_ms > 600000) die(2, "deadline_ms out of range%s%s", "");
    for (int j = 0; j < n; j++) {
        auto* h = static_cast<Handle*>(hs[j]);
        if (h->memset) continue;
        const unsigned* gj = g + 3 * j;
        const unsigned* bj = b + 3 * j;
        const unsigned* cj = c + 3 * j;
        const bool cluster = cj[0] | cj[1] | cj[2];
        if (cluster)
            for (int i = 0; i < 3; i++)
                if (cj[i] == 0 || gj[i] % cj[i] != 0) die(2, "cluster dim %s does not divide the grid%s", std::to_string(i).c_str());
        int max_threads = 0, static_lds = 0, dev_lds = 0;
        HC(hipFuncGetAttribute(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, h->fn));
        HC(hipFuncGetAttribute(&static_lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, h->fn));
        HC(hipDeviceGetAttribute(&dev_lds, hipDeviceAttributeMaxSharedMemoryPerBlock, 0));
        if ((int)(bj[0] * bj[1] * bj[2]) > max_threads) die(2, "block exceeds the function's max threads%s%s", "");
        if (static_lds + (int)dyn_lds > dev_lds) die(2, "LDS exceeds the device limit%s%s", "");
        g1250_check_launch(h->co.c_str(), h->name.c_str(), szs[j], (long)bj[0] * bj[1] * bj[2]);
        g1250_check_cluster(h->co.c_str(), h->name.c_str(), cluster ? (long)cj[0] * cj[1] * cj[2] : 1);
    }
    auto seq = [&](int i) {
        for (int j = 0; j < n; j++)
            enqueue(static_cast<Handle*>(hs[j]), static_cast<char*>(kas[j]) + (size_t)(i % nsets) * szs[j], szs[j], g + 3 * j, b + 3 * j, c + 3 * j, dyn_lds);
    };
    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0));
    HC(hipEventCreate(&e1));
    if (iters <= 0) {
        HC(hipEventRecord(e0, nullptr));
        seq(0);
        HC(hipEventRecord(e1, nullptr));
        wait_event(e1, deadline_ms, "single launch");
        float ms = 0;
        HC(hipEventElapsedTime(&ms, e0, e1));
        out[0] = out[1] = out[2] = 1e3 * ms;
    } else {
        for (int i = 0; i < warm; i++) seq(i);
        HC(hipEventRecord(e1, nullptr));
        wait_event(e1, deadline_ms, "warmup");
        std::vector<double> us;
        for (int s = 0; s < samples; s++) {
            HC(hipEventRecord(e0, nullptr));
            for (int i = 0; i < iters; i++) seq(i);
            HC(hipEventRecord(e1, nullptr));
            wait_event(e1, deadline_ms, "timed samples");
            float ms = 0;
            HC(hipEventElapsedTime(&ms, e0, e1));
            us.push_back(1e3 * ms / iters);
        }
        std::sort(us.begin(), us.end());
        out[0] = us[us.size() / 2];
        out[1] = us.front();
        out[2] = us.back();
    }
    HC(hipEventDestroy(e0));
    HC(hipEventDestroy(e1));
    return 0;
}


// Same contract as g1250_pl_seq with iters > 0, but the `iters` sequences are CAPTURED into ONE hipGraph (rotating through the `nsets` kernarg blobs exactly like the loop form) and the graph is replayed:
// the replay protocol of the torch side (`time_torch`: a CUDA-graph replay of back-to-back calls), so a code object of ours and a vendor kernel pay the same per-launch dispatch cost. out = {median, min, max} us per
// sequence over `samples` replays. Returns 1 when graph capture is unavailable (the caller falls back to the loop form).
int g1250_pl_seq_graph(int n, void** hs, void** kas, const unsigned long* szs, int nsets, const unsigned* g, const unsigned* b, const unsigned* c, unsigned dyn_lds, long deadline_ms,
                       int iters, int warm, int samples, double* out) {
    if (deadline_ms <= 0 || deadline_ms > 600000 || iters <= 0) die(2, "bad graph timing arguments%s%s", "");
    for (int j = 0; j < n; j++) {
        auto* h = static_cast<Handle*>(hs[j]);
        if (h->memset) continue;
        const unsigned* gj = g + 3 * j;
        const unsigned* bj = b + 3 * j;
        const unsigned* cj = c + 3 * j;
        const bool cluster = cj[0] | cj[1] | cj[2];
        if (cluster)
            for (int i = 0; i < 3; i++)
                if (cj[i] == 0 || gj[i] % cj[i] != 0) die(2, "cluster dim %s does not divide the grid%s", std::to_string(i).c_str());
        int max_threads = 0;
        HC(hipFuncGetAttribute(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, h->fn));
        if ((int)(bj[0] * bj[1] * bj[2]) > max_threads) die(2, "block exceeds the function's max threads%s%s", "");
        g1250_check_launch(h->co.c_str(), h->name.c_str(), szs[j], (long)bj[0] * bj[1] * bj[2]);
        g1250_check_cluster(h->co.c_str(), h->name.c_str(), cluster ? (long)cj[0] * cj[1] * cj[2] : 1);
    }
    hipStream_t st;
    HC(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) != hipSuccess) return 1;
    for (int i = 0; i < iters; i++)
        for (int j = 0; j < n; j++)
            enqueue(static_cast<Handle*>(hs[j]), static_cast<char*>(kas[j]) + (size_t)(i % nsets) * szs[j], szs[j], g + 3 * j, b + 3 * j, c + 3 * j, dyn_lds, st);
    if (hipStreamEndCapture(st, &graph) != hipSuccess || !graph) return 1;
    if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) return 1;
    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0));
    HC(hipEventCreate(&e1));
    for (int i = 0; i < std::max(warm / 10, 2); i++) HC(hipGraphLaunch(exec, st));
    HC(hipEventRecord(e1, st));
    wait_event(e1, deadline_ms, "graph warmup");
    std::vector<double> us;
    for (int s = 0; s < samples; s++) {
        HC(hipEventRecord(e0, st));
        HC(hipGraphLaunch(exec, st));
        HC(hipEventRecord(e1, st));
        wait_event(e1, deadline_ms, "graph samples");
        float ms = 0;
        HC(hipEventElapsedTime(&ms, e0, e1));
        us.push_back(1e3 * ms / iters);
    }
    std::sort(us.begin(), us.end());
    out[0] = us[us.size() / 2];
    out[1] = us.front();
    out[2] = us.back();
    HC(hipEventDestroy(e0));
    HC(hipEventDestroy(e1));
    HC(hipGraphExecDestroy(exec));
    HC(hipGraphDestroy(graph));
    HC(hipStreamDestroy(st));
    return 0;
}
}  // extern "C"
