// Generic timing host for the loop probes with kernargs {out @0 (u32 per work-item), iters @8} (probe_g1250_wmma_loop):
//   g1250_loop_host <co> <kernel> <workgroups> <iters> [reps] [workgroup size]
// Prints {"host":"g1250_loop","kernel":..,"us":..} (median of `reps` launches after one warm-up).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s co kernel workgroups iters [reps] [wg size]\n", argv[0]); return 1; }
    const long wgs = atol(argv[3]);
    const int iters = atoi(argv[4]);
    const int reps = argc > 5 ? atoi(argv[5]) : 20;
    const int wgsz = argc > 6 ? atoi(argv[6]) : 128;
    void* d_out = nullptr;
    CK(hipMalloc(&d_out, (size_t)wgs * 512));
    // (unwritten words keep this pattern: a wave that dies before its store shows up in the checksum / the `unwritten` count)
    CK(hipMemset(d_out, 0xAB, (size_t)wgs * 512));
    hipModule_t mod;
    hipFunction_t fn;
    CK(hipModuleLoad(&mod, argv[1]));
    CK(hipModuleGetFunction(&fn, mod, argv[2]));
    struct { void* out; int iters; int pad; } args{d_out, iters, 0};
    size_t asz = sizeof(args);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<float> t;
    for (int r = 0; r <= reps; ++r) {
        CK(hipEventRecord(e0));
        CK(hipModuleLaunchKernel(fn, (unsigned)wgs, 1, 1, wgsz, 1, 1, 0, nullptr, nullptr, cfg));
        CK(hipEventRecord(e1));
        auto t0 = std::chrono::steady_clock::now();
        while (hipEventQuery(e1) == hipErrorNotReady) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) { std::printf("LOOP_HANG\n"); return 3; }
        }
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (r > 0) t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    // the result words: an FNV-1a checksum and the words still holding the fill pattern
    std::vector<uint32_t> h((size_t)wgs * 128);
    CK(hipMemcpy(h.data(), d_out, h.size() * 4, hipMemcpyDeviceToHost));
    uint32_t sum = 2166136261u;
    long unwritten = 0;
    for (uint32_t x : h) { sum = (sum ^ x) * 16777619u; unwritten += (x == 0xABABABABu); }
    std::printf("{\"host\":\"g1250_loop\",\"kernel\":\"%s\",\"wgs\":%ld,\"iters\":%d,\"us\":%.3f,\"sum\":\"%08x\",\"unwritten\":%ld,\"ok\":true}\n", argv[2], wgs, iters, t[t.size() / 2] * 1000.0, sum, unwritten);
    return 0;
}
