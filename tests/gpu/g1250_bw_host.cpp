// Read-bandwidth host for probe_g1250_bw_load / probe_g1250_bw_tdm (crates/amdgpu-kernels/src/probes/g1250_bw.rs).
//   g1250_bw_host <co> <kernel> <MiB> [iters per workgroup] [reps]
// src = MiB of a known pattern; grid = MiB * 64 / iters workgroups (16 KiB per workgroup and iteration); every launch is timed with
// events (median of `reps` after one warm-up), and the digests are checked against the host's XOR of the same bytes.
// Prints one JSON line: {"host":"g1250_bw","kernel":..,"mib":..,"wgs":..,"us":..,"gbs":..,"bad":..,"ok":..}.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s co kernel MiB [iters] [reps]\n", argv[0]); return 1; }
    const char* co = argv[1];
    const char* kn = argv[2];
    const long mib = atol(argv[3]);
    const int iters = argc > 4 ? atoi(argv[4]) : 16;
    const int reps = argc > 5 ? atoi(argv[5]) : 20;
    const bool tdm = std::strstr(kn, "_tdm") != nullptr;
    const bool page = std::strstr(kn, "_page") != nullptr;
    // rows: 16 KiB (load / tdm) or whole 36 864-byte MLA pages, 4 waves per workgroup (page)
    const long row_bytes = page ? 36864 : 16384;
    const long rows = mib * 1048576 / row_bytes;
    // the probes address src with 32-bit byte offsets: at most 4 GiB
    if (mib > 4096) { std::fprintf(stderr, "at most 4096 MiB (32-bit byte offsets in the probes)\n"); return 1; }
    const long per_wg = page ? 4L * iters : iters;
    if (rows < per_wg || (!page && rows % iters != 0) || (tdm && iters < 4)) { std::fprintf(stderr, "MiB must give a multiple of iters rows (iters >= 4 for tdm)\n"); return 1; }
    const long wgs = rows / per_wg;
    const int wg_size = tdm ? 32 : page ? 128 : 256;
    const size_t bytes = (size_t)wgs * per_wg * row_bytes;
    std::vector<uint32_t> h(bytes / 4);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (uint32_t)(i * 2654435761u) ^ (uint32_t)(i >> 7);
    void *d_src = nullptr, *d_out = nullptr;
    CK(hipMalloc(&d_src, bytes));
    CK(hipMalloc(&d_out, (size_t)wgs * wg_size * 4));
    CK(hipMemcpy(d_src, h.data(), bytes, hipMemcpyHostToDevice));
    hipModule_t mod;
    hipFunction_t fn;
    CK(hipModuleLoad(&mod, co));
    CK(hipModuleGetFunction(&fn, mod, kn));
    void* d_junk = nullptr;
    CK(hipMalloc(&d_junk, (size_t)wgs * wg_size * 4));
    struct { void* src; void* out; int iters; int pad; void* junk; } args{d_src, d_out, iters, 0, d_junk};
    size_t asz = sizeof(args);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<float> t;
    for (int r = 0; r <= reps; ++r) {
        CK(hipEventRecord(e0));
        CK(hipModuleLaunchKernel(fn, (unsigned)wgs, 1, 1, wg_size, 1, 1, 0, nullptr, nullptr, cfg));
        CK(hipEventRecord(e1));
        // polled wait (never blocking forever; the watchdog of the runner is the hard limit)
        auto t0 = std::chrono::steady_clock::now();
        while (hipEventQuery(e1) == hipErrorNotReady) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(20)) { std::printf("BW_HANG\n"); return 3; }
        }
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (r > 0) t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2] * 1000.0;
    std::vector<uint32_t> o((size_t)wgs * wg_size);
    CK(hipMemcpy(o.data(), d_out, o.size() * 4, hipMemcpyDeviceToHost));
    long bad = 0;
    for (long w = 0; w < wgs; ++w) {
        for (int l = 0; l < wg_size; ++l) {
            uint32_t x = 0;
            for (int it = 0; it < iters; ++it) {
                const size_t row = (size_t)(w * iters + it) * 4096;
                if (page) {
                    x ^= h[(size_t)((w * 4 + l / 32) * iters + it) * (36864 / 4) + (l % 32)];
                } else if (tdm) {
                    x ^= h[row + l];
                } else {
                    for (int k = 0; k < 4; ++k)
                        for (int d = 0; d < 4; ++d) x ^= h[row + k * 1024 + l * 4 + d];
                }
            }
            if (o[(size_t)w * wg_size + l] != x) ++bad;
        }
    }
    std::printf("{\"host\":\"g1250_bw\",\"kernel\":\"%s\",\"mib\":%ld,\"iters\":%d,\"wgs\":%ld,\"us\":%.3f,\"gbs\":%.1f,\"bad\":%ld,\"ok\":%s}\n", kn, mib, iters, wgs, us,
                bytes / (us * 1e3), bad, bad ? "false" : "true");
    return bad ? 1 : 0;
}
