// LDS-top probe host (probe_g1250_ldstop_c<v>, crates/amdgpu-kernels/src/probes/g1250.rs): ONE workgroup of 128 work-items, a 4 KiB
// region at the top of the 320 KiB LDS read / written by a tensor operation; the kernel copies src (4 KiB) to dst through that region and
// the host checks dst == src bit-exactly.
//
//   g1250_ldstop_host <co> <kernel name> [launches = 1]
// Prints {"host":"g1250_ldstop","kernel":..., "launches":L, "bad_words":N, "ok":bool}. Hang policy as the other probe hosts: a polled deadline
// (PROBE_WATCHDOG_S, default 10 s), PROBE_HANG + _exit(124) without touching the device again. Exit 0 ok, 3 data mismatch, 2 HIP error.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("LDSTOP_FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::fflush(stdout); _exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s co kernel [launches]\n", argv[0]); return 1; }
    const int launches = argc > 3 ? atoi(argv[3]) : 1;
    const double deadline_s = getenv("PROBE_WATCHDOG_S") ? atof(getenv("PROBE_WATCHDOG_S")) : 10.0;
    const size_t words = 1024;
    std::vector<uint32_t> hs(words), hd(words);
    for (size_t i = 0; i < words; ++i) hs[i] = 0x5A000000u ^ (uint32_t)(i * 2654435761u);
    void *ds, *dd;
    CK(hipMalloc(&ds, words * 4));
    CK(hipMalloc(&dd, words * 4));
    CK(hipMemcpy(ds, hs.data(), words * 4, hipMemcpyHostToDevice));
    hipModule_t mod;
    hipFunction_t fn;
    CK(hipModuleLoad(&mod, argv[1]));
    CK(hipModuleGetFunction(&fn, mod, argv[2]));
    struct { void* s; void* d; } args{ds, dd};
    size_t asz = sizeof(args);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
    hipEvent_t e1;
    CK(hipEventCreate(&e1));
    long bad = 0;
    int l = 0;
    for (; l < launches; ++l) {
        CK(hipMemset(dd, 0, words * 4));
        CK(hipModuleLaunchKernel(fn, 1, 1, 1, 128, 1, 1, 0, nullptr, nullptr, cfg));
        CK(hipEventRecord(e1));
        auto t0 = std::chrono::steady_clock::now();
        while (hipEventQuery(e1) == hipErrorNotReady) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > deadline_s) { std::printf("PROBE_HANG %s launch %d\n", argv[2], l); std::fflush(stdout); _exit(124); }
        }
        CK(hipMemcpy(hd.data(), dd, words * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < words; ++i) {
            if (hd[i] != hs[i]) {
                if (bad < 5) std::printf("MISMATCH %s launch %d word %zu: %08x (want %08x)\n", argv[2], l, i, hd[i], hs[i]);
                ++bad;
            }
        }
        if (bad) { ++l; break; }
    }
    std::printf("{\"host\":\"g1250_ldstop\",\"kernel\":\"%s\",\"launches\":%d,\"bad_words\":%ld,\"ok\":%s}\n", argv[2], l, bad, bad ? "false" : "true");
    return bad ? 3 : 0;
}
