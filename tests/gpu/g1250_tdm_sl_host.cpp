// Evidence host for the launch fact g5:tdm_store_before_later_load (probe_g1250_tdm_store_then_load, crates/amdgpu-kernels/src/probes/g1250.rs):
// every wave loads its 4 KiB tile of `a` into its LDS slice, tensor-stores the slice to `dst` and immediately (no wait) tensor-loads its tile
// of `b` into the same slice, REPS times. Every stored block must hold `a`'s tile; a block with `b`'s data means the later load overwrote
// the slice before the earlier store read it.
//
//   g1250_tdm_sl_host <co> <workgroups> <launches> [reps = 8]
// Prints {"host":"g1250_tdm_sl", "blocks":N, "bad":M, "b_data":K, "launches":L, "ok":bool}; hang policy as the other probe hosts (polled
// deadline, PROBE_HANG + _exit(124) without touching the device again).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("TDM_SL_FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::fflush(stdout); _exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s co workgroups launches [reps]\n", argv[0]); return 1; }
    const long wgs = atol(argv[2]);
    const int launches = atoi(argv[3]);
    const int reps = argc > 4 ? atoi(argv[4]) : 8;
    const double deadline_s = getenv("PROBE_WATCHDOG_S") ? atof(getenv("PROBE_WATCHDOG_S")) : 15.0;
    const size_t tile_words = 1024, wave_tiles = 4;
    std::vector<uint32_t> ha(tile_words * wave_tiles), hb(tile_words * wave_tiles);
    for (size_t i = 0; i < ha.size(); ++i) { ha[i] = 0xA0000000u | (uint32_t)i; hb[i] = 0xB0000000u | (uint32_t)i; }
    const size_t dst_words = (size_t)wgs * wave_tiles * reps * tile_words;
    void *da, *db, *dd;
    CK(hipMalloc(&da, ha.size() * 4));
    CK(hipMalloc(&db, hb.size() * 4));
    CK(hipMalloc(&dd, dst_words * 4));
    CK(hipMemcpy(da, ha.data(), ha.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    hipModule_t mod;
    hipFunction_t fn;
    CK(hipModuleLoad(&mod, argv[1]));
    CK(hipModuleGetFunction(&fn, mod, "probe_g1250_tdm_store_then_load"));
    struct { void* a; void* b; void* d; } args{da, db, dd};
    size_t asz = sizeof(args);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
    std::vector<uint32_t> hd(dst_words);
    long bad = 0, bdata = 0, blocks = 0;
    hipEvent_t e1;
    CK(hipEventCreate(&e1));
    for (int l = 0; l < launches; ++l) {
        CK(hipMemset(dd, 0, dst_words * 4));
        CK(hipModuleLaunchKernel(fn, (unsigned)wgs, 1, 1, 128, 1, 1, 0, nullptr, nullptr, cfg));
        CK(hipEventRecord(e1));
        auto t0 = std::chrono::steady_clock::now();
        while (hipEventQuery(e1) == hipErrorNotReady) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > deadline_s) { std::printf("PROBE_HANG launch %d\n", l); std::fflush(stdout); _exit(124); }
        }
        CK(hipMemcpy(hd.data(), dd, dst_words * 4, hipMemcpyDeviceToHost));
        for (long wg = 0; wg < wgs; ++wg) {
            for (size_t w = 0; w < wave_tiles; ++w) {
                for (int r = 0; r < reps; ++r) {
                    const uint32_t* blk = &hd[((wg * wave_tiles + w) * reps + r) * tile_words];
                    const uint32_t* want = &ha[w * tile_words];
                    ++blocks;
                    bool ok = true, sawb = false;
                    for (size_t i = 0; i < tile_words; ++i) {
                        if (blk[i] != want[i]) { ok = false; if ((blk[i] >> 28) == 0xB) sawb = true; }
                    }
                    if (!ok) {
                        if (bad < 5) std::printf("MISMATCH launch %d wg %ld wave %zu rep %d: first word %08x (want %08x)%s\n", l, wg, w, r, blk[0], want[0], sawb ? " [b data]" : "");
                        ++bad;
                        if (sawb) ++bdata;
                    }
                }
            }
        }
        if (bad) break;   // stop at the first anomaly
    }
    std::printf("{\"host\":\"g1250_tdm_sl\",\"wgs\":%ld,\"launches\":%d,\"blocks\":%ld,\"bad\":%ld,\"b_data\":%ld,\"ok\":%s}\n", wgs, launches, blocks, bad, bdata, bad ? "false" : "true");
    return bad ? 3 : 0;
}
