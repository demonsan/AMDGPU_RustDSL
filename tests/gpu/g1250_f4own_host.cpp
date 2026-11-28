// Host of our MXFP4 TDM GEMM (crates/amdgpu-kernels/src/probes/g1250_gemm.rs, gemm_g1250_tdm_stage_f4): C[M][N] f32 = A[M][K] x B[N][K]^T, fp4 e2m1 (two per byte, low nibble first) with E8M0
// scales per 32 K, against an fp32 CPU reference on sampled rows.
//
//   g1250_f4own_host <co> <kernel> M N K [iters=0] [BM=128] [BN=64]
//
// (argv[9] = work-items per work-group, default 128)  Kernargs: a @0, b @8, sa @16, sb @24, c @32 (pointers), k @40, n @44. Grid (N / BN, M / BM), 128 work-items. Hang policy (docs/mi450-nodes.md): polled waits with a wall-clock limit
// (PROBE_WATCHDOG_S, default 15), exit 124 on expiry without touching the device again. Env: SEED (1), CHECK_ROWS (16).
// One JSON line: {"host":"g1250_f4own","kernel":..,"M":..,"N":..,"K":..,"bad":N,"maxrel":..,"us":..,"tflops":..,"ok":bool}
#include <hip/hip_runtime.h>
#include "g1250_co_meta.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); _exit(2); } } while (0)

static double g_limit = 15.0;
static int g_cx = 1, g_cy = 1;   // CLUSTER=cx,cy: launch with the cluster attribute (a multicast kernel); the grid must divide by it

// one launch: plain, or with the cluster dimension attribute (hipDrvLaunchKernelEx)
static unsigned g_gz = 1;   // SPLITS=S: grid z = S (a split-K kernel, launch ABI 4)
static hipError_t launch(hipFunction_t fn, unsigned gx, unsigned gy, unsigned thr, void** cfg) {
    if (g_cx * g_cy <= 1) return hipModuleLaunchKernel(fn, gx, gy, g_gz, thr, 1, 1, 0, nullptr, nullptr, cfg);
    HIP_LAUNCH_CONFIG lc{};
    lc.gridDimX = gx; lc.gridDimY = gy; lc.gridDimZ = 1;
    lc.blockDimX = thr; lc.blockDimY = 1; lc.blockDimZ = 1;
    lc.sharedMemBytes = 0; lc.hStream = nullptr;
    hipLaunchAttribute at{};
    at.id = hipLaunchAttributeClusterDimension;
    at.val.clusterDim.x = g_cx; at.val.clusterDim.y = g_cy; at.val.clusterDim.z = 1;
    lc.attrs = &at; lc.numAttrs = 1;
    return hipDrvLaunchKernelEx(&lc, fn, nullptr, cfg);
}
static void wait_polled(hipEvent_t ev, const char* what) {
    auto t0 = std::chrono::steady_clock::now();
    while (hipEventQuery(ev) == hipErrorNotReady) {
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s > g_limit) { printf("F4OWN_HANG: %s still running after %.0f s; leaving without touching the device (exit 124)\n", what, s); fflush(stdout); _exit(124); }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

static float fp4(uint8_t n) {
    static const float t[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return t[n & 15];
}
static float e8m0(uint8_t e) { uint32_t u = (uint32_t)e << 23; float f; std::memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <co> <kernel> M N K [iters] [BM] [BN]\n", argv[0]); return 1; }
    const char* kn = argv[2];
    const int M = atoi(argv[3]), N = atoi(argv[4]), K = atoi(argv[5]);
    const int iters = argc > 6 ? atoi(argv[6]) : 0;
    const int BM = argc > 7 ? atoi(argv[7]) : 128, BN = argc > 8 ? atoi(argv[8]) : 64, THR = argc > 9 ? atoi(argv[9]) : 128;
    // the tile and the K step the kernel was built for (its name: ..._<BM>x<BN>_..., _ks<n>_): a launch with another tile writes out of C, another K step reads out of A / B
    {
        int nbm = 0, nbn = 0;
        for (const char* p = kn; *p; ++p)
            if (*p == '_' && sscanf(p, "_%dx%d_", &nbm, &nbn) == 2 && nbm >= 64) break; else nbm = nbn = 0;
        if (nbm && (nbm != BM || nbn != BN)) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s is a %d x %d tile kernel, the host was given BM=%d BN=%d\n", kn, nbm, nbn, BM, BN); return 2; }
        const int kstep = strstr(kn, "_ks4") ? 512 : strstr(kn, "_ks2") ? 256 : 128;
        if (strstr(kn, "_vloop") && strstr(kn, "_zc") && (K % (4 * kstep) || K < 12 * kstep)) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s (vloop zc) needs K to be a multiple of %d and at least %d, K=%d\n", kn, 4 * kstep, 12 * kstep, K); return 2; }
        if (strstr(kn, "_carry") && (K % (2 * kstep) || K < 4 * kstep)) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s (carried first stage) needs K to be an even number of slots of %d and at least 4 slots, K=%d\n", kn, kstep, K); return 2; }
        if (K % kstep) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s needs K to be a multiple of %d, K=%d\n", kn, kstep, K); return 2; }
    }
    if (M % BM || N % BN || K % 128) { fprintf(stderr, "M %% %d, N %% %d, K %% 128 required\n", BM, BN); return 1; }
    if (const char* w = getenv("PROBE_WATCHDOG_S")) g_limit = atof(w);
    if (const char* cl = getenv("CLUSTER")) std::sscanf(cl, "%d,%d", &g_cx, &g_cy);
    // the cluster the kernel was compiled for (its kd cluster_dims, exported by the payload): refuse any other launch shape
    if (const char* ex = getenv("EXPECT_CLUSTER")) {
        if (atoi(ex) != g_cx * g_cy) { fprintf(stderr, "the kernel declares a cluster of %s workgroups, the launch asks for %d x %d: refused\n", ex, g_cx, g_cy); return 1; }
    }
    if (g_cx * g_cy > 1 && ((N / BN) % g_cx || (M / BM) % g_cy)) { fprintf(stderr, "the grid (%d x %d) must divide by the cluster (%d x %d)\n", N / BN, M / BM, g_cx, g_cy); return 1; }
    hipDeviceProp_t prop;
    HC(hipGetDeviceProperties(&prop, 0));
    printf("device: %s  arch: %s  CUs: %d\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    hipModule_t mod;
    hipFunction_t fn;
    HC(hipModuleLoad(&mod, argv[1]));
    HC(hipModuleGetFunction(&fn, mod, kn));

    std::mt19937 rng(getenv("SEED") ? atoi(getenv("SEED")) : 1);
    const size_t KB = K / 2, KS = K / 32;
    std::vector<uint8_t> A((size_t)M * KB), B((size_t)N * KB), SA((size_t)M * KS), SB((size_t)N * KS);
    for (auto& x : A) x = getenv("DATA_ZERO") ? 0 : (uint8_t)(rng() & 0xff);
    for (auto& x : B) x = getenv("DATA_ZERO") ? 0 : (uint8_t)(rng() & 0xff);
    const int sc_lo = getenv("SCALE_LO") ? atoi(getenv("SCALE_LO")) : 125, sc_n = getenv("SCALE_N") ? atoi(getenv("SCALE_N")) : 5;   // E8M0 scale range (default 125 .. 129 = 2^-2 .. 2^2)
    for (auto& x : SA) x = (uint8_t)(sc_lo + rng() % sc_n);
    for (auto& x : SB) x = (uint8_t)(sc_lo + rng() % sc_n);
    // ONLY_K=lo,hi: zero every A element outside the K range [lo, hi) (a bisect aid: the output is nonzero only when the K tiles of that range reach the WMMA correctly)
    if (const char* ok = getenv("ONLY_K")) {
        int lo = 0, hi = K;
        std::sscanf(ok, "%d,%d", &lo, &hi);
        for (int i = 0; i < M; ++i)
            for (int k = 0; k < K; ++k)
                if (k < lo || k >= hi) A[(size_t)i * KB + k / 2] &= (k & 1) ? 0x0f : 0xf0;
    }
    uint8_t *dA, *dB, *dSA, *dSB; float* dC;
    // LDA_PAD=bytes: the A / B rows at a pitch of K / 2 + pad bytes (kernarg lda @72; only the `_lda` kernels read it)
    const size_t lda_pad = getenv("LDA_PAD") ? (size_t)atoi(getenv("LDA_PAD")) : 0;
    HC(hipMalloc(&dA, (size_t)M * (KB + lda_pad))); HC(hipMalloc(&dB, (size_t)N * (KB + lda_pad))); HC(hipMalloc(&dSA, SA.size())); HC(hipMalloc(&dSB, SB.size())); const bool bf16 = getenv("OUT_BF16") && strcmp(getenv("OUT_BF16"), "0") != 0;   // the kernel writes bf16 (RNE), M x N x 2 bytes
    HC(hipMalloc(&dC, (size_t)M * N * (bf16 ? 2 : 4)));
    // BPRESHUF=1: the B matrix and its scales pre-shuffled for the swapped-operand kernels in OUR OWN layout (not aiter's shuffle_weight_f4 16 x 16 tiles): bits 3 and 4 of the row index exchanged within every
    // 32-row block, the SB rows permuted the same way (and, with SCALE_SHUF=1, then laid out by shuffle_scale_f4); A and SA stay aiter-compatible;
    // the reference below keeps reading the original B / SB. A kernel declares it in its metadata (.amdc_b_preshuffle) and the launch is refused when kernel and host disagree.
    const int bpremode = getenv("BPRESHUF") ? atoi(getenv("BPRESHUF")) : 0;   // 1: rows 3 / 4 exchanged per 32-row block; 2: + the (block, lane group) order exchanged per 128-row group (direct bf16 stores)
    const bool bpreshuf = bpremode != 0;
    const bool layout_only = getenv("LAYOUT_ONLY") != nullptr;   // with DUMP_LAYOUT: write the operand images and exit before any launch (no kernel check)
    if (!layout_only) {
        g1250_check_bpreshuf(argv[1], kn, bpremode);
        g1250_check_scale_shuf(argv[1], kn, getenv("SCALE_SHUF") != nullptr);
    }
    g1250_check_out_type(argv[1], kn, bf16);
    auto bpre_rows = [&](const std::vector<uint8_t>& s, int rows, size_t rowbytes) {
        std::vector<uint8_t> out(s.size());
        for (int r = 0; r < rows; r++) {
            size_t src;
            if (bpremode == 2) {
                const int blk = (r >> 5) & 3, mp = r & 31, gg = (mp >> 3) & 1, v = (mp & 7) | ((mp >> 4) << 3);
                src = (size_t)((r & ~127) | (64 * gg + 16 * blk + v));
            } else {
                const int i = r & 31, j = (i & 7) | ((i & 8) << 1) | ((i & 16) >> 1);   // exchange bits 3 and 4
                src = (size_t)((r & ~31) | j);
            }
            memcpy(&out[(size_t)r * rowbytes], &s[src * rowbytes], rowbytes);
        }
        return out;
    };
    // mode 3 (the vendor's ABpreShuffle layout of the operands, 16 x 16-byte tiles): memory [row / 16][byte / 16][row % 16][byte % 16]; the scales stay row-major
    auto tile16 = [&](const std::vector<uint8_t>& s, int rows) {
        std::vector<uint8_t> out(s.size());
        for (int r = 0; r < rows; r++)
            for (size_t c = 0; c < KB; c++) out[((size_t)(r / 16) * KB * 16) + (c / 16) * 256 + (size_t)(r % 16) * 16 + c % 16] = s[(size_t)r * KB + c];
        return out;
    };
    // mode 4 = mode 1 (B rows 3 / 4 exchanged, with its scale rows) and then mode 3 (16 x 16-byte tiles of A and of the permuted B): the persistent R-slot bf16 kernels
    // mode 5 = mode 4 for the B matrix (the weights of the swapped bf16 kernels) with a ROW-MAJOR A (the activations: no per-call shuffle)
    // mode 6 = aiter's BpreShuffle contract (the vendor BpreShuffle kernel's inputs: aiter shuffle_weight_f4 = 16 x 16-byte tiles of B WITHOUT a row
    // exchange, the plain scale shuffle of SB, row-major A); mode 3 is aiter's ABpreShuffle contract (A and B tiled, no row exchange)
    const bool pre3m = bpremode == 3 || bpremode == 4;
    const bool pre3b = pre3m || bpremode == 5 || bpremode == 6;
    if (pre3b && lda_pad) { fprintf(stderr, "BPRESHUF=3 / 4 / 5 / 6 needs LDA_PAD=0\n"); return 1; }
    const bool rowx = bpreshuf && bpremode != 3 && bpremode != 6;   // the modes with our row-bit-3/4 exchange of B and SB
    const std::vector<uint8_t> Bu = (bpremode == 3 || bpremode == 6) ? tile16(B, N) : ((bpremode == 4 || bpremode == 5) ? tile16(bpre_rows(B, N, KB), N) : (bpreshuf ? bpre_rows(B, N, KB) : B)), SBu = rowx ? bpre_rows(SB, N, K / 32) : SB;
    const std::vector<uint8_t> Au = pre3m ? tile16(A, M) : A;
    if (pre3b) { HC(hipMemcpy(dA, Au.data(), Au.size(), hipMemcpyHostToDevice)); HC(hipMemcpy(dB, Bu.data(), Bu.size(), hipMemcpyHostToDevice)); }
    else { HC(hipMemcpy2D(dA, KB + lda_pad, A.data(), KB, KB, M, hipMemcpyHostToDevice)); HC(hipMemcpy2D(dB, KB + lda_pad, Bu.data(), KB, KB, N, hipMemcpyHostToDevice)); }
    // SCALE_SHUF=1: the scales in aiter's shuffle_scale_f4 layout ( [rows / 32][K / 128][32 rows][4 bytes]; rows and
    // K / 32 here are multiples of 32 and 4); the reference below keeps reading the row-major SA / SB
    auto shuf_scale = [](const std::vector<uint8_t>& s, int rows, int cols) {
        std::vector<uint8_t> out(s.size());
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++) out[(((size_t)(r / 32) * (cols / 4) + c / 4) * 32 + r % 32) * 4 + c % 4] = s[(size_t)r * cols + c];
        return out;
    };
    const std::vector<uint8_t> dsa = getenv("SCALE_SHUF") ? shuf_scale(SA, M, K / 32) : SA, dsb = getenv("SCALE_SHUF") ? shuf_scale(SBu, N, K / 32) : SBu;
    HC(hipMemcpy(dSA, dsa.data(), dsa.size(), hipMemcpyHostToDevice)); HC(hipMemcpy(dSB, dsb.data(), dsb.size(), hipMemcpyHostToDevice));
    // DUMP_LAYOUT=<prefix>: the row-major operands and the device images (<prefix>.{A,B,SA,SB}.{rm,dev}) for tools/mi450/check_aiter_layout.py
    if (const char* dp = getenv("DUMP_LAYOUT")) {
        auto dump = [&](const char* nm, const std::vector<uint8_t>& v) { std::string p = std::string(dp) + "." + nm; FILE* f = fopen(p.c_str(), "wb"); if (f) { fwrite(v.data(), 1, v.size(), f); fclose(f); } };
        dump("A.rm", A); dump("B.rm", B); dump("SA.rm", SA); dump("SB.rm", SB);
        dump("A.dev", pre3b ? Au : A); dump("B.dev", Bu); dump("SA.dev", dsa); dump("SB.dev", dsb);
    }
    if (layout_only) { printf("LAYOUT_ONLY: operand images written\n"); return 0; }
    HC(hipMemset(dC, 0xff, (size_t)M * N * (bf16 ? 2 : 4)));

    // PERSIST=G: a persistent kernel (a tile loop inside): G workgroups (a multiple of the tile columns N / BN), each takes the tile column
    // w % (N / BN) and the rows w / (N / BN), + G / (N / BN), ..; extra kernargs: tile rows M / BM @48, log2(N / BN) @52, the row step @56.
    // The first (smoke) launch is one workgroup per tile column (row step 1).
    int persist = getenv("PERSIST") ? atoi(getenv("PERSIST")) : 0;
    const int tx = N / BN, ty = M / BM;
    // a persistent kernel without PERSIST: one workgroup per CU (256 of them, at most the tile count); the cluster form needs GYS = PERSIST / TX to be a multiple of the cluster rows dividing the tile rows (checked at the launch)
    if (!persist && strstr(kn, "persist")) { persist = tx * ty < 256 ? tx * ty : 256; fprintf(stderr, "PERSIST not set: using %d\n", persist); }
    int lgx = 0;
    while ((1 << lgx) < tx) ++lgx;
    if (persist && strstr(kn, "_rast") && persist != 256) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s walks the tiles in 16 x 16 blocks of a 256-workgroup launch: PERSIST=256 (got %d)\n", kn, persist); return 2; }
    if (persist && strstr(kn, "_rastc")) { int lgty = 0; while ((1 << lgty) < ty) lgty++; if ((1 << lgty) != ty) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s needs a power-of-two tile-row count (got %d)\n", kn, ty); return 2; } }
    if (persist && strstr(kn, "_rast")) {   // the 16 x 16 (TX < 16: TX x 256 / TX) tile blocks must tile the grid
        const int bw = tx < 16 ? tx : 16, bh = 256 / bw;
        if (tx % bw || ty % bh) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s walks %d x %d tile blocks: the %d x %d tile grid is not a multiple\n", kn, bw, bh, tx, ty); return 2; }
    }
    if (persist && ((1 << lgx) != tx || persist % tx || persist > tx * ty)) { fprintf(stderr, "LAUNCH-REFUSED: PERSIST=%d: N / BN = %d must be a power of two, PERSIST a multiple of it and at most %d tiles (no kernel was launched)\n", persist, tx, tx * ty); return 2; }
    // STAMPS=1: the kernel stores per-wave K-loop phase sums (shader cycles: stage issue, window, wait, barrier; iterations) into a debug buffer (kernarg @64):
    // [tile row][tile column & 63][wave] x 8 dwords; N / BN must be <= 64
    const bool stamps = getenv("STAMPS") != nullptr;
    {   // a stamped kernel (`..._stamps` / `..._tst`) stores its per-phase cycle counts through the debug pointer (kernarg @64): without STAMPS=1 that pointer is null (a memory fault)
        const std::string kns(kn);
        const bool kstamped = kns.size() > 7 && (kns.compare(kns.size() - 7, 7, "_stamps") == 0 || (kns.size() > 4 && kns.compare(kns.size() - 4, 4, "_tst") == 0));
        if (kstamped && !stamps) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s is a stamped kernel: set STAMPS=1 (its debug buffer; TSTAMPS=1 for the per-tile report)\n", kn); return 2; }
    }
    void* dDbg = nullptr;
    const size_t dbg_bytes = (size_t)ty * 64 * 4 * 64;
    if (stamps) { if (tx > 64) { fprintf(stderr, "STAMPS: N / BN = %d must be at most 64\n", tx); return 1; } HC(hipMalloc(&dDbg, dbg_bytes)); HC(hipMemset(dDbg, 0, dbg_bytes)); }
    struct { void *a, *b, *sa, *sb, *c; int k, n, ty, lgx, ystep; int pad_; void* dbg; unsigned lda; unsigned pad2_; void *ws, *ctr; } ka{dA, dB, dSA, dSB, dC, K, N, ty, lgx, 1, 0, dDbg, (unsigned)(KB + lda_pad), 0u, nullptr, nullptr};
    if (strstr(kn, "_rastc")) { int lgty = 0; while ((1 << lgty) < ty) lgty++; ka.pad_ = lgty; }   // the vendor-order block walk reads log2(TY) at kernarg 60
    // SPLITS=S: a split-K kernel (launch ABI 4, `.amdc_split_k` = S): grid z = S, the f32 workspace (S x M x N) @80 and the zeroed per-(tile, wave) counters @88
    const int splits = getenv("SPLITS") ? atoi(getenv("SPLITS")) : 0;
    {
        const CoMeta cm = co_meta(argv[1], kn);
        if ((cm.abi == 4) != (splits > 0) || (cm.abi == 4 && cm.splitk != splits)) {
            fprintf(stderr, "LAUNCH-REFUSED: kernel %s split-K %ld (launch ABI %ld), host SPLITS=%d\n", kn, cm.splitk, cm.abi, splits);
            return 2;
        }
        if (splits > 0) {
            g_gz = (unsigned)splits;
            HC(hipMalloc(&ka.ws, (size_t)splits * M * N * 4));
            HC(hipMalloc(&ka.ctr, (size_t)(M / BM) * (N / BN) * 16));
            HC(hipMemset(ka.ctr, 0, (size_t)(M / BM) * (N / BN) * 16));
        }
    }
    // SWIZZLE=G: the kernel remaps the tile order (rows grouped by G); it needs the log2 of the tile columns (kernarg @52)
    const int swizzle = getenv("SWIZZLE") ? atoi(getenv("SWIZZLE")) : 0;
    if (swizzle && (((1 << lgx) != tx) || ty % swizzle)) { fprintf(stderr, "SWIZZLE=%d: N / BN = %d must be a power of two and the tile rows %d a multiple of it\n", swizzle, tx, ty); return 1; }
    size_t ksz = (persist || swizzle || stamps || lda_pad || splits) ? sizeof(ka) : 48;
    // the launch contract of the kernel, checked BEFORE any launch: the kernarg bytes it reads (a persistent / swizzled / stamped kernel reads more than the plain 48) and its work-group size
    g1250_check_launch(argv[1], kn, ksz, THR);
    g1250_check_cluster(argv[1], kn, (long)g_cx * g_cy);
    if (persist && strstr(kn, "persist") == nullptr) { fprintf(stderr, "LAUNCH-REFUSED: PERSIST=%d but kernel %s is not a persistent kernel\n", persist, kn); return 2; }
    if (!persist && strstr(kn, "persist") != nullptr) { fprintf(stderr, "LAUNCH-REFUSED: kernel %s is persistent: set PERSIST=G (G a multiple of N / BN, at most the tile count)\n", kn); return 2; }
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &ka, HIP_LAUNCH_PARAM_BUFFER_SIZE, &ksz, HIP_LAUNCH_PARAM_END};
    for (int stage = 0; stage < 2; ++stage) {
        unsigned gx = stage == 0 ? g_cx : N / BN, gy = stage == 0 ? g_cy : M / BM;
        if (persist) { gx = stage == 0 ? tx : persist; gy = 1; ka.ystep = gx / tx; }
        if (persist && g_cx * g_cy > 1) {   // a persistent cluster: a (TX, GYS) grid, GYS a multiple of the cluster rows dividing the tile rows
            gx = tx; gy = stage == 0 ? g_cy : persist / tx; ka.ystep = gy;
            if (gy % g_cy || ty % gy) { fprintf(stderr, "LAUNCH-REFUSED: persistent cluster: GYS=%u must be a multiple of %d and divide the tile rows %d\n", gy, g_cy, ty); return 2; }
        }
        if (stage == 1 && gx == 1 && gy == 1) break;
        g1250_check_grid(argv[1], kn, gx, gy, tx, ty, g_cx, g_cy, stage == 0);   // the kernel's declared grid kind against this launch, before it
        hipEvent_t e;
        HC(hipEventCreate(&e));
        HC(launch(fn, gx, gy, THR, cfg));
        HC(hipEventRecord(e, nullptr));
        wait_polled(e, kn);
    }
    std::vector<float> C((size_t)M * N);
    if (bf16) {
        std::vector<uint16_t> Cb((size_t)M * N);
        HC(hipMemcpy(Cb.data(), dC, Cb.size() * 2, hipMemcpyDeviceToHost));
        for (size_t x = 0; x < Cb.size(); ++x) { uint32_t u = (uint32_t)Cb[x] << 16; float f; memcpy(&f, &u, 4); C[x] = f; }
    } else {
        HC(hipMemcpy(C.data(), dC, C.size() * 4, hipMemcpyDeviceToHost));
    }

    // CHECK_BAND=1 (+ CHECK_ROWS rows from CHECK_BAND0): a FULL check of a contiguous band of rows (all columns), threaded, with the true error footprint (blocks of rows x columns) and a search for
    // where a wrong value comes from (does `got` equal the reference of another output position of the band?)
    if (getenv("CHECK_BAND")) {
        const int band0 = getenv("CHECK_BAND0") ? atoi(getenv("CHECK_BAND0")) : 0;
        const int nb = std::min(getenv("CHECK_ROWS") ? atoi(getenv("CHECK_ROWS")) : 256, M - band0);
        std::vector<float> Bd((size_t)N * K);
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < K; ++k) Bd[(size_t)j * K + k] = fp4(B[(size_t)j * KB + k / 2] >> (4 * (k & 1))) * e8m0(SB[(size_t)j * KS + k / 32]);
        std::vector<float> refm((size_t)nb * N);
        std::vector<float> scm((size_t)nb * N);
        const unsigned T = std::max(1u, std::thread::hardware_concurrency());
        auto work = [&](unsigned tid) {
            std::vector<float> arow(K);
            for (int s = (int)tid; s < nb; s += (int)T) {
                const int i = band0 + s;
                for (int k = 0; k < K; ++k) arow[k] = fp4(A[(size_t)i * KB + k / 2] >> (4 * (k & 1))) * e8m0(SA[(size_t)i * KS + k / 32]);
                for (int j = 0; j < N; ++j) {
                    const float* bj = &Bd[(size_t)j * K];
                    double ref = 0, scale = 0;
                    for (int k = 0; k < K; ++k) { const double p = (double)(arow[k] * bj[k]); ref += p; scale += std::fabs(p); }
                    refm[(size_t)s * N + j] = (float)ref;
                    scm[(size_t)s * N + j] = (float)scale;
                }
            }
        };
        std::vector<std::thread> th;
        for (unsigned tid = 0; tid < T; ++tid) th.emplace_back(work, tid);
        for (auto& x : th) x.join();
        struct Bad { int i, j; double got, ref; };
        std::vector<Bad> badv;
        for (int s = 0; s < nb; ++s)
            for (int j = 0; j < N; ++j) {
                const double ref = refm[(size_t)s * N + j], scale = scm[(size_t)s * N + j];
                const double got = C[(size_t)(band0 + s) * N + j];
                const bool ok = !std::isnan(got) && std::fabs(got - ref) <= (bf16 ? 8e-3 * std::fabs(ref) : 0.0) + 5e-4 * scale + 1e-3;
                if (!ok) badv.push_back({band0 + s, j, got, ref});
            }
        printf("band check: rows %d .. %d, all %d columns: %zu wrong elements\n", band0, band0 + nb - 1, N, badv.size());
        // runs of consecutive columns per row, merged over consecutive rows with the same column run -> blocks
        struct Blk { int i0, i1, j0, j1; long n; };
        std::vector<Blk> blks;
        for (size_t a = 0; a < badv.size();) {
            size_t b2 = a;
            while (b2 + 1 < badv.size() && badv[b2 + 1].i == badv[a].i && badv[b2 + 1].j <= badv[b2].j + 1) ++b2;
            const int i = badv[a].i, j0 = badv[a].j, j1 = badv[b2].j;
            bool merged = false;
            for (auto& bk : blks) if (bk.i1 == i - 1 && bk.j0 == j0 && bk.j1 == j1) { bk.i1 = i; bk.n += j1 - j0 + 1; merged = true; break; }
            if (!merged) blks.push_back({i, i, j0, j1, (long)(j1 - j0 + 1)});
            a = b2 + 1;
        }
        printf("footprint: %zu blocks (rows x columns)\n", blks.size());
        for (size_t q = 0; q < blks.size() && q < 48; ++q)
            printf("  block rows [%d..%d] (%d) x cols [%d..%d] (%d): %ld elements; tile row %d, tile col %d, in-tile row %d.., col %d..\n", blks[q].i0, blks[q].i1, blks[q].i1 - blks[q].i0 + 1, blks[q].j0, blks[q].j1,
                   blks[q].j1 - blks[q].j0 + 1, blks[q].n, blks[q].i0 / 256, blks[q].j0 / 256, blks[q].i0 % 256, blks[q].j0 % 256);
        // where does a wrong value come from? the reference of another position of the band (same row / same column), within bf16 resolution
        int shown = 0;
        long same_row = 0, same_col = 0;
        for (size_t q = 0; q < badv.size(); ++q) {
            const Bad& e = badv[q];
            const int s = e.i - band0;
            const double tol = std::max(0.01 * std::fabs(e.got), 2.0);
            int mj = -1, mi = -1;
            for (int j = 0; j < N && mj < 0; ++j) if (j != e.j && std::fabs((double)refm[(size_t)s * N + j] - e.got) <= tol) mj = j;
            for (int s2 = 0; s2 < nb && mi < 0; ++s2) if (s2 != s && std::fabs((double)refm[(size_t)s2 * N + e.j] - e.got) <= tol) mi = band0 + s2;
            if (mj >= 0) ++same_row;
            if (mi >= 0) ++same_col;
            if (shown < 24 && q % 7 == 0) { printf("  C[%d][%d]: got %g ref %g; matches ref of same-row col %d: %s, same-col row %d: %s\n", e.i, e.j, e.got, e.ref, mj, mj >= 0 ? "yes" : "no", mi, mi >= 0 ? "yes" : "no"); ++shown; }
        }
        printf("wrong elements whose got matches (within 1%%) SOME other ref of the same row: %ld, of the same column in the band: %ld (chance level: a few percent)\n", same_row, same_col);
        double maxrel_b = 0;
        printf("{\"host\":\"g1250_f4own\",\"kernel\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"bad\":%zu,\"band\":[%d,%d],\"ok\":%s}\n", argv[2], M, N, K, badv.size(), band0, band0 + nb - 1, badv.empty() ? "true" : "false");
        (void)maxrel_b;
        if (!getenv("CHECK_SAMPLED_TOO")) return badv.empty() ? 0 : 1;   // (CHECK_SAMPLED_TOO=1: continue with the sampled-row check below, 256 rows)
    }
    // fp32 reference on sampled rows (all columns)
    const int nrows = (getenv("CHECK_BAND") && getenv("CHECK_SAMPLED_TOO")) ? 256 : (getenv("CHECK_ROWS") ? atoi(getenv("CHECK_ROWS")) : 16);
    long bad = 0; double maxrel = 0;
    // MISMAP=1: per checked row, the wrong elements per workgroup tile column (a bisect aid for cluster / multicast kernels: which operand slices never arrived)
    const bool mismap = getenv("MISMAP") != nullptr;
    std::vector<std::vector<int>> rowbad;
    std::vector<int> rowid;
    for (int s = 0; s < std::min(nrows, M); ++s) {
        const int i = nrows >= M ? s : (int)((long)s * (M - 1) / std::max(1, nrows - 1));
        std::vector<float> arow(K);
        for (int k = 0; k < K; ++k) arow[k] = fp4(A[(size_t)i * KB + k / 2] >> (4 * (k & 1))) * e8m0(SA[(size_t)i * KS + k / 32]);
        if (mismap) { rowid.push_back(i); rowbad.emplace_back(N / BN, 0); }
        for (int j = 0; j < N; ++j) {
            double ref = 0, scale = 0;
            for (int k = 0; k < K; ++k) {
                double p = (double)arow[k] * fp4(B[(size_t)j * KB + k / 2] >> (4 * (k & 1))) * e8m0(SB[(size_t)j * KS + k / 32]);
                ref += p; scale += std::fabs(p);
            }
            const double got = C[(size_t)i * N + j];
            const double err = std::fabs(got - ref);
            const bool ok = !std::isnan(got) && err <= (bf16 ? 8e-3 * std::fabs(ref) : 0.0) + 5e-4 * scale + 1e-3;
            if (!ok) { if (bad < 8) printf("  mismatch C[%d][%d]: got %g ref %g\n", i, j, got, ref); ++bad; if (mismap) rowbad.back()[j / BN]++; }
            if (!std::isnan(err)) maxrel = std::max(maxrel, err / (scale + 1e-9));
        }
    }
    if (mismap) {
        for (size_t r = 0; r < rowid.size(); ++r) {
            printf("  row %4d:", rowid[r]);
            for (int c : rowbad[r]) printf(" %3d", c);
            printf("\n");
        }
    }
    double us = 0, tflops = 0;
    // SKIPCHECK=1: time even when the result is wrong (profiling kernels with parts removed from the assembly; never for a kernel that is supposed to be correct)
    if (iters > 0 && (bad == 0 || getenv("SKIPCHECK"))) {
        hipEvent_t e0, e1;
        HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
        unsigned gx = N / BN, gy = M / BM;
        if (persist) { gx = persist; gy = 1; ka.ystep = persist / tx; }
        if (persist && g_cx * g_cy > 1) { gx = tx; gy = persist / tx; ka.ystep = gy; }   // a persistent cluster: a (TX, GYS) grid
        g1250_check_grid(argv[1], kn, gx, gy, tx, ty, g_cx, g_cy, false);
        for (int w = 0; w < 3; ++w) HC(launch(fn, gx, gy, THR, cfg));
        HC(hipEventRecord(e0, nullptr));
        for (int i = 0; i < iters; ++i) HC(launch(fn, gx, gy, THR, cfg));
        HC(hipEventRecord(e1, nullptr));
        wait_polled(e1, "timing");
        float ms = 0;
        HC(hipEventElapsedTime(&ms, e0, e1));
        us = 1000.0 * ms / iters;
        tflops = 2.0 * M * N * K / (us * 1e-6) / 1e12;
    }
    if (getenv("TSTAMPS") && stamps) {
    // per-tile stamps of a persistent kernel (tstamps: words 11 .. 13 of the tile's wave record: tile top, after the K loop, after the epilogue): workgroup 0's tile sequence, wave 0 and wave 3
    std::vector<unsigned> rec(dbg_bytes / 4);
    HC(hipMemcpy(rec.data(), dDbg, dbg_bytes, hipMemcpyDeviceToHost));
    const int ystep = persist ? persist / tx : 1;
    {
        // every workgroup (wave 0): first tile top to last tile end, the distribution over the workgroups; and the first tile's top-to-loop-end
        std::vector<long> tot, first, lastloop, setup;
        const int nt = ty / ystep;
        for (int r0 = 0; r0 < ystep; ++r0) for (int c = 0; c < tx; ++c) {
            const unsigned* f = &rec[(((size_t)r0 * 64 + c) * 4 + 0) * 16];
            const unsigned* l = &rec[((((size_t)(r0 + (nt - 1) * ystep)) * 64 + c) * 4 + 0) * 16];
            if (!f[11] || !l[13]) continue;
            setup.push_back((long)(f[11] - l[14])); tot.push_back((long)(l[13] - f[11])); first.push_back((long)(f[12] - f[11])); lastloop.push_back((long)(l[12] - l[11]));
        }
        auto pct = [](std::vector<long> v, double p) { std::sort(v.begin(), v.end()); return v.empty() ? 0L : v[(size_t)(p * (v.size() - 1))]; };
        if (us > 0) printf("{\"clock\":{\"est_ghz\":%.3f,\"basis\":\"median workgroup tile sequence cycles / kernel us\"}}\n", (double)pct(tot, 0.5) / (us * 1e3));
        printf("{\"tile_dist\":{\"wgs\":%zu,\"total_min\":%ld,\"total_med\":%ld,\"total_max\":%ld,\"first_loop_med\":%ld,\"last_loop_med\":%ld,\"last_loop_max\":%ld,\"setup_med\":%ld,\"start_to_end_med\":%ld}}\n", tot.size(), pct(tot, 0), pct(tot, 0.5), pct(tot, 1), pct(first, 0.5), pct(lastloop, 0.5), pct(lastloop, 1), pct(setup, 0.5), pct(setup, 0.5) + pct(tot, 0.5));
    }
    for (int wv : {0, 3}) {
        unsigned prev_end = 0;
        for (int row = 0, k = 0; row < ty; row += ystep, ++k) {
            const unsigned* r = &rec[(((size_t)row * 64 + 0) * 4 + wv) * 16];
            if (!r[11]) continue;
            printf("{\"tile\":{\"wave\":%d,\"k\":%d,\"row\":%d,\"top_to_loop_end\":%u,\"epilogue\":%u,\"gap_from_prev_end\":%d}}\n", wv, k, row, r[12] - r[11], r[13] - r[12], prev_end ? (int)(r[11] - prev_end) : -1);
            prev_end = r[13];
        }
    }
}
if (stamps && iters > 0) {
        HC(hipDeviceSynchronize());
        std::vector<unsigned> rec(dbg_bytes / 4);
        HC(hipMemcpy(rec.data(), dDbg, dbg_bytes, hipMemcpyDeviceToHost));
        const char* ph[4] = {"issue", "window", "wait", "barrier"};
        double clk_tile = 0; int clk_n = 0;
        for (int w = 0; w < 4; ++w) {
            double sum[4] = {0, 0, 0, 0}; long cnt = 0; double it = 0, pro = 0, lp = 0, epi = 0, e1 = 0, e2 = 0, e3 = 0;
            for (int r = 0; r < ty; ++r) for (int c = 0; c < tx; ++c) {
                const unsigned* q = &rec[(((size_t)r * 64 + c) * 4 + w) * 16];
                if (q[4] == 0) continue;
                for (int k = 0; k < 4; ++k) sum[k] += (double)q[k] / q[4];
                it += q[4]; ++cnt; pro += (double)(unsigned)(q[5] - q[8]); lp += (double)(unsigned)(q[6] - q[5]); epi += (double)(unsigned)(q[7] - q[6]); e1 += (double)(unsigned)(q[9] - q[6]); e2 += (double)(unsigned)(q[10] - q[9]); e3 += (double)(unsigned)(q[7] - q[10]);
            }
            if (cnt) printf("{\"stamps\":{\"wave\":%d,\"records\":%ld,\"iters\":%.1f,\"cycles_per_iter\":{\"issue\":%.1f,\"window\":%.1f,\"wait\":%.1f,\"barrier\":%.1f,\"total\":%.1f}}}\n", w, cnt, it / cnt, sum[0] / cnt, sum[1] / cnt, sum[2] / cnt, sum[3] / cnt, (sum[0] + sum[1] + sum[2] + sum[3]) / cnt);
            if (cnt) { clk_tile += (pro + lp + epi) / cnt; ++clk_n; }
            if (cnt) printf("{\"stamps_kernel\":{\"wave\":%d,\"prologue\":%.0f,\"loop\":%.0f,\"epilogue\":%.0f,\"epi_stage\":%.0f,\"epi_issue\":%.0f,\"epi_store_wait\":%.0f}}\n", w, pro / cnt, lp / cnt, epi / cnt, e1 / cnt, e2 / cnt, e3 / cnt);
            (void)ph;
        }
        if (clk_n && us > 0 && !persist) {
            // the hardware runs ceil(tiles / CUs) tiles back to back per CU: the per-tile cycles of the stamps x that, over the kernel time = the core clock the run held
            const int tiles = (N / BN) * (M / BM), cus = 256, per_cu = (tiles + cus - 1) / cus;
            printf("{\"clock\":{\"est_ghz\":%.3f,\"basis\":\"per-tile stamp cycles x %d tiles per CU / kernel us\"}}\n", (clk_tile / clk_n) * per_cu / (us * 1e3), per_cu);
        }
    }
    printf("{\"host\":\"g1250_f4own\",\"kernel\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"bad\":%ld,\"maxrel\":%.3g,\"us\":%.2f,\"tflops\":%.3f,\"ok\":%s}\n", kn, M, N, K, bad, maxrel, us, tflops, bad == 0 ? "true" : "false");
    return bad == 0 ? 0 : 3;
}
