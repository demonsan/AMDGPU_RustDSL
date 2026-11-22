// probe_g1250_gtr8: global_load_tr8_b64 vs ds_load_tr8_b64 on the same 16 x 16-byte tile (byte i of src = i). out[0..64) = the global
// transposing load's two dwords per lane, out[64..128) = the LDS one's. Prints GTR8_SAME when they agree bit for bit (and a few lanes).
//   g1250_gtr8_host <co> <kernel>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s co kernel\n", argv[0]); return 1; }
    std::vector<uint8_t> src(256);
    for (int i = 0; i < 256; ++i) src[i] = (uint8_t)i;
    void *d_src = nullptr, *d_out = nullptr;
    CK(hipMalloc(&d_src, 256));
    CK(hipMalloc(&d_out, 128 * 4));
    CK(hipMemcpy(d_src, src.data(), 256, hipMemcpyHostToDevice));
    CK(hipMemset(d_out, 0xee, 128 * 4));
    hipModule_t mod;
    hipFunction_t fn;
    CK(hipModuleLoad(&mod, argv[1]));
    CK(hipModuleGetFunction(&fn, mod, argv[2]));
    struct { void* src; void* out; } args{d_src, d_out};
    size_t asz = sizeof(args);
    void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
    CK(hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, cfg));
    CK(hipDeviceSynchronize());
    std::vector<uint32_t> o(128);
    CK(hipMemcpy(o.data(), d_out, 128 * 4, hipMemcpyDeviceToHost));
    int diff = 0;
    for (int i = 0; i < 64; ++i) diff += o[i] != o[64 + i];
    for (int l : {0, 1, 15, 16, 31}) std::printf("lane %2d: global %08x %08x  lds %08x %08x\n", l, o[2 * l], o[2 * l + 1], o[64 + 2 * l], o[64 + 2 * l + 1]);
    std::printf("%s (%d of 64 dwords differ)\n", diff ? "GTR8_DIFF" : "GTR8_SAME", diff);
    return diff ? 1 : 0;
}
