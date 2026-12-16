// Standalone BM128 W16 landing diagnostic. Not the Mono launch ABI or rendezvous.
#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1250__)
#error "The cluster observer requires gfx1250"
#endif

namespace {
struct Args {
    uint32_t* slots;   // hits, TTMP9, TTMP6, GET_SE_AID_ID, then optional wave tags
    uint32_t* status;  // arrivals, coordinate errors, timeouts
    uint32_t groups;
    uint32_t reserved[67];  // [0]: zero or 16 extra words per WG
};
static_assert(sizeof(Args) == 288, "unexpected observer argument size");

__device__ inline uint32_t increment(uint32_t* word) {
    return __hip_atomic_fetch_add(word, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__global__ __launch_bounds__(512) void observe(Args args) {
    __shared__ volatile uint32_t lds[320 * 1024 / sizeof(uint32_t)];
    const bool sample_queue = args.reserved[0] == 16;
    const unsigned offset = blockIdx.x % 160u;
    const unsigned i = threadIdx.x * 160u + offset;  // distinct, at most 81919
    uint32_t word = threadIdx.x;
    if (sample_queue) {
        uint32_t v;
        asm volatile("s_getreg_b32 %0, hwreg(24, 0, 6)" : "=s"(v));
        word = ((threadIdx.x / 32u + 1u) << 8) | v;
    }
    lds[i] = word;
    __syncthreads();

    if (threadIdx.x < 32) {
        uint32_t c, raw6, observation;
        asm volatile("s_mov_b32 %0, ttmp9" : "=s"(c));
        asm volatile("s_mov_b32 %0, ttmp6" : "=s"(raw6));
        asm volatile("s_sendmsg_rtn_b32 %0, sendmsg(MSG_RTN_GET_SE_AID_ID)\n\t"
                     "s_wait_kmcnt 0" : "=s"(observation));
        if (threadIdx.x == 0) {
            const uint32_t w = raw6 & 15u;
            if (c >= args.groups / 16) {
                increment(args.status + 1);
            } else {
                uint32_t* slot = args.slots + (sample_queue ? 20u : 4u) * (16 * c + w);
                if (increment(slot) == 0) {
                    slot[1] = c;
                    slot[2] = raw6;
                    slot[3] = observation;
                    if (sample_queue) {
                        // The first barrier made lane zero's tagged SGPR reading visible for each wave.
                        for (unsigned wave = 0; wave < 16; ++wave)
                            slot[4 + wave] = lds[wave * 32u * 160u + offset];
                    }
                } else {
                    increment(args.status + 1);
                }
            }

            // No payload publication: only count simultaneous participants, even on error.
            increment(args.status);
            bool ready = false;
            for (unsigned spin = 0; spin < (1u << 20); ++spin) {
                if (__hip_atomic_load(args.status, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == args.groups) {
                    ready = true;
                    break;
                }
                asm volatile("s_sleep 1" ::: "memory");
            }
            if (!ready) increment(args.status + 2);
        }
    }
    __syncthreads();
    (void)lds[i];
}
}  // namespace

extern "C" int mono_observe_lookup(hipFunction_t* fn) {
    if (!fn) return hipErrorInvalidValue;
    return hipGetFuncBySymbol(fn, reinterpret_cast<const void*>(observe));
}

// Caller retains Args and both device buffers through replay. Counts are in 32-bit words.
extern "C" int mono_observe(hipFunction_t fn, uintptr_t stream, Args* args, size_t karg_size,
                            size_t slot_words, size_t status_words) {
    if (!fn || !args || karg_size != sizeof(Args)) return hipErrorInvalidValue;
    const uint32_t groups = args->groups;
    const uint32_t tags = args->reserved[0];
    uint32_t* slots = args->slots;
    uint32_t* status = args->status;
    if ((groups != 16 && groups != 256) || !slots || !status ||
        (tags != 0 && tags != 16) || slot_words != (4 + tags) * groups || status_words != 3)
        return hipErrorInvalidValue;
    const uintptr_t a = reinterpret_cast<uintptr_t>(slots), b = reinterpret_cast<uintptr_t>(status);
    if ((a | b) % alignof(uint32_t) || (a <= b ? b - a < slot_words * 4 : a - b < status_words * 4))
        return hipErrorInvalidValue;

    void* cfg[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE, &karg_size,
        HIP_LAUNCH_PARAM_END
    };
    HIP_LAUNCH_CONFIG config{};
    config.gridDimX = groups; config.gridDimY = 1; config.gridDimZ = 1;
    config.blockDimX = 512; config.blockDimY = 1; config.blockDimZ = 1;
    config.sharedMemBytes = 0;
    config.hStream = reinterpret_cast<hipStream_t>(stream);
    hipLaunchAttribute attr{};
    attr.id = hipLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = 16;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    return hipDrvLaunchKernelEx(&config, fn, nullptr, cfg);
}
