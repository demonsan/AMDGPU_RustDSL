// Launch-contract check from a code object's own metadata (the AMDGPU note: a msgpack map per kernel with .kernarg_segment_size, .max_flat_workgroup_size, .name):
// a host refuses a launch whose kernarg blob is SMALLER than what the kernel reads (the kernel would read garbage: a persistent kernel launched without PERSIST reads its tile-loop
// kernargs past the blob -> an out-of-range address -> a memory fault) or whose work-group size differs from the one the kernel was built for (a role-split kernel with half its
// waves missing hangs at its first barrier). Own hosts call `g1250_check_launch` BEFORE the first launch; a failed check exits 2 and never touches the device.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include "g1250_launch_grid.h"

struct CoMeta { long kernarg = -1; long max_flat = -1; long cluster = 0; long dyn_cluster = 0; long abi = 0; long ws_bytes = 0; long ctr_bytes = 0; long bpre = 0; long sshuf = 0; long pgrid = 0; long splitk = 0; int out_type = 0; };   // out_type: 0 = not declared, 1 = f32, 2 = bf16 (.amdc_out_type)   // cluster: work-groups per cluster the kernel was built for (0 = not a cluster kernel; dyn_cluster = 1: runtime 1..=cluster)

static inline bool co_msgpack_int(const std::vector<unsigned char>& d, size_t p, long* v) {
    if (p >= d.size()) return false;
    const unsigned char c = d[p];
    if (c < 0x80) { *v = c; return true; }
    if (c == 0xcc && p + 1 < d.size()) { *v = d[p + 1]; return true; }
    if (c == 0xcd && p + 2 < d.size()) { *v = (d[p + 1] << 8) | d[p + 2]; return true; }
    if (c == 0xce && p + 4 < d.size()) { *v = ((long)d[p + 1] << 24) | (d[p + 2] << 16) | (d[p + 3] << 8) | d[p + 4]; return true; }
    return false;
}

static inline size_t co_find(const std::vector<unsigned char>& d, size_t from, size_t to, const std::string& pat) {
    if (to > d.size()) to = d.size();
    if (pat.empty() || to < pat.size() || from > to - pat.size()) return (size_t)-1;
    for (size_t i = from; i + pat.size() <= to; ++i)
        if (d[i] == (unsigned char)pat[0] && memcmp(&d[i], pat.data(), pat.size()) == 0) return i;
    return (size_t)-1;
}

// the metadata of kernel `kname` in the code object `path` (kernarg = -1: not found)
static inline CoMeta co_meta(const char* path, const char* kname) {
    CoMeta m;
    FILE* f = fopen(path, "rb");
    if (!f) return m;
    std::vector<unsigned char> d;
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    const std::string key_ka = std::string(1, (char)(0xa0 | 21)) + ".kernarg_segment_size";
    const std::string key_mf = std::string(1, (char)(0xa0 | 24)) + ".max_flat_workgroup_size";
    const std::string key_nm = std::string(1, (char)(0xa0 | 5)) + ".name";
    const std::string key_cl = std::string(1, (char)(0xa0 | 19)) + ".cluster_workgroups";
    const size_t kl = strlen(kname);
    std::string name_val = kl < 32 ? std::string(1, (char)(0xa0 | kl)) : std::string("\xd9") + (char)kl;
    name_val += kname;
    size_t from = 0;
    for (;;) {
        const size_t p = co_find(d, from, d.size(), key_ka);
        if (p == (size_t)-1) break;
        from = p + 1;
        // the same kernel's map: its .name follows within a few hundred bytes (the keys are sorted)
        const size_t win = p + 900;
        const size_t pn = co_find(d, p, win, key_nm + name_val);
        if (pn == (size_t)-1) continue;
        // the next kernel's .kernarg_segment_size must not lie between: take the nearest kernarg key before the name
        const size_t pk2 = co_find(d, p + 1, pn, key_ka);
        if (pk2 != (size_t)-1) continue;
        long v = 0;
        if (co_msgpack_int(d, p + key_ka.size(), &v)) m.kernarg = v;
        const size_t pm = co_find(d, p, pn, key_mf);
        if (pm != (size_t)-1 && co_msgpack_int(d, pm + key_mf.size(), &v)) m.max_flat = v;
        // the cluster key sorts before .group_segment_fixed_size, i.e. before the kernarg key of the same map: look back a little
        const size_t back = p > 700 ? p - 700 : 0;
        size_t pc = (size_t)-1, at = back;
        for (;;) { const size_t q = co_find(d, at, p, key_cl); if (q == (size_t)-1) break; pc = q; at = q + 1; }
        if (pc != (size_t)-1 && co_msgpack_int(d, pc + key_cl.size(), &v)) m.cluster = v;
        // the launch-ABI keys (.amdc_*) sort before .args: search back to the previous kernel's map (its .kernarg_segment_size)
        size_t lo = 0;
        for (size_t at2 = 0;;) { const size_t q = co_find(d, at2, p, key_ka); if (q == (size_t)-1) break; lo = q + 1; at2 = q + 1; }
        auto last_int = [&](const std::string& key, long* out) {
            size_t pos = (size_t)-1;
            for (size_t at2 = lo;;) { const size_t q = co_find(d, at2, p, key); if (q == (size_t)-1) break; pos = q; at2 = q + 1; }
            long x = 0;
            if (pos != (size_t)-1 && co_msgpack_int(d, pos + key.size(), &x)) *out = x;
        };
        last_int(std::string(1, (char)(0xa0 | 16)) + ".amdc_launch_abi", &m.abi);
        last_int(std::string(1, (char)(0xa0 | 20)) + ".amdc_split_ws_bytes", &m.ws_bytes);
        last_int(std::string(1, (char)(0xa0 | 21)) + ".amdc_split_ctr_bytes", &m.ctr_bytes);
        last_int(std::string(1, (char)(0xa0 | 18)) + ".amdc_b_preshuffle", &m.bpre);
        last_int(std::string(1, (char)(0xa0 | 22)) + ".amdc_scale_preshuffle", &m.sshuf);
        last_int(std::string(1, (char)(0xa0 | 21)) + ".amdc_persistent_grid", &m.pgrid);
        last_int(std::string(1, (char)(0xa0 | 13)) + ".amdc_split_k", &m.splitk);
        last_int(std::string(1, (char)(0xa0 | 21)) + ".amdc_dynamic_cluster", &m.dyn_cluster);
        {   // `.amdc_out_type: f32 | bf16` (a msgpack fixstr value)
            const std::string key = std::string(1, (char)(0xa0 | 14)) + ".amdc_out_type";
            size_t pos = (size_t)-1;
            for (size_t at2 = lo;;) { const size_t q = co_find(d, at2, p, key); if (q == (size_t)-1) break; pos = q; at2 = q + 1; }
            if (pos != (size_t)-1) {
                const size_t vp = pos + key.size();
                if (co_find(d, vp, vp + 4, std::string(1, (char)0xa3) + "f32") == vp) m.out_type = 1;
                else if (co_find(d, vp, vp + 5, std::string(1, (char)0xa4) + "bf16") == vp) m.out_type = 2;
            }
        }
        break;
    }
    return m;
}

// refuse the launch (exit 2, nothing launched) when the contract recorded in the code object is violated; threads <= 0: do not check the work-group size
static inline void g1250_check_launch(const char* path, const char* kname, size_t provided_kargs, long threads, bool strict = true, bool exact = true) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) {
        fprintf(stderr, "LAUNCH-%s: cannot read the metadata of kernel %s in %s\n", strict ? "REFUSED" : "WARNING", kname, path);
        if (strict) _exit(2);
        return;
    }
    if ((long)provided_kargs < m.kernarg) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s reads %ld kernarg bytes, the host passes %zu (a persistent / swizzled / stamped kernel needs its option: PERSIST=G, SWIZZLE=G, STAMPS=1)\n", kname, m.kernarg, provided_kargs);
        _exit(2);
    }
    if (threads > 0 && m.max_flat >= 0 && (exact ? threads != m.max_flat : threads > m.max_flat)) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s was built for %ld work-items per work-group, the host launches %ld (a role-split kernel would hang at its first barrier)\n", kname, m.max_flat, threads);
        _exit(2);
    }
}
// the operand layout: a kernel built for a pre-shuffled B matrix (metadata `.amdc_b_preshuffle: 1`) must get one, and a plain kernel must not (the result would be silently wrong)
static inline void g1250_check_bpreshuf(const char* path, const char* kname, int host_mode) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) return;
    if (m.bpre != host_mode) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s needs B pre-shuffle mode %ld (0 = none, 1 = rows 3 / 4 bits exchanged per 32-row block, 2 = also the block / lane-group order per 128 rows, 3 = A and B in 16 x 16-byte tiles, 4 = 1 then 3, 5 = 4 with a row-major A), the host passes mode %d (BPRESHUF=%ld)\n", kname, m.bpre, host_mode, m.bpre);
        _exit(2);
    }
}
// the scale layout: a kernel built for the aiter pre-shuffled E8M0 scales (`.amdc_scale_preshuffle: 1`) needs SCALE_SHUF=1 and a plain kernel must not get it
static inline void g1250_check_scale_shuf(const char* path, const char* kname, bool host_shuf) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) return;
    if ((m.sshuf != 0) != host_shuf) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s %s pre-shuffled scales (aiter layout [rows / 32][K / 128][32][4]), the host %s them (SCALE_SHUF=1)\n", kname, m.sshuf ? "needs" : "does not take", host_shuf ? "passes" : "passes no");
        _exit(2);
    }
}
// the launch grid: a persistent kernel declares its grid kind (`.amdc_persistent_grid`: 1 = persistent cluster, 2 = persistent without cluster, 0 / absent = not persistent) and the host refuses any other
// grid, right before the launch (tests/gpu/g1250_launch_grid.h; tx, ty = the tile grid N / BN, M / BM; cx, cy = the launch cluster; smoke = the host's first small launch)
static inline void g1250_check_grid(const char* path, const char* kname, long gx, long gy, long tx, long ty, long cx, long cy, bool smoke) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) return;   // the metadata was not found: g1250_check_launch reports it
    g1250_grid_refuse_if((int)m.pgrid, smoke, gx, gy, tx, ty, cx, cy, kname);
}
// the output element type: a kernel declares its C layout (`.amdc_out_type: f32 | bf16`) and the host's output setting (OUT_BF16) must match
// (an f32 kernel launched against a bf16-sized C writes past the buffer: a page fault; the other way round half of C stays unwritten).
// A code object without the key (an older build) only warns.
static inline void g1250_check_out_type(const char* path, const char* kname, bool host_bf16) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) return;   // the metadata was not found: g1250_check_launch reports it
    if (m.out_type == 0) {
        fprintf(stderr, "LAUNCH-WARNING: kernel %s declares no output type (.amdc_out_type); the host assumes %s (OUT_BF16)\n", kname, host_bf16 ? "bf16" : "f32");
        return;
    }
    if ((m.out_type == 2) != host_bf16) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s writes a %s C matrix, the host passes a %s one (OUT_BF16 is %s; %s)\n", kname, m.out_type == 2 ? "bf16" : "f32", host_bf16 ? "bf16" : "f32", host_bf16 ? "set" : "unset or 0", m.out_type == 2 ? "set OUT_BF16=1 to match" : "unset OUT_BF16 (or set it to 0) to match");
        _exit(2);
    }
}
// the cluster launch shape: a kernel built for a cluster of N work-groups must be launched with exactly N per cluster (or 1..=N when `.amdc_dynamic_cluster: 1`), and a plain kernel must not be
static inline void g1250_check_cluster(const char* path, const char* kname, long launch_cluster /* work-groups per cluster the host launches (1 = none) */) {
    const CoMeta m = co_meta(path, kname);
    if (m.kernarg < 0) return;   // the metadata was not found: g1250_check_launch reports it
    if (m.dyn_cluster != 0 && m.cluster > 1) {
        if (launch_cluster < 1 || launch_cluster > m.cluster) {
            fprintf(stderr, "LAUNCH-REFUSED: kernel %s supports dynamic clusters of 1..=%ld work-groups, the host launches clusters of %ld\n", kname, m.cluster, launch_cluster);
            _exit(2);
        }
        return;
    }
    const long built = m.cluster > 1 ? m.cluster : 1;
    if (built != launch_cluster) {
        fprintf(stderr, "LAUNCH-REFUSED: kernel %s was built for clusters of %ld work-groups, the host launches clusters of %ld\n", kname, built, launch_cluster);
        _exit(2);
    }
}