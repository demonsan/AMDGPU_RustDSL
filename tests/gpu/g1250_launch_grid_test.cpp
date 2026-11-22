// CPU-only self-test of tests/gpu/g1250_launch_grid.h against tests/gpu/launch_grid_vectors.txt (the Rust twin in crates/amdgpu-kernels/src/probes/g1250_launch_grid.rs reads the same file).
// build: any C++17 compiler (no HIP):  c++ -std=c++17 -I tests/gpu tests/gpu/g1250_launch_grid_test.cpp -o /tmp/lgt && /tmp/lgt tests/gpu/launch_grid_vectors.txt
#include <fstream>
#include <sstream>
#include <string>
#include "g1250_launch_grid.h"

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <launch_grid_vectors.txt>\n", argv[0]); return 2; }
    std::ifstream in(argv[1]);
    if (!in) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    std::string line;
    int n = 0, bad = 0, ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        size_t b = line.find_first_not_of(" \t\r");
        if (b == std::string::npos || line[b] == '#') continue;
        std::istringstream is(line);
        long kind, smoke, gx, gy, tx, ty, cx, cy;
        std::string expect;
        if (!(is >> kind >> smoke >> gx >> gy >> tx >> ty >> cx >> cy >> expect)) { fprintf(stderr, "line %d: malformed: %s\n", ln, line.c_str()); return 2; }
        const char* e = g1250_grid_error((int)kind, smoke == 1, gx, gy, tx, ty, cx, cy);
        const bool ok = e == nullptr;
        if (ok != (expect == "ok")) { fprintf(stderr, "FAIL line %d: %s -> %s\n", ln, line.c_str(), ok ? "ok" : e); ++bad; }
        ++n;
    }
    printf("launch-grid self-test: %d vectors, %d mismatches\n", n, bad);
    return (bad || n < 30) ? 1 : 0;
}
