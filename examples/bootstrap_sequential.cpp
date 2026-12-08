// bootstrap_sequential.cpp — self-bootstrapping corecursive generator (sequential)
// Generates every N-bit integer with exactly H ones, in ascending order.
//
// Idea: row P = 2^e (e = H .. N-1) is { P | b : b in S(N-1, H-1), b < P }.
// The b's are never stored separately: the odd outputs, shifted right by one,
// are exactly S(N-1, H-1) in order, so each row reads the output written so far.
//
// Build: g++ -O2 -std=c++17 bootstrap_sequential.cpp -o bootstrap_sequential
// Run:   ./bootstrap_sequential 6 3        (print S(6,3))
//        ./bootstrap_sequential --test     (check against brute force)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace std;

using u64 = uint64_t;

vector<u64> bootstrap(int N, int H) {
    vector<u64> c;
    if (H < 1 || H > N || N > 64) return c;
    if (H == 1) {                                   // S(N,1) = powers of two
        for (int j = 0; j < N; ++j) c.push_back(1ULL << j);
        return c;
    }
    c.push_back((1ULL << H) - 1);                   // seed 0..01^H (smallest element)
    if (H == N) return c;

    for (int e = H; e <= N - 1; ++e) {              // one row per MSB position
        const u64 P = 1ULL << e;
        // c.size() grows inside the loop: a row also reads its own appends.
        // The row ends exactly when the read cursor meets the write cursor.
        for (size_t i = 0; i < c.size(); ++i) {
            u64 x = c[i];
            if (x & 1) c.push_back(P | (x >> 1));   // odd x -> b = x>>1 is in S(N-1,H-1)
        }
    }
    return c;
}

// Brute-force reference: scan all integers below 2^N.
static vector<u64> brute(int N, int H) {
    vector<u64> r;
    for (u64 x = 0; x < (1ULL << N); ++x)
        if (__builtin_popcountll(x) == H) r.push_back(x);
    return r;
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--test") == 0) {
        int cases = 0;
        for (int N = 1; N <= 20; ++N)
            for (int H = 1; H <= N; ++H, ++cases)
                if (bootstrap(N, H) != brute(N, H)) {
                    printf("FAIL N=%d H=%d\n", N, H);
                    return 1;
                }
        printf("all %d cases pass (1 <= H <= N <= 20)\n", cases);
        return 0;
    }
    int N = argc > 1 ? atoi(argv[1]) : 6;
    int H = argc > 2 ? atoi(argv[2]) : 3;
    for (u64 x : bootstrap(N, H)) {
        printf("%3llu  ", (unsigned long long)x);
        for (int b = N - 1; b >= 0; --b) putchar((x >> b) & 1 ? '1' : '0');
        putchar('\n');
    }
    return 0;
}
