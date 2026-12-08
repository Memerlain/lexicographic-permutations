#include <iostream>
#include <vector>
#include <cstdint>
#include <cassert>
#include <algorithm>

// Helper to pre-calculate C(N, H) for exact memory reservation
uint64_t binomial_coeff(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    if (k > n / 2) k = n - k;
    uint64_t res = 1;
    for (int i = 1; i <= k; ++i) {
        res = res * (n - i + 1) / i;
    }
    return res;
}

// Self-bootstrapping corecursive Hamming sequence generator
std::vector<uint64_t> generate_hamming_sequence(int N, int H) {
    std::vector<uint64_t> c;
    if (H <= 0 || H > N || N > 64) return c;

    c.reserve(binomial_coeff(N, H));

    // Base case: H = 1 (powers of 2)
    if (H == 1) {
        for (int j = 0; j < N; ++j) {
            c.push_back(1ULL << j);
        }
        return c;
    }

    // Seed c[0] = 2^H - 1 (guard H == 64 against 64-bit shift UB)
    c.push_back((H == 64) ? ~0ULL : ((1ULL << H) - 1));

    // If H == N, only a single element (2^N - 1) exists
    if (H == N) return c;

    // Sweep through MSB rows P = 2^H, 2^(H+1), ..., 2^(N-1)
    uint64_t P_max = 1ULL << (N - 1);
    uint64_t P = 1ULL << H;
    while (true) {
        size_t read_idx = 0;

        // c grows dynamically inside this loop, feeding its own odd elements back
        while (read_idx < c.size()) {
            uint64_t val = c[read_idx];

            // Skip even elements
            if ((val & 1ULL) == 0) {
                ++read_idx;
                continue;
            }

            // Reverse step: SRL on odd element yields next B_i
            uint64_t b_val = val >> 1;

            // Masking condition: stop row when b_val reaches P
            if (b_val >= P) {
                break;
            }

            // Forward step: outer-sum entry P + b_val appended to c
            c.push_back(P + b_val);
            ++read_idx;
        }

        if (P == P_max) break; // Prevents 64-bit unsigned shift overflow when N == 64
        P <<= 1;
    }

    return c;
}

// Reference oracle (Gosper's Hack) with 64-bit safe boundary handling
std::vector<uint64_t> gospers_hack_reference(int N, int H) {
    std::vector<uint64_t> res;
    if (H <= 0 || H > N || N > 64) return res;

    res.reserve(binomial_coeff(N, H));
    uint64_t x = (H == 64) ? ~0ULL : ((1ULL << H) - 1);

    while (true) {
        res.push_back(x);
        if (H == 64) break;
        uint64_t u = x & -x;
        uint64_t v = x + u;
        if (v == 0) break; // Overflow past 64 bits
        x = v + (((v ^ x) / u) >> 2);
        if (N < 64 && x >= (1ULL << N)) break;
    }
    return res;
}

int popcount64(uint64_t x) {
    int count = 0;
    while (x) {
        x &= (x - 1);
        ++count;
    }
    return count;
}

struct TestCase {
    int N;
    int H;
    const char* category;
};

int main() {
    std::vector<TestCase> tests = {
        // 1. Invalid / Boundary inputs
        {0, 0, "Invalid: N=0, H=0"},
        {5, 0, "Invalid: H=0"},
        {5, -1, "Invalid: H<0"},
        {4, 5, "Invalid: H>N"},
        {65, 3, "Invalid: N>64"},

        // 2. Base cases (H = 1)
        {1, 1, "Base case: N=1, H=1"},
        {4, 1, "Base case: N=4, H=1"},
        {8, 1, "Base case: N=8, H=1"},

        // 3. Full Hamming weight (H = N)
        {2, 2, "Full weight: N=2, H=2"},
        {5, 5, "Full weight: N=5, H=5"},
        {10, 10, "Full weight: N=10, H=10"},

        // 4. Small & Medium combinations
        {3, 2, "Small: N=3, H=2"},
        {4, 2, "Small: N=4, H=2"},
        {5, 2, "Small: N=5, H=2"},
        {5, 3, "Small: N=5, H=3"},
        {6, 3, "Medium: N=6, H=3"},
        {7, 4, "Medium: N=7, H=4 (Worked Example)"},
        {8, 4, "Medium: N=8, H=4"},
        {8, 5, "Medium: N=8, H=5"},
        {10, 5, "Medium: N=10, H=5"},
        {12, 6, "Medium: N=12, H=6"},
        {16, 8, "Stress: N=16, H=8 (12,870 elements)"},

        // 5. 64-bit Upper Boundary cases
        {64, 1, "64-bit Edge: N=64, H=1"},
        {64, 2, "64-bit Edge: N=64, H=2"},
        {63, 62, "64-bit Edge: N=63, H=62"},
        {64, 63, "64-bit Edge: N=64, H=63"},
        {64, 64, "64-bit Edge: N=64, H=64"}
    };

    int passed = 0;
    for (size_t idx = 0; idx < tests.size(); ++idx) {
        const auto& tc = tests[idx];
        std::vector<uint64_t> actual = generate_hamming_sequence(tc.N, tc.H);
        std::vector<uint64_t> expected = gospers_hack_reference(tc.N, tc.H);

        bool size_ok = (actual.size() == expected.size());
        bool exact_match = (actual == expected);
        bool sorted_ok = std::is_sorted(actual.begin(), actual.end());
        bool weight_ok = true;
        for (uint64_t val : actual) {
            if (popcount64(val) != tc.H) {
                weight_ok = false;
                break;
            }
        }

        if (size_ok && exact_match && sorted_ok && weight_ok) {
            std::cout << "[PASS] Test #" << (idx + 1) << " (" << tc.category
                      << ") -> " << actual.size() << " elements\n";
            ++passed;
        } else {
            std::cerr << "[FAIL] Test #" << (idx + 1) << " (" << tc.category << ")\n";
            std::cerr << "       Expected size: " << expected.size()
                      << ", Actual size: " << actual.size() << "\n";
            return 1;
        }
    }

    std::cout << "\nSummary: " << passed << "/" << tests.size() << " tests passed!\n";
    return 0;
}
