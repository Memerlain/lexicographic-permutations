// column_consume.cpp — consume-mode benchmark: optimized across-rows kernel vs AVX-512 Gosper.
// Build (from code/): g++ -O3 -std=c++20 -march=native -fopenmp column_consume.cpp -o column_consume
// Needs AVX-512F + AVX-512CD.
// column2: across-rows consume kernel with the two optimizations the model points to:
//  (1) seeds unranked once per thread (32 persistent Gosper chains), not once per tile;
//  (2) each transposed vector holds 8 consecutive b; rows above msb(b7) run unmasked,
//      with 2^e built by doubling a vector register (no scalar->vector broadcast).
#include <omp.h>
#include "baselines.hpp"   // cw::unrank, cw::binom, cw::gosper_next, detail::gosper_next_512, detail::transpose8x8
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
using namespace cw;

static inline int msb(u64 x) { return 63 - std::countl_zero(x); }

// Fold all outputs 2^e | b (e > msb(b)) for the 8 consecutive b in w.
static inline __m512i rows8(__m512i w, __m512i acc, int N) {
    alignas(64) u64 t[8]; _mm512_store_si512(t, w);
    const int lo = msb(t[0]), hi = msb(t[7]);
    for (int e = lo + 1; e <= hi; ++e) {                 // boundary rows: some lanes not yet valid
        const __m512i P = _mm512_set1_epi64((long long)(1ULL << e));
        const __mmask8 m = _mm512_cmplt_epu64_mask(w, P);
        acc = _mm512_mask_xor_epi64(acc, m, acc, _mm512_or_si512(w, P));
    }
    __m512i P = _mm512_set1_epi64((long long)(1ULL << (hi + 1)));
    for (int e = hi + 1; e <= N - 1; ++e) {               // all lanes valid: unmasked
        acc = _mm512_ternarylogic_epi64(acc, w, P, 0x1E);   // acc ^ (w | P)
        P = _mm512_add_epi64(P, P);
    }
    return acc;
}
static inline u64 hxor(__m512i v) { alignas(64) u64 t[8]; _mm512_store_si512(t, v); u64 r = 0; for (u64 x : t) r ^= x; return r; }

static u64 column2(int N, int H) {
    const u64 Cb = binom(N - 1, H - 1);
    u64 acc_all = 0;
    #pragma omp parallel reduction(^:acc_all)
    {
        const int T = omp_get_num_threads(), tid = omp_get_thread_num();
        const u64 r0 = Cb * tid / T, r1 = Cb * (tid + 1) / T;
        constexpr int V = 4, CH = 32;
        const u64 len = ((r1 - r0) / CH) & ~u64(7);       // steps per chain, multiple of 8
        __m512i acc = _mm512_setzero_si512();
        u64 sacc = 0;
        if (len >= 8) {
            alignas(64) u64 seed[CH];
            for (int k = 0; k < CH; ++k) seed[k] = unrank(r0 + (u64)k * len, N - 1, H - 1);
            __m512i v[V];
            for (int j = 0; j < V; ++j) v[j] = _mm512_load_si512(seed + 8 * j);
            for (u64 i = 0; i < len; i += 8)
                for (int j = 0; j < V; ++j) {
                    __m512i r[8];
                    for (int s = 0; s < 8; ++s) { r[s] = v[j]; v[j] = detail::gosper_next_512(v[j]); }
                    detail::transpose8x8(r);                // r[l] = 8 consecutive b of chain 8j+l
                    for (int l = 0; l < 8; ++l) acc = rows8(r[l], acc, N);
                }
        }
        // remainder [r0 + CH*len, r1): scalar
        u64 j0 = r0 + (u64)CH * len;
        if (j0 < r1) {
            u64 b = unrank(j0, N - 1, H - 1);
            for (u64 j = j0; j < r1; ++j) {
                for (int e = msb(b) + 1; e <= N - 1; ++e) sacc ^= (1ULL << e) | b;
                if (j + 1 < r1) b = gosper_next(b);
            }
        }
        acc_all ^= hxor(acc) ^ sacc;
    }
    return acc_all;
}
// baseline: identical to column.cpp's gosper_consume
static u64 gosper_consume(int N, int H) {
    const u64 cnt = binom(N, H); u64 acc = 0;
    #pragma omp parallel reduction(^:acc)
    {
        const int Tn = omp_get_num_threads(), tid = omp_get_thread_num();
        const u64 r0 = cnt * tid / Tn, r1 = cnt * (tid + 1) / Tn, tot = r1 - r0;
        constexpr int V = 4, C = 32; const u64 len = tot / C; u64 a = 0;
        if (len >= 1) {
            alignas(64) u64 seed[C];
            for (int k = 0; k < C; ++k) seed[k] = unrank(r0 + (u64)k * len, N, H);
            __m512i v[V], x[V];
            for (int j = 0; j < V; ++j) { v[j] = _mm512_load_si512(seed + 8 * j); x[j] = _mm512_setzero_si512(); }
            for (u64 i = 0; i < len; ++i)
                for (int j = 0; j < V; ++j) { x[j] = _mm512_xor_si512(x[j], v[j]); v[j] = detail::gosper_next_512(v[j]); }
            for (int j = 0; j < V; ++j) a ^= hxor(x[j]);
        }
        u64 w = unrank(r0 + (u64)C * len, N, H);
        for (u64 i = r0 + (u64)C * len; i < r1; ++i) { a ^= w; if (i + 1 < r1) w = gosper_next(w); }
        acc ^= a;
    }
    return acc;
}
template<class F> double best(F f,int r){double bb=1e300;for(int i=0;i<r;++i){auto t0=std::chrono::steady_clock::now();f();auto t1=std::chrono::steady_clock::now();bb=std::min(bb,std::chrono::duration<double,std::nano>(t1-t0).count());}return bb;}
int main(){
  int bad=0;
  for(int N=2;N<=22;++N)for(int H=2;H<=N;++H){ u64 ref=0; for(u64 x=0;x<(1ULL<<N);++x) if(std::popcount(x)==H) ref^=x;
    for(int t:{1,2}){ omp_set_num_threads(t); if(column2(N,H)!=ref||gosper_consume(N,H)!=ref){++bad;printf("MISMATCH %d %d t=%d\n",N,H,t);} } }
  printf("correctness (2<=H<=N<=22, 1 and 2 threads): %s\n", bad?"FAIL":"all match");
  const double PRED[] = {.067,.075,.106,.128,.180,.300,.306,.312,.467,.496};
  std::vector<std::pair<int,int>> grid={{64,3},{64,4},{40,5},{36,6},{30,8},{20,10},{24,12},{28,14},{30,25},{40,35}};
  for(int run=1;run<=2;++run){ omp_set_num_threads(1);
   printf("\n== 1 thread, run %d ==  ns per output element\n",run);
   printf("%-6s | %8s %8s | %10s %10s | %8s %8s\n","N,H","gosper","column2","pred col2","meas/pred","speedup","pred");
   int i=0;
   for(auto [N,H]:grid){ size_t c=binom(N,H); int reps=c>20000000?5:(c>1000000?9:41); volatile u64 s;
     double tg=best([&]{s=gosper_consume(N,H);},reps)/c, tc=best([&]{s=column2(N,H);},reps)/c;
     printf("%-6s | %8.3f %8.3f | %10.3f %9.2fx | %7.2fx %7.2fx\n",(std::to_string(N)+","+std::to_string(H)).c_str(),tg,tc,PRED[i],tc/PRED[i],tg/tc,0.268/PRED[i]); ++i; } }
  omp_set_num_threads(2);
  printf("\n== 2 threads ==\n%-6s | %8s %8s | %8s\n","N,H","gosper","column2","speedup");
  for(auto [N,H]:grid){ size_t c=binom(N,H); int reps=c>20000000?5:(c>1000000?9:41); volatile u64 s;
    double tg=best([&]{s=gosper_consume(N,H);},reps)/c, tc=best([&]{s=column2(N,H);},reps)/c;
    printf("%-6s | %8.3f %8.3f | %7.2fx\n",(std::to_string(N)+","+std::to_string(H)).c_str(),tg,tc,tg/tc); }
}
