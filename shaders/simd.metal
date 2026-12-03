#include <metal_stdlib>
using namespace metal;
kernel void simdOracle(device uint* out [[buffer(0)]],uint lane [[thread_index_in_simdgroup]],uint i [[thread_position_in_grid]]) { uint s=simd_sum(lane+1); out[i]=s+simd_shuffle(lane,0); }
