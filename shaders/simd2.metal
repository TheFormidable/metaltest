#include <metal_stdlib>
using namespace metal;

// Operaciones SIMD y de quad. 16 salidas por hilo; el oráculo de CPU (src/tests_more.mm) usa el ancho del pipeline.
kernel void simdOps(device uint *out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]], uint i [[thread_position_in_grid]]) {
  uint v = lane * 3u + 1u;
  device uint *o = out + i * 16;
  o[0] = simd_prefix_exclusive_sum(v);
  o[1] = simd_prefix_inclusive_sum(v);
  o[2] = simd_shuffle_xor(v, ushort(5));
  o[3] = simd_shuffle_down(v, ushort(3));
  o[4] = simd_shuffle_up(v, ushort(2));
  o[5] = simd_broadcast(v, ushort(7));
  o[6] = simd_max(v);
  o[7] = simd_min(v ^ 0x55u);
  o[8] = simd_and(v | 0xF0000000u);
  o[9] = simd_or(1u << (lane & 31u));
  o[10] = simd_xor(v);
  simd_vote::vote_t b = static_cast<simd_vote::vote_t>(simd_ballot((lane % 3u) == 0u));
  o[11] = uint(b & 0xffffffffull);
  o[12] = uint(b >> 32);
  o[13] = (simd_all(v > 0u) ? 1u : 0u) | (simd_any(lane == 5u) ? 2u : 0u) | (simd_all(lane < 4u) ? 4u : 0u);
  o[14] = quad_sum(v);
  o[15] = quad_shuffle(v, ushort(2));
}
