#include <metal_stdlib>
using namespace metal;

// Microbenchmarks. Cada uno tiene comprobación en src/micro.mm.

// coste por dispatch: casi nada de trabajo
kernel void microNop(device uint *o [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[i & 1023u] = k + i;
}

// coste por draw: triángulo pequeño en una posición dada
struct MV2 {
  float4 position [[position]];
};
vertex MV2 microVert(uint vid [[vertex_id]], constant float4 &r [[buffer(0)]]) {
  float2 c = vid == 0u ? float2(0.0f) : (vid == 1u ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f));
  MV2 o;
  o.position = float4(r.xy + c * r.zw, 0.5f, 1.0f);
  return o;
}
fragment float4 microFrag(constant float4 &c [[buffer(0)]]) { return c; }
fragment float4 microFragTex(MV2 v [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(0u)); }

// ancho de banda de cómputo: lee y escribe float4
kernel void microCopy4(device const float4 *a [[buffer(0)]], device float4 *b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  b[i] = a[i] * 2.0f + 1.0f;
}

// ALU FP32: 8 cadenas de fma independientes
kernel void microFma32(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float a0 = float(i & 255u) * 1e-3f;
  float a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f, a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
  const float m = 0.9999f, c = 0.0001f;
  for (uint k = 0; k < iters; k++) {
    a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
    a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
  }
  out[i] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

// ALU FP16 (half2: 16 operaciones por iteración)
kernel void microFma16(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  half2 a0 = half2(half(float(i & 255u) * 1e-3f)), a1 = a0 + half2(0.1h), a2 = a0 + half2(0.2h), a3 = a0 + half2(0.3h);
  const half2 m = half2(0.999h), c = half2(0.001h);
  for (uint k = 0; k < iters; k++) {
    a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
  }
  half2 s = (a0 + a1) + (a2 + a3);
  out[i] = float(s.x) + float(s.y);
}

// ALU entera: 8 cadenas de LCG
kernel void microInt32(device uint *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  uint a0 = i, a1 = i + 1u, a2 = i + 2u, a3 = i + 3u, a4 = i + 4u, a5 = i + 5u, a6 = i + 6u, a7 = i + 7u;
  for (uint k = 0; k < iters; k++) {
    a0 = a0 * 1664525u + 1013904223u; a1 = a1 * 1664525u + 1013904223u; a2 = a2 * 1664525u + 1013904223u; a3 = a3 * 1664525u + 1013904223u;
    a4 = a4 * 1664525u + 1013904223u; a5 = a5 * 1664525u + 1013904223u; a6 = a6 * 1664525u + 1013904223u; a7 = a7 * 1664525u + 1013904223u;
  }
  out[i] = a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
}

// muestreo de texturas: 16 muestras bilineales por hilo
kernel void microSample(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *out [[buffer(0)]],
                        constant uint &w [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
  float2 uv = (float2(p) + 0.5f) / float(w);
  float4 acc = float4(0.0f);
  for (uint k = 0; k < 16u; k++) {
    float2 o = float2(float(k & 3u), float(k >> 2)) * (0.37f / float(w));
    acc += t.sample(s, uv + o);
  }
  out[p.y * w + p.x] = acc.x + acc.y + acc.z + acc.w;
}

// tasa de relleno: triángulo de pantalla completa y color constante
struct FV {
  float4 position [[position]];
};
vertex FV microFull(uint vid [[vertex_id]]) {
  float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
  FV o;
  o.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
  return o;
}
fragment float4 microSolid(constant float4 &c [[buffer(0)]]) { return c; }

// memoria de threadgroup: 256 floats, lecturas con paso 33
kernel void microTg(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint l [[thread_index_in_threadgroup]],
                    uint g [[threadgroup_position_in_grid]]) {
  threadgroup float sh[256];
  sh[l] = float(l);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = 0.0f;
  for (uint k = 0; k < iters; k++) acc += sh[(l + k * 33u) & 255u];
  out[g * 256u + l] = acc;
}

// atómicos: todos a una dirección (spread 1) o repartidos
kernel void microAtomic(device atomic_uint *c [[buffer(0)]], constant uint &spread [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  atomic_fetch_add_explicit(c + (i % spread), 1u, memory_order_relaxed);
}

// ida y vuelta CPU -> GPU sobre memoria compartida: la GPU suma lo que la CPU acaba de escribir
kernel void microSum(device const uint4 *a [[buffer(0)]], device atomic_uint *total [[buffer(1)]], uint i [[thread_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  uint4 v = a[i];
  uint s = simd_sum(v.x + v.y + v.z + v.w);
  if (lane == 0u) atomic_fetch_add_explicit(total, s, memory_order_relaxed);
}
