#include <metal_stdlib>
using namespace metal;

// Compilación en frío: la constante salt cambia el código, así que cada valor nuevo falla en todas las cachés
// (las claves del driver llevan los valores de las constantes). Referencia de CPU en src/compile_bench.mm.
constant uint salt [[function_constant(0)]];

kernel void compileKernel(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  uint x = in[i] ^ salt;
  uint a = x * 2654435761u, b = x + salt;
  for (uint j = 0; j < 24u; j++) {
    if (((a >> (j & 31u)) & 1u) != 0u) {
      a = ((a << 3) | (a >> 29)) ^ (b + salt * j);
      b += a >> 5;
    } else {
      a = a * 1664525u + 1013904223u + salt;
      b ^= a << 7;
    }
    if ((salt & (1u << (j & 7u))) != 0u) b = b * 3u + j;
  }
  out[i] = a ^ b;
}

struct CV {
  float4 pos [[position]];
  float2 uv;
};
vertex CV compileVert(uint id [[vertex_id]]) {
  float2 p = float2(float((id << 1) & 2u), float(id & 2u));
  CV o;
  o.pos = float4(p * 2.0f - 1.0f, 0.0f, 1.0f);
  o.uv = p;
  return o;
}
fragment float4 compileFrag(CV v [[stage_in]]) {
  float s = float(salt & 0xffffu) * 1e-4f;
  float2 c = v.uv * 2.5f - float2(1.75f + s * 0.01f, 1.25f);
  float2 z = float2(0.0f);
  uint n = 0;
  for (uint k = 0; k < 64u + (salt & 15u); k++) {
    z = float2(z.x * z.x - z.y * z.y, 2.0f * z.x * z.y) + c;
    if (dot(z, z) > 4.0f) break;
    n++;
  }
  float t = float(n) / 80.0f;
  return float4(0.5f + 0.5f * cos(6.2831f * (t + float3(0.0f, 0.33f, 0.67f) + s)), 1.0f);
}
