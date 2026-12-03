#include <metal_stdlib>
using namespace metal;

// un texel muestreado (formatos, sRGB, BGRA, BC)
kernel void sampleTexel(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                        constant float2 &uv [[buffer(1)]]) {
  out[0] = t.sample(s, uv);
}
kernel void readTexelInt(texture2d<int, access::read> t [[texture(0)]], device int4 *out [[buffer(0)]]) { out[0] = t.read(uint2(1, 2)); }
kernel void readTexelUint(texture2d<uint, access::read> t [[texture(0)]], device uint4 *out [[buffer(0)]]) { out[0] = t.read(uint2(1, 2)); }

// modos de dirección del sampler (sampler de argumento, no constexpr)
kernel void samplerModes(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                         constant float2 *uv [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  out[i] = t.sample(s, uv[i]);
}
// límites de LOD del sampler
kernel void sampleLevel(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                        constant float &lod [[buffer(1)]]) {
  out[0] = t.sample(s, float2(0.5f), level(lod));
}
// sampler de comparación sobre profundidad
kernel void sampleCompare(depth2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float *out [[buffer(0)]],
                          constant float *ref [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  out[i] = t.sample_compare(s, float2(0.5f), ref[i]);
}
// cubo: una dirección por cara
kernel void cubeSample(texturecube<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
  float3 d = float3(0.0f);
  if (i == 0u) d = float3(1, 0, 0);
  else if (i == 1u) d = float3(-1, 0, 0);
  else if (i == 2u) d = float3(0, 1, 0);
  else if (i == 3u) d = float3(0, -1, 0);
  else if (i == 4u) d = float3(0, 0, 1);
  else d = float3(0, 0, -1);
  out[i] = t.sample(s, d);
}
// volumen 4x4x4: lectura por texel y muestreo en el centro
kernel void volumeRead(texture3d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *out [[buffer(0)]],
                       uint i [[thread_position_in_grid]]) {
  uint3 p = uint3(i % 4u, (i / 4u) % 4u, i / 16u);
  out[i * 2u] = t.read(p);
  out[i * 2u + 1u] = t.sample(s, (float3(p) + 0.5f) / 4.0f);
}
