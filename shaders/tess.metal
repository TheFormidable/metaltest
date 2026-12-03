#include <metal_stdlib>
using namespace metal;

// teselación de un quad: factores escritos por cómputo, función post-teselación con puntos de control por stage_in
struct QuadFactors {
  half edge[4];
  half inside[2];
};
kernel void tessFactors(device QuadFactors *f [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  for (int k = 0; k < 4; k++) f[i].edge[k] = half(4.0h);
  f[i].inside[0] = half(4.0h);
  f[i].inside[1] = half(4.0h);
}

struct ControlPoint {
  float4 position [[attribute(0)]];
};
struct PatchIn {
  patch_control_point<ControlPoint> cp;
};
struct TOut {
  float4 position [[position]];
  float4 color;
};
[[patch(quad, 4)]] vertex TOut tessVert(PatchIn p [[stage_in]], float2 uv [[position_in_patch]]) {
  float4 a = mix(p.cp[0].position, p.cp[1].position, uv.x);
  float4 b = mix(p.cp[3].position, p.cp[2].position, uv.x);
  TOut o;
  o.position = mix(a, b, uv.y);
  o.color = float4(uv.x, uv.y, 0.0f, 1.0f);
  return o;
}
fragment float4 tessFrag(TOut v [[stage_in]]) { return v.color; }
