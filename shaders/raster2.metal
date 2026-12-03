#include <metal_stdlib>
using namespace metal;

// stage_in con descriptor de vértices: float2, uchar4 normalizado, half2 por vértice; float y uchar4 por instancia
struct VIn {
  float2 pos [[attribute(0)]];
  float4 color [[attribute(1)]];
  half2 k [[attribute(2)]];
  float offset [[attribute(3)]];
  float4 icolor [[attribute(4)]];
};
struct VOut {
  float4 position [[position]];
  float4 color;
};
vertex VOut stageInVert(VIn v [[stage_in]]) {
  VOut o;
  o.position = float4(v.pos.x + v.offset, v.pos.y, 0.5f, 1.0f);
  o.color = float4(v.color.rgb * v.icolor.rgb * float(v.k.x), float(v.k.y));
  return o;
}
fragment float4 stageInFrag(VOut v [[stage_in]]) { return v.color; }

// puntos con tamaño, líneas y tiras
struct PV {
  float4 position [[position]];
  float size [[point_size]];
};
vertex PV primVert(uint vid [[vertex_id]], constant float4 *p [[buffer(0)]]) {
  PV o;
  o.position = p[vid];
  o.size = 8.0f;
  return o;
}
fragment float4 primFrag(constant float4 &c [[buffer(0)]]) { return c; }

// triángulo de pantalla completa con z dada
struct DV {
  float4 position [[position]];
};
vertex DV fullTri(uint vid [[vertex_id]], constant float &z [[buffer(0)]]) {
  float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
  DV o;
  o.position = float4(p * 2.0f - 1.0f, z, 1.0f);
  return o;
}
// vértices dados (rectángulos para las posiciones de muestra)
vertex DV posVert(uint vid [[vertex_id]], constant float4 *p [[buffer(0)]]) {
  DV o;
  o.position = p[vid];
  return o;
}
fragment float4 solidFrag(constant float4 &c [[buffer(0)]]) { return c; }

// discard + profundidad escrita por el fragmento
struct DepthOut {
  float4 color [[color(0)]];
  float depth [[depth(any)]];
};
fragment DepthOut discardDepthFrag(DV v [[stage_in]]) {
  if (v.position.x < 16.0f) discard_fragment();
  DepthOut o;
  o.color = float4(1.0f, 0.0f, 0.0f, 1.0f);
  o.depth = 0.25f;
  return o;
}

// ocho adjuntos de color con formatos distintos
struct MRT8 {
  float4 c0 [[color(0)]];  // RGBA8Unorm
  float4 c1 [[color(1)]];  // RGBA16Float
  float c2 [[color(2)]];   // R32Float
  float4 c3 [[color(3)]];  // RGB10A2Unorm
  uint c4 [[color(4)]];    // R8Uint
  uint4 c5 [[color(5)]];   // RGBA32Uint
  float4 c6 [[color(6)]];  // RG11B10Float
  float2 c7 [[color(7)]];  // RG16Snorm
};
fragment MRT8 mrt8Frag(DV v [[stage_in]]) {
  MRT8 o;
  o.c0 = float4(0.2f, 0.4f, 0.6f, 0.8f);
  o.c1 = float4(1.5f, -2.25f, 0.125f, 65504.0f);
  o.c2 = 3.14159274f;
  o.c3 = float4(0.3f, 0.6f, 0.9f, 1.0f);
  o.c4 = 200u;
  o.c5 = uint4(1u, 0xFFFFFFFFu, 123456789u, 42u);
  o.c6 = float4(2.5f, 0.0625f, 100.0f, 1.0f);
  o.c7 = float2(-0.3f, 0.7f);
  return o;
}

// mezcla de dos fuentes (dual-source blending)
struct DualOut {
  float4 c0 [[color(0), index(0)]];
  float4 c1 [[color(0), index(1)]];
};
fragment DualOut dualFrag(DV v [[stage_in]]) {
  DualOut o;
  o.c0 = float4(0.8f, 0.6f, 0.4f, 1.0f);
  o.c1 = float4(0.5f, 0.25f, 1.0f, 0.75f);
  return o;
}

// amplificación de vértices: cada vista a una capa
struct AV {
  float4 position [[position]];
  uint layer [[render_target_array_index]];
  float4 color;
};
vertex AV ampVert(uint vid [[vertex_id]], ushort amp [[amplification_id]]) {
  float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
  AV o;
  o.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
  o.layer = 0u;
  o.color = amp == 0 ? float4(0.0f, 1.0f, 0.0f, 1.0f) : float4(0.0f, 0.0f, 1.0f, 1.0f);
  return o;
}
fragment float4 ampFrag(AV v [[stage_in]]) { return v.color; }
