#include <metal_stdlib>
using namespace metal;

// raster order groups: 8 triángulos superpuestos, cada fragmento lee, suma 1 y escribe; con orden el resultado es 8
struct RV {
  float4 position [[position]];
};
vertex RV rogVert(uint vid [[vertex_id]]) {
  float2 p = float2(float((vid << 1) & 2u), float(vid & 2u));
  RV o;
  o.position = float4(p * 2.0f - 1.0f, 0.5f, 1.0f);
  return o;
}
fragment void rogFrag(RV v [[stage_in]], texture2d<uint, access::read_write> t [[texture(0), raster_order_group(0)]]) {
  uint2 p = uint2(v.position.xy);
  uint x = t.read(p).r;
  t.write(uint4(x + 1u), p);
}
