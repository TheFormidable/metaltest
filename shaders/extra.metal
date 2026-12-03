// MetalTest: cobertura extra (suite "extra"). Cada prueba comprueba la función contra la CPU cuando el dispositivo la anuncia.
#include <metal_stdlib>
using namespace metal;
extern float extraScale(float x);   // libextra_dylib.metallib (shaders/dylib/extra_dylib.metal)
kernel void extraDylibCaller(device const float *a [[buffer(0)]], device float *b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  b[i] = extraScale(a[i]) - a[i];
}
kernel void extraReadTexture(texture2d<float, access::read> t [[texture(0)]], device float4 *o [[buffer(0)]],
                             uint2 g [[thread_position_in_grid]]) {
  if (g.x < t.get_width() && g.y < t.get_height()) o[g.y * t.get_width() + g.x] = t.read(g);
}
