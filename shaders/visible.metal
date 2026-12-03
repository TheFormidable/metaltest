#include <metal_stdlib>
using namespace metal;

// funciones visibles llamadas por una tabla (punteros a función)
[[visible]] float visDouble(float x) { return x * 2.0f; }
[[visible]] float visSquarePlusOne(float x) { return x * x + 1.0f; }

kernel void visibleCaller(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                          visible_function_table<float(float)> table [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  out[i] = table[i % 2u](in[i]);
}
