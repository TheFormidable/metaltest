#include <metal_stdlib>
using namespace metal;
constant uint multiplier [[function_constant(0)]];
kernel void specialize(device uint* out [[buffer(0)]],uint i [[thread_position_in_grid]]) {out[i]=i*multiplier+11;}
