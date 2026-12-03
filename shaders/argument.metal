#include <metal_stdlib>
using namespace metal;
struct Args { device const uint* input [[id(0)]]; device uint* output [[id(1)]]; texture2d<float> tex [[id(2)]]; sampler samp [[id(3)]]; };
kernel void argumentOracle(constant Args& a [[buffer(0)]],uint i [[thread_position_in_grid]]) { float x=a.tex.sample(a.samp,float2(0.5),level(0)).r; a.output[i]=a.input[i]*3+uint(round(x*255)); }
