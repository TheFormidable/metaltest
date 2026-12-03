#include <metal_stdlib>
using namespace metal;
struct S { uint a,b,c,d; };
kernel void integerOracle(device const uint* in [[buffer(0)]],device uint* out [[buffer(1)]],uint i [[thread_position_in_grid]]) { uint x=in[i],a=x^0x9e3779b9u,b=x+17; for(uint j=0;j<13;j++){if((a>>j)&1u){uint t=a;a=b^((a<<5)|(a>>27));b=t+3*j;}else{a=a*1664525u+1013904223u;b^=a>>7;}} out[i]=a^b; }
kernel void floatOracle(device const float* in [[buffer(0)]],device float* out [[buffer(1)]],uint i [[thread_position_in_grid]]) { float x=in[i]; float3 a=float3(x,2*x,-x),b=float3(0.25,0.5,0.125); float3x3 m=float3x3(float3(1,2,0),float3(0,1,1),float3(2,0,1)); float3 z=m*a; half h=half(x*0.5); out[i]=dot(z,b)+float(h)+sqrt(x*x+1.0); }
kernel void groupOracle(device uint* out [[buffer(0)]],uint tid [[thread_index_in_threadgroup]],uint gid [[threadgroup_position_in_grid]]) { threadgroup uint v[64]; v[tid]=tid+gid; threadgroup_barrier(mem_flags::mem_threadgroup); for(uint stride=32;stride>0;stride>>=1){if(tid<stride)v[tid]+=v[tid+stride];threadgroup_barrier(mem_flags::mem_threadgroup);} if(tid==0)out[gid]=v[0]; }
kernel void atomicOracle(device atomic_uint* out [[buffer(0)]],uint i [[thread_position_in_grid]]) { atomic_fetch_add_explicit(out+(i%8),i%17+1,memory_order_relaxed); }
kernel void textureWrite(texture2d<uint,access::write> t [[texture(0)]],uint2 p [[thread_position_in_grid]]) { if(any(p>=uint2(t.get_width(),t.get_height())))return; t.write(uint4(p.x+17*p.y,0,0,0),p); }
kernel void textureRead(texture2d<uint,access::read> t [[texture(0)]],device uint* out [[buffer(0)]],uint2 p [[thread_position_in_grid]]) { if(any(p>=uint2(t.get_width(),t.get_height())))return;out[p.y*t.get_width()+p.x]=t.read(p).r; }
struct V {float4 pos [[position]];};
vertex V testVert(uint id [[vertex_id]],constant float& z [[buffer(0)]]) { float2 p=float2(float((id<<1)&2),float(id&2));return {float4(p*2-1,z,1)}; }
fragment float4 testFrag(constant float4& color [[buffer(0)]]) { return color; }
kernel void makeIndirect(device uint* a [[buffer(0)]],uint i [[thread_position_in_grid]]) { if(i==0){a[0]=3;a[1]=1;a[2]=0;a[3]=0;} }
kernel void arrayMipOracle(texture2d_array<float> t [[texture(0)]],device uint* out [[buffer(0)]],uint i [[thread_position_in_grid]]) { constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::nearest); float4 v=t.sample(s,float2(0.37,0.63),(i/4)%2,level(float(i%4))); out[i]=uint(round(v.r*255)); }
