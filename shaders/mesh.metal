#include <metal_stdlib>
using namespace metal;
struct MV { float4 position [[position]]; float4 color; };
using Mesh = metal::mesh<MV,void,3,1,metal::topology::triangle>;
[[mesh]] void meshTriangle(Mesh m,uint tid [[thread_index_in_threadgroup]]) { if(tid==0){MV a={float4(-1,-1,0,1),float4(0,1,0,1)},b={float4(3,-1,0,1),float4(0,1,0,1)},c={float4(-1,3,0,1),float4(0,1,0,1)};m.set_vertex(0,a);m.set_vertex(1,b);m.set_vertex(2,c);m.set_index(0,0);m.set_index(1,1);m.set_index(2,2);m.set_primitive_count(1);} }
fragment float4 meshFrag(MV p [[stage_in]]) { return p.color; }
