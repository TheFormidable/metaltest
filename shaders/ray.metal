#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;
kernel void rayOracle(primitive_acceleration_structure accel [[buffer(0)]],device uint* out [[buffer(1)]],uint i [[thread_position_in_grid]]) { ray r; r.origin=float3(i%2?3.0:0.0,0,1);r.direction=float3(0,0,-1);r.min_distance=0.001;r.max_distance=10;intersector<triangle_data> isect;isect.assume_geometry_type(geometry_type::triangle); auto hit=isect.intersect(r,accel);out[i]=(hit.type==intersection_type::triangle && abs(hit.distance-1.0)<0.001)?1:0; }
