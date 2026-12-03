#include <metal_stdlib>
using namespace metal;
struct Params { uint width,height,steps,iterations; float time; uint objects, pad0,pad1; };
struct V { float4 pos [[position]]; float2 uv; };
vertex V fullscreen(uint id [[vertex_id]]) { float2 p=float2(float((id<<1)&2),float(id&2)); return {float4(p*2-1,0,1),p}; }
float bulb(float3 p,uint n) {
    float3 z=p; float dr=1,r=0;
    for(uint i=0;i<n;i++) { r=length(z); if(r>2.5) break; r=max(r,0.0001); float th=acos(clamp(z.z/r,-1.0,1.0)), ph=atan2(z.y,z.x); float r7=pow(r,7.0); dr=8.0*r7*dr+1.0; float zr=r7*r; th*=8; ph*=8; z=zr*float3(sin(th)*cos(ph),sin(th)*sin(ph),cos(th))+p; }
    return 0.5*log(max(r,0.0001))*r/max(dr,0.0001);
}
float field(float3 p,uint n) { return min(bulb(p,n),p.y+1.35); }
float3 normalAt(float3 p,uint n) { float e=0.0015; return normalize(float3(field(p+float3(e,0,0),n)-field(p-float3(e,0,0),n),field(p+float3(0,e,0),n)-field(p-float3(0,e,0),n),field(p+float3(0,0,e),n)-field(p-float3(0,0,e),n))+float3(1e-8)); }
struct MRT { half4 color [[color(0)]]; half4 aux [[color(1)]]; };
fragment MRT sceneFragment(V v [[stage_in]],constant Params& u [[buffer(0)]]) {
    float2 q=(v.uv*2-1)*float2(float(u.width)/float(u.height),1); float a=u.time*0.28; float3 ro=float3(3.7*sin(a),0.65+0.2*sin(a*2),3.7*cos(a)); float3 fw=normalize(-ro),rt=normalize(cross(fw,float3(0,1,0))),up=cross(rt,fw); float3 rd=normalize(fw+q.x*rt*0.78+q.y*up*0.78);
    float t=0, glow=0; bool hit=false; float3 p=ro;
    for(uint i=0;i<u.steps;i++){p=ro+rd*t; float d=field(p,u.iterations); glow+=exp(-abs(d)*18)*0.012; if(d<0.0015){hit=true;break;} t+=clamp(d*0.78,0.001,0.45); if(t>14)break;}
    float3 c=float3(0.018,0.032,0.08)+float3(0.04,0.10,0.19)*max(rd.y,0.0); float3 n=float3(0); float ao=1;
    if(hit){n=normalAt(p,u.iterations); float3 l=normalize(float3(-0.7,1,0.4)); float diff=max(dot(n,l),0.0), shadow=1, st=0.02; for(uint k=0;k<24;k++){float sd=field(p+n*0.004+l*st,u.iterations);shadow=min(shadow,12*max(sd,0.0)/st);st+=clamp(sd,0.015,0.3);if(st>4)break;} for(uint k=1;k<=4;k++){float h=0.035*k;ao-=max(h-field(p+n*h,u.iterations),0.0)*1.2;} ao=clamp(ao,0.15,1.0); float3 base=0.5+0.5*cos(float3(0.0,2.0,4.0)+length(p)*5.5+p.y*3.0); if(p.y<-1.34)base=float3(0.10,0.13,0.20)*(0.5+0.5*step(0.5,fract(p.x*2)+fract(p.z*2))); float spec=pow(max(dot(n,normalize(l-rd)),0.0),48.0); c=base*(0.18+1.6*diff*shadow)*ao+spec*1.8+float3(0.10,0.42,0.7)*pow(1-max(dot(n,-rd),0.0),3.0); c=mix(c,float3(0.035,0.05,0.1),1-exp(-t*0.045));}
    c+=float3(0.13,0.55,1.0)*glow; return {half4(half3(c),1),half4(half3(n*0.5+0.5),half(hit?clamp(t/14,0.0,1.0):1.0))};
}
struct Obj { float4 center; float4 tint; };
kernel void animate(device Obj* o [[buffer(0)]], constant Params& u [[buffer(1)]], uint i [[thread_position_in_grid]]) { if(i>=u.objects)return; float a=float(i)*2.399963+u.time*0.23; float r=1.45+float(i%19)*0.075; o[i].center=float4(cos(a)*r,sin(a*1.7)*0.9,sin(a)*r,0.025+float(i%7)*0.009); o[i].tint=float4(0.5+0.5*cos(a+float3(0,2,4)),1); }
struct G { float4 pos [[position]]; float3 n; float3 tint; };
vertex G geometry(uint vid [[vertex_id]],uint iid [[instance_id]],device const Obj* o [[buffer(0)]],constant Params& u [[buffer(1)]]) { const float3 verts[8]={float3(-1,-1,-1),float3(1,-1,-1),float3(1,1,-1),float3(-1,1,-1),float3(-1,-1,1),float3(1,-1,1),float3(1,1,1),float3(-1,1,1)}; const uint ix[36]={0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,3,7,6,3,6,2,0,4,7,0,7,3,1,2,6,1,6,5}; float3 p=verts[ix[vid%36]], n=normalize(p); float3 wp=o[iid].center.xyz+p*o[iid].center.w; float a=u.time*0.28; float3 ro=float3(3.7*sin(a),0.65+0.2*sin(a*2),3.7*cos(a)); float3 f=normalize(-ro),r=normalize(cross(f,float3(0,1,0))),up=cross(r,f),d=wp-ro; float z=dot(d,f); return {float4(dot(d,r)/(0.78*float(u.width)/float(u.height)),dot(d,up)/0.78, z-0.1,z),n,o[iid].tint.xyz}; }
fragment half4 geometryFrag(G g [[stage_in]]) { return half4(half3(g.tint*(0.25+max(dot(normalize(g.n),normalize(float3(-1,2,1))),0.0)*1.7)),1); }
kernel void bloom(texture2d<half,access::read> src [[texture(0)]],texture2d<half,access::write> dst [[texture(1)]],uint2 p [[thread_position_in_grid]]) { if(any(p>=uint2(dst.get_width(),dst.get_height())))return; uint2 b=p*2; half3 c=0; for(uint y=0;y<2;y++)for(uint x=0;x<2;x++)c+=max(src.read(min(b+uint2(x,y),uint2(src.get_width()-1,src.get_height()-1))).rgb-half3(0.65h),half3(0)); dst.write(half4(c*0.25h,1),p); }
fragment half4 composite(V v [[stage_in]],texture2d<half> hdr [[texture(0)]],texture2d<half> bright [[texture(1)]],texture2d<half> aux [[texture(2)]]) { constexpr sampler s(coord::normalized,address::clamp_to_edge,filter::linear); float2 uv=float2(v.uv.x,1-v.uv.y); float3 c=float3(hdr.sample(s,uv).rgb); float3 b=0; float2 dx=1.0/float2(bright.get_width(),bright.get_height()); for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++)b+=float3(bright.sample(s,uv+float2(x,y)*dx*1.5).rgb); c+=b*0.045; float fog=float(aux.sample(s,uv).a); c+=float3(0.012,0.019,0.035)*fog; c=c/(1+c); c=pow(max(c,0.0),float3(1.0/2.2)); return half4(half3(c),1); }
