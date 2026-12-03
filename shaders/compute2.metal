#include <metal_stdlib>
using namespace metal;

// Formas de dispatch: rejilla no uniforme (bordes parciales), 16 valores por hilo
kernel void dispatchShape(device uint *out [[buffer(0)]], constant uint3 &grid [[buffer(1)]],
                          uint3 g [[thread_position_in_grid]], uint3 tg [[threadgroup_position_in_grid]],
                          uint3 l [[thread_position_in_threadgroup]], uint3 ntg [[threads_per_threadgroup]],
                          uint li [[thread_index_in_threadgroup]], uint3 ngroups [[threadgroups_per_grid]]) {
  if (any(g >= grid)) return;
  uint id = (g.z * grid.y + g.y) * grid.x + g.x;
  device uint *o = out + id * 16;
  o[0] = g.x; o[1] = g.y; o[2] = g.z;
  o[3] = tg.x; o[4] = tg.y; o[5] = tg.z;
  o[6] = l.x; o[7] = l.y; o[8] = l.z;
  o[9] = ntg.x; o[10] = ntg.y; o[11] = ntg.z;
  o[12] = li;
  o[13] = ngroups.x; o[14] = ngroups.y; o[15] = ngroups.z;
}

// Más de 65535 grupos en y (el driver lo parte en trozos): una marca por grupo
kernel void bigGrid(device uint *out [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  if (l == 0u) out[tg.y * 2u + tg.x] = tg.y * 2u + tg.x + 1u;
}

// dispatch indirecto: un kernel escribe los argumentos, otro se lanza con ellos
kernel void makeDispatchArgs(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i == 0u) { a[0] = 5u; a[1] = 3u; a[2] = 2u; }
}
kernel void indirectTarget(device atomic_uint *c [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]], uint3 n [[threadgroups_per_grid]]) {
  atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
  if (all(tg == uint3(0u))) atomic_store_explicit(c + 1, n.x * 10000u + n.y * 100u + n.z, memory_order_relaxed);
}

// Peligros sin seguimiento: el segundo dispatch lee lo que escribieron otros hilos del primero
kernel void hazardWrite(device uint *a [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  a[i] = i * k + 1u;
}
kernel void hazardRead(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]], constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  b[i] = a[(i * 7919u) % n] + a[n - 1u - i];
}

// texture_buffer: escritura y lectura sobre un buffer con desplazamiento
kernel void texBufferWrite(texture_buffer<float, access::write> t [[texture(0)]], uint i [[thread_position_in_grid]]) {
  t.write(float4(float(i), float(i) * 2.0f, float(i) * 3.0f, 1.0f), i);
}
kernel void texBufferRead(texture_buffer<float, access::read> t [[texture(0)]], device float4 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  out[i] = t.read(i) + float4(0.5f);
}

// Lecturas con desplazamientos de 4 bytes (packed_float3, ushort2): la guarda de alineación del driver
kernel void packedReads(device const packed_float3 *p [[buffer(0)]], device const ushort2 *s [[buffer(1)]], device float *out [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  float3 v = float3(p[i]);
  out[i] = v.x + v.y * 2.0f + v.z * 4.0f + float(s[i].x) + float(s[i].y) * 0.5f;
}

// buffer gestionado (managed): la GPU lo cambia y la CPU lo vuelve a leer
kernel void incr(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  a[i] = a[i] * 2u + 1u;
}
