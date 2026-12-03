#include <metal_stdlib>
using namespace metal;

// Precisión de la biblioteca matemática (fast math apagado en build.sh). Una entrada por hilo, MATH_K resultados.
// Orden de las salidas = tabla kMath de src/tests_more.mm
#define MATH_K 23
kernel void mathOracle(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float x = in[i];
  float p = fabs(x) * 0.5f + 0.01f;
  device float *o = out + i * MATH_K;
  o[0] = sin(x);
  o[1] = cos(x);
  o[2] = tan(x * 0.15f);
  o[3] = exp(x);
  o[4] = exp2(x);
  o[5] = log(p);
  o[6] = log2(p);
  o[7] = pow(p, 2.5f);
  o[8] = sqrt(p);
  o[9] = rsqrt(p);
  o[10] = atan2(x, p);
  o[11] = fma(x, 1.5f, -0.25f);
  o[12] = fmod(x, 1.75f);
  o[13] = floor(x * 1.3f);
  o[14] = round(x * 3.3f);
  o[15] = trunc(x * 2.2f);
  o[16] = fract(x);
  o[17] = asin(x * 0.099f);
  o[18] = tanh(x * 0.3f);
  o[19] = x / p;
  o[20] = fast::sin(x);
  o[21] = fast::exp(x * 0.5f);
  o[22] = fast::pow(p, 1.5f);
}

// half: conversión con redondeo al par más cercano, producto y suma en half
kernel void halfOracle(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float x = in[i];
  half h = half(x);
  half a = half(x * 0.25f);
  half b = half(1.5f);
  out[i * 3 + 0] = float(h);
  out[i * 3 + 1] = float(a * b);
  out[i * 3 + 2] = float(a + h);
}

// Enteros de 32 bits: biblioteca de enteros de Metal. Orden = refInt32 en src/tests_more.mm
kernel void int32Oracle(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  uint x = in[i];
  uint y = in[(i * 7u + 3u) & 4095u] | 1u;
  int sx = as_type<int>(x);
  int sy = int((y >> 8) | 2u) * (((y & 2u) != 0u) ? -1 : 1);
  device uint *o = out + i * 16;
  o[0] = mulhi(x, y);
  o[1] = as_type<uint>(mulhi(sx, sy));
  o[2] = x / y;
  o[3] = x % y;
  o[4] = as_type<uint>(sx / sy);
  o[5] = as_type<uint>(sx % sy);
  o[6] = popcount(x);
  o[7] = clz(x);
  o[8] = ctz(x);
  o[9] = reverse_bits(x);
  o[10] = rotate(x, y & 31u);
  o[11] = extract_bits(x, y & 15u, 9u);
  o[12] = insert_bits(x, y, (y >> 4) & 15u, 7u);
  o[13] = absdiff(sx, sy);
  o[14] = addsat(x, y);
  o[15] = as_type<uint>(addsat(sx, sy));
}

// Enteros de 64 bits: producto, división, módulo, desplazamientos lógicos y aritméticos
kernel void int64Oracle(device const ulong *in [[buffer(0)]], device ulong *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  ulong x = in[i];
  ulong y = in[(i * 13u + 5u) & 1023u] | 1ul;
  long sx = as_type<long>(x);
  long sy = long((y >> 20) | 2ul) * (((y & 2ul) != 0ul) ? -1l : 1l);
  device ulong *o = out + i * 6;
  o[0] = x * y;
  o[1] = x / y;
  o[2] = x % y;
  o[3] = as_type<ulong>(sx / sy);
  o[4] = (x << (y & 63ul)) ^ (x >> ((y >> 6) & 63ul));
  o[5] = as_type<ulong>(sx >> (y & 63ul));
}
