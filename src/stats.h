// MetalTest - estadística de tiempos (C++ puro, se prueba también en Linux: tools/test_host.cpp)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mt {

// Percentil con interpolación lineal entre rangos (tipo 7 de Hyndman-Fan, el de numpy por defecto). v ordenado.
inline double percentile_sorted(const std::vector<double> &v, double q) {
  if (v.empty()) return NAN;
  if (q <= 0) return v.front();
  if (q >= 1) return v.back();
  const double pos = q * double(v.size() - 1);
  const size_t lo = size_t(std::floor(pos)), hi = std::min(lo + 1, v.size() - 1);
  const double f = pos - double(lo);
  return v[lo] + (v[hi] - v[lo]) * f;
}

// Generador determinista (xorshift64*) para el bootstrap: dos ejecuciones iguales dan el mismo intervalo
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 2685821657736338717ull;
  }
  size_t below(size_t n) { return size_t(next() % n); }
};

struct Summary {
  size_t n = 0;
  double mean = NAN, stdev = NAN, cv = NAN, min = NAN, max = NAN;
  double p50 = NAN, p90 = NAN, p95 = NAN, p99 = NAN, p999 = NAN;
  double low1_mean = NAN;   // media del 1 % más lento (no 1000/P99): "1 % low" real
  double low01_mean = NAN;  // media del 0,1 % más lento
  double ci95_median_lo = NAN, ci95_median_hi = NAN, ci95_mean_lo = NAN, ci95_mean_hi = NAN;
  size_t over2x = 0, over3x = 0;  // tirones: muestras por encima de 2x y 3x la mediana
  std::vector<size_t> hist;      // conteo por los cortes de hist_edges()
};

// Cortes del histograma en ms: pensados para tiempos de fotograma (0,5 ms .. 100 ms y más)
inline const std::vector<double> &hist_edges() {
  static const std::vector<double> e = {0.5, 1, 2, 4, 6.94, 8.33, 11.1, 16.7, 25, 33.3, 50, 100};
  return e;
}

// Media del peor `frac` de las muestras (por arriba: la cola lenta); al menos una muestra
inline double tail_mean_sorted(const std::vector<double> &v, double frac) {
  if (v.empty()) return NAN;
  size_t k = size_t(std::ceil(frac * double(v.size())));
  k = std::max<size_t>(1, std::min(k, v.size()));
  double s = 0;
  for (size_t i = v.size() - k; i < v.size(); i++) s += v[i];
  return s / double(k);
}

// Intervalo bootstrap del 95 % de la mediana y de la media. Las muestras de fotogramas están autocorrelacionadas: este
// intervalo es optimista; el honesto es el de varias ejecuciones (compare.py, --repeat).
inline void bootstrap_ci(const std::vector<double> &v, uint64_t seed, int reps, Summary &s) {
  if (v.size() < 2 || reps < 20) return;
  Rng r(seed);
  std::vector<double> med(reps), mean(reps), tmp(v.size());
  for (int k = 0; k < reps; k++) {
    double sum = 0;
    for (size_t i = 0; i < v.size(); i++) { tmp[i] = v[r.below(v.size())]; sum += tmp[i]; }
    mean[k] = sum / double(v.size());
    std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
    med[k] = tmp[tmp.size() / 2];
  }
  std::sort(med.begin(), med.end());
  std::sort(mean.begin(), mean.end());
  s.ci95_median_lo = percentile_sorted(med, 0.025);
  s.ci95_median_hi = percentile_sorted(med, 0.975);
  s.ci95_mean_lo = percentile_sorted(mean, 0.025);
  s.ci95_mean_hi = percentile_sorted(mean, 0.975);
}

inline Summary summarize(std::vector<double> v, uint64_t seed = 1, int bootstrap_reps = 400) {
  Summary s;
  v.erase(std::remove_if(v.begin(), v.end(), [](double x) { return !std::isfinite(x); }), v.end());
  s.n = v.size();
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / double(v.size());
  double ss = 0;
  for (double x : v) ss += (x - s.mean) * (x - s.mean);
  s.stdev = v.size() > 1 ? std::sqrt(ss / double(v.size() - 1)) : 0;
  s.cv = s.mean != 0 ? s.stdev / s.mean : NAN;
  s.min = v.front();
  s.max = v.back();
  s.p50 = percentile_sorted(v, 0.5);
  s.p90 = percentile_sorted(v, 0.9);
  s.p95 = percentile_sorted(v, 0.95);
  s.p99 = percentile_sorted(v, 0.99);
  s.p999 = percentile_sorted(v, 0.999);
  s.low1_mean = tail_mean_sorted(v, 0.01);
  s.low01_mean = tail_mean_sorted(v, 0.001);
  for (double x : v) {
    if (x > 2 * s.p50) s.over2x++;
    if (x > 3 * s.p50) s.over3x++;
  }
  const auto &e = hist_edges();
  s.hist.assign(e.size() + 1, 0);
  for (double x : v) s.hist[size_t(std::upper_bound(e.begin(), e.end(), x) - e.begin())]++;
  // el bootstrap sobre muchas muestras se reduce a 100.000 tomadas a paso fijo: mismo resultado práctico, acotado
  if (v.size() > 100000) {
    std::vector<double> w;
    const double step = double(v.size()) / 100000.0;
    for (size_t i = 0; i < 100000; i++) w.push_back(v[size_t(double(i) * step)]);
    bootstrap_ci(w, seed, bootstrap_reps, s);
  } else
    bootstrap_ci(v, seed, bootstrap_reps, s);
  return s;
}

// t de Student de dos colas al 95 % para gl grados de libertad (tabla corta + aproximación): para el IC entre ejecuciones
inline double t95(double df) {
  static const double t[] = {0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
                             2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086};
  if (!(df >= 1)) return NAN;
  if (df <= 20) return t[int(std::floor(df))];
  return 1.96 + 2.4 / df;  // suficiente para df > 20
}

}  // namespace mt
