// Pruebas de la parte de C++ puro (estadística y lectura del log del driver). Se compilan en cualquier sistema:
//   c++ -std=c++17 -O1 -I src tools/test_host.cpp -o /tmp/test_host && /tmp/test_host
#include <cassert>
#include <cstdio>
#include "stats.h"
#include "driver_log.h"

static int fails = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      fprintf(stderr, "FALLO %s:%d: %s\n", __FILE__, __LINE__, #c); \
      fails++;                                                      \
    }                                                               \
  } while (0)
static bool near(double a, double b, double t = 1e-9) { return std::fabs(a - b) <= t; }

int main() {
  // percentiles tipo 7 (los de numpy)
  std::vector<double> v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  CHECK(near(mt::percentile_sorted(v, 0.5), 5.5));
  CHECK(near(mt::percentile_sorted(v, 0.9), 9.1));
  CHECK(near(mt::percentile_sorted(v, 0.99), 9.91));
  // 1 % low real: media del 1 % más lento
  std::vector<double> f(1000, 10.0);
  for (int i = 0; i < 10; i++) f[size_t(i * 97)] = 50.0;
  mt::Summary s = mt::summarize(f, 3);
  CHECK(s.n == 1000 && near(s.p50, 10) && near(s.low1_mean, 50) && s.over2x == 10 && s.over3x == 10);
  CHECK(s.ci95_median_lo <= 10 && s.ci95_median_hi >= 10);
  CHECK(near(s.mean, 10.4));
  // determinista con la misma semilla
  mt::Summary s2 = mt::summarize(f, 3);
  CHECK(s.ci95_mean_lo == s2.ci95_mean_lo && s.ci95_mean_hi == s2.ci95_mean_hi);
  // NaN fuera
  mt::Summary sn = mt::summarize({1.0, NAN, 3.0});
  CHECK(sn.n == 2 && near(sn.mean, 2));
  // histograma: 16.7 ms cae en el corte de 16.7
  mt::Summary sh = mt::summarize({16.7, 0.4, 200});
  size_t total = 0;
  for (size_t c : sh.hist) total += c;
  CHECK(total == 3 && sh.hist.front() == 1 && sh.hist.back() == 1);
  CHECK(near(mt::t95(4), 2.776));

  // log del driver
  mt::DriverLog d;
  mt::driver_log_line(d, "compute and render pipelines: AIR to NIR ON in MetalTest (NVMTL_AIR_NIR)");
  mt::driver_log_line(d, "air-nir: kernel integerOracle: AIR to NIR (3.25 ms, translated)");
  mt::driver_log_line(d, "air-nir: kernel microTg (threadgroup-memory variant): AIR to NIR (0.80 ms, its NIR from the shader cache)");
  mt::driver_log_line(d, "air-nir: kernel bigGrid stays on the SPIR-V road: uses something not handled yet");
  mt::driver_log_line(d, "air-nir: pipeline stageInVert / stageInFrag: AIR to NIR (5.00 ms, translated)");
  mt::driver_log_line(d, "air-nir: pipeline tessVert / tessFrag stays on the SPIR-V road: vertex tessVert: post-tessellation vertex");
  mt::driver_log_line(d, "air-nir: fragment compositeFrag is made with the translator: reflection");
  mt::driver_log_line(d, "compute roads in MetalTest: AIR to NIR 40 pipeline(s) and 2 variant(s), SPIR-V 3 pipeline(s) and 0 variant(s); 1 took");
  mt::driver_log_line(d, "render roads in MetalTest: AIR to NIR 20 pipeline(s), SPIR-V 1 pipeline(s); 1 took the SPIR-V road after");
  mt::driver_log_line(d, "channel 3 FAILED to recover");
  CHECK(d.road_on == 1);
  CHECK(d.functions["integerOracle"].road == "air_nir" && near(d.functions["integerOracle"].ms, 3.25) && !d.functions["integerOracle"].from_cache);
  CHECK(d.functions["microTg"].road == "air_nir" && d.functions["microTg"].from_cache);
  CHECK(d.functions["bigGrid"].road == "spirv" && d.functions["bigGrid"].reason == "uses something not handled yet");
  CHECK(d.functions["stageInVert"].road == "air_nir" && d.functions["stageInFrag"].road == "air_nir");
  CHECK(d.functions["tessVert"].road == "spirv" && d.functions["tessFrag"].road == "");  // solo la etapa nombrada
  CHECK(d.functions["compositeFrag"].translator_reflection);
  CHECK(d.compute_air == 40 && d.compute_air_var == 2 && d.compute_spv == 3 && d.compute_refused == 1);
  CHECK(d.render_air == 20 && d.render_spv == 1 && d.render_refused == 1);
  CHECK(d.warnings.size() == 1);

  // filtrado por pid y tiempos por dispatch
  const char *lp = "/tmp/ma_test_driver.log", *tp = "/tmp/ma_test_disptime.log";
  FILE *fl = fopen(lp, "w");
  fprintf(fl, "pid 11 NVMTL: air-nir: kernel a: AIR to NIR (1.0 ms, translated)\n");
  fprintf(fl, "pid 12 NVMTL: air-nir: kernel b: AIR to NIR (1.0 ms, translated)\n");
  fclose(fl);
  mt::DriverLog r = mt::read_driver_log(lp, 11);
  CHECK(r.found && r.lines == 1 && r.functions.count("a") && !r.functions.count("b"));
  FILE *ft = fopen(tp, "w");
  fprintf(ft, "cb 1 d 0 microNop threads 64x1x1 tg 64x1x1 gpu_us 3.5 gap_us 0.1\n");
  fprintf(ft, "cb 2 d 0 microNop threads 64x1x1 tg 64x1x1 gpu_us 4.5 gap_us 0.2\n");
  fclose(ft);
  auto dt = mt::read_dispatch_times(tp);
  CHECK(dt["microNop"].count == 2 && near(dt["microNop"].gpu_us[1], 4.5));
  // rechazos por capacidad de NVGMetal: el motivo tal cual, solo los del pid y solo desde el offset de la prueba
  mt::DriverRefusal rf;
  CHECK(mt::driver_refusal_line("nvg-core: UNSUPPORTED (newTextureWithDescriptor:): ASTC: the GPU has no ASTC decoder "
                                "(textureCompressionASTC_LDR = 0); not emulated, decision of 2026-12-04; use BC1-BC7",
                                rf) &&
        rf.selector == "newTextureWithDescriptor:" &&
        rf.reason == "ASTC: the GPU has no ASTC decoder (textureCompressionASTC_LDR = 0); not emulated, decision of 2026-12-04; use BC1-BC7");
  CHECK(!mt::driver_refusal_line("nvg-core: UNSUPPORTED newTextureWithDescriptor: sin paréntesis", rf));
  CHECK(!mt::driver_refusal_line("nvg-core: UNSUPPORTED (x): ", rf));
  mt::DriverLog dr;
  mt::driver_log_line(dr, "nvg-core: UNSUPPORTED (renderCommandEncoderWithDescriptor:): imageblocks need tile memory");
  CHECK(dr.nvg_unsupported == 1 && dr.warnings.empty());
  fl = fopen(lp, "w");
  fprintf(fl, "pid 11 NVMTL: nvg-core: UNSUPPORTED (newTextureWithDescriptor:): antes de la prueba\n");
  fclose(fl);
  long mark = 0;
  {
    FILE *fm = fopen(lp, "r");
    fseek(fm, 0, SEEK_END);
    mark = ftell(fm);
    fclose(fm);
  }
  fl = fopen(lp, "a");
  fprintf(fl, "pid 12 NVMTL: nvg-core: UNSUPPORTED (newTextureWithDescriptor:): otro proceso\n");
  fprintf(fl, "pid 11 NVMTL: nvg-core: UNSUPPORTED (newTextureWithDescriptor:): MTLStorageModeMemoryless: needs tile memory, "
              "which this GPU does not have\n");
  fprintf(fl, "pid 11 NVMTL: air-nir: kernel c: AIR to NIR (1.0 ms, translated)\n");
  fclose(fl);
  bool lfound = false;
  auto rs = mt::read_driver_refusals(lp, 11, mark, &lfound);
  CHECK(lfound && rs.size() == 1 && rs[0].reason == "MTLStorageModeMemoryless: needs tile memory, which this GPU does not have");
  CHECK(mt::read_driver_refusals(lp, 11, 0).size() == 2);
  mt::read_driver_refusals("/nonexistent/metaltest.log", 11, 0, &lfound);
  CHECK(!lfound);
  remove(lp);
  remove(tp);
  printf(fails ? "%d FALLOS\n" : "todo bien\n", fails);
  return fails ? 1 : 0;
}
