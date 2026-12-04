// MetalTest - lectura del log del plugin NullMoth (C++ puro; tools/test_host.cpp lo prueba en Linux)
//
// Con NVMTL_PROCESS_ENV=1 y NVMTL_LOG_PATH, el plugin de release escribe "pid <pid> NVMTL: <texto>" y, por cada función,
// la primera vez, qué camino tomó (plugin/NVMTLAirNir.m de la 3.0.51):
//   air-nir: kernel F[ (threadgroup-memory variant)]: AIR to NIR (X ms, its NIR from the shader cache|translated)
//   air-nir: kernel F[ (variant)] stays on the SPIR-V road: RAZÓN
//   air-nir: pipeline V / F: AIR to NIR (X ms, both stages' NIR from the shader cache|translated)
//   air-nir: pipeline V / F stays on the SPIR-V road: RAZÓN
//   SPIR-V road in PROCESO: ETAPA F: RAZÓN
//   air-nir: ETAPA F is made with the translator: RAZÓN
//   air-nir: ETAPA F translated to SPIR-V now (X ms): RAZÓN
//   compute and render pipelines: AIR to NIR ON|off in PROCESO (...)
//   compute roads in P: AIR to NIR a pipeline(s) and b variant(s), SPIR-V c pipeline(s) and d variant(s); e took ...
//   render roads in P: AIR to NIR a pipeline(s), SPIR-V b pipeline(s); c took ...
// Backend propietario de NVIDIA (xnu-nvg, Stage 145; NVMTL_BACKEND=nvidia-proprietary):
//   backend nvidia-proprietary: kernel F: SPIR-V (provisional) -> NVIDIA compiler (N B, X ms)
//   backend nvidia-proprietary: pipeline V / F: SPIR-V (provisional) -> NVIDIA compiler (N+M B)
//   backend nvidia-proprietary: function F linked into K: SPIR-V (provisional) -> NVIDIA compiler
//   vk: backend nvidia-proprietary REFUSED - ... (no Vulkan device, no fallback)
// NVGMetal (nvg-core, metal/core/nvg_rules.c de xnu-nvg) rechaza lo que la GPU no tiene devolviendo nil y escribiendo
// una línea por rechazo, con el motivo exacto del veredicto de nvg_check:
//   nvg-core: UNSUPPORTED (SELECTOR): MOTIVO      p. ej. "nvg-core: UNSUPPORTED (newTextureWithDescriptor:): ASTC: ..."
// Con NVMTL_DISPATCH_TIME=1 escribe $TMPDIR/nvmtl-disptime-<pid>.log:
//   cb N d I NOMBRE threads AxBxC tg DxExF gpu_us X gap_us Y
#pragma once
#include <cstdio>
#include <cstdlib>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace mt {

struct FunctionRoute {
  std::string road;         // "air_nir", "spirv" (NVK), "nvidia_spirv" (backend propietario) o "" (sin línea)
  double ms = -1;           // tiempo que el plugin dio al camino AIR a NIR
  bool from_cache = false;  // su NIR salió de la caché de shaders
  std::string reason;       // por qué fue a SPIR-V
  bool spirv_late = false;  // su SPIR-V se hizo después de que el camino lo tomara (reflexión, enlace...)
  bool translator_reflection = false;  // "is made with the translator"
};

// Un rechazo por capacidad de NVGMetal: el selector que devolvió nil y el motivo tal cual
struct DriverRefusal {
  std::string selector;
  std::string reason;
};

inline bool driver_refusal_line(const std::string &t, DriverRefusal &r) {
  static const std::regex re(R"(^nvg-core: UNSUPPORTED \(([^)]+)\): (.+)$)");
  std::smatch m;
  if (!std::regex_match(t, m, re)) return false;
  r.selector = m[1];
  r.reason = m[2];
  return true;
}

struct DriverLog {
  bool found = false;
  int road_on = -1;  // 1 ON, 0 off, -1 sin línea
  std::string road_line;
  std::map<std::string, FunctionRoute> functions;  // por nombre de función MSL
  std::map<std::string, FunctionRoute> pipelines;  // "V / F"
  long compute_air = -1, compute_air_var = -1, compute_spv = -1, compute_spv_var = -1, compute_refused = -1;
  long render_air = -1, render_spv = -1, render_refused = -1;
  std::vector<std::string> warnings;  // líneas con fault / Xid / timed out / lost / FAILED (hasta 200)
  long proprietary_kernels = 0, proprietary_pipelines = 0;
  std::string proprietary_refused;     // la primera línea "vk: backend ... REFUSED"
  long nvg_unsupported = 0;            // líneas "nvg-core: UNSUPPORTED (...)" (rechazos por capacidad)
  size_t lines = 0;
};

inline std::string trim(const std::string &s) {
  size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// Aplica una línea (ya sin "pid N NVMTL: ") al resultado
inline void driver_log_line(DriverLog &d, const std::string &t) {
  static const std::regex kAir(R"(^air-nir: kernel (\S+)( \(threadgroup-memory variant\))?: AIR to NIR \(([0-9.]+) ms, (.*)\)$)");
  static const std::regex kSpv(R"(^air-nir: kernel (\S+)( \(variant\))? stays on the SPIR-V road: (.*)$)");
  static const std::regex pAir(R"(^air-nir: pipeline (\S+) / (\S+): AIR to NIR \(([0-9.]+) ms, (.*)\)$)");
  static const std::regex pSpv(R"(^air-nir: pipeline (\S+) / (\S+) stays on the SPIR-V road: (.*)$)");
  static const std::regex road(R"(^SPIR-V road in .+?: (kernel variant|[a-z]+) (\S+(?: / \S+)?): (.*)$)");
  static const std::regex trans(R"(^air-nir: (\S+) (\S+) is made with the translator: (.*)$)");
  static const std::regex late(R"(^air-nir: (\S+) (\S+) translated to SPIR-V now \(([0-9.]+) ms\): (.*)$)");
  static const std::regex on(R"(^compute and render pipelines: AIR to NIR (ON|off) in )");
  static const std::regex croads(R"(^compute roads in .+?: AIR to NIR (\d+) pipeline\(s\) and (\d+) variant\(s\), SPIR-V (\d+) pipeline\(s\) and (\d+) variant\(s\); (\d+) took)");
  static const std::regex rroads(R"(^render roads in .+?: AIR to NIR (\d+) pipeline\(s\), SPIR-V (\d+) pipeline\(s\); (\d+) took)");
  static const std::regex nvK(R"(^backend nvidia-proprietary: kernel (\S+): SPIR-V \(provisional\) -> NVIDIA compiler \(([0-9]+) B, ([0-9.]+) ms\)$)");
  static const std::regex nvP(R"(^backend nvidia-proprietary: pipeline (\S+) / (\S+): SPIR-V \(provisional\) -> NVIDIA compiler \(([0-9]+)\+([0-9]+) B\)$)");
  static const std::regex nvRef(R"(^vk: backend .*REFUSED)");
  static const std::regex nvL(R"(^backend nvidia-proprietary: function (\S+) linked into (\S+): SPIR-V \(provisional\) -> NVIDIA compiler$)");
  static const std::regex warn(R"((fault|Xid|timed out|lost|FAILED|refused|gave up))", std::regex::icase);
  std::smatch m;
  d.lines++;
  auto air = [&](const std::string &f, double ms, const std::string &how) {
    auto &r = d.functions[f];
    if (r.road != "spirv" && r.road != "nvidia_spirv") r.road = "air_nir";
    if (r.ms < 0) r.ms = ms;
    r.from_cache = how.find("cache") != std::string::npos;
  };
  auto spv = [&](const std::string &f, const std::string &why) {
    auto &r = d.functions[f];
    if (r.road != "nvidia_spirv") r.road = "spirv";
    if (r.reason.empty()) r.reason = why;
  };
  auto nv = [&](const std::string &f, double ms) {
    auto &r = d.functions[f];
    r.road = "nvidia_spirv";
    if (r.ms < 0) r.ms = ms;
  };
  DriverRefusal refusal;
  if (driver_refusal_line(t, refusal)) {
    d.nvg_unsupported++;
  } else if (std::regex_search(t, m, nvK)) {
    d.proprietary_kernels++;
    nv(m[1], atof(m[3].str().c_str()));
  } else if (std::regex_search(t, m, nvP)) {
    d.proprietary_pipelines++;
    d.pipelines[m[1].str() + " / " + m[2].str()].road = "nvidia_spirv";
    nv(m[1], -1);
    if (m[2] != "-") nv(m[2], -1);
  } else if (std::regex_search(t, m, nvL)) {
    nv(m[1], -1);
  } else if (std::regex_search(t, m, nvRef)) {
    if (d.proprietary_refused.empty()) d.proprietary_refused = t;
  } else if (std::regex_search(t, m, kAir)) {
    air(m[1], atof(m[3].str().c_str()), m[4]);
  } else if (std::regex_search(t, m, kSpv)) {
    spv(m[1], m[3]);
  } else if (std::regex_search(t, m, pAir)) {
    const std::string key = m[1].str() + " / " + m[2].str();
    auto &p = d.pipelines[key];
    p.road = "air_nir"; p.ms = atof(m[3].str().c_str()); p.from_cache = m[4].str().find("cache") != std::string::npos;
    air(m[1], p.ms, m[4]);
    if (m[2] != "-") air(m[2], p.ms, m[4]);
  } else if (std::regex_search(t, m, pSpv)) {
    const std::string key = m[1].str() + " / " + m[2].str();
    auto &p = d.pipelines[key];
    p.road = "spirv"; p.reason = m[3];
    // la razón dice qué etapa: "vertex f: ..." o "fragment f: ..."; sin ella, las dos
    const std::string why = m[3];
    const std::string v = m[1], f = m[2];
    if (why.rfind("vertex " + v + ":", 0) == 0) spv(v, why);
    else if (f != "-" && why.rfind("fragment " + f + ":", 0) == 0) spv(f, why);
    else { spv(v, why); if (f != "-") spv(f, why); }
  } else if (std::regex_search(t, m, road)) {
    const std::string what = m[1], name = m[2], why = m[3];
    if (why.rfind("its SPIR-V made after the road took it", 0) == 0) d.functions[name].spirv_late = true;
    else if (what == "pipeline") d.pipelines[name].road = "spirv";
    else spv(name, why);
  } else if (std::regex_search(t, m, late)) {
    d.functions[m[2]].spirv_late = true;
  } else if (std::regex_search(t, m, trans)) {
    d.functions[m[2]].translator_reflection = true;
  } else if (std::regex_search(t, m, on)) {
    d.road_on = m[1] == "ON" ? 1 : 0;
    d.road_line = t;
  } else if (std::regex_search(t, m, croads)) {
    d.compute_air = atol(m[1].str().c_str()); d.compute_air_var = atol(m[2].str().c_str());
    d.compute_spv = atol(m[3].str().c_str()); d.compute_spv_var = atol(m[4].str().c_str());
    d.compute_refused = atol(m[5].str().c_str());
  } else if (std::regex_search(t, m, rroads)) {
    d.render_air = atol(m[1].str().c_str()); d.render_spv = atol(m[2].str().c_str()); d.render_refused = atol(m[3].str().c_str());
  }
  if (d.warnings.size() < 200 && std::regex_search(t, m, warn)) d.warnings.push_back(t.size() > 400 ? t.substr(0, 400) : t);
}

// Lee el log entero y se queda con las líneas de este pid
inline DriverLog read_driver_log(const std::string &path, long pid) {
  DriverLog d;
  FILE *f = fopen(path.c_str(), "r");
  if (!f) return d;
  d.found = true;
  const std::string prefix = "pid " + std::to_string(pid) + " NVMTL: ";
  std::string line;
  char buf[4096];
  while (fgets(buf, sizeof buf, f)) {
    line += buf;
    if (line.empty() || line.back() != '\n') {
      if (!feof(f)) continue;
    }
    if (line.rfind(prefix, 0) == 0) driver_log_line(d, trim(line.substr(prefix.size())));
    line.clear();
  }
  fclose(f);
  return d;
}

// Rechazos de NVGMetal que escribió el proceso pid a partir del byte offset del log (lo que ha provocado una prueba;
// offset es el tamaño del log al empezarla). found queda a false si el log no se puede abrir.
inline std::vector<DriverRefusal> read_driver_refusals(const std::string &path, long pid, long offset, bool *found = nullptr) {
  std::vector<DriverRefusal> out;
  FILE *f = fopen(path.c_str(), "r");
  if (found) *found = f != nullptr;
  if (!f) return out;
  if (offset > 0 && fseek(f, offset, SEEK_SET) != 0) {
    fclose(f);
    return out;
  }
  const std::string prefix = "pid " + std::to_string(pid) + " NVMTL: ";
  std::string line;
  char buf[4096];
  while (fgets(buf, sizeof buf, f)) {
    line += buf;
    if (line.empty() || line.back() != '\n') {
      if (!feof(f)) continue;
    }
    DriverRefusal r;
    if (line.rfind(prefix, 0) == 0 && driver_refusal_line(trim(line.substr(prefix.size())), r)) out.push_back(r);
    line.clear();
  }
  fclose(f);
  return out;
}

struct DispatchTime {
  size_t count = 0;
  std::vector<double> gpu_us;
};

// $TMPDIR/nvmtl-disptime-<pid>.log: tiempos de GPU por dispatch medidos por el propio plugin (timestamps de Vulkan)
inline std::map<std::string, DispatchTime> read_dispatch_times(const std::string &path) {
  std::map<std::string, DispatchTime> out;
  FILE *f = fopen(path.c_str(), "r");
  if (!f) return out;
  char buf[1024], name[256];
  unsigned long long cb;
  unsigned d, t0, t1, t2, l0, l1, l2;
  double us, gap;
  while (fgets(buf, sizeof buf, f)) {
    if (sscanf(buf, "cb %llu d %u %255s threads %ux%ux%u tg %ux%ux%u gpu_us %lf gap_us %lf", &cb, &d, name, &t0, &t1, &t2, &l0, &l1,
               &l2, &us, &gap) == 11) {
      auto &e = out[name];
      e.count++;
      e.gpu_us.push_back(us);
    }
  }
  fclose(f);
  return out;
}

}  // namespace mt
