// MetalTest - procedencia del backend propietario de NVIDIA (xnu-nvg, Stage 145). Incluido desde main.mm.
//
// Con --require-nvidia-proprietary MetalTest no cree a nadie: cada afirmación sobre qué ejecutó el trabajo se
// demuestra con algo que el proceso puede leer por sí mismo:
//   - el informe del plugin (nvmtl_backend_report_v1, exportado por el NVMTLDriver que hizo el MTLDevice): backend
//     pedido y listo, driverID de Vulkan, UUIDs, dueño (módulo ELF + offset) de vkCreate*Pipelines / vkQueueSubmit,
//     contadores de pipelines, submits, módulos SPIR-V, peticiones AIR a NIR / SASS / cargador de Khronos, DEVICE_LOST;
//   - la identidad de la fachada xnu-nvg (nvg_backend_identity_v1, incluida en ese informe): versión del driver y de
//     RM, PCI, SHA-256 del manifiesto y de los cinco módulos ELF de NVIDIA, "nvk": false, "nak": false;
//   - las imágenes cargadas en el proceso (dyld): ni libvulkan_nouveau (NVK y NAK) ni el cargador de Khronos;
//   - el log del plugin: la línea "backend nvidia-proprietary: kernel|pipeline ...: SPIR-V (provisional) -> NVIDIA
//     compiler" de cada función (ruta provisional AIR -> SPIR-V -> compilador de NVIDIA; la meta es AIR -> NVVM).
// Lo que no se puede demostrar es UNVERIFIED; lo que se demuestra mal es FAIL. Nunca al revés.

#import <objc/message.h>

static bool gRequireProprietary = false;
static std::string gBackendArg;   // --backend
static std::string gIcdArg;       // --icd
static std::string gPluginArg;    // --nvmtl-plugin
typedef int (*BackendReportFn)(char *, size_t);
static BackendReportFn gBackendReportFn = nullptr;
static NSString *gBackendReportImage = nil;
static int gUnverified = 0;

// ---- carga del plugin de desarrollo (sin instalar nada) ---------------------------------------------------------
// Como tools/air-nir/plugin_run.m: dlopen del NVMTLDriver indicado y NVMTLDevice sobre el servicio NVAccel. Así el
// plugin instalado no entra en el proceso (MTLCopyAllDevices no se llama).
static id<MTLDevice> loadPluginDevice(const char *path) {
  if (objc_lookUpClass("NVMTLDevice")) {
    fprintf(stderr, "--nvmtl-plugin: ya hay un plugin Metal de NVIDIA cargado en el proceso\n");
    return nil;
  }
  if (!dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
    fprintf(stderr, "--nvmtl-plugin: dlopen %s: %s\n", path, dlerror());
    return nil;
  }
  Class cls = objc_lookUpClass("NVMTLDevice");
  // El acelerador de NVIDIA: NVAccel (NullMoth) o NVGAccelerator (el de xnu-nvg sobre NVGRM). Se usa el primero que haya.
  const char *accel = NULL;
  io_service_t svc = 0;
  for (const char *c : {"NVAccel", "NVGAccelerator"})
    if ((svc = IOServiceGetMatchingService(kIOMasterPortDefault, IOServiceMatching(c)))) { accel = c; break; }
  if (!svc) {
    fprintf(stderr, "--nvmtl-plugin: no hay ningún acelerador de NVIDIA (ni NVAccel ni NVGAccelerator) en el registro de IOKit\n");
    return nil;
  }
  SEL ini = sel_registerName("initWithAcceleratorPort:");
  id d = cls ? ((id(*)(id, SEL, mach_port_t))objc_msgSend)([cls alloc], ini, svc) : nil;
  IOObjectRelease(svc);
  if (!d) fprintf(stderr, "--nvmtl-plugin: el plugin %s no hizo ningún dispositivo sobre %s (mira su log)\n", path, accel);
  else fprintf(stderr, "--nvmtl-plugin: dispositivo sobre el acelerador %s\n", accel);
  return (id<MTLDevice>)d;
}

// ---- informe del plugin ------------------------------------------------------------------------------------------
// Se busca en la imagen que define la clase del MTLDevice elegido: es el plugin que de verdad hace el trabajo.
static BackendReportFn findBackendReport() {
  if (gBackendReportFn) return gBackendReportFn;
  const char *img = dev ? class_getImageName([(NSObject *)dev class]) : nullptr;
  if (!img) return nullptr;
  void *h = dlopen(img, RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL);
  if (!h) return nullptr;
  gBackendReportFn = (BackendReportFn)dlsym(h, "nvmtl_backend_report_v1");
  gBackendReportImage = @(img);
  return gBackendReportFn;
}

static NSDictionary *backendReport() {
  BackendReportFn f = findBackendReport();
  if (!f) return nil;
  std::vector<char> buf(1 << 16, 0);
  int n = f(buf.data(), buf.size());
  if (n <= 0 || (size_t)n >= buf.size()) return nil;
  NSData *data = [NSData dataWithBytes:buf.data() length:(NSUInteger)n];
  id j = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  return [j isKindOfClass:[NSDictionary class]] ? j : nil;
}

static const char *kBackendCounters[] = {"graphics_pipelines", "compute_pipelines", "pipeline_failures", "non_spirv_stages", "queue_submits",
                                         "device_lost",        "spirv_modules",     "nir_requests",      "sass_requests",    "loader_fallbacks"};

static NSDictionary *backendCounters() {
  NSDictionary *r = backendReport();
  if (!r) return nil;
  NSMutableDictionary *c = [NSMutableDictionary dictionary];
  for (const char *k : kBackendCounters)
    if ([r[@(k)] isKindOfClass:[NSNumber class]]) c[@(k)] = r[@(k)];
  return c;
}

static NSDictionary *backendDelta(NSDictionary *a, NSDictionary *b) {
  if (!a || !b) return nil;
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  for (const char *k : kBackendCounters) d[@(k)] = @([b[@(k)] longLongValue] - [a[@(k)] longLongValue]);
  return d;
}

// ---- imágenes cargadas ------------------------------------------------------------------------------------------
static NSArray *imagesMatching(BOOL (^pred)(NSString *)) {
  NSMutableArray *a = [NSMutableArray array];
  for (uint32_t i = 0; i < _dyld_image_count(); i++)
    if (const char *n = _dyld_get_image_name(i))
      if (pred(@(n))) [a addObject:@(n)];
  return a;
}
static NSString *realPath(NSString *p) {
  char b[PATH_MAX];
  return p && realpath(p.fileSystemRepresentation, b) ? @(b) : p;
}

// ---- veredicto del proceso --------------------------------------------------------------------------------------
// checks: {name, result PASS|FAIL|UNVERIFIED, detail}
static NSString *processVerdict(NSArray *checks) {
  BOOL fail = NO, unv = NO;
  for (NSDictionary *c in checks) {
    if ([c[@"result"] isEqual:@"FAIL"]) fail = YES;
    else if (![c[@"result"] isEqual:@"PASS"]) unv = YES;
  }
  return fail ? @"FAIL" : unv ? @"UNVERIFIED" : @"VERIFIED";
}

static NSMutableArray *proprietaryChecks(NSDictionary *r) {
  NSMutableArray *checks = [NSMutableArray array];
  auto add = [&](NSString *name, NSString *result, NSString *detail) {
    [checks addObject:@{@"name" : name, @"result" : result, @"detail" : detail ?: @""}];
  };
  auto num = [&](NSString *k) -> long long { return [r[k] isKindOfClass:[NSNumber class]] ? [r[k] longLongValue] : -1; };
  auto str = [&](NSString *k) -> NSString * { return [r[k] isKindOfClass:[NSString class]] ? r[k] : @""; };

  add(@"device_class", [@(object_getClassName(dev)) isEqualToString:@"NVMTLDevice"] ? @"PASS" : @"FAIL",
      fmt(@"%s from %@", object_getClassName(dev), gBackendReportImage ?: @(class_getImageName([(NSObject *)dev class]) ?: "?")));
  if (!r) {
    add(@"plugin_report", @"FAIL",
        @"the NVMTLDriver that made this MTLDevice exports no nvmtl_backend_report_v1: it cannot select the proprietary backend");
    return checks;
  }
  add(@"plugin_report", @"PASS", gBackendReportImage);
  add(@"backend_requested", [str(@"requested") isEqual:@"nvidia-proprietary"] ? @"PASS" : @"FAIL", str(@"requested"));
  add(@"strict_in_plugin", [r[@"strict"] boolValue] ? @"PASS" : @"FAIL", @"NVMTL_BACKEND_STRICT=1 seen by the plugin");
  add(@"backend_ready", [r[@"ready"] boolValue] && ![r[@"refused"] boolValue] ? @"PASS" : @"FAIL",
      [r[@"refused"] boolValue] ? str(@"refusal") : @"Vulkan device made on the requested backend");
  add(@"vulkan_driver_id", num(@"driver_id") == 4 ? @"PASS" : @"FAIL",
      fmt(@"driverID %lld (4 = VK_DRIVER_ID_NVIDIA_PROPRIETARY), %@ %@", num(@"driver_id"), str(@"driver_name"), str(@"driver_info")));
  add(@"vendor", num(@"vendor_id") == 0x10de ? @"PASS" : @"FAIL", fmt(@"0x%llx:0x%llx %@", num(@"vendor_id"), num(@"device_id"), str(@"device_name")));
  NSDictionary *owners = [r[@"owners"] isKindOfClass:[NSDictionary class]] ? r[@"owners"] : @{};
  BOOL ownOk = owners.count == 4;
  for (NSString *k in owners) {
    NSString *o = [owners[k] description];
    if (![o hasPrefix:@"libnvidia-"] || [o rangeOfString:@"OUTSIDE"].location != NSNotFound) ownOk = NO;
  }
  add(@"entry_point_owners", ownOk ? @"PASS" : @"FAIL",
      [[owners.allKeys sortedArrayUsingSelector:@selector(compare:)] componentsJoinedByString:@", "].length
          ? [NSString stringWithFormat:@"%@", owners] : @"none recorded");
  add(@"nvk_hooks", num(@"nvk_hooks") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld NVK private entry points resolved", num(@"nvk_hooks")));
  add(@"air_to_nir_requests", num(@"nir_requests") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld", num(@"nir_requests")));
  add(@"nvk_sass_requests", num(@"sass_requests") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld (refused on this backend)", num(@"sass_requests")));
  add(@"loader_fallbacks", num(@"loader_fallbacks") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld", num(@"loader_fallbacks")));
  add(@"non_spirv_stages", num(@"non_spirv_stages") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld", num(@"non_spirv_stages")));
  add(@"device_lost", num(@"device_lost") == 0 ? @"PASS" : @"FAIL", fmt(@"%lld VK_ERROR_DEVICE_LOST", num(@"device_lost")));
  add(@"shader_route", [str(@"shader_route") hasPrefix:@"air-spirv-nvidia"] ? @"PASS" : @"FAIL", str(@"shader_route"));

  // identidad de la fachada (el cargador de xnu-nvg la escribe tras verificar el manifiesto y los SHA-256 de los ELF)
  NSDictionary *id_ = [r[@"identity"] isKindOfClass:[NSDictionary class]] ? r[@"identity"] : nil;
  BOOL idOk = id_ && [id_[@"backend"] isEqual:@"nvidia-proprietary"] && [id_[@"state"] isEqual:@"ready"] && id_[@"nvk"] &&
              ![id_[@"nvk"] boolValue] && id_[@"nak"] && ![id_[@"nak"] boolValue] && [id_[@"modules"] isKindOfClass:[NSArray class]] &&
              [id_[@"modules"] count] == 5 && [id_[@"manifest_sha256"] length] == 64;
  add(@"facade_identity", idOk ? @"PASS" : @"FAIL",
      id_ ? fmt(@"driver %@ rm %@ pci %@ manifest %@", id_[@"driver"], id_[@"rm_version"], id_[@"pci"], id_[@"manifest_sha256"])
          : @"no identity from the facade");
  // un interpositor de investigación (NVG_LINK_INTERPOSE, p. ej. air2nvvm) se sienta entre el driver y su compilador:
  // lo que compiló ya no se puede demostrar con las líneas de ruta del plugin, así que la ejecución es UNVERIFIED
  if ([id_[@"interpose"] isKindOfClass:[NSDictionary class]])
    add(@"research_interposer", @"UNVERIFIED",
        fmt(@"NVG_LINK_INTERPOSE %@ (sha256 %@, %@ export(s) replaced): the compile path is a research hook's, not the reviewed one",
            id_[@"interpose"][@"path"], id_[@"interpose"][@"sha256"], id_[@"interpose"][@"replaced"]));
  if (idOk && ![id_[@"driver"] isEqual:id_[@"rm_version"]])
    add(@"driver_matches_rm", @"FAIL", fmt(@"user-space %@ against RM %@", id_[@"driver"], id_[@"rm_version"]));

  // imágenes: nada de NVK/NAK ni del cargador de Khronos; la fachada que el plugin dice haber abierto, cargada
  NSArray *nvk = imagesMatching(^BOOL(NSString *s) {
    NSString *b = s.lastPathComponent;
    return [b rangeOfString:@"vulkan_nouveau"].location != NSNotFound || [b hasPrefix:@"libvulkan."] || [b isEqualToString:@"libvulkan.dylib"] ||
           [b rangeOfString:@"MoltenVK"].location != NSNotFound || [b hasPrefix:@"libnak"];
  });
  add(@"no_nvk_nak_loader_images", nvk.count ? @"FAIL" : @"PASS", nvk.count ? [nvk componentsJoinedByString:@", "] : @"none loaded");
  NSString *icd = realPath(str(@"icd_path"));
  NSArray *facade = imagesMatching(^BOOL(NSString *s) { return [realPath(s) isEqualToString:icd]; });
  NSArray *bridges = imagesMatching(^BOOL(NSString *s) {
    return [s.lastPathComponent isEqualToString:@"libnvg_abi.dylib"] || [s.lastPathComponent isEqualToString:@"libnvg_tls.dylib"];
  });
  add(@"facade_loaded", facade.count == 1 && bridges.count == 2 ? @"PASS" : @"FAIL",
      fmt(@"%@ (%lu image), bridges %lu", icd, (unsigned long)facade.count, (unsigned long)bridges.count));
  return checks;
}

// hashes y UUIDs de lo que corrió: plugin, fachada, puentes, módulos ELF
static NSDictionary *proprietaryIdentity(NSDictionary *r) {
  NSMutableDictionary *o = [NSMutableDictionary dictionary];
  if (!r) return o;
  for (NSString *k in @[ @"driver_id", @"driver_name", @"driver_info", @"device_name", @"api_version", @"pipeline_cache_uuid", @"device_uuid",
                         @"driver_uuid", @"owners", @"shader_route", @"icd_path", @"identity" ])
    if (r[k]) o[k] = r[k];
  NSMutableDictionary *h = [NSMutableDictionary dictionary];
  if (gBackendReportImage) h[gBackendReportImage] = sha256File(gBackendReportImage) ?: @"?";
  for (NSString *p in imagesMatching(^BOOL(NSString *s) { return [s.lastPathComponent hasPrefix:@"libnvg_"]; }))
    h[p] = sha256File(p) ?: @"?";
  o[@"sha256"] = h;
  NSMutableDictionary *u = [NSMutableDictionary dictionary];
  for (uint32_t i = 0; i < _dyld_image_count(); i++) {
    const char *n = _dyld_get_image_name(i);
    if (!n) continue;
    NSString *s = @(n);
    if ([s.lastPathComponent hasPrefix:@"libnvg_"] || [s isEqualToString:gBackendReportImage ?: @""])
      u[s] = imageUUID(_dyld_get_image_header(i)) ?: @"?";
  }
  o[@"image_uuids"] = u;
  return o;
}

// ---- final: estado de cada prueba ---------------------------------------------------------------------------------
// Ruta por función (log del plugin): "nvidia_spirv" es la única aceptada; "air_nir"/"spirv" (las de NVK) son FAIL;
// sin línea, UNVERIFIED. Contadores de la prueba: DEVICE_LOST, AIR a NIR, etapas no SPIR-V o pipelines fallidos son
// FAIL; command buffers terminados sin ningún vkQueueSubmit que llegara al driver de NVIDIA, UNVERIFIED.
static void finishProvenance(const mt::DriverLog *d) {
  if (!gRequireProprietary && gBackendArg != "nvidia-proprietary") return;
  NSDictionary *r = backendReport();
  NSMutableArray *checks = proprietaryChecks(r);
  if (!d || !d->found) [checks addObject:@{@"name" : @"driver_log", @"result" : @"UNVERIFIED", @"detail" : @"the plugin's log was not found"}];
  else if (d->proprietary_refused.size())
    [checks addObject:@{@"name" : @"driver_log", @"result" : @"FAIL", @"detail" : @(d->proprietary_refused.c_str())}];
  NSString *verdict = processVerdict(checks);
  int nv = 0, ns = 0, nu = 0, nk = 0;
  NSMutableSet *all = [NSMutableSet set];
  for (NSMutableDictionary *t in results) {
    NSString *st = t[@"status"];
    if (![st isEqual:@"PASS"] && ![st isEqual:@"UNSUPPORTED"]) continue;
    NSMutableArray *why = [NSMutableArray array];
    BOOL fail = NO, unv = NO;
    NSMutableDictionary *route = [NSMutableDictionary dictionary];
    for (NSString *f in [t[@"functions"] isKindOfClass:[NSArray class]] ? t[@"functions"] : @[]) {
      std::string road;
      if (d) {
        auto it = d->functions.find(f.UTF8String);
        if (it != d->functions.end()) road = it->second.road;
      }
      route[f] = road.empty() ? @"unknown" : @(road.c_str());
      [all addObject:f];
      if (road == "nvidia_spirv") continue;
      if (road.empty()) { unv = YES; [why addObject:fmt(@"%@: no route line", f)]; }
      else { fail = YES; [why addObject:fmt(@"%@: %s", f, road.c_str())]; }
    }
    t[@"route"] = route;
    NSDictionary *bd = t[@"backend_delta"];
    if (![bd isKindOfClass:[NSDictionary class]]) { unv = YES; [why addObject:@"no backend counters around the test"]; }
    else {
      for (NSString *k in @[ @"device_lost", @"nir_requests", @"non_spirv_stages", @"pipeline_failures", @"loader_fallbacks" ])
        if ([bd[k] longLongValue] > 0) { fail = YES; [why addObject:fmt(@"%@ +%@", k, bd[k])]; }
      if ([t[@"command_buffers"] longLongValue] > 0 && [bd[@"queue_submits"] longLongValue] == 0) {
        unv = YES;
        [why addObject:fmt(@"%@ command buffer(s) completed but no vkQueueSubmit reached the NVIDIA driver", t[@"command_buffers"])];
      }
    }
    if ([verdict isEqual:@"FAIL"]) { fail = YES; [why addObject:@"the process did not run on the proprietary backend (see nvidia_proprietary.checks)"]; }
    else if ([verdict isEqual:@"UNVERIFIED"]) { unv = YES; [why addObject:@"the process's backend could not be proven"]; }
    t[@"provenance"] = fail ? @"FAIL" : unv ? @"UNVERIFIED" : @"VERIFIED";
    if (why.count) t[@"provenance_detail"] = [why componentsJoinedByString:@"; "];
    if ([st isEqual:@"PASS"] && gRequireProprietary && (fail || unv)) {
      t[@"status"] = fail ? @"FAIL" : @"UNVERIFIED";
      t[@"detail"] = fmt(@"--require-nvidia-proprietary: %@. %@", [why componentsJoinedByString:@"; "], t[@"detail"] ?: @"");
    }
  }
  for (NSString *f in all) {
    std::string road;
    if (d) {
      auto it = d->functions.find(f.UTF8String);
      if (it != d->functions.end()) road = it->second.road;
    }
    if (road == "nvidia_spirv") nv++;
    else if (road.empty()) nu++;
    else if (road == "spirv") ns++;
    else nk++;
  }
  report[@"nvidia_proprietary"] = @{
    @"required" : @(gRequireProprietary),
    @"verdict" : verdict,
    @"checks" : checks,
    @"backend_report" : r ?: [NSNull null],
    @"identity" : proprietaryIdentity(r),
    @"function_routes" : @{@"nvidia_spirv" : @(nv), @"nvk_spirv" : @(ns), @"nvk_air_nir" : @(nk), @"unknown" : @(nu)},
    @"route_target" : @"air-nvvm (not yet: the provisional route is AIR -> SPIR-V -> NVIDIA compiler)",
    @"nvvm_route" : @"UNAVAILABLE: the AIR -> NVVM compile path is not integrated yet; SPIR-V is still used"
  };
  printf("Backend propietario de NVIDIA: %s (funciones: %d por el compilador de NVIDIA, %d sin línea, %d por NVK)\n", verdict.UTF8String, nv, nu,
         ns + nk);
  for (NSDictionary *c in checks)
    if (![c[@"result"] isEqual:@"PASS"]) printf("  %-10s %-28s %s\n", [c[@"result"] UTF8String], [c[@"name"] UTF8String], [c[@"detail"] UTF8String]);
}
