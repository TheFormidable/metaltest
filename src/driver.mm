// MetalTest - identidad del driver, interruptores de NullMoth y lectura de su log
// (incluido desde main.mm)

// ---- interruptores del driver: se ponen en el entorno y el proceso se vuelve a lanzar ------------------------------
// El plugin de release olvida las variables NVMTL_/NVK_/NAK_/MESA_ heredadas salvo que el proceso ponga
// NVMTL_PROCESS_ENV=1 (plugin/nvmtl_env_knobs.h); con eso además escribe su log en NVMTL_LOG_PATH. Como el plugin se
// carga al pedir los dispositivos, el entorno tiene que estar puesto desde el arranque: por eso el re-exec.
static std::vector<std::pair<std::string, std::string>> gDriverEnv;
static NSString *gDriverLogPath;

static void reexecWithDriverEnv(int argc, const char **argv) {
  if (gDriverEnv.empty() || getenv("METALTEST_ENV_APPLIED")) return;
  if (geteuid() == 0) {
    fprintf(stderr, "Aviso: como root el plugin ignora todos sus interruptores (nvmtl_env_privileged); no uses sudo.\n");
  }
  setenv("NVMTL_PROCESS_ENV", "1", 1);
  for (auto &kv : gDriverEnv) setenv(kv.first.c_str(), kv.second.c_str(), 1);
  setenv("METALTEST_ENV_APPLIED", "1", 1);
  char path[4096];
  uint32_t size = sizeof path;
  if (_NSGetExecutablePath(path, &size) != 0) {
    fprintf(stderr, "No se pudo relanzar con los interruptores del driver\n");
    exit(2);
  }
  execv(path, (char *const *)argv);
  perror("execv");
  exit(2);
}

// entorno de driver que este proceso ve de verdad (tras el re-exec)
static NSDictionary *driverEnvSeen() {
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  for (char **e = *_NSGetEnviron(); e && *e; e++) {
    const char *kv = *e;
    if (!strncmp(kv, "NVMTL_", 6) || !strncmp(kv, "NVK_", 4) || !strncmp(kv, "NAK_", 4) || !strncmp(kv, "MESA_", 5) ||
        !strncmp(kv, "METAL2VULKAN_", 13) || !strncmp(kv, "NVRM_", 5) || !strncmp(kv, "MTL_", 4)) {
      const char *eq = strchr(kv, '=');
      if (eq) d[[[NSString alloc] initWithBytes:kv length:eq - kv encoding:NSUTF8StringEncoding]] = @(eq + 1);
    }
  }
  return d;
}

// ---- identidad -------------------------------------------------------------------------------------------------
static NSString *sha256File(NSString *path, uint64_t maxBytes = 1ull << 31) {
  FILE *f = fopen(path.fileSystemRepresentation, "rb");
  if (!f) return nil;
  CC_SHA256_CTX c;
  CC_SHA256_Init(&c);
  std::vector<uint8_t> b(1 << 20);
  uint64_t total = 0;
  size_t n;
  while ((n = fread(b.data(), 1, b.size(), f)) > 0 && total < maxBytes) {
    CC_SHA256_Update(&c, b.data(), (CC_LONG)n);
    total += n;
  }
  fclose(f);
  uint8_t md[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(md, &c);
  NSMutableString *s = [NSMutableString string];
  for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) [s appendFormat:@"%02x", md[i]];
  return s;
}

static NSString *sysctlString(const char *name) {
  size_t len = 0;
  if (sysctlbyname(name, NULL, &len, NULL, 0) != 0 || !len) return nil;
  std::vector<char> b(len + 1, 0);
  if (sysctlbyname(name, b.data(), &len, NULL, 0) != 0) return nil;
  return @(b.data());
}
static NSNumber *sysctlNumber(const char *name) {
  int64_t v = 0;
  size_t len = sizeof v;
  if (sysctlbyname(name, &v, &len, NULL, 0) != 0) return nil;
  if (len == 4) v = (int64_t)(int32_t)v;
  return @(v);
}

static id plistSafe(id v, int depth = 0) {
  if ([v isKindOfClass:[NSString class]] || [v isKindOfClass:[NSNumber class]]) return v;
  if ([v isKindOfClass:[NSData class]]) {
    NSData *d = v;
    if (d.length > 64) return fmt(@"<%lu bytes>", (unsigned long)d.length);
    NSMutableString *s = [NSMutableString stringWithString:@"0x"];
    const uint8_t *p = (const uint8_t *)d.bytes;
    for (NSUInteger i = 0; i < d.length; i++) [s appendFormat:@"%02x", p[i]];
    return s;
  }
  if (depth < 2 && [v isKindOfClass:[NSDictionary class]]) {
    NSMutableDictionary *o = [NSMutableDictionary dictionary];
    for (id k in (NSDictionary *)v) {
      id x = plistSafe(((NSDictionary *)v)[k], depth + 1);
      if (x && [k isKindOfClass:[NSString class]]) o[k] = x;
    }
    return o;
  }
  if (depth < 2 && [v isKindOfClass:[NSArray class]]) {
    NSMutableArray *o = [NSMutableArray array];
    for (id e in (NSArray *)v)
      if (id x = plistSafe(e, depth + 1)) [o addObject:x];
    return o;
  }
  return nil;
}

// propiedades del acelerador (IORegistry) del dispositivo elegido y de su GPU PCI
static NSDictionary *ioregInfo(uint64_t registryID, NSString **pluginName) {
  NSMutableDictionary *out = [NSMutableDictionary dictionary];
  io_service_t s = IOServiceGetMatchingService(kIOMasterPortDefault, IORegistryEntryIDMatching(registryID));
  if (!s) return out;
  CFMutableDictionaryRef props = NULL;
  if (IORegistryEntryCreateCFProperties(s, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
    NSDictionary *p = CFBridgingRelease(props);
    for (NSString *k in p) {
      BOOL want = [k hasPrefix:@"NV"] || [k hasPrefix:@"nv"] || [k hasPrefix:@"Metal"] || [k hasPrefix:@"IOGL"] ||
                  [k isEqualToString:@"IOClass"] || [k isEqualToString:@"model"] || [k isEqualToString:@"PerformanceStatistics"];
      if (want)
        if (id v = plistSafe(p[k])) out[k] = v;
    }
    if (pluginName && [p[@"MetalPluginName"] isKindOfClass:[NSString class]]) *pluginName = p[@"MetalPluginName"];
  }
  io_registry_entry_t parent = 0;
  if (IORegistryEntryGetParentEntry(s, kIOServicePlane, &parent) == KERN_SUCCESS) {
    for (NSString *k in @[ @"model", @"device-id", @"vendor-id", @"subsystem-id", @"revision-id", @"IOName" ]) {
      CFTypeRef v = IORegistryEntryCreateCFProperty(parent, (__bridge CFStringRef)k, kCFAllocatorDefault, 0);
      if (v)
        if (id x = plistSafe(CFBridgingRelease(v))) out[[@"pci." stringByAppendingString:k]] = x;
    }
    IOObjectRelease(parent);
  }
  IOObjectRelease(s);
  return out;
}

// UUID (LC_UUID) de una imagen cargada
static NSString *imageUUID(const struct mach_header *h) {
  if (!h) return nil;
  const uint8_t *p = (const uint8_t *)h + (h->magic == MH_MAGIC_64 ? sizeof(struct mach_header_64) : sizeof(struct mach_header));
  for (uint32_t i = 0; i < h->ncmds; i++) {
    const struct load_command *lc = (const struct load_command *)p;
    if (lc->cmd == LC_UUID) {
      const uint8_t *u = ((const struct uuid_command *)p)->uuid;
      return [[[NSUUID alloc] initWithUUIDBytes:u] UUIDString];
    }
    p += lc->cmdsize;
  }
  return nil;
}

// imágenes del driver cargadas en este proceso: dicen qué compilación corre de verdad
static NSArray *loadedDriverImages() {
  NSMutableArray *a = [NSMutableArray array];
  for (uint32_t i = 0; i < _dyld_image_count(); i++) {
    const char *n = _dyld_get_image_name(i);
    if (!n) continue;
    NSString *s = @(n);
    if ([s rangeOfString:@"GPUBundles"].location == NSNotFound && [s rangeOfString:@"nvmtl" options:NSCaseInsensitiveSearch].location == NSNotFound &&
        [s rangeOfString:@"NullMoth" options:NSCaseInsensitiveSearch].location == NSNotFound &&
        [s rangeOfString:@"vulkan_nouveau"].location == NSNotFound && [s rangeOfString:@"libvulkan"].location == NSNotFound &&
        ![s.lastPathComponent hasPrefix:@"libnvg_"])
      continue;
    [a addObject:@{@"path" : s, @"uuid" : imageUUID(_dyld_get_image_header(i)) ?: @"?"}];
  }
  return a;
}

static NSDictionary *driverIdentity() {
  NSMutableDictionary *d = [NSMutableDictionary dictionary];
  NSString *plugin = nil;
  d[@"ioreg"] = ioregInfo(dev.registryID, &plugin);
  if (plugin) {
    // MetalPluginName es relativo a /System/Library/Extensions
    NSString *base = plugin.isAbsolutePath ? plugin : [@"/System/Library/Extensions" stringByAppendingPathComponent:plugin];
    NSString *bundlePath = [base.stringByStandardizingPath stringByAppendingPathExtension:@"bundle"];
    d[@"plugin_bundle"] = bundlePath;
    NSBundle *b = [NSBundle bundleWithPath:bundlePath];
    if (b) {
      NSDictionary *info = b.infoDictionary;
      d[@"plugin_version"] = info[@"CFBundleShortVersionString"] ?: [NSNull null];
      d[@"plugin_build"] = info[@"CFBundleVersion"] ?: [NSNull null];
      d[@"plugin_identifier"] = info[@"CFBundleIdentifier"] ?: [NSNull null];
      if (opt.hashDriver) {
        NSMutableDictionary *h = [NSMutableDictionary dictionary];
        NSString *macos = [bundlePath stringByAppendingPathComponent:@"Contents/MacOS"];
        for (NSString *f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:macos error:nil]) {
          NSString *p = [macos stringByAppendingPathComponent:f];
          BOOL dir = NO;
          if ([[NSFileManager defaultManager] fileExistsAtPath:p isDirectory:&dir] && !dir)
            if (NSString *s = sha256File(p)) h[f] = s;
        }
        d[@"plugin_sha256"] = h;
      }
    }
  }
  if (opt.hashDriver) {
    NSMutableDictionary *h = [NSMutableDictionary dictionary];
    NSString *dir = @"/Library/GPUBundles/nvmtl";
    for (NSString *f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil])
      if ([f hasSuffix:@".dylib"])
        if (NSString *s = sha256File([dir stringByAppendingPathComponent:f])) h[f] = s;
    if (h.count) d[@"nvmtl_dylibs_sha256"] = h;
  }
  NSString *ver = [NSString stringWithContentsOfFile:@"/Library/NullMoth/driver-version" encoding:NSUTF8StringEncoding error:nil];
  if (ver) d[@"nullmoth_driver_version"] = [ver stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
  // archivo de ajustes del driver: hash y líneas activas (los ajustes cambian el rendimiento: NVRM_610_BOOST, etc.)
  NSString *conf = @"/Library/GPUBundles/nvmtl/nvrm610.conf";
  if (NSString *text = [NSString stringWithContentsOfFile:conf encoding:NSUTF8StringEncoding error:nil]) {
    NSMutableArray *lines = [NSMutableArray array];
    for (NSString *l in [text componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]]) {
      NSString *t = [l stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
      if (t.length && ![t hasPrefix:@"#"] && lines.count < 200) [lines addObject:t];
    }
    d[@"conf"] = @{@"path" : conf, @"sha256" : sha256File(conf) ?: @"?", @"active_lines" : lines};
  }
  d[@"boot_args"] = sysctlString("kern.bootargs") ?: @"";
  d[@"loaded_images"] = loadedDriverImages();
  const char *img = class_getImageName([(NSObject *)dev class]);
  d[@"device_class"] = @(object_getClassName(dev));
  d[@"device_class_image"] = img ? @(img) : @"?";
  d[@"counters_at_start"] = countersDict(readCounters());
  return d;
}

static NSDictionary *systemInfo() {
  return @{
    @"os" : [NSProcessInfo processInfo].operatingSystemVersionString,
    @"os_build" : sysctlString("kern.osversion") ?: @"?",
    @"hw_model" : sysctlString("hw.model") ?: @"?",
    @"cpu" : sysctlString("machdep.cpu.brand_string") ?: @"?",
    @"cpu_cores" : sysctlNumber("hw.ncpu") ?: @0,
    @"memory_bytes" : sysctlNumber("hw.memsize") ?: @0,
    @"thermal_state_start" : @(thermal()),
    @"low_power_mode" : @([NSProcessInfo processInfo].lowPowerModeEnabled),
    @"metaltest" : @MT_VERSION,
    @"argv" : [NSProcessInfo processInfo].arguments
  };
}

static NSDictionary *deviceInfo() {
  NSMutableArray *fam = [NSMutableArray array];
  struct {
    MTLGPUFamily f;
    const char *n;
  } fams[] = {{MTLGPUFamilyApple1, "Apple1"}, {MTLGPUFamilyApple2, "Apple2"}, {MTLGPUFamilyApple3, "Apple3"}, {MTLGPUFamilyApple4, "Apple4"},
              {MTLGPUFamilyApple5, "Apple5"}, {MTLGPUFamilyApple6, "Apple6"}, {MTLGPUFamilyApple7, "Apple7"}, {MTLGPUFamilyApple8, "Apple8"},
              {MTLGPUFamilyApple9, "Apple9"}, {MTLGPUFamilyMac2, "Mac2"},     {MTLGPUFamilyCommon1, "Common1"}, {MTLGPUFamilyCommon2, "Common2"},
              {MTLGPUFamilyCommon3, "Common3"}, {MTLGPUFamilyMetal3, "Metal3"}};
  for (auto &f : fams)
    if ([dev supportsFamily:f.f]) [fam addObject:@(f.n)];
  NSMutableArray *counters = [NSMutableArray array];
  for (id<MTLCounterSet> s in dev.counterSets) [counters addObject:s.name ?: @"?"];
  return @{
    @"name" : dev.name,
    @"registry_id" : fmt(@"0x%llx", (unsigned long long)dev.registryID),
    @"families" : fam,
    @"location" : @(dev.location),
    @"location_number" : @(dev.locationNumber),
    @"low_power" : @(dev.lowPower),
    @"headless" : @(dev.headless),
    @"removable" : @(dev.removable),
    @"unified_memory" : @(dev.hasUnifiedMemory),
    @"max_transfer_rate" : @(dev.maxTransferRate),
    @"recommended_working_set_bytes" : @(dev.recommendedMaxWorkingSetSize),
    @"max_buffer_length" : @(dev.maxBufferLength),
    @"max_threadgroup_memory" : @(dev.maxThreadgroupMemoryLength),
    @"max_threads_per_threadgroup" : @[ @(dev.maxThreadsPerThreadgroup.width), @(dev.maxThreadsPerThreadgroup.height), @(dev.maxThreadsPerThreadgroup.depth) ],
    @"argument_buffer_tier" : @(dev.argumentBuffersSupport),
    @"read_write_texture_tier" : @(dev.readWriteTextureSupport),
    @"raytracing" : @(dev.supportsRaytracing),
    @"function_pointers" : @(dev.supportsFunctionPointers),
    @"dynamic_libraries" : @(dev.supportsDynamicLibraries),
    @"bc_textures" : @(dev.supportsBCTextureCompression),
    @"float32_filtering" : @(dev.supports32BitFloatFiltering),
    @"query_texture_lod" : @(dev.supportsQueryTextureLOD),
    @"pull_model_interpolation" : @(dev.supportsPullModelInterpolation),
    @"barycentric_coords" : @(dev.supportsShaderBarycentricCoordinates),
    @"programmable_sample_positions" : @(dev.programmableSamplePositionsSupported),
    @"raster_order_groups" : @(dev.rasterOrderGroupsSupported),
    @"depth24_stencil8" : @(dev.depth24Stencil8PixelFormatSupported),
    @"vertex_amplification_2" : @([dev supportsVertexAmplificationCount:2]),
    @"msaa4" : @([dev supportsTextureSampleCount:4]),
    @"counter_sets" : counters,
    @"counter_sampling" : @{
      @"stage" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]),
      @"draw" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary]),
      @"dispatch" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]),
      @"blit" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary]),
      @"tile" : @([dev supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary])
    },
    @"current_allocated_bytes_start" : @(dev.currentAllocatedSize)
  };
}

// ---- ruta AIR a NIR por función, leída del log del plugin ---------------------------------------------------------
static bool gDriverLogDone = false;
static mt::DriverLog gDriverLogParsed;  // lo que leyó finishDriverLog (la procedencia lo usa)
static void finishDriverLog() {
  if (gDriverLogDone) return;
  gDriverLogDone = true;
  // tiempos por dispatch del propio driver (NVMTL_DISPATCH_TIME=1)
  if (getenv("NVMTL_DISPATCH_TIME")) {
    const char *td = getenv("TMPDIR");
    NSString *p = fmt(@"%s/nvmtl-disptime-%d.log", td && *td ? td : "/private/tmp", (int)getpid());
    p = [p stringByStandardizingPath];
    auto times = mt::read_dispatch_times(p.UTF8String);
    NSMutableDictionary *dt = [NSMutableDictionary dictionary];
    for (auto &kv : times) {
      mt::Summary s = mt::summarize(kv.second.gpu_us, 7, 0);
      dt[@(kv.first.c_str())] = @{@"count" : @(kv.second.count), @"gpu_us_p50" : num(s.p50), @"gpu_us_mean" : num(s.mean),
                                  @"gpu_us_p95" : num(s.p95), @"gpu_us_max" : num(s.max)};
    }
    report[@"driver_dispatch_time"] = @{@"path" : p, @"kernels" : dt};
  }
  if (!gDriverLogPath) {
    report[@"air_to_nir_route"] = @"UNVERIFIED: run with --driver-log (the plugin's per-function log)";
    return;
  }
  usleep(200 * 1000);  // el plugin escribe con fopen/fclose por línea: dar tiempo a las últimas
  gDriverLogParsed = mt::read_driver_log(gDriverLogPath.UTF8String, getpid());
  const mt::DriverLog &d = gDriverLogParsed;
  NSMutableDictionary *fns = [NSMutableDictionary dictionary];
  for (auto &kv : d.functions) {
    const mt::FunctionRoute &r = kv.second;
    fns[@(kv.first.c_str())] = @{@"road" : r.road.empty() ? @"unknown" : @(r.road.c_str()), @"ms" : num(r.ms), @"from_cache" : @(r.from_cache),
                                 @"reason" : @(r.reason.c_str()), @"spirv_made_late" : @(r.spirv_late),
                                 @"translator_reflection" : @(r.translator_reflection)};
  }
  NSMutableArray *warn = [NSMutableArray array];
  for (auto &w : d.warnings) [warn addObject:@(w.c_str())];
  report[@"driver_log"] = @{
    @"path" : gDriverLogPath,
    @"found" : @(d.found),
    @"lines_of_this_process" : @(d.lines),
    @"road_on" : d.road_on < 0 ? (id)[NSNull null] : (id)@(d.road_on == 1),
    @"road_line" : @(d.road_line.c_str()),
    @"functions" : fns,
    @"compute_roads" : @{@"air_nir" : @(d.compute_air), @"air_nir_variants" : @(d.compute_air_var), @"spirv" : @(d.compute_spv),
                         @"spirv_variants" : @(d.compute_spv_var), @"refused_then_spirv" : @(d.compute_refused)},
    @"render_roads" : @{@"air_nir" : @(d.render_air), @"spirv" : @(d.render_spv), @"refused_then_spirv" : @(d.render_refused)},
    @"nvidia_proprietary_roads" : @{@"kernels" : @(d.proprietary_kernels), @"pipelines" : @(d.proprietary_pipelines),
                                    @"refused" : @(d.proprietary_refused.c_str())},
    @"warnings" : warn
  };
  // cada prueba: por qué camino fueron sus funciones
  int air = 0, spv = 0, unk = 0, nvs = 0;
  NSMutableSet *all = [NSMutableSet set];
  for (NSMutableDictionary *r in results) {
    NSArray *f = r[@"functions"];
    if (![f isKindOfClass:[NSArray class]] || !f.count) continue;
    NSMutableDictionary *route = [NSMutableDictionary dictionary];
    BOOL anySpv = NO;
    for (NSString *name in f) {
      auto it = d.functions.find(name.UTF8String);
      NSString *road = it == d.functions.end() || it->second.road.empty() ? @"unknown" : @(it->second.road.c_str());
      route[name] = road;
      if ([road isEqualToString:@"spirv"]) anySpv = YES;
      [all addObject:name];
    }
    r[@"route"] = route;
    if (opt.requireAirNir && anySpv && [r[@"status"] isEqual:@"PASS"]) {
      r[@"status"] = @"FAIL";
      r[@"detail"] = [@"--require-air-nir: a function took the SPIR-V road; " stringByAppendingString:r[@"detail"] ?: @""];
    }
  }
  for (NSString *name in all) {
    auto it = d.functions.find(name.UTF8String);
    if (it == d.functions.end() || it->second.road.empty()) unk++;
    else if (it->second.road == "nvidia_spirv") nvs++;
    else if (it->second.road == "spirv") spv++;
    else air++;
  }
  NSString *verdict;
  if (!d.found) verdict = @"UNVERIFIED: the driver log was not found (release plugin without NVMTL_PROCESS_ENV=1, or a root process)";
  else if (nvs || d.proprietary_refused.size())
    verdict = fmt(@"NOT USED: backend nvidia-proprietary (%d function(s) by the NVIDIA compiler from SPIR-V; AIR to NIR is NVK's and is never taken there)", nvs);
  else if (d.road_on == 0) verdict = fmt(@"OFF: the driver says AIR to NIR is off in this process: %s", d.road_line.c_str());
  else if (!spv && !unk && air) verdict = fmt(@"VERIFIED: all %d benchmark functions with a log line took AIR to NIR", air);
  else verdict = fmt(@"PARTIAL: %d AIR to NIR, %d SPIR-V, %d without a log line (MPS/MetalFX internals, or created before logging)", air, spv, unk);
  report[@"air_to_nir_route"] = verdict;
  report[@"air_to_nir_counts"] = @{@"air_nir" : @(air), @"spirv" : @(spv), @"unknown" : @(unk), @"nvidia_spirv" : @(nvs)};
}
