// MetalTest - suite "extra": funciones de Metal fuera de las 49 pruebas de conformidad, clasificadas por lo que el
// dispositivo anuncia y por lo que de verdad hace:
//   PASS         anunciada y el resultado de la GPU coincide con la CPU
//   FAIL         anunciada y el resultado es incorrecto, o anuncia algo que esta GPU no puede cumplir
//   UNSUPPORTED  no anunciada (el motivo dice qué falta), o pedida y rechazada por el driver con su motivo (ASTC,
//                memoryless e imageblocks se prueban por capacidad: el motivo es el texto exacto de NVGMetal)
//   UNVERIFIED   la procedencia del backend no se puede demostrar (provenance.mm, igual que en las demás suites)
// Nada se rebaja: si el dispositivo anuncia una función, se ejecuta y se compara.

#include <sys/stat.h>

static NSString *familiesNote() {
  NSMutableArray *a = [NSMutableArray array];
  struct { MTLGPUFamily f; const char *n; } k[] = {{MTLGPUFamilyApple2, "Apple2"}, {MTLGPUFamilyApple4, "Apple4"},
                                                   {MTLGPUFamilyApple6, "Apple6"}, {MTLGPUFamilyApple7, "Apple7"},
                                                   {MTLGPUFamilyMac2, "Mac2"}, {MTLGPUFamilyMetal3, "Metal3"}};
  for (auto &x : k)
    if ([dev supportsFamily:x.f]) [a addObject:@(x.n)];
  return [a componentsJoinedByString:@","];
}

// RGBA float por píxel de una textura legible (extraReadTexture), para formatos que un blit no puede copiar a RGBA8
static std::vector<simd_float4> readTextureFloat(id<MTLTexture> t, NSString *label) {
  auto p = cps(fn(lib(@"extra"), @"extraReadTexture"));
  auto o = buf(t.width * t.height * sizeof(simd_float4));
  auto c = cmd(label);
  auto e = [c computeCommandEncoder];
  [e setComputePipelineState:p];
  [e setTexture:t atIndex:0];
  [e setBuffer:o offset:0 atIndex:0];
  [e dispatchThreads:MTLSizeMake(t.width, t.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  [e endEncoding];
  done(c);
  auto v = (const simd_float4 *)o.contents;
  return std::vector<simd_float4>(v, v + t.width * t.height);
}

// Rechazo por capacidad. Lo que la GPU no tiene se pide de verdad: si el driver lo crea, se ejecuta y se compara; si
// devuelve nil, la prueba es UNSUPPORTED con el motivo exacto que NVGMetal escribe en su log
// ("nvg-core: UNSUPPORTED (SELECTOR): MOTIVO", driver_log.h). Un nil sin motivo es un rechazo sucio: FAIL.
// Sin log del driver (--driver-log o --require-nvidia-proprietary) el motivo no se puede comprobar y se dice.
static long driverLogMark() {
  if (!gDriverLogPath) return -1;
  struct stat st;
  return stat(gDriverLogPath.UTF8String, &st) == 0 ? (long)st.st_size : 0;
}
[[noreturn]] static void refusedByDriver(const char *selector, long mark, NSString *what) {
  if (mark < 0) skip(fmt(@"%@: %s returned nil (the driver's reason was not checked: run with --driver-log)", what, selector));
  bool found = false;
  auto rs = mt::read_driver_refusals(gDriverLogPath.UTF8String, getpid(), mark, &found);
  for (auto it = rs.rbegin(); it != rs.rend(); ++it)
    if (it->selector == selector) {
      metricObj(@"refused_by", @(selector));
      skip(@(it->reason.c_str()));
    }
  require(false, fmt(@"%@: %s returned nil and the driver gave no reason (%@; NVGMetal must write \"nvg-core: UNSUPPORTED (%s): "
                     @"<reason>\" when it refuses)",
                     what, selector, found ? @"no such line in its log" : @"its log was not found", selector));
  abort();
}

static void registerExtraTests() {
  reg("extra", "extra_dynamic_library", [] {
    if (!dev.supportsDynamicLibraries) skip(@"dynamic libraries not advertised (supportsDynamicLibraries NO)");
    NSError *er = nil;
    NSString *path = [root stringByAppendingPathComponent:@"libextra_dylib.metallib"];
    require([[NSFileManager defaultManager] fileExistsAtPath:path], [@"Missing library: " stringByAppendingString:path]);
    double t = nowMs();
    id<MTLLibrary> dl = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&er];
    require(dl != nil, fmt(@"dynamic library metallib: %@", err(er)));
    require(dl.type == MTLLibraryTypeDynamic, @"libextra_dylib.metallib did not load as MTLLibraryTypeDynamic");
    id<MTLDynamicLibrary> dyn = [dev newDynamicLibrary:dl error:&er];
    require(dyn != nil, fmt(@"newDynamicLibrary: %@", err(er)));
    metric(@"dylib_load_ms", nowMs() - t);
    auto cd = [MTLComputePipelineDescriptor new];
    cd.computeFunction = fn(lib(@"extra"), @"extraDylibCaller");
    cd.preloadedLibraries = @[ dyn ];
    t = nowMs();
    auto p = [dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&er];
    notePipeline(@"compute+dylib", @[ @"extraDylibCaller" ], nowMs() - t);
    require(p != nil, fmt(@"pipeline with the dynamic library: %@", err(er)));
    const uint32_t n = 4096;
    auto a = buf(n * 4), b = buf(n * 4);
    for (uint32_t i = 0; i < n; i++) ((float *)a.contents)[i] = float(i) * 0.25f - 300.0f;
    auto c = cmd(@"dynamic library");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, n);
    [e endEncoding];
    done(c);
    for (uint32_t i = 0; i < n; i++) {
      float x = ((float *)a.contents)[i], ex = fmaf(x, 3.0f, 1.0f) - x, g = ((float *)b.contents)[i];
      require(g == ex, fmt(@"index %u: got %g expected %g (extraScale from the dynamic library)", i, g, ex));
    }
    return @"extraScale called from libextra_dylib.metallib (MTLDynamicLibrary, preloadedLibraries), 4096 exact";
  });

  reg("extra", "extra_astc_textures", [] {
    // Por capacidad, no por familia: se pide una textura ASTC 4x4 LDR. Las GPU de escritorio de NVIDIA no tienen
    // decodificador ASTC; NVGMetal la rechaza con su motivo (no la emula). Un driver que la cree tiene que
    // decodificarla bien, y eso se comprueba aquí.
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatASTC_4x4_LDR width:8 height:8 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = hostTexStorage();
    const long mark = driverLogMark();
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    if (!t) {
      require(![dev supportsFamily:MTLGPUFamilyApple2],
              fmt(@"ASTC 4x4 LDR texture allocation failed although the device claims Apple2 (%@)", familiesNote()));
      refusedByDriver("newTextureWithDescriptor:", mark, @"ASTC 4x4 LDR texture");
    }
    // bloque de color constante ("void extent"): bits 0-8 0x1FC, bit 9 LDR, bits 10-11 11, extensión toda a unos,
    // y RGBA en UNORM16. Cuatro bloques de 16 bytes para 8x8.
    uint64_t blk[2] = {0xFFFFFFFFFFFFFDFCull, 0xFFFFull << 48 | 0xBFBFull << 32 | 0x8080ull << 16 | 0x4040ull};
    uint8_t data[64];
    for (int i = 0; i < 4; i++) memcpy(data + i * 16, blk, 16);
    [t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:data bytesPerRow:32];
    auto px = readTextureFloat(t, @"ASTC read");
    const simd_float4 ex = simd_make_float4(0x4040 / 65535.f, 0x8080 / 65535.f, 0xBFBF / 65535.f, 1);
    for (size_t i = 0; i < px.size(); i++)
      require(simd_reduce_max(simd_abs(px[i] - ex)) < 2.f / 255, fmt(@"ASTC texel %zu: got %.4f,%.4f,%.4f,%.4f expected %.4f,%.4f,%.4f,1", i,
                                                                   px[i][0], px[i][1], px[i][2], px[i][3], ex[0], ex[1], ex[2]));
    return @"ASTC 4x4 LDR constant-colour blocks decoded exactly (8x8)";
  });

  reg("extra", "extra_memoryless", [] {
    // Por capacidad: un adjunto MSAA 4x en MTLStorageModeMemoryless (memoria de tesela de las GPU Apple), borrado y
    // resuelto a una textura normal. Sin memoria de tesela, NVGMetal lo rechaza con su motivo; aceptarlo sin anunciar
    // una familia Apple es FAIL aunque la resolución sea correcta.
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
    d.textureType = MTLTextureType2DMultisample;
    d.sampleCount = 4;
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeMemoryless;
    const long mark = driverLogMark();
    id<MTLTexture> ms = [dev newTextureWithDescriptor:d];
    if (!ms) refusedByDriver("newTextureWithDescriptor:", mark, @"memoryless 4x MSAA render target");
    require(ms.storageMode == MTLStorageModeMemoryless, fmt(@"memoryless texture created with storage mode %lu", (unsigned long)ms.storageMode));
    auto rt = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    auto pd = pass(ms);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    pd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    pd.colorAttachments[0].resolveTexture = rt;
    auto c = cmd(@"memoryless resolve");
    [[c renderCommandEncoderWithDescriptor:pd] endEncoding];
    auto out = readback(c, rt);
    done(c);
    checkPixel(out, 64, 128, 191, 255);
    // memoryless es memoria de tesela (todas las familias Apple); un driver sin ella que la acepte la está simulando
    // con memoria normal, y eso no se da por bueno aunque el resultado coincida (metal/docs/11 de xnu-nvg)
    require([dev supportsFamily:MTLGPUFamilyApple1],
            fmt(@"memoryless texture accepted on a device without tile memory (no Apple family; device: %@): it can only be "
                @"backed by ordinary memory, which is not memoryless (resolve was correct)",
                familiesNote()));
    return @"4x MSAA memoryless attachment cleared and resolved to a normal texture (32x32)";
  });

  reg("extra", "extra_imageblocks", [] {
    // Por capacidad: un render pass con imageblockSampleLength > 0. Los imageblocks viven en la memoria de tesela
    // (familia Apple4+); sin ella, NVGMetal rechaza el encoder con su motivo. Aceptarlos sin anunciar Apple4 sería
    // prometer algo que la GPU no tiene.
    auto rt = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    auto pd = pass(rt);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    pd.imageblockSampleLength = 16;
    auto c = cmd(@"imageblock pass");
    const long mark = driverLogMark();
    id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:pd];
    if (!e) refusedByDriver("renderCommandEncoderWithDescriptor:", mark, @"render pass with imageblockSampleLength 16");
    [e endEncoding];
    require([dev supportsFamily:MTLGPUFamilyApple4],
            fmt(@"render pass with imageblockSampleLength 16 accepted on a device without tile memory (Apple4+; device: %@)", familiesNote()));
    auto out = readback(c, rt);
    done(c);
    checkPixel(out, 64, 128, 191, 255);
    return @"render pass with a 16-byte imageblock accepted and cleared (32x32)";
  });

  reg("extra", "extra_sparse_textures", [] {
    // Por capacidad, no por familia: un driver que no declara familias Apple puede tener texturas dispersas. Se pide un
    // heap MTLHeapTypeSparse de verdad: si el driver lo crea, sparseTileSizeInBytes tiene que ser > 0 y el mapeo se
    // ejecuta y se compara; si devuelve nil, UNSUPPORTED con el motivo de NVGMetal (nil sin motivo: FAIL).
    const NSUInteger tile = dev.sparseTileSizeInBytes;
    auto hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = (tile ? tile : 65536) * 64;
    const long mark = driverLogMark();
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    if (!heap) refusedByDriver("newHeapWithDescriptor:", mark, fmt(@"sparse heap (sparseTileSizeInBytes %lu)", (unsigned long)tile));
    require(tile > 0, @"sparse heap created but sparseTileSizeInBytes is 0");
    metric(@"sparse_tile_bytes", tile);
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:512 height:512 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    const long tmark = driverLogMark();
    id<MTLTexture> t = [heap newTextureWithDescriptor:td];
    if (!t) refusedByDriver("newTextureWithDescriptor:", tmark, @"512x512 RGBA8Unorm sparse texture (ShaderRead | RenderTarget)");
    MTLSize ts = [dev sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:MTLPixelFormatRGBA8Unorm sampleCount:1];
    require(ts.width && ts.height, @"sparse tile size is 0");
    auto c = cmd(@"sparse map");
    auto rs = [c resourceStateCommandEncoder];
    [rs updateTextureMapping:t mode:MTLSparseTextureMappingModeMap region:MTLRegionMake2D(0, 0, 1, 1) mipLevel:0 slice:0];
    [rs endEncoding];
    auto pd = pass(t);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    [[c renderCommandEncoderWithDescriptor:pd] endEncoding];
    auto out = readback(c, t);
    done(c);
    // readback() copies with the texture's own pitch (rowBytes(512, 4)): every texel is read at that pitch.
    const NSUInteger cw = std::min<NSUInteger>(ts.width, 32), ch = std::min<NSUInteger>(ts.height, 32);
    for (NSUInteger y = 0; y < ch; y++)
      for (NSUInteger x = 0; x < cw; x++) {
        const uint8_t *v = pixelAt(out, x, y, t.width);
        require(abs(v[0] - 64) <= 1 && abs(v[1] - 128) <= 1 && abs(v[2] - 191) <= 1 && abs(v[3] - 255) <= 1,
                fmt(@"mapped tile: pixel %lu,%lu RGBA got %d,%d,%d,%d expected 64,128,191,255", (unsigned long)x, (unsigned long)y, v[0], v[1],
                    v[2], v[3]));
      }
    // The tile next to it was never mapped: it reads 0 (the unmapped half of the contract).
    if (ts.width < t.width) {
      const uint8_t *u = pixelAt(out, ts.width, 0, t.width);
      require(!u[0] && !u[1] && !u[2] && !u[3], fmt(@"unmapped tile: pixel %lu,0 RGBA got %d,%d,%d,%d expected 0,0,0,0", (unsigned long)ts.width,
                                                     u[0], u[1], u[2], u[3]));
    }
    return fmt(@"one %lux%lu tile mapped in a sparse heap, cleared and read back; the unmapped tile next to it reads 0", (unsigned long)ts.width,
               (unsigned long)ts.height);
  });

  reg("extra", "extra_tile_shaders", [] {
    // Tile shaders e imageblocks usan la memoria de tesela de las GPU Apple (familia Apple4+). Una GPU de NVIDIA no la
    // tiene: anunciarla sería una promesa que el driver no puede cumplir.
    if (![dev supportsFamily:MTLGPUFamilyApple4]) skip(fmt(@"tile shaders/imageblocks not advertised (Apple4+ tile memory; device: %@)", familiesNote()));
    require(false, fmt(@"the device advertises the Apple4 family (tile memory) on a GPU without it (%@)", dev.name));
    return @"";
  });

  reg("extra", "extra_metalfx_temporal", [] {
    if (![MTLFXTemporalScalerDescriptor supportsDevice:dev]) skip(@"MetalFX temporal not advertised (MTLFXTemporalScalerDescriptor supportsDevice NO)");
    auto d = [MTLFXTemporalScalerDescriptor new];
    d.inputWidth = 64;
    d.inputHeight = 64;
    d.outputWidth = 128;
    d.outputHeight = 128;
    d.colorTextureFormat = MTLPixelFormatRGBA16Float;
    d.depthTextureFormat = MTLPixelFormatDepth32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    d.outputTextureFormat = MTLPixelFormatRGBA16Float;
    auto sc = [d newTemporalScalerWithDevice:dev];
    require(sc != nil, @"MetalFX temporal scaler creation failed although it is advertised");
    auto col = tex(MTLPixelFormatRGBA16Float, 64, 64, sc.colorTextureUsage | MTLTextureUsageRenderTarget),
         dep = tex(MTLPixelFormatDepth32Float, 64, 64, sc.depthTextureUsage | MTLTextureUsageRenderTarget),
         mot = tex(MTLPixelFormatRG16Float, 64, 64, sc.motionTextureUsage | MTLTextureUsageRenderTarget),
         out = tex(MTLPixelFormatRGBA16Float, 128, 128, sc.outputTextureUsage | MTLTextureUsageShaderRead);
    auto c = cmd(@"MetalFX temporal");
    auto pd = pass(col);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    pd.colorAttachments[1].texture = mot;
    pd.colorAttachments[1].loadAction = MTLLoadActionClear;
    pd.colorAttachments[1].storeAction = MTLStoreActionStore;
    pd.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0);
    pd.depthAttachment.texture = dep;
    pd.depthAttachment.loadAction = MTLLoadActionClear;
    pd.depthAttachment.storeAction = MTLStoreActionStore;
    pd.depthAttachment.clearDepth = 1;
    [[c renderCommandEncoderWithDescriptor:pd] endEncoding];
    sc.colorTexture = col;
    sc.depthTexture = dep;
    sc.motionTexture = mot;
    sc.outputTexture = out;
    sc.inputContentWidth = 64;
    sc.inputContentHeight = 64;
    sc.jitterOffsetX = 0;
    sc.jitterOffsetY = 0;
    sc.motionVectorScaleX = 1;
    sc.motionVectorScaleY = 1;
    sc.reset = YES;
    [sc encodeToCommandBuffer:c];
    done(c);
    auto px = readTextureFloat(out, @"MetalFX temporal read");
    const simd_float4 ex = simd_make_float4(0.25f, 0.5f, 0.75f, 1);
    for (size_t i = 0; i < px.size(); i++)
      require(simd_reduce_max(simd_abs(px[i] - ex)) < 0.02f, fmt(@"output pixel %zu: got %.3f,%.3f,%.3f,%.3f expected 0.25,0.5,0.75,1", i,
                                                                px[i][0], px[i][1], px[i][2], px[i][3]));
    return @"constant colour, zero motion, reset: 2x temporal upscale readback; not an image-quality test";
  });

  reg("extra", "extra_metal4", [] {
    if (@available(macOS 26.0, *)) {
      if (![dev supportsFamily:MTLGPUFamilyMetal4]) skip(fmt(@"Metal 4 not advertised (MTLGPUFamilyMetal4 NO; device: %@)", familiesNote()));
      id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
      require(q != nil, @"newMTL4CommandQueue failed although Metal 4 is advertised");
      id<MTL4CommandAllocator> al = [dev newCommandAllocator];
      require(al != nil, @"newCommandAllocator failed");
      const NSUInteger n = 65536;
      auto b = buf(n);
      memset(b.contents, 0, n);
      NSError *er = nil;
      auto rd = [MTLResidencySetDescriptor new];
      id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rd error:&er];
      require(rs != nil, fmt(@"residency set: %@", err(er)));
      [rs addAllocation:b];
      [rs commit];
      [q addResidencySet:rs];
      id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
      require(cb != nil, @"MTL4 command buffer failed");
      [cb beginCommandBufferWithAllocator:al];
      id<MTL4ComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e fillBuffer:b range:NSMakeRange(0, n) value:0x5a];
      [e endEncoding];
      [cb endCommandBuffer];
      id<MTLSharedEvent> ev = [dev newSharedEvent];
      [q commit:&cb count:1];
      [q signalEvent:ev value:1];
      require([ev waitUntilSignaledValue:1 timeoutMS:(uint64_t)opt.timeoutMs], @"Metal 4 queue never signalled its event");
      for (NSUInteger i = 0; i < n; i++)
        require(((uint8_t *)b.contents)[i] == 0x5a, fmt(@"byte %lu: got 0x%02x expected 0x5a", (unsigned long)i, ((uint8_t *)b.contents)[i]));
      return @"MTL4CommandQueue + allocator + residency set: fillBuffer of 64 KiB exact";
    }
    skip(@"Metal 4 needs macOS 26");
    return @"";
  });
}
