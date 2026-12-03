// MetalTest - suite "extra": funciones de Metal fuera de las 49 pruebas de conformidad, clasificadas por lo que el
// dispositivo anuncia y por lo que de verdad hace:
//   PASS         anunciada y el resultado de la GPU coincide con la CPU
//   FAIL         anunciada y el resultado es incorrecto, o anuncia algo que esta GPU no puede cumplir
//   UNSUPPORTED  no anunciada (el motivo dice qué falta)
//   UNVERIFIED   la procedencia del backend no se puede demostrar (provenance.mm, igual que en las demás suites)
// Nada se rebaja: si el dispositivo anuncia una función, se ejecuta y se compara.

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
    // ASTC es de las familias Apple (Apple2+). Las GPU de escritorio de NVIDIA no lo decodifican en hardware; un driver
    // que lo anuncie tiene que decodificarlo bien, y eso se comprueba aquí.
    if (![dev supportsFamily:MTLGPUFamilyApple2]) skip(fmt(@"ASTC not advertised (needs an Apple2+ family; device: %@)", familiesNote()));
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatASTC_4x4_LDR width:8 height:8 mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = hostTexStorage();
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    require(t != nil, @"ASTC 4x4 LDR texture allocation failed although ASTC is advertised");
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

  reg("extra", "extra_sparse_textures", [] {
    // Las texturas dispersas (MTLHeapTypeSparse) son de la familia Apple6+ en Metal.
    if (![dev supportsFamily:MTLGPUFamilyApple6]) skip(fmt(@"sparse textures not advertised (needs an Apple6+ family; device: %@)", familiesNote()));
    const NSUInteger tile = dev.sparseTileSizeInBytes;
    require(tile > 0, @"sparse textures advertised but sparseTileSizeInBytes is 0");
    auto hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.size = tile * 64;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    require(heap != nil, @"sparse heap allocation failed");
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:512 height:512 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [heap newTextureWithDescriptor:td];
    require(t != nil, @"sparse texture allocation failed");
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
    checkPixel(out, 64, 128, 191, 255, 1, std::min<NSUInteger>(ts.width, 32), std::min<NSUInteger>(ts.height, 32));
    return fmt(@"one %lux%lu tile mapped in a sparse heap, cleared and read back", (unsigned long)ts.width, (unsigned long)ts.height);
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
