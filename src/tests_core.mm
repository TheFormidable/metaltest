// MetalTest - las 23 pruebas de la 0.1 (mismos nombres y oráculos), con tiempos y contadores por prueba
// (incluido desde main.mm)

static uint32_t refInt(uint32_t x) {
  uint32_t a = x ^ 0x9e3779b9u, b = x + 17;
  for (uint32_t j = 0; j < 13; j++) {
    if ((a >> j) & 1u) {
      uint32_t t = a;
      a = b ^ ((a << 5) | (a >> 27));
      b = t + 3 * j;
    } else {
      a = a * 1664525u + 1013904223u;
      b ^= a >> 7;
    }
  }
  return a ^ b;
}

static void registerCoreTests() {
  reg("tests", "integer_controlflow_phi_bitops", [] {
    auto p = cps(fn(lib(@"core"), @"integerOracle"));
    auto a = buf(N * 4), b = buf(N * 4);
    for (uint32_t i = 0; i < N; i++) ((uint32_t *)a.contents)[i] = i * 2654435761u;
    memset(b.contents, 0xcd, N * 4);
    auto c = cmd(@"integer oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    checkU(b, N, [](uint32_t i) { return refInt(i * 2654435761u); });
    return @"4096 exact CPU matches";
  });
  reg("tests", "float_matrix_half_math", [] {
    auto p = cps(fn(lib(@"core"), @"floatOracle"));
    auto a = buf(N * 4), b = buf(N * 4);
    for (uint32_t i = 0; i < N; i++) ((float *)a.contents)[i] = (int(i % 129) - 64) / 16.f;
    memset(b.contents, 0xff, N * 4);
    auto c = cmd(@"float oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    float maxerr = 0;
    for (uint32_t i = 0; i < N; i++) {
      float x = ((float *)a.contents)[i], v = ((float *)b.contents)[i], r = 2.375f * x + sqrtf(x * x + 1);
      require(std::isfinite(v) && fabsf(v - r) < 0.003f, fmt(@"index %u got %g expected %g", i, v, r));
      maxerr = std::max(maxerr, fabsf(v - r));
    }
    metric(@"max_abs_error", maxerr);
    return fmt(@"4096 values, max error %.8g", maxerr);
  });
  reg("tests", "threadgroup_memory_barriers", [] {
    auto p = cps(fn(lib(@"core"), @"groupOracle"));
    auto b = buf(64 * 4);
    memset(b.contents, 0xcd, 64 * 4);
    auto c = cmd(@"group oracle");
    auto e = [c computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:b offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    done(c);
    checkU(b, 64, [](uint32_t i) { return 2016 + 64 * i; });
    return @"64 exact reductions";
  });
  reg("tests", "device_atomics", [] {
    auto p = cps(fn(lib(@"core"), @"atomicOracle"));
    auto b = buf(32);
    memset(b.contents, 0, 32);
    uint32_t expected[8] = {};
    for (uint32_t i = 0; i < N; i++) expected[i % 8] += i % 17 + 1;
    auto c = cmd(@"atomic oracle");
    auto e = [c computeCommandEncoder];
    [e setBuffer:b offset:0 atIndex:0];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    checkU(b, 8, [&](uint32_t i) { return expected[i]; });
    return @"4096 atomic adds, 8 exact counters";
  });
  reg("tests", "simd_reduction_shuffle", [] {
    auto p = cps(fn(lib(@"simd"), @"simdOracle"));
    NSUInteger w = p.threadExecutionWidth;
    require(w > 0 && w <= p.maxTotalThreadsPerThreadgroup, @"bad SIMD width");
    auto b = buf(w * 64 * 4);
    memset(b.contents, 0xcd, w * 64 * 4);
    auto c = cmd(@"simd oracle");
    auto e = [c computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:b offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    [e endEncoding];
    done(c);
    checkU(b, w * 64, [=](uint32_t) { return uint32_t(w * (w + 1) / 2); });
    metric(@"simd_width", w);
    return fmt(@"SIMD width %lu", (unsigned long)w);
  });
  reg("tests", "storage_texture_write_read", [] {
    auto l = lib(@"core");
    auto p = cps(fn(l, @"textureWrite")), q = cps(fn(l, @"textureRead"));
    auto t = tex(MTLPixelFormatR32Uint, 64, 64, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
    auto b = buf(4096 * 4);
    memset(b.contents, 0xcd, 4096 * 4);
    auto c = cmd(@"texture oracle");
    auto e = [c computeCommandEncoder];
    [e setTexture:t atIndex:0];
    dispatch2(e, p, 64, 64);
    [e endEncoding];
    e = [c computeCommandEncoder];
    [e setTexture:t atIndex:0];
    [e setBuffer:b offset:0 atIndex:0];
    dispatch2(e, q, 64, 64);
    [e endEncoding];
    done(c);
    checkU(b, 4096, [](uint32_t i) { return i % 64 + 17 * (i / 64); });
    return @"4096 texels exact; cross-encoder visibility";
  });
  reg("tests", "function_constants", [] {
    uint32_t k = 37;
    auto values = [MTLFunctionConstantValues new];
    [values setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
    auto p = cps(fnc(lib(@"special"), @"specialize", values));
    auto b = buf(N * 4);
    memset(b.contents, 0xcd, N * 4);
    auto c = cmd(@"specialization");
    auto e = [c computeCommandEncoder];
    [e setBuffer:b offset:0 atIndex:0];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    checkU(b, N, [](uint32_t i) { return i * 37 + 11; });
    return @"4096 specialized results";
  });
  reg("tests", "argument_buffer_texture_sampler", [] {
    auto f = fn(lib(@"argument"), @"argumentOracle");
    auto p = cps(f);
    auto enc = [f newArgumentEncoderWithBufferIndex:0];
    require(enc != nil && enc.encodedLength > 0, @"argument encoder unavailable");
    auto a = buf(N * 4), b = buf(N * 4), ab = buf(enc.encodedLength);
    for (uint32_t i = 0; i < N; i++) ((uint32_t *)a.contents)[i] = i;
    memset(b.contents, 0xcd, N * 4);
    auto t = tex(MTLPixelFormatRGBA8Unorm, 1, 1, MTLTextureUsageShaderRead, 1, hostTexStorage());
    uint8_t pixel[] = {73, 0, 0, 255};
    [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:pixel bytesPerRow:4];
    auto sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    auto s = [dev newSamplerStateWithDescriptor:sd];
    require(s != nil, @"sampler failed");
    [enc setArgumentBuffer:ab offset:0];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:1];
    [enc setTexture:t atIndex:2];
    [enc setSamplerState:s atIndex:3];
    auto c = cmd(@"argument buffer");
    auto e = [c computeCommandEncoder];
    [e useResource:a usage:MTLResourceUsageRead];
    [e useResource:b usage:MTLResourceUsageWrite];
    [e useResource:t usage:MTLResourceUsageRead];
    [e setBuffer:ab offset:0 atIndex:0];
    dispatch1(e, p, N);
    [e endEncoding];
    done(c);
    checkU(b, N, [](uint32_t i) { return i * 3 + 73; });
    return @"buffer pointers, texture and sampler validated";
  });
}

static void raster(NSString *mode) {
  auto l = lib(@"core");
  NSUInteger samples = [mode isEqualToString:@"msaa"] ? 4 : 1;
  bool depth = [mode isEqualToString:@"depth_stencil"], blend = [mode isEqualToString:@"blend"], indirect = [mode isEqualToString:@"indirect"],
       icb = [mode isEqualToString:@"icb"], indexed = [mode isEqualToString:@"indexed"];
  if (samples > 1 && ![dev supportsTextureSampleCount:samples]) skip(@"4x MSAA not advertised");
  auto d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = fn(l, @"testVert");
  d.fragmentFunction = fn(l, @"testFrag");
  d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
  d.rasterSampleCount = samples;
  d.supportIndirectCommandBuffers = icb;
  if (depth) {
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
  }
  if (blend) {
    auto a = d.colorAttachments[0];
    a.blendingEnabled = YES;
    a.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    a.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    a.sourceAlphaBlendFactor = MTLBlendFactorOne;
    a.destinationAlphaBlendFactor = MTLBlendFactorZero;
  }
  auto p = rps(d);
  auto target = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
  auto rt = samples > 1 ? tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget, samples) : target;
  auto pd = pass(rt);
  if (samples > 1) {
    pd.colorAttachments[0].resolveTexture = target;
    pd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
  }
  id<MTLDepthStencilState> ds = nil, dsEqual = nil;
  if (depth) {
    auto z = tex(MTLPixelFormatDepth32Float_Stencil8, 32, 32, MTLTextureUsageRenderTarget);
    pd.depthAttachment.texture = z;
    pd.depthAttachment.loadAction = MTLLoadActionClear;
    pd.depthAttachment.clearDepth = 1;
    pd.stencilAttachment.texture = z;
    pd.stencilAttachment.loadAction = MTLLoadActionClear;
    pd.stencilAttachment.clearStencil = 0;
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    auto s = [MTLStencilDescriptor new];
    s.depthStencilPassOperation = MTLStencilOperationReplace;
    dd.frontFaceStencil = s;
    dd.backFaceStencil = s;
    ds = [dev newDepthStencilStateWithDescriptor:dd];
    s.stencilCompareFunction = MTLCompareFunctionEqual;
    s.depthStencilPassOperation = MTLStencilOperationKeep;
    dd.frontFaceStencil = s;
    dd.backFaceStencil = s;
    dsEqual = [dev newDepthStencilStateWithDescriptor:dd];
    require(ds && dsEqual, @"depth stencil state failed");
  }
  auto c = cmd(mode);
  id<MTLBuffer> args = nil;
  if (indirect) {
    args = buf(16, MTLResourceStorageModePrivate);
    auto ce = [c computeCommandEncoder];
    [ce setBuffer:args offset:0 atIndex:0];
    dispatch1(ce, cps(fn(l, @"makeIndirect")), 1);
    [ce endEncoding];
  }
  auto e = [c renderCommandEncoderWithDescriptor:pd];
  [e setRenderPipelineState:p];
  float z = .3;
  simd_float4 color = {0, 1, 0, 1};
  if (blend) color = {1, 0, 0, .5};
  if (depth) {
    [e setDepthStencilState:ds];
    [e setStencilReferenceValue:5];
  }
  [e setVertexBytes:&z length:4 atIndex:0];
  [e setFragmentBytes:&color length:16 atIndex:0];
  if (indirect) {
    [e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:args indirectBufferOffset:0];
  } else if (indexed) {
    auto ib = buf(6);
    uint16_t ix[] = {0, 1, 2};
    memcpy(ib.contents, ix, 6);
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0];
  } else if (icb) {
    auto desc = [MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes = MTLIndirectCommandTypeDraw;
    desc.inheritPipelineState = YES;
    desc.inheritBuffers = NO;
    desc.maxVertexBufferBindCount = 1;
    desc.maxFragmentBufferBindCount = 1;
    auto ib = [dev newIndirectCommandBufferWithDescriptor:desc maxCommandCount:1 options:0];
    require(ib != nil, @"ICB allocation failed");
    auto zb = buf(4), cb = buf(16);
    memcpy(zb.contents, &z, 4);
    memcpy(cb.contents, &color, 16);
    auto rc = [ib indirectRenderCommandAtIndex:0];
    [rc setVertexBuffer:zb offset:0 atIndex:0];
    [rc setFragmentBuffer:cb offset:0 atIndex:0];
    [rc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    [e useResource:zb usage:MTLResourceUsageRead];
    [e useResource:cb usage:MTLResourceUsageRead];
    [e executeCommandsInBuffer:ib withRange:NSMakeRange(0, 1)];
    [e endEncoding];
    auto b = readback(c, target);
    done(c);
    checkPixel(b, 0, 255, 0, 255);
    return;
  } else {
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  }
  if (depth) {
    [e setDepthStencilState:dsEqual];
    [e setStencilReferenceValue:5];
    z = .8;
    color = {1, 0, 0, 1};
    [e setVertexBytes:&z length:4 atIndex:0];
    [e setFragmentBytes:&color length:16 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    z = .1;
    [e setStencilReferenceValue:7];
    [e setVertexBytes:&z length:4 atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  }
  [e endEncoding];
  auto b = readback(c, target);
  done(c);
  if (blend)
    checkPixel(b, 128, 0, 0, 128);
  else
    checkPixel(b, 0, 255, 0, 255);
}

static void registerCoreTests2() {
  for (NSString *n in @[ @"basic", @"blend", @"depth_stencil", @"msaa", @"indirect", @"icb", @"indexed" ])
    reg("tests", [@"raster_" stringByAppendingString:n].UTF8String, [=] {
      raster(n);
      return @"pixel readback matches CPU expectation";
    });
  reg("tests", "heap_blit_fence", [] {
    auto d = [MTLHeapDescriptor new];
    d.storageMode = MTLStorageModePrivate;
    auto sa = [dev heapBufferSizeAndAlignWithLength:4096 options:MTLResourceStorageModePrivate];
    d.size = sa.size + sa.align;
    auto h = [dev newHeapWithDescriptor:d];
    require(h != nil, @"heap allocation failed");
    auto a = [h newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
    require(a != nil, @"heap buffer failed");
    auto b = buf(4096);
    memset(b.contents, 0, 4096);
    auto fence = [dev newFence];
    require(fence != nil, @"fence failed");
    auto c = cmd(@"heap and fence");
    auto e = [c blitCommandEncoder];
    [e fillBuffer:a range:NSMakeRange(0, 4096) value:0x7b];
    [e updateFence:fence];
    [e endEncoding];
    e = [c blitCommandEncoder];
    [e waitForFence:fence];
    [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:4096];
    [e endEncoding];
    done(c);
    checkU(b, 1024, [](uint32_t) { return 0x7b7b7b7bu; });
    return @"4096 bytes verified";
  });
  reg("tests", "hardware_ray_intersection", [] {
    if (!dev.supportsRaytracing) skip(@"device does not advertise ray tracing");
    auto p = cps(fn(lib(@"ray"), @"rayOracle"));
    auto vb = buf(36);
    float v[] = {-1, -1, 0, 1, -1, 0, 0, 1, 0};
    memcpy(vb.contents, v, 36);
    auto g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = vb;
    g.vertexStride = 12;
    g.triangleCount = 1;
    g.opaque = YES;
    auto d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[ g ];
    auto sizes = [dev accelerationStructureSizesWithDescriptor:d];
    auto a = [dev newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    require(a != nil, @"acceleration structure allocation failed");
    auto scratch = buf(sizes.buildScratchBufferSize, MTLResourceStorageModePrivate);
    auto b = buf(256 * 4);
    memset(b.contents, 0xcd, 256 * 4);
    auto c = cmd(@"ray intersection");
    auto ae = [c accelerationStructureCommandEncoder];
    [ae buildAccelerationStructure:a descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
    [ae endEncoding];
    auto e = [c computeCommandEncoder];
    [e setAccelerationStructure:a atBufferIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    dispatch1(e, p, 256);
    [e endEncoding];
    done(c);
    checkU(b, 256, [](uint32_t i) { return 1 - i % 2; });
    return @"128 hits and 128 misses verified";
  });
  reg("tests", "mesh_shader", [] {
    if (![dev supportsFamily:MTLGPUFamilyMac2] && ![dev supportsFamily:MTLGPUFamilyApple7]) skip(@"Mac2 / Apple7 not advertised; mesh untested");
    auto l = lib(@"mesh");
    auto d = [MTLMeshRenderPipelineDescriptor new];
    d.maxTotalThreadsPerMeshThreadgroup = 1;
    d.meshFunction = fn(l, @"meshTriangle");
    d.fragmentFunction = fn(l, @"meshFrag");
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError *er = nil;
    double t = nowMs();
    auto p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&er];
    notePipeline(@"mesh", @[ @"meshTriangle", @"meshFrag" ], nowMs() - t);
    require(p != nil, err(er));
    auto tt = tex(MTLPixelFormatRGBA8Unorm, 32, 32, MTLTextureUsageRenderTarget);
    auto c = cmd(@"mesh oracle");
    auto e = [c renderCommandEncoderWithDescriptor:pass(tt)];
    [e setRenderPipelineState:p];
    [e drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    auto b = readback(c, tt);
    done(c);
    checkPixel(b, 0, 255, 0, 255);
    return @"mesh-generated triangle validated";
  });
  reg("tests", "texture_array_mipmaps", [] {
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:YES];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = 2;
    d.storageMode = hostTexStorage();
    d.usage = MTLTextureUsageShaderRead;
    auto t = [dev newTextureWithDescriptor:d];
    require(t != nil, @"array texture allocation failed");
    uint8_t p[256];
    for (NSUInteger a = 0; a < 2; a++) {
      for (int i = 0; i < 64; i++) {
        p[i * 4] = a ? 193 : 61;
        p[i * 4 + 1] = 0;
        p[i * 4 + 2] = 0;
        p[i * 4 + 3] = 255;
      }
      [t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:a withBytes:p bytesPerRow:32 bytesPerImage:256];
    }
    auto b = buf(64 * 4);
    memset(b.contents, 0xcd, 64 * 4);
    auto pso = cps(fn(lib(@"core"), @"arrayMipOracle"));
    auto c = cmd(@"array mipmaps");
    auto bl = [c blitCommandEncoder];
    [bl generateMipmapsForTexture:t];
    [bl endEncoding];
    auto e = [c computeCommandEncoder];
    [e setTexture:t atIndex:0];
    [e setBuffer:b offset:0 atIndex:0];
    dispatch1(e, pso, 64);
    [e endEncoding];
    done(c);
    checkU(b, 64, [](uint32_t i) { return (i / 4) % 2 ? 193 : 61; });
    return @"array layers, four mip levels and filtered sampling";
  });
  reg("tests", "compute_pipeline_reflection", [] {
    auto f = fn(lib(@"core"), @"integerOracle");
    NSError *er = nil;
    MTLComputePipelineReflection *reflection = nil;
    double t = nowMs();
    auto p = [dev newComputePipelineStateWithFunction:f
                                              options:MTLPipelineOptionArgumentInfo | MTLPipelineOptionBufferTypeInfo
                                           reflection:&reflection
                                                error:&er];
    notePipeline(@"compute+reflection", @[ @"integerOracle" ], nowMs() - t);
    require(p && reflection, err(er));
    bool in = false, out = false;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    for (MTLArgument *a in reflection.arguments) {
      if (a.type != MTLArgumentTypeBuffer || !a.active) continue;
      if (a.index == 0) in = true;
      if (a.index == 1) out = true;
    }
#pragma clang diagnostic pop
    require(in && out, @"expected two active buffer arguments at indices 0 and 1");
    return @"expected active buffer binding indices present";
  });
  reg("tests", "shared_event_cross_queue", [] {
    auto event = [dev newSharedEvent];
    if (!event) skip(@"shared event unavailable");
    auto other = [dev newCommandQueue];
    require(other != nil, @"second queue failed");
    auto a = buf(4096, MTLResourceStorageModePrivate), b = buf(4096);
    memset(b.contents, 0, 4096);
    auto c = cmd(@"producer");
    auto e = [c blitCommandEncoder];
    [e fillBuffer:a range:NSMakeRange(0, 4096) value:0x6a];
    [e endEncoding];
    [c encodeSignalEvent:event value:1];
    done(c);
    auto d = [other commandBuffer];
    d.label = @"consumer";
    [d encodeWaitForEvent:event value:1];
    e = [d blitCommandEncoder];
    [e copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:4096];
    [e endEncoding];
    done(d);
    require(event.signaledValue >= 1, @"signal not observed");
    checkU(b, 1024, [](uint32_t) { return 0x6a6a6a6au; });
    return @"two queues, signal and wait; producer completed first (shared_event_wait_before_signal tests the other order)";
  });
  reg("tests", "mps_matrix_multiply", [] {
    if (!MPSSupportsMTLDevice(dev)) skip(@"MPS not advertised");
    NSUInteger n = 32, row = n * 4;
    auto a = buf(n * row), b = buf(n * row), o = buf(n * row);
    auto av = (float *)a.contents, bv = (float *)b.contents, ov = (float *)o.contents;
    for (NSUInteger i = 0; i < n * n; i++) {
      av[i] = float(int(i % 7) - 3);
      bv[i] = float(int(i % 5) - 2);
      ov[i] = 123456.f;
    }
    auto d = [MPSMatrixDescriptor matrixDescriptorWithRows:n columns:n rowBytes:row dataType:MPSDataTypeFloat32];
    auto am = [[MPSMatrix alloc] initWithBuffer:a descriptor:d], bm = [[MPSMatrix alloc] initWithBuffer:b descriptor:d],
         om = [[MPSMatrix alloc] initWithBuffer:o descriptor:d];
    auto op = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                transposeLeft:NO
                                               transposeRight:NO
                                                   resultRows:n
                                                resultColumns:n
                                              interiorColumns:n
                                                        alpha:1
                                                         beta:0];
    require(op != nil, @"MPS op unavailable");
    auto c = cmd(@"MPS GEMM");
    [op encodeToCommandBuffer:c leftMatrix:am rightMatrix:bm resultMatrix:om];
    done(c);
    for (NSUInteger y = 0; y < n; y++)
      for (NSUInteger x = 0; x < n; x++) {
        float ref = 0;
        for (NSUInteger k = 0; k < n; k++) ref += av[y * n + k] * bv[k * n + x];
        require(std::isfinite(ov[y * n + x]) && fabsf(ov[y * n + x] - ref) < 0.001f,
                fmt(@"MPS matrix mismatch at %lu,%lu: got %g expected %g", (unsigned long)y, (unsigned long)x, ov[y * n + x], ref));
      }
    return @"1024 GEMM outputs matched CPU";
  });
  reg("tests", "metalfx_spatial", [] {
    if (![MTLFXSpatialScalerDescriptor supportsDevice:dev]) skip(@"MetalFX spatial not advertised");
    auto d = [MTLFXSpatialScalerDescriptor new];
    d.inputWidth = 64;
    d.inputHeight = 64;
    d.outputWidth = 128;
    d.outputHeight = 128;
    d.colorTextureFormat = MTLPixelFormatRGBA8Unorm;
    d.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
    auto sc = [d newSpatialScalerWithDevice:dev];
    require(sc != nil, @"MetalFX scaler creation failed");
    auto a = tex(MTLPixelFormatRGBA8Unorm, 64, 64, sc.colorTextureUsage | MTLTextureUsageRenderTarget),
         b = tex(MTLPixelFormatRGBA8Unorm, 128, 128, sc.outputTextureUsage);
    auto c = cmd(@"MetalFX spatial");
    auto pd = pass(a);
    pd.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
    auto e = [c renderCommandEncoderWithDescriptor:pd];
    [e endEncoding];
    sc.colorTexture = a;
    sc.outputTexture = b;
    sc.inputContentWidth = 64;
    sc.inputContentHeight = 64;
    [sc encodeToCommandBuffer:c];
    auto out = readback(c, b);
    done(c);
    checkPixel(out, 64, 128, 191, 255, 5, 128, 128);
    return @"constant color 2x upscale readback; not a full image-quality test";
  });
}
