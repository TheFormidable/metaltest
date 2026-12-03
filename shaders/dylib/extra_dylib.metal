// MetalTest: biblioteca dinámica de Metal (MTLLibraryTypeDynamic) para extra_dynamic_library. build.sh la compila con
// -dynamiclib antes que extra.metal, que la enlaza (-lextra_dylib) y la carga en tiempo de ejecución por preloadedLibraries.
#include <metal_stdlib>
using namespace metal;
float extraScale(float x) { return fma(x, 3.0f, 1.0f); }
