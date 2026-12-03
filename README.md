# MetalTest 0.3: conformidad y rendimiento de un driver Metal, pensado para NullMoth

Benchmark propio en Objective-C++ y MSL. Ejecuta pruebas de conformidad con oráculo de CPU, microbenchmarks que aíslan
cada coste del driver, tiempos de compilación de pipelines y la escena de la 0.1 medida como un juego. Con
`--driver-log` comprueba, función por función, si el plugin de NullMoth la llevó por AIR a NIR o por SPIR-V.

No necesita sudo, ni tocar AMFI, ni cambiar nada del sistema. Como root el plugin ignora sus interruptores, así que no
uses sudo.

Antes se llamaba MetalAbyss. Cambió el nombre y nada más: mismas pruebas, mismos shaders y el mismo esquema de informe
(2), así que `compare.py` sigue leyendo los informes de MetalAbyss 0.1 y 0.2. Lo que cambia de nombre: el ejecutable
(`build/MetalTest`), la aplicación (`build/MetalTest.app`, identificador `org.metaltest.benchmark`), la variable interna
`METALTEST_ENV_APPLIED`, la clave `metaltest` del informe y la carpeta de resultados de la aplicación. Los resultados
de la aplicación con el nombre anterior siguen en `~/Library/Application Support/Metal Abyss/Results/`; para verlos en
el historial nuevo, muévelos a mano:

```bash
mkdir -p ~/Library/Application\ Support/MetalTest
mv ~/Library/Application\ Support/Metal\ Abyss/Results ~/Library/Application\ Support/MetalTest/
```

## Interfaz gráfica nativa (0.3)

La versión 0.3 conserva las suites, shaders y diagnósticos de la 0.2 y añade una aplicación SwiftUI/AppKit para macOS Intel y Apple Silicon (se compila para la arquitectura local). No necesita navegador, Python para la GUI, ni Vulkan en la aplicación.

```bash
bash build.sh
open "build/MetalTest.app"
```

También puedes abrir `Abrir MetalTest.command` desde Finder para compilar la primera vez y abrir la aplicación. Hace falta Xcode con Metal Toolchain. No uses sudo. La aplicación se firma localmente ad hoc, no está notarizada. Si el motor ya está compilado, `./build_gui.sh --reuse-engine` vuelve a empaquetarlo con la GUI. `./build.sh --cli-only` conserva el modo antiguo.

- Por defecto selecciona la escena 3D a 1080p, High, 30 segundos, dos fotogramas en vuelo y AIR → NIR solicitado. Pulsa **Iniciar benchmark**: se abre el render real en otra ventana nativa, con HUD, FPS, tiempo de GPU, resolución y contador de frames. El botón verde permite pantalla completa. La resolución interna permanece fija; el visor ajusta la imagen al tamaño de la ventana.
- Puedes cambiar la resolución de 720p a 8K, el preset, duración, VSync, número de fotogramas en vuelo, repeticiones y muestreo por pase. Extreme/8K pueden exceder la memoria disponible o activar el timeout; comienza por Light/1080p.
- **Todo** activa las cuatro suites. La selección individual se obtiene del registro real del motor. El panel no intenta utilizar Metal directamente: lanza un proceso de benchmark, captura su stdout/stderr en disco, lee el JSON que se actualiza tras cada prueba y conserva el registro si falla. Detener cancela el proceso y conserva los archivos parciales. No se promete que un bloqueo de toda la GPU o WindowServer permita seguir usando la GUI.
- El HUD y el gráfico usan la diferencia de fotogramas GPU completados por intervalo (~350 ms), no el contador de envíos a la cola. El tiempo GPU en vivo es la última muestra disponible. Las estadísticas finales mantienen el cálculo de la 0.2. Los FPS finales son de completado; no equivalen necesariamente a FPS presentados en pantalla.
- La selección Directo solicita `NVMTL_AIR_NIR=1`. El interruptor de fallback marca las rutas SPIR-V detectadas como FAIL, no impide que el driver use fallback. Los shaders sin línea de log siguen sin verificar. No confundir un PASS con un VERIFIED de AIR → NIR. Elige SPIR-V para crear una referencia y luego Directo para comparar. Mantén los mismos parámetros. Puedes seleccionar un JSON de referencia en el historial para comparar píxeles con el motor original.
- Las pestañas muestran estados, métricas, captura real, registro e historial. Los JSON, PNG, RGBA, CSV y logs se guardan en `~/Library/Application Support/MetalTest/Results/`, no dentro del bundle. Los informes conservan el esquema 2 para `compare.py`.
- La interfaz y el código del HUD son nuevos; la compilación y ejecución de Metal/SwiftUI requieren verificación en macOS. No se han modificado los shaders ni las pruebas de conformidad de la 0.2.

## Compilar y arrancar

```bash
./build.sh --cli-only      # cada .metal por separado: un shader que no compila solo tumba sus pruebas
./run.sh --list-tests      # qué hay
./run.sh                   # todo: pruebas, micro, compilación y escena 20 s, con el log del driver
```

Hace falta Xcode con la cadena de Metal (`xcodebuild -downloadComponent MetalToolchain` si `xcrun metal` no existe).
El resultado queda en `results/<fecha>.json` junto con `.log`, `.driver.log`, las capturas `.png` y las crudas `.rgba`.

## Qué mide y cómo

**Cuatro suites** (`--suites tests,micro,compile,scene` o `--tests-only`, `--micro-only`, `--compile-only`, `--scene-only`):

| Suite | Qué hay |
|---|---|
| `tests` | Las 23 pruebas de la 0.1 y 26 nuevas. Matemática con error en ULP por función frente a la especificación de Metal (23 funciones), half con redondeo exacto, 16 funciones enteras de 32 bits y 6 de 64 bits, SIMD y quad (prefijos, shuffles, ballot), grids no uniformes y de más de 65535 grupos, dispatch indirecto escrito por la GPU, heaps sin rastreo con barreras, eventos compartidos con el consumidor en cola antes que el productor, dos colas a la vez, texture buffers y offsets, managed buffers, vertex descriptors con instancias y baseVertex, puntos, líneas y tiras, discard con profundidad exportada, 8 render targets de formatos distintos, dual-source blending, posiciones de muestra programables, amplificación de vértices, raster order groups, teselación, 15 formatos de textura (incluido BC), modos de sampler, LOD clamp y comparación, cube y 3D, tablas de funciones visibles, binary archives. Todo con resultado esperado calculado en la CPU. |
| `micro` | Ida y vuelta de un command buffer, command buffers por segundo, coste por dispatch (serie y concurrente), coste por draw (mismo PSO, cambio de PSO, cambio de textura), ancho de banda (subida, bajada, copia y relleno en VRAM, copia por compute), GFLOPS FP32 y FP16, INT32 (con aviso si la fma no sale exacta, que indica que se partió en mul+add), muestras de textura por segundo, relleno 4K RGBA8 y RGBA16F con y sin blending, memoria de threadgroup, atómicos con 1, 32 y 1024 direcciones, ida y vuelta CPU→GPU→CPU por memoria compartida y subida de texturas. `--micro-quick` para tamaños pequeños. |
| `compile` | Compilación de pipelines de compute y de render en frío y otra vez con las mismas constantes, y varios a la vez con la API asíncrona. Separa lo que tarda Metal en especializar la función de lo que tarda el driver en crear el pipeline. |
| `scene` | La escena de la 0.1 (Mandelbulb por ray marching, MRT HDR, cubos instanciados, bloom por compute, composición). |

**Cada prueba guarda** su estado, tiempo de pared, tiempo de GPU (`GPUStartTime`/`GPUEndTime`), tiempo de compilación,
cada pipeline creado con sus funciones, CPU del proceso, memoria de la GPU y del proceso, estado térmico y las métricas
propias. Antes y después de cada prueba lee los contadores de fallos del driver (`debug.nvrm_xid_count`,
`nvrm_chan_recovered`, `nvrm_chan_gave_up`, `nvrm_chan_dropped`, `nvrm_bugchecks`...). Si alguno sube, la prueba es FAIL
aunque los datos salgan bien, porque el canal se reconstruyó por el camino.

**Cuelgues.** Ningún command buffer se espera con `waitUntilCompleted`. Todos tienen límite (`--timeout-ms`, 10 s). Si
uno no termina, el informe se escribe con `"hang"` y el proceso sale con código 3, sin quedarse colgado.

**Estadística.** Percentiles interpolados (los de numpy), 1 % low y 0,1 % low de verdad (media del 1 % más lento, no
1000/P99), tirones (fotogramas por encima de 2x y 3x la mediana), histograma, e intervalo bootstrap de la mediana y la
media con semilla fija. Los fotogramas de una ejecución están autocorrelacionados, así que el intervalo honesto es el de
varias ejecuciones: `--repeat N` en la escena y `run_matrix.sh` entre configuraciones.

**Escena.**
- `--inflight 1..4` fotogramas en vuelo, cada uno con sus propios recursos.
- Por fotograma guarda:
  - el intervalo entre fotogramas completados (de ahí salen los FPS);
  - el tiempo de GPU;
  - la latencia desde que empieza a prepararse hasta que la GPU acaba;
  - lo que tarda la CPU en codificarlo, y la CPU del proceso (el plugin corre dentro del proceso);
  - la espera del drawable y la presentación real, con `--window` (y `--vsync`, `--drawables 2|3`).
- Antes de medir hay un calentamiento (`--warmup-seconds`). La duración se da con `--seconds` o `--frames`, y `--repeat N` da el intervalo de confianza entre ejecuciones.
- **Tiempos por pase:** animate, fractal, geometría, bloom, composición y copia al drawable. Salen de una ejecución aparte y corta, para que las de FPS no paguen nada. El modo se elige con `--pass-timing`:
  - `auto` usa el mejor punto de muestreo de contadores que anuncie la GPU (etapa, encoder o blit);
  - si no hay ninguno, separa cada pase en su propio command buffer.
- `--csv` guarda cada fotograma.

**Imagen.** Cada captura (`--snapshot-frames 0,240`) se renderiza dos veces. Si salen distintas, el informe dice "NOT
deterministic". Se guarda en PNG y en crudo. `--reference otro/report.json` compara con las capturas de una ejecución de
confianza y da FAIL si no se cumplen los umbrales:
- PSNR mínimo (`--ref-psnr`, 30 dB);
- porcentaje máximo de píxeles malos (`--ref-bad-pct`, 1 %), contando como malos los que se pasan de `--ref-tolerance` (8).

También deja una imagen de diferencias amplificada.

## Lo propio de NullMoth

El plugin lee sus variables al cargarse y en release solo las acepta con `NVMTL_PROCESS_ENV=1`. MetalTest pone ese
entorno y se relanza solo, así que basta con las opciones:

| Opción | Efecto |
|---|---|
| `--driver-log` | El plugin escribe su log junto al informe (`NVMTL_LOG_PATH`). MetalTest lo lee y pone en cada prueba la ruta de cada función (`air_nir`, `spirv` o `unknown`), con el motivo si fue por SPIR-V, si salió de la caché, y los totales del driver. `air_to_nir_route` dice VERIFIED, PARTIAL, OFF o UNVERIFIED. |
| `--require-air-nir` | Una prueba cuya función fue por SPIR-V cuenta como FAIL. |
| `--air-nir on\|off` | `NVMTL_AIR_NIR=1/0`, para comparar los dos caminos. |
| `--driver-cold` | Apaga las cachés del driver (SPIR-V, constantes, reflexión, enlazado y la de Mesa): compilación de verdad en frío. |
| `--dispatch-time` | `NVMTL_DISPATCH_TIME=1`: el driver mide cada kernel con timestamps de Vulkan; el informe resume por kernel. |
| `--driver-env K=V` | Cualquier otro interruptor (por ejemplo `NVMTL_FETCH_DIRECT=0`). Se puede repetir. |

El informe identifica el driver:
- versión de `/Library/NullMoth/driver-version`;
- plugin, versión y SHA-256 de sus binarios y de `/Library/GPUBundles/nvmtl/*.dylib`;
- líneas activas y hash de `nvrm610.conf`;
- boot-args;
- imágenes del driver cargadas, con su UUID;
- propiedades del IORegistry de la GPU, incluida `NVAccelAirNir`.

Así dos informes solo se comparan sabiendo exactamente qué driver corría.

**Compilación en frío.** Cada pipeline de la suite `compile` lleva una constante nueva, así que no la encuentra ninguna
caché. Sin `--seed` cambia en cada ejecución. Con `--seed N` fijo, una segunda ejecución mide la caché de disco del
driver.

## Comparar

```bash
# A/B alternado: SPIR-V contra AIR a NIR, 3 veces cada uno, 20 s de pausa entre ejecuciones
./run_matrix.sh -n 3 -c 20 -- --suites micro,compile,scene --seconds 15
# otra comparación cualquiera
A="--driver-env NVMTL_FETCH_DIRECT=0" B="" ./run_matrix.sh -n 3 -- --micro-only
# dos informes sueltos, o grupos
python3 compare.py results/a.json results/b.json
python3 compare.py --group base results/a*.json --group nuevo results/b*.json --markdown cmp.md --fail-on-regression 5
# cada prueba en su propio proceso
SUITES=tests,micro ./run_isolated.sh
```

`compare.py` da:
- las pruebas que cambian de estado;
- las funciones que cambian de camino;
- cada métrica con su cambio y si es significativo (t de Welch al 95 % con varias ejecuciones; con una sola, solo el umbral);
- si las capturas son idénticas o, si no, su PSNR.

Sabe qué métricas mejoran al subir (FPS, GB/s, GFLOPS...) y cuáles al bajar (ms, µs, ULP). Para comparar bien:
- usa la misma máquina, resolución y modo de presentación;
- ejecuta varias veces;
- mira el campo `thermal` de cada ejecución.

## Lo que todavía no prueba

- Tile shaders e imageblocks.
- Texturas dispersas.
- ASTC.
- Funciones dinámicas y bibliotecas dinámicas.
- Ray tracing con funciones de intersección.
- Calidad de MetalFX con imágenes reales.
- La escena no tiene oráculo de píxel propio: se valida contra una ejecución de referencia (`--reference`) y por determinismo.
