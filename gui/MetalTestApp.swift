import SwiftUI
import AppKit
import Foundation
import UniformTypeIdentifiers
import Darwin

private let accent = Color(red: 0.69, green: 0.92, blue: 0.30)
private let panel = Color(red: 0.105, green: 0.12, blue: 0.15)
private let backdrop = Color(red: 0.055, green: 0.065, blue: 0.085)

struct TestItem: Identifiable, Hashable {
    let suite: String
    let name: String
    var id: String { name }
}
struct TestResult: Identifiable {
    let id: Int
    let name: String, suite: String, status: String, detail: String, route: String, duration: String
}
struct DisplayReport {
    var rows: [TestResult] = []
    var route = "Sin verificar", gpu = "—", driver = "—"
    var fps: Double?, low: Double?, p99: Double?, gpuMs: Double?
    var completed = false
    var snapshot: NSImage?
    var passes = 0, fails = 0, skipped = 0, air = 0, spv = 0, unknown = 0
    var hasRoutes = false
    var metrics: [(String, String)] = []
    var imageValidation = "—"
    init() {}
    init(_ d: [String: Any], at url: URL) {
        route = d["air_to_nir_route"] as? String ?? "Sin verificar"
        gpu = d["gpu"] as? String ?? "—"
        let driverInfo = d["driver"] as? [String: Any] ?? [:]
        driver = driverInfo["nullmoth_driver_version"] as? String ?? driverInfo["plugin_version"] as? String ?? "—"
        completed = d["complete"] as? Bool ?? false
        let b = d["benchmark"] as? [String: Any] ?? [:]
        let scene = d["scene"] as? [String: Any] ?? [:]
        let across = scene["across_runs"] as? [String: Any] ?? [:]
        fps = across["fps_mean"] as? Double ?? b["fps_wall"] as? Double
        low = b["one_percent_low_fps"] as? Double
        p99 = b["p99_frame_ms"] as? Double
        gpuMs = b["gpu_median_ms"] as? Double
        let counts = d["air_to_nir_counts"] as? [String: Int] ?? [:]
        hasRoutes = !counts.isEmpty
        air = counts["air_nir"] ?? 0; spv = counts["spirv"] ?? 0; unknown = counts["unknown"] ?? 0
        for (i, t) in (d["tests"] as? [[String: Any]] ?? []).enumerated() {
            let name = t["test"] as? String ?? "?", status = t["status"] as? String ?? "?"
            let routes = t["route"] as? [String: String] ?? [:]
            let r = routes.isEmpty ? "—" : ["air_nir", "spirv", "unknown"].map { key in
                "\(key): \(routes.values.filter { $0 == key }.count)"
            }.joined(separator: " · ") + "\n" + routes.keys.sorted().map { "\($0) → \(routes[$0] ?? "unknown")" }.joined(separator: "\n")
            rows.append(TestResult(id: i, name: name, suite: t["suite"] as? String ?? "", status: status,
                                   detail: t["detail"] as? String ?? "", route: r,
                                   duration: (t["wall_ms"] as? Double).map { String(format: "%.1f ms", $0) } ?? "—"))
            if status == "PASS" { passes += 1 } else if status == "FAIL" || status == "TIMEOUT" { fails += 1 } else if status == "UNSUPPORTED" { skipped += 1 }
            for (k,v) in (t["metrics"] as? [String: Any] ?? [:]).sorted(by: {$0.key < $1.key}) {
                if let n = v as? NSNumber { metrics.append(("\(name) / \(k)", String(format: "%.5g", n.doubleValue))) }
            }
        }
        if let s = (scene["snapshots"] as? [[String: Any]])?.first {
            if let path = s["png"] as? String {
                let original = URL(fileURLWithPath: path)
                let local = url.deletingLastPathComponent().appendingPathComponent(original.lastPathComponent)
                snapshot = NSImage(contentsOf: local) ?? NSImage(contentsOf: original)
            }
            imageValidation = (s["deterministic"] as? Bool == true) ? "Captura reproducible" : "Captura no determinista / sin confirmar"
            if let validation = scene["image_validation"] as? [String: Any] { imageValidation += " · \(validation)" }
        }
    }
}

final class BenchmarkModel: ObservableObject {
    @Published var devices = ["NVIDIA"]
    @Published var device = "NVIDIA"
    @Published var catalog: [TestItem] = []
    @Published var suites: Set<String> = ["scene"]
    @Published var only: Set<String> = []
    @Published var preset = "high"
    @Published var resolution = "1920×1080"
    @Published var seconds = 30
    @Published var inflight = 2
    @Published var repetitions = 1
    @Published var timing = "auto"
    @Published var road = "on"
    @Published var window = true
    @Published var vsync = false
    @Published var requireAIR = true
    @Published var cold = false
    @Published var quick = false
    @Published var csv = true
    @Published var reference: URL?
    @Published var running = false
    @Published var stopping = false
    @Published var status = "Listo para iniciar"
    @Published var currentTest = "—"
    @Published var progress = 0.0
    @Published var liveFPS: Double?
    @Published var liveGPU: Double?
    @Published var liveFrames = 0
    @Published var historyFPS: [Double] = []
    @Published var logs: [String] = []
    @Published var display = DisplayReport()
    @Published var resultsURL: URL?
    @Published var history: [URL] = []
    @Published var errorText: String?
    @Published var tab = "Resultados"
    private var process: Process?, timer: Timer?, outputHandle: FileHandle?, reader: FileHandle?
    private var lineBuffer = Data(), cancelled = false, lastReportData: Data?
    private var completedExpected = 1, expectedTests = 1, selectedScene = true, repetitionsAtStart = 1
    private var activeSuite = "", activeRun = 0
    private let fm = FileManager.default
    private var resourceDir: URL { Bundle.main.resourceURL! }
    private var engine: URL { Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/MetalTestEngine") }
    private var directory: URL { fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("MetalTest/Results", isDirectory: true) }

    init() { reloadHistory(); discover() }
    func reloadHistory() {
        try? fm.createDirectory(at: directory, withIntermediateDirectories: true)
        history = ((try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "json" }.sorted { $0.lastPathComponent > $1.lastPathComponent }
    }
    func discover() {
        guard !running else { return }
        let engineURL = engine
        DispatchQueue.global(qos: .utility).async { [weak self] in
            func get(_ arg: String) -> String {
                let p = Process(), pipe = Pipe(); p.executableURL = engineURL; p.arguments = [arg]
                p.standardOutput = pipe; p.standardError = FileHandle.nullDevice
                do { try p.run(); let data = pipe.fileHandleForReading.readDataToEndOfFile(); p.waitUntilExit(); return String(decoding: data, as: UTF8.self) } catch { return "" }
            }
            let list = get("--list-tests").split(separator: "\n").compactMap { line -> TestItem? in
                let a = line.split(separator: "\t"); guard a.count == 2 else { return nil }; return TestItem(suite: String(a[0]), name: String(a[1]))
            }
            let names = get("--list").split(separator: "\n").compactMap { line -> String? in
                guard line.hasPrefix("GPU "), let r = line.range(of: " registryID=") else { return nil }
                return String(line[line.index(line.startIndex, offsetBy: 4)..<r.lowerBound])
            }
            DispatchQueue.main.async {
                guard let self = self else { return }; self.catalog = list
                if !names.isEmpty { self.devices = names; if !self.running { self.device = names.first(where: { $0.localizedCaseInsensitiveContains("NVIDIA") }) ?? names[0] } }
            }
        }
    }
    func chooseReference() {
        let p = NSOpenPanel(); p.allowedContentTypes = [.json]; p.allowsMultipleSelection = false; p.canChooseDirectories = false
        if p.runModal() == .OK { reference = p.url }
    }
    func reveal() { NSWorkspace.shared.activateFileViewerSelecting([resultsURL ?? directory]) }
    func load(_ url: URL) {
        guard !running else { return }
        resultsURL = url; lastReportData = nil; display = DisplayReport(); readReport(); status = "Informe guardado · \(url.deletingPathExtension().lastPathComponent)"
        liveFPS = nil; liveGPU = nil; historyFPS = []; progress = display.completed ? 1 : 0; currentTest = "—"; logs = []
        let log = url.deletingPathExtension().appendingPathExtension("log")
        if let handle = try? FileHandle(forReadingFrom: log) {
            let size = (try? handle.seekToEnd()) ?? 0
            try? handle.seek(toOffset: size > 100_000 ? size - 100_000 : 0)
            let data = (try? handle.readToEnd()) ?? Data(); try? handle.close()
            logs = Array(String(decoding: data, as: UTF8.self).split(separator: "\n").map(String.init).filter {!$0.hasPrefix("MT_UI_")}.suffix(500))
        }
        tab = "Resultados"
    }
    func start() {
        guard !running, !suites.isEmpty else { return }
        let chosen = catalog.filter { suites.contains($0.suite) && (only.isEmpty || only.contains($0.name)) }
        if !catalog.isEmpty && chosen.isEmpty { errorText = "No hay pruebas seleccionadas."; return }
        selectedScene = catalog.isEmpty ? suites.contains("scene") : chosen.contains { $0.suite == "scene" }
        expectedTests = max(1, chosen.count); completedExpected = 0; repetitionsAtStart = repetitions
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            let date = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
            let url = directory.appendingPathComponent("\(date)-\(UUID().uuidString.prefix(6)).json")
            let log = url.deletingPathExtension().appendingPathExtension("log")
            guard fm.createFile(atPath: log.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
            let wh = try FileHandle(forWritingTo: log), rh = try FileHandle(forReadingFrom: log)
            let res = resolution.split(separator: "×").map(String.init)
            var args = ["--libs", resourceDir.path, "--output", url.path, "--device", device, "--suites", suites.sorted().joined(separator: ","), "--gui-progress", "--driver-log", "--preset", preset, "--width", res[0], "--height", res[1], "--seconds", String(seconds), "--inflight", String(inflight), "--repeat", String(repetitions), "--pass-timing", timing, "--seed", "20261202"]
            if !only.isEmpty { args += ["--only", only.sorted().joined(separator: ",")] }
            if road != "auto" { args += ["--air-nir", road] }
            if requireAIR && road != "off" { args.append("--require-air-nir") }
            if selectedScene && window { args.append("--window"); if vsync { args.append("--vsync") } }
            if cold { args.append("--driver-cold") }; if quick { args.append("--micro-quick") }; if csv { args.append("--csv") }
            if let ref = reference, selectedScene { args += ["--reference", ref.path] }
            let p = Process(); p.executableURL = engine; p.arguments = args; p.currentDirectoryURL = directory
            var env = ProcessInfo.processInfo.environment; env.removeValue(forKey: "METALTEST_ENV_APPLIED"); p.environment = env
            p.standardOutput = wh; p.standardError = wh
            do { try p.run() } catch { try? wh.close(); try? rh.close(); throw error }
            process = p; outputHandle = wh; reader = rh; resultsURL = url; lastReportData = nil; lineBuffer = Data()
            logs = []; display = DisplayReport(); historyFPS = []; liveFPS = nil; liveGPU = nil; liveFrames = 0
            progress = 0; currentTest = "Inicializando Metal"; activeSuite = ""; activeRun = 0; status = "Ejecutando · \(device)"; running = true; stopping = false; cancelled = false; tab = "Resultados"
            timer = Timer.scheduledTimer(withTimeInterval: 0.45, repeats: true) { [weak self] _ in self?.poll() }
        } catch { errorText = "No se pudo iniciar el motor: \(error.localizedDescription)" }
    }
    func stop() {
        guard let p = process, p.isRunning, !stopping else { return }
        cancelled = true; stopping = true; status = "Deteniendo prueba…"; p.terminate()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self, weak p] in
            if let p = p, self?.process === p, p.isRunning { Darwin.kill(p.processIdentifier, SIGKILL) }
        }
    }
    private func parseLine(_ line: String) {
        let a = line.components(separatedBy: "\t")
        if a.first == "MT_UI_TEST", a.count >= 3 {
            activeSuite = a[1]; currentTest = a[2]; status = "Ejecutando · \(a[1])"; activeRun = 0
        } else if a.first == "MT_UI_PHASE", a.count >= 3 {
            activeRun = Int(a[2]) ?? 0
            switch a[1] { case "warmup": status = "Calentamiento de GPU"; case "measurement": status = "Escena 3D · ejecución \(activeRun + 1)"; case "pass_timing": status = "Midiendo pases por separado"; case "snapshots": status = "Validando capturas"; default: break }
        } else if a.first == "MT_UI_FRAME", a.count == 8 {
            if a[2] == "measurement" {
                liveFPS = Double(a[5]); liveGPU = Double(a[6]).flatMap { $0.isFinite ? $0 : nil }; liveFrames = Int(a[4]) ?? 0
                if let fps = liveFPS, fps.isFinite { historyFPS.append(fps); if historyFPS.count > 240 { historyFPS.removeFirst() } }
                let fraction = min(1, max(0, Double(a[7]) ?? 0))
                progress = min(0.995, (Double(completedExpected) + (Double(activeRun) + fraction)/Double(repetitionsAtStart))/Double(expectedTests))
            }
        } else if !line.isEmpty {
            logs.append(line); if logs.count > 500 { logs.removeFirst(logs.count - 500) }
        }
    }
    private func consume(_ data: Data, final: Bool = false) {
        lineBuffer.append(data)
        while let i = lineBuffer.firstIndex(of: 10) {
            let line = String(decoding: lineBuffer.prefix(upTo: i), as: UTF8.self)
            lineBuffer.removeSubrange(...i); parseLine(line)
        }
        if final && !lineBuffer.isEmpty { parseLine(String(decoding: lineBuffer, as: UTF8.self)); lineBuffer = Data() }
        if lineBuffer.count > 1_000_000 { lineBuffer = Data() }
    }
    private func readReport() {
        guard let url = resultsURL, let data = try? Data(contentsOf: url), data != lastReportData,
              let d = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return }
        lastReportData = data; display = DisplayReport(d, at: url)
        completedExpected = display.rows.count
        if running && activeSuite != "scene" { progress = min(0.995, Double(completedExpected)/Double(expectedTests)) }
    }
    private func poll() {
        guard let p = process else { return }
        if let data = try? reader?.read(upToCount: 262_144), !data.isEmpty { consume(data) }
        readReport()
        guard !p.isRunning else { return }
        while let data = try? reader?.read(upToCount: 262_144), !data.isEmpty { consume(data) }
        consume(Data(), final: true); readReport(); timer?.invalidate(); timer = nil
        try? outputHandle?.close(); try? reader?.close(); outputHandle = nil; reader = nil; process = nil
        running = false; stopping = false
        if cancelled { status = "Interrumpido por el usuario · informe parcial" }
        else if p.terminationReason == .uncaughtSignal { status = "El motor terminó por señal \(p.terminationStatus) · revisar registro" }
        else if p.terminationStatus == 0 && display.completed { status = "Finalizado · consultar conformidad y ruta"; progress = 1 }
        else if display.completed { status = "Finalizado con fallos · código \(p.terminationStatus)"; progress = 1 }
        else { status = "Ejecución incompleta · código \(p.terminationStatus)" }
        currentTest = "—"; reloadHistory()
    }
    func terminateForExit() { if let p = process, p.isRunning { p.terminate(); Darwin.kill(p.processIdentifier, SIGKILL) } }
}

struct Panel<Content: View>: View {
    let content: Content
    init(@ViewBuilder content: () -> Content) { self.content = content() }
    var body: some View { content.padding(16).frame(maxWidth: .infinity, alignment: .leading).background(panel, in: RoundedRectangle(cornerRadius: 12)).overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.white.opacity(0.07))) }
}
struct MetricCard: View {
    let title: String, value: String, unit: String
    var body: some View { Panel { VStack(alignment: .leading, spacing: 7) { Text(title.uppercased()).font(.system(size: 10, weight: .semibold)).foregroundStyle(.secondary); HStack(alignment: .firstTextBaseline, spacing: 4) { Text(value).font(.system(size: 29, weight: .semibold, design: .monospaced)).foregroundStyle(accent); Text(unit).font(.caption).foregroundStyle(.secondary) } } } }
}
struct FPSGraph: View {
    let values: [Double]
    var body: some View {
        Canvas { context, size in
            for i in 0...4 { var grid = Path(); let y = size.height * CGFloat(i)/4; grid.move(to: CGPoint(x:0,y:y)); grid.addLine(to: CGPoint(x:size.width,y:y)); context.stroke(grid, with: .color(.white.opacity(0.08)), lineWidth: 1) }
            guard values.count > 1 else { return }
            let top = max(30, values.max() ?? 30), n = values.count - 1
            var line = Path(); for (i,v) in values.enumerated() { let p = CGPoint(x: size.width*CGFloat(i)/CGFloat(n), y: size.height*(1-CGFloat(v/top))); if i == 0 { line.move(to:p) } else { line.addLine(to:p) } }
            var area = line; area.addLine(to: CGPoint(x:size.width,y:size.height)); area.addLine(to:CGPoint(x:0,y:size.height)); area.closeSubpath()
            context.fill(area, with: .linearGradient(Gradient(colors:[accent.opacity(0.24),accent.opacity(0.01)]),startPoint:.zero,endPoint:CGPoint(x:0,y:size.height)))
            context.stroke(line, with: .color(accent), style: StrokeStyle(lineWidth: 2, lineJoin: .round))
        }.frame(height: 80).accessibilityLabel("Historial de FPS en vivo")
    }
}
struct Dashboard: View {
    @ObservedObject var m: BenchmarkModel
    @State private var filter = ""
    @State private var selection: Int?
    @State private var showTests = false
    private let presets = [("light","Light"),("high","High"),("extreme","Extreme")]
    private func val(_ v: Double?, _ digits: Int = 1) -> String { guard let v = v, v.isFinite else { return "—" }; return String(format:"%.*f",digits,v) }
    private func suiteToggle(_ key: String, _ title: String) -> some View {
        Toggle(title, isOn: Binding(get: { m.suites.contains(key) }, set: { if $0 { m.suites.insert(key) } else { m.suites.remove(key) }; m.only.removeAll() }))
    }
    private var visibleRows: [TestResult] { m.display.rows.filter { filter.isEmpty || "\($0.name) \($0.status) \($0.suite)".localizedCaseInsensitiveContains(filter) } }
    private var config: some View {
        VStack(alignment: .leading, spacing: 15) {
            Text("CONFIGURACIÓN").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            VStack(alignment:.leading, spacing: 8) {
                Text("Dispositivo Metal").font(.caption).foregroundStyle(.secondary)
                Picker("GPU", selection: $m.device) { ForEach(m.devices, id: \.self) { Text($0).tag($0) } }.labelsHidden()
                TextField("Nombre de GPU", text: $m.device).font(.caption).textFieldStyle(.roundedBorder)
                Button("Detectar GPU y pruebas") { m.discover() }.font(.caption)
            }
            Divider()
            Text("Pruebas").font(.headline)
            suiteToggle("scene", "Escena 3D (VSBM)")
            suiteToggle("tests", "Conformidad Metal")
            suiteToggle("micro", "Microbenchmarks GPU")
            suiteToggle("compile", "Compilación de shaders")
            Button(m.only.isEmpty ? "Elegir pruebas individuales…" : "\(m.only.count) pruebas seleccionadas…") { showTests = true }.font(.caption).disabled(m.catalog.isEmpty)
            HStack { Button("Solo 3D") { m.suites = ["scene"]; m.only = [] }; Button("Todo") { m.suites = ["scene","tests","micro","compile"]; m.only = [] } }.font(.caption)
            Divider()
            Text("Escena").font(.headline)
            Picker("Calidad",selection:$m.preset) { ForEach(presets,id:\.0) { Text($0.1).tag($0.0) } }.pickerStyle(.segmented)
            Picker("Resolución",selection:$m.resolution) { ForEach(["1280×720","1920×1080","2560×1440","3840×2160","7680×4320"],id:\.self){Text($0).tag($0)} }
            Picker("Duración",selection:$m.seconds) { ForEach([10,20,30,60,120,300,600,1800,3600],id:\.self){Text("\($0) s").tag($0)} }
            Picker("Frames en vuelo",selection:$m.inflight) { ForEach(1...4,id:\.self){Text("\($0)").tag($0)} }
            Picker("Repeticiones",selection:$m.repetitions) { ForEach([1,2,3,5],id:\.self){Text("\($0)").tag($0)} }
            Toggle("Ventana 3D en directo",isOn:$m.window)
            Toggle("VSync (limita presentación)",isOn:$m.vsync).disabled(!m.window)
            Picker("Tiempos por pase",selection:$m.timing) { ForEach(["auto","stage","encoder","blit","split","counters","off"],id:\.self){Text($0).tag($0)} }
            Divider()
            Text("Ruta del driver").font(.headline)
            Picker("AIR → NIR",selection:$m.road) { Text("Directo").tag("on"); Text("SPIR-V").tag("off"); Text("Auto").tag("auto") }.pickerStyle(.segmented)
            Toggle("Marcar fallback SPIR-V como FAIL",isOn:$m.requireAIR).disabled(m.road == "off")
            Text("Solicita la ruta; no bloquea el fallback. Los shaders sin log siguen sin verificar.").font(.caption2).foregroundStyle(.secondary)
            Toggle("Cachés del driver desactivadas",isOn:$m.cold)
            Toggle("Microbenchmarks rápidos",isOn:$m.quick)
            Toggle("Guardar CSV por fotograma",isOn:$m.csv)
            HStack { Button("Referencia JSON…") { m.chooseReference() }; if m.reference != nil { Button("Quitar") { m.reference = nil } } }.font(.caption)
            if let r = m.reference { Text(r.lastPathComponent).font(.caption2).lineLimit(2) }
        }.disabled(m.running)
    }
    private var controls: some View {
        VStack(spacing: 0) {
            ScrollView { config.padding(18) }
            Divider()
            VStack(spacing: 8) {
                Button { if m.running { m.stop() } else { m.start() } } label: { Label(m.running ? "Detener" : "Iniciar benchmark", systemImage: m.running ? "stop.fill" : "play.fill").font(.headline).frame(maxWidth:.infinity).padding(.vertical,9).foregroundStyle(.black) }.buttonStyle(.borderedProminent).tint(m.running ? .orange : accent).disabled(m.stopping || (!m.running && m.suites.isEmpty))
                Button("Abrir carpeta de resultados") { m.reveal() }.buttonStyle(.plain).font(.caption).foregroundStyle(.secondary)
            }.padding(16)
        }.frame(width: 310).background(panel)
    }
    private var header: some View {
        HStack(alignment: .center) {
            VStack(alignment:.leading, spacing:4) { HStack(spacing:8) { Image(systemName:"cube.transparent").font(.title2).foregroundStyle(accent); Text("METALTEST").font(.system(size:25,weight:.bold,design:.monospaced)); Text("0.3").font(.caption.monospaced()).foregroundStyle(.secondary) }; Text("Native Metal · Driver validation lab").font(.caption).foregroundStyle(.secondary) }
            Spacer(); VStack(alignment:.trailing,spacing:4) { Text(m.status).font(.caption.weight(.semibold)).foregroundStyle(m.running ? accent : .primary).lineLimit(2); Text(m.display.gpu == "—" ? m.device : m.display.gpu).font(.caption2).foregroundStyle(.secondary); if m.display.driver != "—" { Text("Driver \(m.display.driver)").font(.caption2).foregroundStyle(.secondary) } }
        }
    }
    private var mainContent: some View {
        VStack(alignment:.leading,spacing:14) {
            header
            ProgressView(value:m.progress).tint(accent)
            HStack { Text(m.currentTest).font(.caption.monospaced()).lineLimit(1); Spacer(); Text("\(Int(m.progress*100)) %").font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
            HStack(spacing:9) { MetricCard(title:m.running ? "FPS en vivo" : "FPS medio",value:val(m.running ? m.liveFPS : m.display.fps),unit:"fps"); MetricCard(title:"GPU",value:val(m.running ? m.liveGPU : m.display.gpuMs,2),unit:"ms"); MetricCard(title:"1% low · run 1",value:val(m.display.low),unit:"fps"); MetricCard(title:"P99 · run 1",value:val(m.display.p99,2),unit:"ms") }
            Panel { VStack(alignment:.leading,spacing:7) {
                HStack { Text("RENDER EN TIEMPO REAL").font(.caption.weight(.semibold)).foregroundStyle(.secondary); Spacer(); Text("\(m.liveFrames) frames · GPU completados").font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
                FPSGraph(values:m.historyFPS)
                Text(m.running ? "La escena Metal se abre en su propia ventana. Pulsa el botón verde para pantalla completa." : "El gráfico usa fotogramas completados por GPU, no fotogramas generados.").font(.caption2).foregroundStyle(.secondary)
            } }
            Panel { VStack(alignment:.leading, spacing:8) {
                HStack { Text("AIR → NIR").font(.headline); Spacer(); Text("PASS \(m.display.passes)   FAIL \(m.display.fails)   N/A \(m.display.skipped)").font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
                Text(m.display.route).font(.caption).textSelection(.enabled).foregroundStyle(m.display.route.hasPrefix("VERIFIED") ? accent : .primary)
                if m.display.hasRoutes { HStack { Text("\(m.display.air) directos").foregroundStyle(accent); Text("\(m.display.spv) SPIR-V").foregroundStyle(.orange); Text("\(m.display.unknown) desconocidos").foregroundStyle(.secondary) }.font(.caption.monospacedDigit()) }
            } }
            Picker("Vista",selection:$m.tab) { ForEach(["Resultados","Captura","Métricas","Registro","Historial"],id:\.self){Text($0).tag($0)} }.pickerStyle(.segmented).labelsHidden()
            tabView.frame(minHeight: 180,maxHeight:.infinity)
        }.padding(20)
    }
    @ViewBuilder private var tabView: some View {
        switch m.tab {
        case "Resultados":
            VStack(alignment:.leading,spacing:7) {
                TextField("Filtrar por nombre, estado o suite",text:$filter).textFieldStyle(.roundedBorder)
                Table(visibleRows,selection:$selection) {
                    TableColumn("Prueba") { Text($0.name).font(.caption.monospaced()).lineLimit(1) }
                    TableColumn("Estado") { r in Text(r.status).font(.caption.weight(.semibold)).foregroundStyle(r.status == "PASS" ? accent : r.status == "FAIL" || r.status == "TIMEOUT" ? .red : .secondary) }.width(min:65,ideal:95)
                    TableColumn("Tiempo") { Text($0.duration).font(.caption.monospacedDigit()) }.width(min:55,ideal:80)
                }
                if let id = selection, let r = m.display.rows.first(where: {$0.id == id}) { ScrollView { VStack(alignment:.leading,spacing:5) { Text(r.name).font(.caption.weight(.bold)); Text(r.route).font(.caption.monospaced()).foregroundStyle(.secondary); Text(r.detail).font(.caption).textSelection(.enabled) }.frame(maxWidth:.infinity,alignment:.leading) }.frame(maxHeight:90) }
            }
        case "Captura":
            if let image = m.display.snapshot { VStack { Image(nsImage:image).resizable().aspectRatio(contentMode:.fit); Text(m.display.imageValidation).font(.caption).lineLimit(3) }.frame(maxWidth:.infinity,maxHeight:.infinity) }
            else { Text("La captura real aparecerá al finalizar la escena.").foregroundStyle(.secondary).frame(maxWidth:.infinity,maxHeight:.infinity) }
        case "Métricas":
            ScrollView { LazyVStack(alignment:.leading,spacing:6) { ForEach(m.display.metrics.indices,id:\.self) { i in HStack { Text(m.display.metrics[i].0).font(.caption); Spacer(); Text(m.display.metrics[i].1).font(.caption.monospacedDigit()).foregroundStyle(accent) }; Divider() } }.padding(8) }
        case "Registro":
            ScrollViewReader { proxy in ScrollView { LazyVStack(alignment:.leading,spacing:3) { ForEach(m.logs.indices,id:\.self) { i in Text(m.logs[i]).font(.system(size:11,design:.monospaced)).textSelection(.enabled).frame(maxWidth:.infinity,alignment:.leading) }; Color.clear.frame(height:1).id("end") }.padding(8) }.onChange(of:m.logs.count) { _ in proxy.scrollTo("end",anchor:.bottom) } }
        case "Historial":
            ScrollView { LazyVStack(alignment:.leading) { ForEach(m.history,id:\.self) { u in HStack { Button(u.deletingPathExtension().lastPathComponent) { m.load(u) }.disabled(m.running); Spacer(); Button("Referencia") { m.reference = u }.disabled(m.running) }.font(.caption); Divider() } }.padding(8) }
        default: EmptyView()
        }
    }
    var body: some View {
        HStack(spacing:0) { controls; mainContent.frame(maxWidth:.infinity,maxHeight:.infinity) }.background(backdrop).preferredColorScheme(.dark)
            .frame(minWidth: 1010, minHeight: 700)
            .sheet(isPresented:$showTests) {
                VStack(alignment:.leading,spacing:12) {
                    Text("Selección de pruebas").font(.title2.bold()); Text("Sin selección explícita se ejecutan todas las pruebas de las suites activadas.").font(.caption).foregroundStyle(.secondary)
                    ScrollView { VStack(alignment:.leading,spacing:6) { ForEach(m.catalog.filter{m.suites.contains($0.suite)}) { t in Toggle("\(t.suite) · \(t.name)",isOn:Binding(get:{m.only.contains(t.name)},set:{if $0 {m.only.insert(t.name)} else {m.only.remove(t.name)}})).font(.system(.caption,design:.monospaced)) } } }
                    HStack { Button("Todas (sin filtro)") { m.only.removeAll() }; Spacer(); Button("Aceptar") { showTests=false }.keyboardShortcut(.defaultAction) }
                }.padding(22).frame(width:660,height:540)
            }
            .alert("MetalTest",isPresented:Binding(get:{m.errorText != nil},set:{if !$0 {m.errorText=nil}})) { Button("Aceptar",role:.cancel){m.errorText=nil} } message: { Text(m.errorText ?? "") }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    static weak var model: BenchmarkModel?
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { Self.model?.terminateForExit() }
}
@main struct MetalTestApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var model = BenchmarkModel()
    var body: some Scene {
        WindowGroup("MetalTest") { Dashboard(m:model).onAppear { AppDelegate.model = model } }.defaultSize(width:1200,height:830)
    }
}
