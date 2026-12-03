#!/usr/bin/env python3
"""Compara informes de MetalTest (y los de MetalAbyss 0.1 y 0.2, su nombre anterior).

  compare.py base.json nuevo.json                         una ejecución contra otra
  compare.py --group A a1.json a2.json --group B b1.json   grupos de ejecuciones (run_matrix.sh)
  compare.py --summary *.json                              resumen de cada informe
Opciones: --markdown salida.md  --fail-on-regression PORCENTAJE  --all (todas las métricas, no solo las que cambian)

Con varias ejecuciones por grupo usa la t de Welch al 95 %: una diferencia solo cuenta si es significativa Y supera el
umbral. Con una sola ejecución por grupo no hay varianza: solo el umbral (y se avisa).
"""
import json
import math
import os
import sys

HIGHER = ("fps", "gbps", "gflops", "per_s", "speedup", "gsamples", "gpixels", "greads", "gmads", "overlap", "hit",
          "exact", "formats_checked", "command_buffers_per_s")
LOWER = ("_ms", "_us", "latency", "ulp", "max_abs", "bytes_delta", "drops", "not_presented", "over_2x", "over_3x")
T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086]


def t95(df):
    if not df or df < 1:
        return float("nan")
    return T95[int(df)] if df <= 20 else 1.96 + 2.4 / df


def direction(name):
    n = name.lower()
    if any(k in n for k in HIGHER):
        return 1
    if any(k in n for k in LOWER):
        return -1
    return 0


def load(path):
    with open(path) as f:
        r = json.load(f)
    r["_path"] = path
    return r


def number(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    if isinstance(v, dict) and "p50" in v:  # resumen de MetalTest: la mediana
        return number(v["p50"])
    return None


def metrics_of(report):
    """{(prueba, métrica): valor} de un informe."""
    out = {}
    for t in report.get("tests", []):
        name = t.get("test", "?")
        for k in ("gpu_ms", "compile_ms"):
            v = number(t.get(k))
            if v is not None and t.get("suite") != "tests":
                out[(name, k)] = v
        for k, v in (t.get("metrics") or {}).items():
            x = number(v)
            if x is not None:
                out[(name, k)] = x
    sc = report.get("scene")
    if sc:
        fr = (sc.get("across_runs") or {}).get("fps_per_run") or []
        if fr:
            out[("scene", "fps_mean_of_runs")] = sum(x for x in fr if x) / max(1, len(fr))
        pt = ((sc.get("pass_timing") or {}).get("run") or {}).get("passes_ms") or {}
        for k, v in pt.items():
            x = number(v)
            if x is not None:
                out[("scene", "pass_%s_ms" % k)] = x
    b = report.get("benchmark")
    if b and not sc:  # informe de la 0.1
        for k in ("fps_wall", "median_frame_ms", "p95_frame_ms", "p99_frame_ms", "gpu_median_ms"):
            x = number(b.get(k))
            if x is not None:
                out[("scene", k)] = x
    return out


def statuses(report):
    return {t.get("test"): t.get("status") for t in report.get("tests", [])}


def routes(report):
    out = {}
    for t in report.get("tests", []):
        for fn, road in (t.get("route") or {}).items():
            out[fn] = road
    return out


def mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
    return m, sd


def welch(a, b):
    """(t, gl) de Welch, o (nan, nan) si no hay varianza."""
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    ma_, sa = mean_sd(a)
    mb, sb = mean_sd(b)
    va, vb = sa * sa / len(a), sb * sb / len(b)
    if va + vb == 0:
        return (float("inf") if ma_ != mb else 0.0), float(len(a) + len(b) - 2)
    t = (mb - ma_) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va * va / (len(a) - 1) if len(a) > 1 else 0) + (vb * vb / (len(b) - 1) if len(b) > 1 else 0) or 1e-300)
    return t, df


def psnr_raw(pa, pb):
    try:
        with open(pa, "rb") as f:
            a = f.read()
        with open(pb, "rb") as f:
            b = f.read()
    except OSError:
        return None
    if len(a) != len(b) or not a:
        return None
    se, n, bad = 0, 0, 0
    for i in range(0, len(a), 4):
        m = 0
        for j in range(3):
            d = a[i + j] - b[i + j]
            se += d * d
            m = max(m, abs(d))
        n += 3
        bad += m > 8
    mse = se / n
    return (float("inf") if mse == 0 else 10 * math.log10(255 * 255 / mse)), 100.0 * bad / (len(a) // 4)


def summary(reports):
    for r in reports:
        s = r.get("summary", {})
        sc = (r.get("scene") or {}).get("across_runs") or {}
        drv = r.get("driver") or {}
        print("%s: PASS %s FAIL %s UNSUPPORTED %s | driver %s | AIR a NIR: %s | FPS %s" % (
            os.path.basename(r["_path"]), s.get("pass"), s.get("fail"), s.get("unsupported"),
            drv.get("nullmoth_driver_version", drv.get("plugin_version", "?")), r.get("air_to_nir_route", "?"),
            "%.2f" % sc["fps_mean"] if isinstance(sc.get("fps_mean"), (int, float)) else "-"))
        for t in r.get("tests", []):
            if t.get("status") not in ("PASS", "UNSUPPORTED"):
                print("   %s %s: %s" % (t.get("status"), t.get("test"), (t.get("detail") or "")[:300]))


def main(argv):
    groups, cur, md, thr, show_all, summ = [], None, None, 5.0, False, False
    i = 0
    loose = []
    while i < len(argv):
        a = argv[i]
        if a == "--group":
            cur = [argv[i + 1], []]
            groups.append(cur)
            i += 2
            continue
        if a == "--markdown":
            md = argv[i + 1]
            i += 2
            continue
        if a == "--fail-on-regression":
            thr = float(argv[i + 1])
            i += 2
            continue
        if a == "--all":
            show_all = True
        elif a == "--summary":
            summ = True
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        elif cur is not None:
            cur[1].append(a)
        else:
            loose.append(a)
        i += 1
    fail_on = "--fail-on-regression" in argv
    if summ:
        summary([load(p) for p in loose + [p for g in groups for p in g[1]]])
        return 0
    if not groups:
        if len(loose) != 2:
            print(__doc__)
            return 2
        groups = [["base", [loose[0]]], ["new", [loose[1]]]]
    if len(groups) != 2 or not all(g[1] for g in groups):
        print("Hacen falta exactamente dos grupos con informes", file=sys.stderr)
        return 2
    (na, pa), (nb, pb) = groups
    ra, rb = [load(p) for p in pa], [load(p) for p in pb]
    lines = []
    out = lines.append
    out("# MetalTest: %s (%d) contra %s (%d)" % (na, len(ra), nb, len(rb)))
    for name, rs in ((na, ra), (nb, rb)):
        d = rs[0].get("driver") or {}
        env = (rs[0].get("driver_env") or {}).get("requested") or {}
        out("- %s: driver %s, plugin %s, entorno %s, AIR a NIR: %s" % (
            name, d.get("nullmoth_driver_version", "?"), d.get("plugin_version", "?"),
            ", ".join("%s=%s" % kv for kv in sorted(env.items())) or "-", rs[0].get("air_to_nir_route", "?")))
    if len(ra) < 2 or len(rb) < 2:
        out("- Aviso: con una ejecución por grupo no hay varianza; solo cuenta el umbral del %.1f %%. Usa run_matrix.sh." % thr)
    regress, improve = [], []
    # estados
    sa, sb = statuses(ra[0]), statuses(rb[0])
    changed = [(t, sa.get(t), sb.get(t)) for t in sorted(set(sa) | set(sb)) if sa.get(t) != sb.get(t)]
    out("\n## Estados que cambian")
    for t, x, y in changed:
        out("- %s: %s -> %s" % (t, x, y))
        if x == "PASS" and y in ("FAIL", "TIMEOUT", None):
            regress.append("%s dejó de pasar" % t)
    if not changed:
        out("- ninguno")
    # caminos
    ca, cb = routes(ra[0]), routes(rb[0])
    rc = [(f, ca.get(f), cb.get(f)) for f in sorted(set(ca) | set(cb)) if ca.get(f) != cb.get(f)]
    out("\n## Funciones que cambian de camino (AIR a NIR / SPIR-V)")
    for f, x, y in rc:
        out("- %s: %s -> %s" % (f, x, y))
    if not rc:
        out("- ninguna")
    # métricas
    ma_ = [metrics_of(r) for r in ra]
    mb = [metrics_of(r) for r in rb]
    keys = sorted(set().union(*[set(m) for m in ma_ + mb]))
    rows = []
    for k in keys:
        a = [m[k] for m in ma_ if k in m]
        b = [m[k] for m in mb if k in m]
        if not a or not b:
            continue
        am, bm = sum(a) / len(a), sum(b) / len(b)
        pct = (bm - am) / abs(am) * 100 if am else (0.0 if bm == am else float("inf"))
        t, df = welch(a, b)
        sig = (abs(t) > t95(df)) if math.isfinite(df) else None
        d = direction(k[1])
        verdict = ""
        if d and abs(pct) >= thr and sig is not False:
            better = (pct > 0) == (d > 0)
            verdict = "mejor" if better else "PEOR"
            (improve if better else regress).append("%s %s %+.1f %%" % (k[0], k[1], pct))
        if show_all or verdict:
            rows.append((k, am, bm, pct, sig, verdict))
    out("\n## Métricas%s (umbral %.1f %%)" % ("" if show_all else " que cambian", thr))
    out("| prueba | métrica | %s | %s | cambio | signif. | |" % (na, nb))
    out("|---|---|---:|---:|---:|---|---|")
    for (t, m), am, bm, pct, sig, v in rows:
        out("| %s | %s | %.4g | %.4g | %+.1f %% | %s | %s |" % (t, m, am, bm, pct, {True: "sí", False: "no", None: "-"}[sig], v))
    # imágenes
    out("\n## Imágenes de la escena")
    sna = {s["frame"]: s for s in ((ra[0].get("scene") or {}).get("snapshots") or [])}
    snb = {s["frame"]: s for s in ((rb[0].get("scene") or {}).get("snapshots") or [])}
    for fr in sorted(set(sna) & set(snb)):
        x, y = sna[fr], snb[fr]
        if x.get("fnv1a64_rgba") == y.get("fnv1a64_rgba"):
            out("- fotograma %s: idénticos (%s)" % (fr, x.get("fnv1a64_rgba")))
            continue
        p = psnr_raw(x.get("raw_rgba", ""), y.get("raw_rgba", ""))
        if p:
            out("- fotograma %s: distintos, PSNR %.1f dB, %.2f %% de píxeles con más de 8 de diferencia" % (fr, p[0], p[1]))
            if p[0] < 30:
                regress.append("imagen del fotograma %s distinta (PSNR %.1f dB)" % (fr, p[0]))
        else:
            out("- fotograma %s: hash distinto; no se pudieron leer las imágenes crudas" % fr)
    if not (set(sna) & set(snb)):
        out("- sin capturas comunes")
    out("\n## Veredicto")
    out("- empeora: %s" % ("; ".join(regress) if regress else "nada"))
    out("- mejora: %s" % ("; ".join(improve) if improve else "nada"))
    text = "\n".join(lines)
    print(text)
    if md:
        with open(md, "w") as f:
            f.write(text + "\n")
    return 1 if (fail_on and regress) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
