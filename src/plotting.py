"""
Dependency-free publication-grade SVG chart engine and HTML report builder.

Produces sharp vector SVG plots for:
1. Fractal Silver Stepsize Schedules (Strongly-Convex vs Smooth-Convex)
2. Convergence suboptimality trajectories (full non-monotone sawtooth + dyadic envelope)
3. Hessian eigenvalue spectrum of Rossmann retail feature matrix
4. Rossmann daily retail sales forecast vs actual holdout demand
"""

from __future__ import annotations
from html import escape
import math
from pathlib import Path
import numpy as np


PALETTE = {
    "silver": "#D95F02",        # Vivid Vermilion/Orange for Silver Stepsize
    "silver_restart": "#E7298A",# Magenta for Restarted Silver Proximal
    "constant": "#4D4D4D",      # Charcoal for Constant GD / ISTA
    "chebyshev": "#7570B3",     # Slate Purple for Chebyshev
    "momentum": "#1B9E77",      # Emerald Teal for Nesterov / FISTA
}


def _nice_log_ticks(vmin: float, vmax: float) -> list[int]:
    e_min = math.floor(math.log10(max(vmin, 1e-300)))
    e_max = math.ceil(math.log10(max(vmax, 1e-299)))
    if e_max <= e_min:
        e_max = e_min + 1
    span = e_max - e_min
    step = 1 if span <= 8 else (2 if span <= 16 else max(2, span // 6))
    return list(range(e_min, e_max + 1, step))


def _nice_linear_ticks(vmin: float, vmax: float, n_ticks: int = 6) -> list[float]:
    if vmax <= vmin:
        return [vmin]
    raw_step = (vmax - vmin) / max(1, n_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        step = 1.0 * mag
    elif norm <= 3.0:
        step = 2.0 * mag
    elif norm <= 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.ceil(vmin / step) * step
    ticks: list[float] = []
    cur = start
    while cur <= vmax + 1e-9 * step:
        ticks.append(round(cur, 10))
        cur += step
    return ticks


def render_convergence_svg(
    out_path: str | Path,
    title: str,
    subtitle: str,
    series_list: list[dict],
    x_label: str = "Iteration t",
    y_label: str = "Objective Suboptimality F(w_t) - F(w*)",
    x_log: bool = False,
    width: int = 860,
    height: int = 500,
    y_floor: float = 1e-13,
) -> str:
    """
    Render a multi-series log-y convergence plot as a clean vector SVG.
    Each item in `series_list` is a dict:
      {
        "label": str,
        "x": array-like,
        "y": array-like,
        "color": str,
        "dashed": bool (optional),
        "opacity": float (optional),
        "stroke_width": float (optional),
        "markers_x": array-like (optional, e.g. dyadic checkpoints),
        "markers_y": array-like (optional),
      }
    """
    ml, mr, mt, mb = 88, 34, 68, 64
    pw = width - ml - mr
    ph = height - mt - mb

    all_x: list[float] = []
    all_y: list[float] = []
    for s in series_list:
        xs = np.asarray(s["x"], dtype=np.float64)
        ys = np.asarray(s["y"], dtype=np.float64)
        valid = np.isfinite(xs) & np.isfinite(ys) & (ys > 0)
        if x_log:
            valid &= xs > 0
        if np.any(valid):
            all_x.extend(xs[valid].tolist())
            all_y.extend(np.maximum(ys[valid], y_floor).tolist())

    if not all_x or not all_y:
        all_x = [1.0, 100.0]
        all_y = [1e-6, 1.0]

    xmin = min(all_x) if x_log else 0.0
    xmax = max(all_x)
    if xmax <= xmin:
        xmax = xmin + 1.0

    ymin = max(y_floor, min(all_y) * 0.5)
    ymax = min(1e6, max(all_y) * 2.5)
    if ymax <= ymin:
        ymax = ymin * 10.0

    log_ymin = math.log10(ymin)
    log_ymax = math.log10(ymax)

    def map_x(xv: float) -> float:
        if x_log:
            lx = math.log10(max(xv, 1e-12))
            lmin, lmax = math.log10(xmin), math.log10(xmax)
            return ml + pw * (lx - lmin) / max(1e-12, lmax - lmin)
        return ml + pw * (xv - xmin) / max(1e-12, xmax - xmin)

    def map_y(yv: float) -> float:
        ly = math.log10(min(max(yv, ymin), ymax))
        return mt + ph * (1.0 - (ly - log_ymin) / max(1e-12, log_ymax - log_ymin))

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; background:#FFFFFF;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700" fill="#111827">{escape(title)}</text>',
        f'<text x="{ml}" y="48" font-size="12.5" fill="#4B5563">{escape(subtitle)}</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FAFAFC" stroke="#D1D5DB" stroke-width="1"/>',
    ]

    # Y grid & log10 ticks
    y_exps = _nice_log_ticks(ymin, ymax)
    for e in y_exps:
        val = 10.0 ** e
        if ymin <= val <= ymax:
            yp = map_y(val)
            lines.append(f'<line x1="{ml}" y1="{yp:.2f}" x2="{ml + pw}" y2="{yp:.2f}" stroke="#E5E7EB" stroke-width="1"/>')
            lines.append(
                f'<text x="{ml - 10}" y="{yp + 4:.2f}" font-size="11.5" fill="#374151" text-anchor="end">10^{e}</text>'
            )

    # X grid & ticks
    if x_log:
        x_exps = _nice_log_ticks(xmin, xmax)
        for e in x_exps:
            val = 10.0 ** e
            if xmin <= val <= xmax:
                xp = map_x(val)
                lines.append(f'<line x1="{xp:.2f}" y1="{mt}" x2="{xp:.2f}" y2="{mt + ph}" stroke="#E5E7EB" stroke-width="1"/>')
                lines.append(
                    f'<text x="{xp:.2f}" y="{mt + ph + 20}" font-size="11.5" fill="#374151" text-anchor="middle">10^{e}</text>'
                )
    else:
        for xv in _nice_linear_ticks(xmin, xmax, n_ticks=7):
            xp = map_x(xv)
            lines.append(f'<line x1="{xp:.2f}" y1="{mt}" x2="{xp:.2f}" y2="{mt + ph}" stroke="#E5E7EB" stroke-width="1"/>')
            lbl = f"{int(xv)}" if abs(xv - round(xv)) < 1e-6 else f"{xv:g}"
            lines.append(
                f'<text x="{xp:.2f}" y="{mt + ph + 20}" font-size="11.5" fill="#374151" text-anchor="middle">{lbl}</text>'
            )

    # Axis titles
    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 16}" font-size="12.5" font-weight="600" fill="#1F2937" text-anchor="middle">{escape(x_label)}</text>'
    )
    lines.append(
        f'<text transform="translate(22, {mt + ph / 2:.1f}) rotate(-90)" font-size="12.5" font-weight="600" fill="#1F2937" text-anchor="middle">{escape(y_label)}</text>'
    )

    # Clip region for curves
    clip_id = f"clip_{abs(hash(title)) % 100000}"
    lines.append(f'<defs><clipPath id="{clip_id}"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}"/></clipPath></defs>')
    lines.append(f'<g clip-path="url(#{clip_id})">')

    for s in series_list:
        xs = np.asarray(s["x"], dtype=np.float64)
        ys = np.asarray(s["y"], dtype=np.float64)
        valid = np.isfinite(xs) & np.isfinite(ys) & (ys > 0)
        if x_log:
            valid &= xs > 0
        if not np.any(valid):
            continue

        xv_arr = xs[valid]
        yv_arr = np.maximum(ys[valid], y_floor)
        pts = " ".join(f"{map_x(float(x)):.2f},{map_y(float(y)):.2f}" for x, y in zip(xv_arr, yv_arr))
        color = s.get("color", "#111827")
        sw = s.get("stroke_width", 2.2)
        op = s.get("opacity", 1.0)
        dash = ' stroke-dasharray="6,4"' if s.get("dashed", False) else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-opacity="{op}"{dash} points="{pts}"/>'
        )

        if "markers_x" in s and "markers_y" in s:
            mx = np.asarray(s["markers_x"], dtype=np.float64)
            my = np.asarray(s["markers_y"], dtype=np.float64)
            mvalid = np.isfinite(mx) & np.isfinite(my) & (my > 0)
            if x_log:
                mvalid &= mx > 0
            for xpt, ypt in zip(mx[mvalid], np.maximum(my[mvalid], y_floor)):
                cx, cy = map_x(float(xpt)), map_y(float(ypt))
                lines.append(
                    f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.6" fill="{color}" stroke="#FFFFFF" stroke-width="1.1"/>'
                )

    lines.append("</g>")

    # Legend box (top-right inside plot area)
    leg_items = [s for s in series_list if s.get("label")]
    if leg_items:
        leg_w = 250
        leg_h = 14 + 20 * len(leg_items)
        lx0 = ml + pw - leg_w - 12
        ly0 = mt + 10
        lines.append(
            f'<rect x="{lx0}" y="{ly0}" width="{leg_w}" height="{leg_h}" fill="#FFFFFF" fill-opacity="0.92" '
            f'stroke="#D1D5DB" stroke-width="1" rx="5"/>'
        )
        for idx, s in enumerate(leg_items):
            iy = ly0 + 16 + idx * 20
            color = s.get("color", "#111827")
            dash = ' stroke-dasharray="5,3"' if s.get("dashed", False) else ""
            lines.append(f'<line x1="{lx0 + 10}" y1="{iy - 4}" x2="{lx0 + 32}" y2="{iy - 4}" stroke="{color}" stroke-width="2.4"{dash}/>')
            if "markers_x" in s:
                lines.append(f'<circle cx="{lx0 + 21}" cy="{iy - 4}" r="3.2" fill="{color}"/>')
            lines.append(f'<text x="{lx0 + 40}" y="{iy}" font-size="11.5" fill="#1F2937">{escape(s["label"])}</text>')

    lines.append("</svg>")
    svg_text = "\n".join(lines)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")
    return svg_text


def render_fractal_schedule_svg(
    out_path: str | Path,
    convex_norm_steps: np.ndarray,
    sc_norm_steps: np.ndarray,
    kappa_sc: float,
    width: int = 860,
    height: int = 440,
) -> str:
    """
    Side-by-side visualization of the non-monotonic fractal Silver Stepsize Schedules
    (reproducing Figure 1 of Altschuler & Parrilo 2023a and 2023b).
    """
    ml, mr, mt, mb = 60, 28, 66, 56
    gap = 58
    panel_w = (width - ml - mr - gap) / 2.0
    ph = height - mt - mb

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; background:#FFFFFF;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        '<text x="60" y="28" font-size="16" font-weight="700" fill="#111827">Fractal Structure of Precomputed Silver Stepsize Schedules</text>',
        '<text x="60" y="47" font-size="12.5" fill="#4B5563">Normalized stepsizes M * alpha_t vs classical stability limit 2.0 (dashed line)</text>',
    ]

    panels = [
        (ml, convex_norm_steps, "Smooth Convex & Proximal Silver (n = 63)", "#D95F02"),
        (ml + panel_w + gap, sc_norm_steps, f"Strongly-Convex Silver (n = 64, kappa = {kappa_sc:g})", "#1B9E77"),
    ]

    for px0, arr, ptitle, color in panels:
        n = len(arr)
        ymax = max(4.0, float(np.max(arr)) * 1.08)
        lines.append(f'<text x="{px0:.1f}" y="{mt - 8}" font-size="12.5" font-weight="600" fill="#1F2937">{escape(ptitle)}</text>')
        lines.append(f'<rect x="{px0:.1f}" y="{mt}" width="{panel_w:.1f}" height="{ph}" fill="#FAFAFC" stroke="#D1D5DB"/>')

        for yv in _nice_linear_ticks(0.0, ymax, n_ticks=6):
            yp = mt + ph * (1.0 - yv / ymax)
            lines.append(f'<line x1="{px0:.1f}" y1="{yp:.2f}" x2="{px0 + panel_w:.1f}" y2="{yp:.2f}" stroke="#E5E7EB"/>')
            lines.append(f'<text x="{px0 - 7:.1f}" y="{yp + 4:.2f}" font-size="11" fill="#374151" text-anchor="end">{yv:g}</text>')

        # Stability threshold M * alpha = 2
        if ymax >= 2.0:
            y2 = mt + ph * (1.0 - 2.0 / ymax)
            lines.append(
                f'<line x1="{px0:.1f}" y1="{y2:.2f}" x2="{px0 + panel_w:.1f}" y2="{y2:.2f}" '
                f'stroke="#B2182B" stroke-width="1.4" stroke-dasharray="5,3"/>'
            )
            lines.append(f'<text x="{px0 + 6:.1f}" y="{y2 - 5:.2f}" font-size="10.5" fill="#B2182B">2/M divergence limit</text>')

        bar_step = panel_w / float(n)
        bar_w = max(2.2, bar_step * 0.68)
        for idx, val in enumerate(arr):
            bx = px0 + idx * bar_step + 0.16 * bar_step
            bh = ph * (float(val) / ymax)
            by = mt + ph - bh
            lines.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" fill="{color}" rx="1"/>')

        for xt in range(0, n + 1, 16):
            xp = px0 + (xt / max(1, n)) * panel_w
            lines.append(f'<text x="{xp:.2f}" y="{mt + ph + 18}" font-size="11" fill="#374151" text-anchor="middle">{xt}</text>')

        lines.append(
            f'<text x="{px0 + panel_w / 2:.1f}" y="{height - 14}" font-size="12" font-weight="600" fill="#1F2937" text-anchor="middle">Step index t</text>'
        )

    lines.append("</svg>")
    svg_text = "\n".join(lines)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")
    return svg_text


def render_forecast_svg(
    out_path: str | Path,
    dates_str: list[str],
    actual_daily: np.ndarray,
    pred_series: list[tuple[str, np.ndarray, str, bool]],
    title: str = "Rossmann 48-Day Holdout Retail Demand Forecast (Total Daily Chain Sales)",
    subtitle: str = "Aggregated daily sales across 1,115 stores (2015-06-14 to 2015-07-31)",
    width: int = 860,
    height: int = 440,
) -> str:
    """Render daily retail sales time-series comparison (Actual vs Silver-GD forecasts)."""
    ml, mr, mt, mb = 86, 30, 66, 70
    pw = width - ml - mr
    ph = height - mt - mb

    n_pts = len(dates_str)
    ymax = float(np.max(actual_daily))
    for _, arr, _, _ in pred_series:
        ymax = max(ymax, float(np.max(arr)))
    ymax *= 1.12

    def map_x(i: int) -> float:
        return ml + pw * (i / max(1, n_pts - 1))

    def map_y(v: float) -> float:
        return mt + ph * (1.0 - v / max(1e-9, ymax))

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif; background:#FFFFFF;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="8"/>',
        f'<text x="{ml}" y="28" font-size="16" font-weight="700" fill="#111827">{escape(title)}</text>',
        f'<text x="{ml}" y="47" font-size="12.5" fill="#4B5563">{escape(subtitle)}</text>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#FAFAFC" stroke="#D1D5DB"/>',
    ]

    for yv in _nice_linear_ticks(0.0, ymax, n_ticks=6):
        yp = map_y(yv)
        lines.append(f'<line x1="{ml}" y1="{yp:.2f}" x2="{ml + pw}" y2="{yp:.2f}" stroke="#E5E7EB"/>')
        lbl = f"{yv / 1e6:.1f}M" if ymax >= 1e6 else f"{yv:,.0f}"
        lines.append(f'<text x="{ml - 10}" y="{yp + 4:.2f}" font-size="11.5" fill="#374151" text-anchor="end">{lbl}</text>')

    step_x = max(1, n_pts // 8)
    for i in range(0, n_pts, step_x):
        xp = map_x(i)
        lines.append(f'<line x1="{xp:.2f}" y1="{mt}" x2="{xp:.2f}" y2="{mt + ph}" stroke="#E5E7EB"/>')
        lines.append(
            f'<text x="{xp:.2f}" y="{mt + ph + 20}" font-size="11" fill="#374151" text-anchor="middle">{escape(dates_str[i][5:])}</text>'
        )

    # Actual sales curve
    pts_act = " ".join(f"{map_x(i):.2f},{map_y(float(v)):.2f}" for i, v in enumerate(actual_daily))
    lines.append(f'<polyline fill="none" stroke="#111827" stroke-width="2.5" points="{pts_act}"/>')
    for i, v in enumerate(actual_daily):
        lines.append(f'<circle cx="{map_x(i):.2f}" cy="{map_y(float(v)):.2f}" r="2.6" fill="#111827"/>')

    for _, arr, color, dashed in pred_series:
        pts_p = " ".join(f"{map_x(i):.2f},{map_y(float(v)):.2f}" for i, v in enumerate(arr))
        dash_attr = ' stroke-dasharray="6,3"' if dashed else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.1"{dash_attr} points="{pts_p}"/>')

    # Legend
    leg_entries = [("Actual Holdout Sales", "#111827", False)] + [
        (lbl, col, dsh) for lbl, _, col, dsh in pred_series
    ]
    leg_w = 250
    leg_h = 14 + 20 * len(leg_entries)
    lx0 = ml + pw - leg_w - 12
    ly0 = mt + 10
    lines.append(
        f'<rect x="{lx0}" y="{ly0}" width="{leg_w}" height="{leg_h}" fill="#FFFFFF" fill-opacity="0.93" stroke="#D1D5DB" rx="5"/>'
    )
    for idx, (lbl, col, dsh) in enumerate(leg_entries):
        iy = ly0 + 16 + idx * 20
        dash_attr = ' stroke-dasharray="5,3"' if dsh else ""
        lines.append(f'<line x1="{lx0 + 10}" y1="{iy - 4}" x2="{lx0 + 32}" y2="{iy - 4}" stroke="{col}" stroke-width="2.4"{dash_attr}/>')
        lines.append(f'<text x="{lx0 + 40}" y="{iy}" font-size="11.5" fill="#1F2937">{escape(lbl)}</text>')

    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 16}" font-size="12.5" font-weight="600" fill="#1F2937" text-anchor="middle">Holdout Date (2015)</text>'
    )
    lines.append(
        f'<text transform="translate(22, {mt + ph / 2:.1f}) rotate(-90)" font-size="12.5" font-weight="600" fill="#1F2937" text-anchor="middle">Daily Chain Sales (EUR)</text>'
    )
    lines.append("</svg>")
    svg_text = "\n".join(lines)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")
    return svg_text


def build_html_dashboard(
    out_path: str | Path,
    summary_rows: list[dict],
    svg_blocks: list[str],
    dataset_stats: dict,
) -> None:
    """Generate a self-contained HTML dashboard embedding summary metrics & vector SVG plots."""
    rows_html = []
    for r in summary_rows:
        status_badge = (
            '<span style="color:#B91C1C;font-weight:700;">DIVERGED</span>'
            if r["Diverged"]
            else '<span style="color:#047857;font-weight:600;">Converged</span>'
        )
        rows_html.append(
            "<tr>"
            f"<td><b>{escape(str(r['Model']))}</b></td>"
            f"<td>{escape(str(r['Solver']))}</td>"
            f"<td>{r['Kappa']:.1f}</td>"
            f"<td>{r['Iterations']}</td>"
            f"<td>{r['Time_sec']:.3f}s</td>"
            f"<td>{r['Final_Obj_Gap']:.3e}</td>"
            f"<td>{r['Grad_Norm']:.3e}</td>"
            f"<td><b>{r['Val_RMSPE']:.4f}</b></td>"
            f"<td>{r['Val_RMSE']:,.1f}</td>"
            f"<td>{r['Val_MAE']:,.1f}</td>"
            f"<td>{status_badge}</td>"
            "</tr>"
        )

    charts_html = "\n".join(
        f'<div style="margin: 24px 0; background:#fff; padding:16px; border-radius:10px; box-shadow:0 1px 4px rgba(0,0,0,0.08);">{svg}</div>'
        for svg in svg_blocks
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Retail Demand Forecasting — Precomputed Silver Step Sizes</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background:#F3F4F6; color:#111827; margin:0; padding:32px; }}
  .container {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin-bottom: 6px; }}
  .sub {{ color:#4B5563; margin-bottom: 24px; font-size: 14px; }}
  .cards {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:24px; }}
  .card {{ background:#FFFFFF; padding:14px 18px; border-radius:8px; box-shadow:0 1px 3px rgba(0,0,0,0.07); }}
  .card .k {{ font-size:12px; color:#6B7280; text-transform:uppercase; }}
  .card .v {{ font-size:20px; font-weight:700; margin-top:4px; color:#111827; }}
  table {{ width:100%; border-collapse:collapse; background:#FFFFFF; border-radius:8px; overflow:hidden; font-size:13px; box-shadow:0 1px 3px rgba(0,0,0,0.08); }}
  th {{ background:#1F2937; color:#FFFFFF; text-align:left; padding:10px 10px; }}
  td {{ padding:8px 10px; border-bottom:1px solid #E5E7EB; }}
  tr:hover td {{ background:#F9FAFB; }}
</style>
</head>
<body>
<div class="container">
  <h1>Retail Demand Forecasting Using Regularized Linear Models with Precomputed GD Step Sizes</h1>
  <div class="sub">Empirical &amp; Theoretical Benchmark on Rossmann Store Sales (Silver Stepsize Schedules vs Chebyshev, Constant GD/ISTA, and Nesterov/FISTA)</div>
  <div class="cards">
    <div class="card"><div class="k">Training Open Rows</div><div class="v">{dataset_stats['n_train']:,}</div></div>
    <div class="card"><div class="k">Sparse Features (d)</div><div class="v">{dataset_stats['n_features']:,}</div></div>
    <div class="card"><div class="k">Smoothness L_max</div><div class="v">{dataset_stats['L_data']:.4f}</div></div>
    <div class="card"><div class="k">Holdout Window</div><div class="v">48 Days ({dataset_stats['n_val']:,} rows)</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Optimizer / Schedule</th><th>&kappa;</th><th>Iters</th><th>Time</th>
        <th>F(w) - F*</th><th>||Grad Map||</th><th>Val RMSPE</th><th>Val RMSE</th><th>Val MAE</th><th>Status</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
  {charts_html}
</div>
</body>
</html>
"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
