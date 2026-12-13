"""Phase 9: Build 14-slide 16:9 Aerospace Presentation from verified pipeline JSON & figures."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FIGS = ROOT / "deliverables" / "figures"
OUT_PPTX = ROOT / "deliverables" / "Final_Presentation.pptx"

SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.5
CONTENT_W = SLIDE_W - 2 * MARGIN
FONT = "Calibri"

# Visual design system matching src/plot_style.py
NAVY = RGBColor(0x0B, 0x13, 0x2B)
SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
SLATE_MUTED = RGBColor(0x64, 0x74, 0x8B)
SLATE_LIGHT = RGBColor(0x94, 0xA3, 0xB8)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)
BORDER = RGBColor(0xE2, 0xE8, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CYAN = RGBColor(0x0E, 0xA5, 0xE9)
CYAN_SOFT = RGBColor(0x38, 0xBD, 0xF8)
EMERALD = RGBColor(0x10, 0xB9, 0x81)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
CORAL = RGBColor(0xEF, 0x44, 0x44)

TOTAL_SLIDES = 14


def load_reports() -> dict[str, dict]:
    """Load all five ground-truth JSON audit/modeling/statistical/bonus reports."""
    names = [
        "data_audit_report.json",
        "feature_report.json",
        "model_results.json",
        "stat_validation.json",
        "bonus_report.json",
    ]
    return {n.replace(".json", ""): json.loads((PROC / n).read_text(encoding="utf-8")) for n in names}


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_textbox(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    size: float = 12,
    bold: bool = False,
    color: RGBColor = SLATE_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr: float = 0.06,
    margin_tb: float = 0.04,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tf


def add_rich_bullets(
    tf,
    items: list[tuple[str, str]],
    size: float = 11.5,
    space_after: float = 5,
    lead_color: RGBColor = NAVY,
    body_color: RGBColor = SLATE_DARK,
    bullet_char: str = "• ",
) -> None:
    """Populate text_frame with bold lead-in + regular detail bullets."""
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = 1.12
        if lead:
            r0 = p.add_run()
            r0.text = f"{bullet_char}{lead} "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = False
            r1.font.color.rgb = body_color
        else:
            r1 = p.add_run()
            r1.text = f"{bullet_char}{body}"
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.color.rgb = body_color


def add_header_footer(slide, title: str, section_pill: str, slide_num: int) -> None:
    set_bg(slide, BG_LIGHT)
    add_rect(slide, 0.0, 0.0, SLIDE_W, 0.84, NAVY)
    add_rect(slide, 0.0, 0.84, SLIDE_W, 0.04, CYAN)
    add_textbox(
        slide, MARGIN, 0.10, 9.15, 0.64, title, size=20.5, bold=True, color=WHITE, valign=MSO_ANCHOR.MIDDLE
    )
    pill = add_rect(slide, 9.75, 0.21, 3.08, 0.42, SLATE_DARK, line_color=CYAN, line_pt=1.0, rounded=True)
    pill.adjustments[0] = 0.45
    add_textbox(
        slide,
        9.75,
        0.21,
        3.08,
        0.42,
        section_pill,
        size=10,
        bold=True,
        color=CYAN_SOFT,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.04,
        margin_tb=0.02,
    )
    # Footer line & labels
    add_rect(slide, MARGIN, 7.12, CONTENT_W, 0.015, BORDER)
    add_textbox(
        slide,
        MARGIN,
        7.15,
        9.5,
        0.28,
        "Space Weather & Satellite Solar Array Telemetry Analytics  |  May 2024 Mission (UTC)",
        size=9,
        color=SLATE_MUTED,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    add_textbox(
        slide,
        11.2,
        7.15,
        1.633,
        0.28,
        f"Slide {slide_num} / {TOTAL_SLIDES}",
        size=9,
        bold=True,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.0,
        margin_tb=0.0,
    )


def add_kpi_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    value: str,
    label: str,
    sub: str,
    accent: RGBColor = CYAN,
    val_size: float = 21,
) -> None:
    add_rect(slide, x, y, w, h, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, x + 0.04, y + 0.01, w - 0.08, 0.055, accent)
    add_textbox(slide, x + 0.08, y + 0.08, w - 0.16, 0.24, label.upper(), size=8.5, bold=True, color=SLATE_MUTED, margin_tb=0.01)
    add_textbox(slide, x + 0.08, y + 0.30, w - 0.16, 0.40, value, size=val_size, bold=True, color=NAVY, margin_tb=0.01)
    add_textbox(slide, x + 0.08, y + h - 0.26, w - 0.16, 0.23, sub, size=8.5, color=SLATE_MUTED, margin_tb=0.01)


def add_card_with_header(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    accent: RGBColor = CYAN,
    title_size: float = 13,
):
    add_rect(slide, x, y, w, h, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, x + 0.04, y + 0.01, w - 0.08, 0.05, accent)
    add_textbox(slide, x + 0.10, y + 0.08, w - 0.20, 0.32, title, size=title_size, bold=True, color=NAVY)
    tf = add_textbox(slide, x + 0.10, y + 0.42, w - 0.20, h - 0.50)
    return tf


def add_picture_fit(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float) -> tuple[float, float]:
    """Insert image preserving exact native aspect ratio centered within (box_x, box_y, box_w, box_h)."""
    with Image.open(img_path) as im:
        pw, ph = im.size
    ratio = pw / ph
    if box_w / box_h > ratio:
        draw_h = box_h
        draw_w = draw_h * ratio
    else:
        draw_w = box_w
        draw_h = draw_w / ratio
    x0 = box_x + (box_w - draw_w) / 2.0
    y0 = box_y + (box_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x0), Inches(y0), width=Inches(draw_w), height=Inches(draw_h))
    return draw_w, draw_h


def add_figure_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    img_path: Path,
    caption: str | None = None,
    cap_h: float = 0.0,
) -> None:
    add_rect(slide, x, y, w, h, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    pad = 0.08
    img_area_h = h - 2 * pad - (cap_h + 0.06 if caption else 0.0)
    add_picture_fit(slide, img_path, x + pad, y + pad, w - 2 * pad, img_area_h)
    if caption and cap_h > 0:
        cap_y = y + h - cap_h - 0.04
        add_rect(slide, x + pad, cap_y - 0.03, w - 2 * pad, 0.015, BORDER)
        add_textbox(
            slide,
            x + pad + 0.04,
            cap_y,
            w - 2 * pad - 0.08,
            cap_h,
            caption,
            size=9.5,
            color=SLATE_DARK,
            valign=MSO_ANCHOR.MIDDLE,
        )


def add_styled_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 9.5,
    header_size: float = 9.5,
    highlight_rows: dict[int, RGBColor] | None = None,
    right_align_cols: set[int] | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header row
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if (right_align_cols and ci in right_align_cols) else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(rows):
        bg = WHITE if ri % 2 == 0 else ROW_ALT
        if highlight_rows and ri in highlight_rows:
            bg = highlight_rows[ri]
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (right_align_cols and ci in right_align_cols) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = ci == 0 or (highlight_rows is not None and ri in highlight_rows)
            r.font.color.rgb = NAVY if ci == 0 else SLATE_DARK
    return shape


# ---------------------------------------------------------------------------
# Slide Builders (1 to 14)
# ---------------------------------------------------------------------------

def build_slide_01_title(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    add_rect(slide, 0.0, 0.0, SLIDE_W, 0.10, CYAN)
    add_rect(slide, 0.70, 1.35, 0.12, 2.35, CYAN)

    add_textbox(
        slide,
        1.00,
        1.25,
        11.6,
        0.35,
        "AEROSPACE TELEMETRY & SPACE WEATHER ANALYTICS  |  MAY 2024 MISSION",
        size=11.5,
        bold=True,
        color=CYAN_SOFT,
    )
    add_textbox(
        slide,
        1.00,
        1.65,
        11.6,
        1.42,
        "Space Weather & Satellite Solar Array\nTelemetry Analytics",
        size=36,
        bold=True,
        color=WHITE,
    )
    add_textbox(
        slide,
        1.00,
        3.05,
        11.4,
        0.75,
        "May 2024 Mission Audit, Leakage-Free Power Forecasting, Statistical Validation & G5 Superstorm Investigation",
        size=16,
        color=SLATE_LIGHT,
    )

    # KPI badges row
    da = rep["data_audit_report"]
    sv = rep["stat_validation"]
    bn = rep["bonus_report"]
    n_1m = da["telemetry_1min_audit"]["clean_1min_shape"][0]
    n_5m = da["causal_integration_audit"]["aligned_shape"][0]
    mlp_rmse = sv["test_metrics_full"]["MLP_Neural"]["rmse_W"]
    mlp_r2 = sv["test_metrics_full"]["MLP_Neural"]["r2"]
    xgb_ood = sv["storm_window_out_of_sample_check"]["metrics"]["XGBoost"]["rmse_W"]
    xgb_ood_r2 = sv["storm_window_out_of_sample_check"]["metrics"]["XGBoost"]["r2"]
    p_sev = bn["regime_and_panel_analysis"]["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]["p_value"]
    pct_sev = bn["regime_and_panel_analysis"]["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]["mean_diff_pct"]

    kpis = [
        (f"{n_1m:,} -> {n_5m:,}", "CAUSAL GRID ALIGNMENT", "1-min telemetry -> 5-min UTC grid", CYAN),
        (f"{mlp_rmse:.4f} W", "BEST TEST RMSE (MLP)", f"R2 = {mlp_r2:.4f} (quiet test; OOD caveat)", EMERALD),
        (f"{xgb_ood:.4f} W", "BEST G5 STORM OOD (XGB)", f"R2 = {xgb_ood_r2:.4f} vs MLP 0.8278 W", AMBER),
        (f"p = {p_sev:.4f}", "G5 STORM SOLAR EFFECT", f"{pct_sev:+.3f}% sunlit shift (N={bn['investigation_metadata']['orbit_aggregation']['n_complete_orbits']} orbits)", CYAN_SOFT),
    ]
    bw = 2.82
    gap = 0.24
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        bx = 0.70 + i * (bw + gap)
        by = 4.45
        add_rect(slide, bx, by, bw, 1.55, SLATE_DARK, line_color=RGBColor(0x33, 0x41, 0x55), line_pt=1.0, rounded=True)
        add_rect(slide, bx + 0.05, by + 0.01, bw - 0.10, 0.06, acc)
        add_textbox(slide, bx + 0.12, by + 0.14, bw - 0.24, 0.24, lbl, size=9, bold=True, color=SLATE_LIGHT)
        add_textbox(slide, bx + 0.12, by + 0.42, bw - 0.24, 0.55, val, size=22, bold=True, color=WHITE)
        add_textbox(slide, bx + 0.12, by + 1.05, bw - 0.24, 0.38, sub, size=9.5, color=SLATE_LIGHT)

    add_textbox(
        slide,
        0.70,
        6.55,
        11.9,
        0.45,
        "Data Window: 2024-05-01T00:00Z to 2024-05-27T23:55Z  |  GOES Particle Flux + OMNI IMF/Plasma + Dual-Panel CubeSat Telemetry",
        size=10.5,
        color=SLATE_LIGHT,
    )


def build_slide_02_problem(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Problem Statement & Engineering Context", "SEC 1 · MISSION CONTEXT", 2)

    da = rep["data_audit_report"]
    sw_min = da["spaceweather_5min_audit"]["sentinel_audit_per_column"]["SYM_H"]["clean_min"]
    ae_max = da["spaceweather_5min_audit"]["sentinel_audit_per_column"]["AE"]["clean_max"]

    tf_left = add_card_with_header(slide, MARGIN, 1.02, 6.02, 4.72, "Mission Framing & Analytical Objectives", CYAN)
    add_rich_bullets(
        tf_left,
        [
            ("Operational Context:", "Monitor dual CubeSat solar arrays (Panel 1 + Panel 2) across 27 days in LEO (May 1-27, 2024), spanning the extreme May 10-12 G5 geomagnetic superstorm."),
            ("Objective 1 - Causal Forecasting:", "Forecast next-5-min (t+1) Total_Solar_Power_W using strictly causal history (t-5m, t] to support onboard power budgeting and residual anomaly detection."),
            ("Objective 2 - Flight Robustness:", "Benchmark persistence, linear, GBDT, and neural models across quiet regimes, sharp eclipse transitions, and unseen G5 storm conditions."),
            ("Objective 3 - Storm Attribution (Bonus):", f"Test whether SYM_H ({sw_min:.0f} nT), AE ({ae_max:.0f} nT), or solar protons/electrons cause measurable solar array power or V-I shifts."),
            ("Zero-Leakage Discipline:", "Train-only FFT/CCF/VIF/selection, causal right-labeled binning, strict chronological splits, and explicit missingness preservation."),
        ],
        size=11.5,
        space_after=8,
    )

    tf_right = add_card_with_header(slide, 6.81, 1.02, 6.02, 4.72, "Dual-Source Telemetry & Space-Weather Inventory", EMERALD)
    add_rich_bullets(
        tf_right,
        [
            ("Satellite Power Telemetry (CSV):", f"{da['telemetry_1min_audit']['raw_shape'][0]:,} rows x {da['telemetry_1min_audit']['raw_shape'][1]} cols at strict 60 s UTC cadence; Panel 1 & 2 Voltage/Current/Power + raw ADC mV/mA channels."),
            ("Space Weather Workbook (XLSX):", f"Sheet goess_part_flux_P5M: {da['spaceweather_5min_audit']['raw_shape'][0]:,} rows x {da['spaceweather_5min_audit']['raw_shape'][1]} cols at 5-min cadence (7,773 valid UTC rows after trailing nulls)."),
            ("Energetic Particle Channels:", "GOES P1-P100 integral protons (pfu) and E_8, E2_0, E4_0 relativistic electrons (cm^-2 s^-1 sr^-1)."),
            ("Solar Wind & IMF (OMNI/DSCOVR):", "SW_speed (306-997 km/s), SW_density, SW_temperature, Proton_density/Temp, and BGSEc_1..3 vector components (nT)."),
            ("Geomagnetic Indices:", "Auroral electrojet (AE, AL, AU) and ring-current / asymmetric indices (SYM_H, SYM_D, ASY_H, ASY_D in nT)."),
        ],
        size=11.5,
        space_after=8,
    )

    # Bottom 4-pillar architecture strip
    pillars = [
        ("1. AUDIT & ALIGN", "Purge 868 null rows & sentinels; causal (t-5m,t] -> 7,776 grid", CYAN),
        ("2. REPRESENTATION", "Train FFT (90.0 min) + 118 features pruned via VIF/MI/LGBM -> 30", EMERALD),
        ("3. MODEL & STRESS", "Chronological Train/Val/Test + 5-fold CV + May 10-13 G5 OOD", AMBER),
        ("4. VALIDATE & AUDIT", "DM HAC (lag=18), block-bootstrap CIs, SHAP, 432-orbit FDR study", NAVY),
    ]
    pw = 2.93
    pg = 0.204
    for i, (ptitle, pbody, pacc) in enumerate(pillars):
        px = MARGIN + i * (pw + pg)
        add_rect(slide, px, 5.90, pw, 1.12, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
        add_rect(slide, px + 0.04, 5.91, pw - 0.08, 0.05, pacc)
        add_textbox(slide, px + 0.08, 5.99, pw - 0.16, 0.24, ptitle, size=9.5, bold=True, color=pacc if pacc != NAVY else NAVY)
        add_textbox(slide, px + 0.08, 6.24, pw - 0.16, 0.72, pbody, size=9.5, color=SLATE_DARK)


def build_slide_03_data_quality(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Data Quality Audit — Before vs. After Cleaning", "SEC 2 · DATA AUDIT", 3)

    da = rep["data_audit_report"]
    t1 = da["telemetry_1min_audit"]
    sw = da["spaceweather_5min_audit"]

    kpis = [
        (f"{t1['clean_1min_shape'][0]:,}", "CLEAN 1-MIN TELEMETRY", "0 nulls, 0 dupes, exact 60 s step", CYAN),
        ("1000.00x", "mV/mA -> V/A VERIFIED", f"Max diff 5.0e-7; P=V*I err <= {t1['power_identity_checks']['p1_eq_v1_i1_max_err_W']:.1e} W", EMERALD),
        (f"{sw['null_timestamp_rows_dropped']}", "NULL-TIME XLSX DROPPED", f"Trailing rows {sw['null_timestamp_row_range'][0]}-{sw['null_timestamp_row_range'][1]} removed", AMBER),
        ("0.0%", "SILENT SENTINELS LEFT", "E_8 & E4_0 100% fill dropped; -999.9->NaN", CORAL),
    ]
    kw = 2.93
    kg = 0.204
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        add_kpi_card(slide, MARGIN + i * (kw + kg), 1.02, kw, 0.96, val, lbl, sub, accent=acc, val_size=20)

    # Compact two-column audit rules above Fig 01
    add_rect(slide, MARGIN, 2.06, CONTENT_W, 1.08, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    tf_l = add_textbox(slide, MARGIN + 0.10, 2.11, 5.95, 0.98)
    add_rich_bullets(
        tf_l,
        [
            ("Telemetry Redundancy Removed:", "Dropped raw ADC mV/mA cols (v_in_0..c_in_1) after 1000x identity verification; P_tot = P1 + P2 max error 1.0e-9 W."),
            ("Physical Non-Negativity:", "0 negative V/I/P values across all 38,876 rows; clean schema reduced from 12 to 7 signals + timestamp."),
        ],
        size=10.2,
        space_after=4,
    )
    tf_r = add_textbox(slide, 6.72, 2.11, 6.02, 0.98)
    add_rich_bullets(
        tf_r,
        [
            ("Domain-Aware Sentinel Rules:", "Unsigned channels (<0 -> NaN) purge GOES -100000 & OMNI -999.9/-1000 while keeping real SYM_H (-497 nT) & AL (-3338 nT)."),
            ("Zero Leakage Missingness:", "Replaced 292 OMNI plasma & 4-7 GOES fills with NaN + 4 explicit *_is_missing flags prior to splitting."),
        ],
        size=10.2,
        space_after=4,
    )

    add_figure_card(slide, MARGIN, 3.22, CONTENT_W, 3.82, FIGS / "fig01_data_quality_before_after.png")


def build_slide_04_integration(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Temporal Integration & May 2024 Mission Overview", "SEC 2 · TEMPORAL ALIGNMENT", 4)

    da = rep["data_audit_report"]
    ci = da["causal_integration_audit"]
    ec = da["telemetry_1min_audit"]["eclipse_distribution"]
    sw_sent = da["spaceweather_5min_audit"]["sentinel_audit_per_column"]

    tf_left = add_card_with_header(slide, MARGIN, 1.02, 4.78, 6.02, "Causal Integration & Mission Regimes", CYAN)
    add_rich_bullets(
        tf_left,
        [
            ("Causal Windowing (t-5m, t] -> t:", "Resampled 1-min telemetry with label='right', closed='right' (mean, intra-bin std, max); guarantees zero future leak."),
            ("Regular 5-Min UTC Grid:", f"{ci['aligned_shape'][0]:,} x {ci['aligned_shape'][1]} unified frame (May 1 00:00Z to May 27 23:55Z) with {ci['telemetry_missing_after_resample']} telemetry NaNs."),
            ("3 Space-Weather Grid Gaps:", "May 1 08:30Z, 08:35Z, 09:00Z flagged via sw_grid_gap_is_missing=1 (no forward global imputation)."),
            ("LEO 50% Eclipse Cycle:", f"{ec['eclipse_fraction']*100:.2f}% zero-power eclipse ({ec['eclipse_zero_power_rows']:,} 1-min rows); sunlit plateau {ec['sunlit_min_W']:.2f}-{ec['sunlit_max_W']:.2f} W (median {ec['sunlit_median_W']:.2f} W)."),
            ("May 10-12 G5 Superstorm:", f"Historic SYM_H = {sw_sent['SYM_H']['clean_min']:.1f} nT, AE = {sw_sent['AE']['clean_max']:.1f} nT, SW_speed = {sw_sent['SW_speed']['clean_max']:.1f} km/s, P10 = {sw_sent['P10']['clean_max']:.1f} pfu, E2_0 = {sw_sent['E2_0']['clean_max']:.0f}."),
            ("Missingness Flags Preserved:", "omni_plasma=295 (3.79%), goes_proton=7, goes_e2=5, sw_gap=3 rows retained cleanly for Train-fit pipelines."),
        ],
        size=10.8,
        space_after=7,
    )

    add_figure_card(
        slide,
        5.42,
        1.02,
        7.41,
        6.02,
        FIGS / "fig02_telemetry_spaceweather_overview.png",
        caption="Fig 02: 27-day aligned power envelope (~4.43 W sunlit plateau vs. 0 W eclipse) alongside May 10-12 G5 superstorm signatures (SYM_H, AE, P10, E2_0, SW_speed).",
        cap_h=0.64,
    )


def build_slide_05_features(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Feature Engineering & Orbital / Space-Weather Physics", "SEC 3 · FEATURE ENGINEERING", 5)

    fr = rep["feature_report"]
    ds = fr["dataset_summary"]
    fft = fr["orbital_fft_train_verification"]
    ccf = fr["spaceweather_ccf_train"]
    acf = fft["acf_orbital_harmonics"]

    kpis = [
        (f"{ds['engineered_feature_count']}", "CAUSAL FEATURES BUILT", f"{ds['telemetry_feature_count']} telemetry + {ds['space_weather_feature_count']} space weather", CYAN),
        (f"{fft['dominant_period_min']:.2f} min", "TRAIN-ONLY FFT PERIOD", f"Harmonics: 30, 18, 12.9, 10 min", EMERALD),
        (f"r = {acf['18']:.4f}", "1-ORBIT AUTOCORRELATION", f"Lag 18 (90m) vs Lag 9 (45m): {acf['9']:.4f}", AMBER),
        (f"|r| <= {ccf['Bz_south']['max_abs_corr_all']:.4f}", "MAX SW CCF (TRAIN)", f"Bz_south lag {ccf['Bz_south']['best_lag_min']}m (vs orb_sin {ds['max_train_feature_target_abs_corr']:.3f})", CORAL),
    ]
    kw = 2.93
    kg = 0.204
    for i, (val, lbl, sub, acc) in enumerate(kpis):
        add_kpi_card(slide, MARGIN + i * (kw + kg), 1.02, kw, 0.94, val, lbl, sub, accent=acc, val_size=20)

    # 2-column feature breakdown box
    add_rect(slide, MARGIN, 2.02, CONTENT_W, 1.24, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    tf_l = add_textbox(slide, MARGIN + 0.10, 2.06, 5.95, 1.16)
    add_rich_bullets(
        tf_l,
        [
            ("Orbital & Telemetry Dynamics (50):", "Train-verified 90.00-min orb_sin/orb_cos, UTC diurnal sin/cos, Panel 1/2 V-I-P, intra-bin std/max, lags 1..36 (5m..180m), 1st/2nd diffs, rolling 3/6/18-step stats, panel_asymmetry_ratio."),
            ("Targets & Warmup Discipline:", f"{ds['total_rows']:,} clean feature rows ({ds['train_rows_may1_18']:,} Train / {ds['test_rows_may19_27']:,} Val+Test) after dropping {ds['warmup_rows_dropped']} warmup rows and 1 trailing NaN; strict shift(-1/-3/-18)."),
        ],
        size=10.3,
        space_after=4,
    )
    tf_r = add_textbox(slide, 6.72, 2.06, 6.02, 1.16)
    add_rich_bullets(
        tf_r,
        [
            ("Space-Weather Transforms (68):", "Causal ffill(limit=6) only, log1p flux transforms (P1..P100, E2_0, SW_T), southward IMF Bz_south=max(0,-Bz), |B_total|, dynamic pressure P_dyn=n*v^2, dSYM_H/dt, plus 4 missingness flags."),
            ("Train-Only CCF Peak Lags:", f"Added physical lags 1/6/12/18/36 + CCF peaks (SYM_H lag {ccf['SYM_H']['best_lag_steps']}, Bz_south lag {ccf['Bz_south']['best_lag_steps']}, P_dyn lag {ccf['P_dyn']['best_lag_steps']}, P10/E2_0 lag {ccf['log1p_P10']['best_lag_steps']})."),
        ],
        size=10.3,
        space_after=4,
    )

    add_figure_card(slide, MARGIN, 3.34, CONTENT_W, 3.70, FIGS / "fig03_orbital_fft_and_lags.png")


def build_slide_06_selection_complexity(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Feature Selection Funnel & Algorithmic Complexity", "SEC 3 · SELECTION & COMPLEXITY", 6)

    fr = rep["feature_report"]
    cv = fr["feature_selection_comparison"]["corr_vif_stats"]
    comp = fr["algorithmic_complexity"]
    theo = comp["theoretical_complexity"]
    emp_full = comp["empirical_scaling"][-1]

    tf_top = add_card_with_header(slide, MARGIN, 1.02, 5.10, 3.00, "3-Stage Leakage-Free Selection (Train Only)", EMERALD)
    add_rich_bullets(
        tf_top,
        [
            ("Stage 1 — Corr & VIF Pruning:", f"{cv['input_features']} -> {cv['kept_features_count']} features (dropped {cv['constant_features_dropped']} constant + {cv['dropped_collinear_count']} collinear |r|>0.92). Median VIF fell {cv['median_vif_before']:.1f} -> {cv['median_vif_after']:.2f}."),
            ("Stage 2 — Non-Linear Consensus:", "Ranked 75 pruned features by average normalized Mutual Info (k-NN), LightGBM Gain, and inner-val Permutation Importance."),
            ("Stage 3 — Final Feature Sets:", "Selected 30 full features (23 telemetry/orbital + 7 space weather) and 23 telemetry_selected ablation features."),
            ("Top Drivers:", "orb_sin (1.00), total_power_diff_2 (0.32), Panel2_Power_W_std (0.30); SW top rank #24 (log1p_SW_temperature)."),
        ],
        size=10.3,
        space_after=5,
    )

    # Complexity table on bottom-left
    add_rect(slide, MARGIN, 4.14, 5.10, 2.90, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, MARGIN + 0.04, 4.15, 5.02, 0.05, AMBER)
    add_textbox(slide, MARGIN + 0.10, 4.22, 4.90, 0.28, f"Algorithmic Complexity (N={emp_full['n_rows_feature_eng']:,} / {emp_full['n_rows_selection']:,} train)", size=12, bold=True, color=NAVY)
    rows_c = [
        ["Feature Eng.", theo["feature_engineering"]["time"], f"{emp_full['feature_eng_ms']:.1f}", f"{emp_full['feature_eng_peak_mb']:.1f}"],
        ["Corr + VIF", theo["corr_vif_pruning"]["time"], f"{emp_full['corr_vif_ms']:.1f}", f"{emp_full['corr_vif_peak_mb']:.1f}"],
        ["Mutual Info", theo["mutual_info_regression"]["time"], f"{emp_full['mutual_info_ms']:.1f}", f"{emp_full['mutual_info_peak_mb']:.1f}"],
        ["LGBM Gain", theo["lgbm_importance"]["time"], f"{emp_full['lgbm_ms']:.1f}", f"{emp_full['lgbm_peak_mb']:.1f}"],
    ]
    add_styled_table(
        slide,
        MARGIN + 0.10,
        4.55,
        4.90,
        2.36,
        ["Stage", "Time Big-O", "ms", "Peak MB"],
        rows_c,
        [1.10, 2.15, 0.78, 0.87],
        font_size=9.5,
        header_size=9.5,
        highlight_rows={2: RGBColor(0xFE, 0xF3, 0xC7)},
        right_align_cols={2, 3},
    )

    add_figure_card(
        slide,
        5.74,
        1.02,
        7.09,
        6.02,
        FIGS / "fig04_feature_selection_and_complexity.png",
        caption="Fig 04: Consensus selection rankings (telemetry dominates top 23; SW <0.01), VIF drop (124.4 -> 8.3), and empirical ms/MB scaling confirming Kraskov k-NN MI as runtime bottleneck.",
        cap_h=0.64,
    )


def build_slide_07_modeling_strategy(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Modeling Strategy & Leakage-Free Validation Protocol", "SEC 4 · MODELING STRATEGY", 7)

    mr = rep["model_results"]
    sp = mr["splits"]
    hp = mr["tuned_hyperparameters"]
    sv_ood = rep["stat_validation"]["storm_window_out_of_sample_check"]

    # Top chronological split bar
    add_rect(slide, MARGIN, 1.02, CONTENT_W, 1.02, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_textbox(slide, MARGIN + 0.10, 1.05, 12.1, 0.24, "STRICT CHRONOLOGICAL SPLITS & OUT-OF-DISTRIBUTION STRESS PROTOCOLS (ZERO RANDOM SHUFFLING)", size=9.2, bold=True, color=SLATE_MUTED, margin_tb=0.01)
    segs = [
        (f"TRAIN: May 1-18  ({sp['train_rows']:,} rows)", "Includes May 10-12 G5 storm; imputers/scalers fit here", 4.45, NAVY, WHITE),
        (f"VAL: May 19-22  ({sp['val_rows']:,} rows)", "Hyperparam & early-stopping", 2.40, CYAN, WHITE),
        (f"TEST: May 23-27  ({sp['test_rows']:,} rows)", "Untouched holdout + horizons", 2.65, EMERALD, WHITE),
        (f"G5 OOD  ({sv_ood['test_g5_storm_rows']:,} rows)", "Train May 1-9 -> Test May 10-13", 2.33, AMBER, NAVY),
    ]
    sx = MARGIN + 0.10
    for title_s, sub_s, sw, bgc, fgc in segs:
        add_rect(slide, sx, 1.32, sw, 0.64, bgc, rounded=True)
        add_textbox(slide, sx + 0.06, 1.34, sw - 0.12, 0.26, title_s, size=9.5, bold=True, color=fgc, margin_tb=0.01)
        add_textbox(slide, sx + 0.06, 1.60, sw - 0.12, 0.34, sub_s, size=8.2, color=fgc, margin_tb=0.01)
        sx += sw + 0.10

    # Middle 2 cards: Model Families & Validation Mechanics
    tf_m = add_card_with_header(slide, MARGIN, 2.12, 6.02, 3.04, "7 Model Families & Validation-Tuned Hyperparameters", CYAN)
    add_rich_bullets(
        tf_m,
        [
            ("Persistence Baselines:", "Persistence_Naive (y_t) and Persistence_Orbital (y_{t-17} = same orbital phase 85 min prior, causal for h < 18)."),
            ("Linear Regularized:", f"Ridge_Baseline (Median Imputer + StandardScaler + RidgeCV, alpha={hp['Ridge_Baseline']['alpha_selected']:.4f})."),
            ("LightGBM (Full & Tel-Only):", f"leaves={hp['LightGBM']['num_leaves']}, trees={hp['LightGBM']['n_estimators']}, lr={hp['LightGBM']['learning_rate']}, colsample={hp['LightGBM']['colsample_bytree']}, L2={hp['LightGBM']['reg_lambda']}; identical params on 23-feature ablation."),
            ("XGBoost:", f"max_depth={hp['XGBoost']['max_depth']}, trees={hp['XGBoost']['n_estimators']}, lr={hp['XGBoost']['learning_rate']}, colsample={hp['XGBoost']['colsample_bytree']}, L2={hp['XGBoost']['reg_lambda']}."),
            ("MLP Neural:", f"Hidden {hp['MLP_Neural']['hidden_layer_sizes']}, L2 alpha={hp['MLP_Neural']['alpha']}, StandardScaler, early_stopping=True (15% val)."),
        ],
        size=10.5,
        space_after=5,
    )

    tf_v = add_card_with_header(slide, 6.81, 2.12, 6.02, 3.04, "Leakage Prevention & Temporal Cross-Validation", EMERALD)
    add_rich_bullets(
        tf_v,
        [
            ("No Global Preprocessing:", "All SimpleImputer(median) and StandardScaler layers reside inside sklearn Pipelines fit strictly on Train folds."),
            ("5-Fold Expanding TimeSeriesSplit:", f"Evaluated across {sp['train_val_cv_rows']:,} Train+Val rows (May 1-22) to check temporal stability across quiet and storm folds."),
            ("Multi-Horizon Benchmark:", "Re-evaluated at t+1 (5 min), t+3 (15 min), and t+18 (90 min) with horizon-specific early stopping on Val."),
            ("G5 Storm OOD Protocol:", f"Trained strictly on pre-storm May 1-9 (SYM_H >= {sv_ood['train_quiet_sym_h_min']} nT) and tested blind on May 10-13 G5 peak ({sv_ood['test_g5_sym_h_min']} nT)."),
        ],
        size=10.5,
        space_after=6,
    )

    # Bottom rationale card: Why LSTM & SARIMAX were NOT selected
    tf_rej = add_card_with_header(slide, MARGIN, 5.24, CONTENT_W, 1.80, "Architecture Selection Rationale — Why LSTM & SARIMAX Were Not Selected", CORAL)
    add_rich_bullets(
        tf_rej,
        [
            ("Why SARIMAX Was Rejected:", "LEO solar power has sharp square-wave eclipse transitions every 90 min (18 lags) plus 30 non-linear covariates; high-order seasonal SARIMAX scales poorly (O(N*s^3)), blurs step edges, and is too heavy for microsecond onboard inference."),
            ("Why LSTM / Deep Sequence Nets Were Rejected:", "5,148 training rows (~288 orbits) is small for recurrent nets; lagged orbital sin/cos + rolling dynamics already give tabular models R2 > 0.99 at 0.9-4.9 us/sample, and MLP_Neural already exposed how continuous neural nets catastrophically extrapolate under unseen G5 space-weather shifts."),
        ],
        size=10.3,
        space_after=5,
    )


def build_slide_08_model_comparison(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Quantitative Model Comparison & Operational Footprint", "SEC 4 & 5 · MODEL BENCHMARK", 8)

    mr = rep["model_results"]
    sv = rep["stat_validation"]
    tm = sv["test_metrics_full"]
    cv = mr["timeseriessplit_5fold_cv"]
    op = mr["operational_profiling"]
    mh = mr["multi_horizon_test_skill"]

    order = [
        "MLP_Neural",
        "XGBoost",
        "LightGBM_TelemetryOnly",
        "LightGBM",
        "Persistence_Orbital",
        "Ridge_Baseline",
        "Persistence_Naive",
    ]
    rows = []
    for m in order:
        t = tm[m]
        c = cv[m]
        p = op[m]
        rows.append([
            m,
            f"{t['rmse_W']:.4f}",
            f"{t['mae_W']:.4f}",
            f"{t['r2']:.4f}",
            f"{t['nmae_pct_peak']:.2f}%",
            f"{c['cv_rmse_mean']:.4f} +/- {c['cv_rmse_std']:.4f}",
            f"{p['inference_latency_us_per_sample']:.3f}",
            f"{p['model_size_kb']:.2f}",
        ])

    add_styled_table(
        slide,
        MARGIN,
        1.02,
        CONTENT_W,
        2.32,
        ["Model", "Test RMSE (W)", "Test MAE (W)", "Test R2", "NMAE (% Peak)", "5-Fold CV RMSE", "Latency (us/row)", "Size (KB)"],
        rows,
        [2.38, 1.25, 1.20, 1.00, 1.30, 2.25, 1.65, 1.303],
        font_size=9.5,
        header_size=9.5,
        highlight_rows={0: RGBColor(0xEC, 0xFD, 0xF5), 1: RGBColor(0xE0, 0xF2, 0xFE)},
        right_align_cols={1, 2, 3, 4, 5, 6, 7},
    )

    add_rect(slide, MARGIN, 3.40, CONTENT_W, 0.34, WHITE, line_color=BORDER, line_pt=0.8, rounded=True)
    add_textbox(
        slide,
        MARGIN + 0.10,
        3.41,
        CONTENT_W - 0.20,
        0.32,
        f"Multi-Horizon & Efficiency:  XGBoost leads 15m (RMSE {mh['t_plus_3_15min']['XGBoost']['rmse_W']:.4f} W) & 90m ({mh['t_plus_18_90min']['XGBoost']['rmse_W']:.4f} W) vs Naive ({mh['t_plus_3_15min']['Persistence_Naive']['rmse_W']:.2f} W at 15m); LightGBM_TelemetryOnly beats full LightGBM in CV & Test.",
        size=9.8,
        bold=True,
        color=NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_figure_card(slide, MARGIN, 3.80, CONTENT_W, 3.24, FIGS / "fig05_model_comparison.png")


def build_slide_09_diagnostics_ood(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Error Diagnostics, Regimes & G5 Storm OOD Discovery", "SEC 5 · DIAGNOSTICS & OOD", 9)

    sv = rep["stat_validation"]
    reg = sv["test_regime_stratified"]
    ood = sv["storm_window_out_of_sample_check"]
    om = ood["metrics"]

    # Top-left critical OOD alert card
    tf_ood = add_card_with_header(slide, MARGIN, 1.02, 4.92, 2.78, "CRITICAL OOD DISCOVERY: MLP Blowup on G5 Storm", CORAL)
    add_rich_bullets(
        tf_ood,
        [
            ("OOD Stress Design:", f"Trained strictly on pre-storm May 1-9 ({ood['train_quiet_rows']:,} rows, SYM_H >= {ood['train_quiet_sym_h_min']} nT) and tested blind on May 10-13 G5 ({ood['test_g5_storm_rows']:,} rows, SYM_H={ood['test_g5_sym_h_min']} nT)."),
            ("MLP Catastrophic Extrapolation:", f"MLP_Neural jumps 4.5x to RMSE {om['MLP_Neural']['rmse_W']:.4f} W (R2={om['MLP_Neural']['r2']:.4f}, bias {om['MLP_Neural']['bias_W']:+.3f} W, P99 {om['MLP_Neural']['p99_abs_err_W']:.2f} W) and spikes to 0.7157 W in CV Fold 2!"),
            ("Tree Models Stay Bounded:", f"XGBoost ({om['XGBoost']['rmse_W']:.4f} W, R2={om['XGBoost']['r2']:.4f}) & LightGBM ({om['LightGBM']['rmse_W']:.4f} W) outperform Persistence_Orbital ({om['Persistence_Orbital']['rmse_W']:.4f} W) because axis-aligned splits clamp unseen SW values."),
        ],
        size=10.0,
        space_after=4,
    )

    # Bottom-left regime RMSE comparison table
    add_rect(slide, MARGIN, 3.92, 4.92, 3.12, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, MARGIN + 0.04, 3.93, 4.84, 0.05, CYAN)
    add_textbox(slide, MARGIN + 0.10, 4.00, 4.72, 0.28, "Regime-Stratified RMSE (W) — Test & G5 OOD", size=11.5, bold=True, color=NAVY)
    reg_rows = [
        ["Sunlit (n=745)", f"{reg['Sunlit (y>0.05W)']['XGBoost']['rmse_W']:.3f}", f"{reg['Sunlit (y>0.05W)']['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{reg['Sunlit (y>0.05W)']['MLP_Neural']['rmse_W']:.3f}", f"{reg['Sunlit (y>0.05W)']['Persistence_Orbital']['rmse_W']:.3f}"],
        ["Eclipse (n=694)", f"{reg['Eclipse (y<=0.05W)']['XGBoost']['rmse_W']:.3f}", f"{reg['Eclipse (y<=0.05W)']['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{reg['Eclipse (y<=0.05W)']['MLP_Neural']['rmse_W']:.3f}", f"{reg['Eclipse (y<=0.05W)']['Persistence_Orbital']['rmse_W']:.3f}"],
        ["Transit. (n=222)", f"{reg['Transitions (|dy|>0.5W)']['XGBoost']['rmse_W']:.3f}", f"{reg['Transitions (|dy|>0.5W)']['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{reg['Transitions (|dy|>0.5W)']['MLP_Neural']['rmse_W']:.3f}", f"{reg['Transitions (|dy|>0.5W)']['Persistence_Orbital']['rmse_W']:.3f}"],
        ["Quiet SW (n=1049)", f"{reg['Quiet_SW (AE<300 nT)']['XGBoost']['rmse_W']:.3f}", f"{reg['Quiet_SW (AE<300 nT)']['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{reg['Quiet_SW (AE<300 nT)']['MLP_Neural']['rmse_W']:.3f}", f"{reg['Quiet_SW (AE<300 nT)']['Persistence_Orbital']['rmse_W']:.3f}"],
        ["Active SW (n=390)", f"{reg['Active_SW (AE>=300 nT)']['XGBoost']['rmse_W']:.3f}", f"{reg['Active_SW (AE>=300 nT)']['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{reg['Active_SW (AE>=300 nT)']['MLP_Neural']['rmse_W']:.3f}", f"{reg['Active_SW (AE>=300 nT)']['Persistence_Orbital']['rmse_W']:.3f}"],
        ["G5 OOD (n=1152)", f"{om['XGBoost']['rmse_W']:.3f}", f"{om['LightGBM_TelemetryOnly']['rmse_W']:.3f}", f"{om['MLP_Neural']['rmse_W']:.3f}*", f"{om['Persistence_Orbital']['rmse_W']:.3f}"],
    ]
    add_styled_table(
        slide,
        MARGIN + 0.10,
        4.33,
        4.72,
        2.58,
        ["Regime", "XGB", "LGBM_Tel", "MLP", "OrbPers"],
        reg_rows,
        [1.52, 0.78, 0.86, 0.78, 0.78],
        font_size=9.2,
        header_size=9.2,
        highlight_rows={5: RGBColor(0xFE, 0xE2, 0xE2)},
        right_align_cols={1, 2, 3, 4},
    )

    add_figure_card(
        slide,
        5.56,
        1.02,
        7.27,
        6.02,
        FIGS / "fig06_diagnostics_and_regimes.png",
        caption="Fig 06: Holdout tracking & residual diagnostics (top), regime errors across transitions & active AE (bottom-left), and May 10-13 G5 OOD blowup of MLP_Neural vs tree stability (bottom-right).",
        cap_h=0.64,
    )


def build_slide_10_stat_shap(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Statistical Validation & SHAP Feature Interpretability", "SEC 6 · STATISTICAL VALIDATION", 10)

    sv = rep["stat_validation"]
    pairs = {p["pair"]: p for p in sv["pairwise_statistical_validation"]}
    shap_cat = sv["shap_interpretability_lgbm_test"]["category_mean_abs_shap_share_pct"]
    shap_top = sv["shap_interpretability_lgbm_test"]["top_12_features"]

    # Top-left H0/H1 + SHAP box
    tf_stat = add_card_with_header(slide, MARGIN, 1.02, 4.78, 2.34, "Hypotheses & SHAP Attribution", CYAN, title_size=12)
    add_rich_bullets(
        tf_stat,
        [
            ("H0 vs H1:", "Two-sided Diebold-Mariano (Newey-West HAC lag=18, HLN-adjusted) + 2,000 circular block bootstrap (90-min blocks)."),
            ("SHAP Test Share:", f"Telemetry {shap_cat['Telemetry Dynamics']:.2f}% + Orbital {shap_cat['Orbital / Temporal']:.2f}% vs Space Weather {shap_cat['Space Weather']:.2f}%."),
            ("Top SHAP Drivers:", f"{shap_top[0]['feature']} ({shap_top[0]['mean_abs_shap_W']:.3f} W), {shap_top[1]['feature']} ({shap_top[1]['mean_abs_shap_W']:.3f} W), {shap_top[2]['feature']} ({shap_top[2]['mean_abs_shap_W']:.3f} W)."),
            ("Stat vs Practical:", "LGBM_Tel beats full LGBM on MAE (p=0.0013), confirming 7 SW features add zero practical gain."),
        ],
        size=9.8,
        space_after=3.5,
    )

    # Top-right DM & Bootstrap table
    selected_pairs = [
        "LightGBM vs Persistence_Naive",
        "LightGBM vs Ridge_Baseline",
        "XGBoost vs Persistence_Orbital",
        "MLP_Neural vs Persistence_Orbital",
        "LightGBM vs LightGBM_TelemetryOnly",
    ]
    dm_rows = []
    for pname in selected_pairs:
        p = pairs[pname]
        ci = p["delta_rmse_ci95_W"]
        p_mse = p["dm_mse_lag18"]["p_value"]
        p_mae = p["dm_mae_lag18"]["p_value"]
        dm_rows.append([
            pname.replace("Persistence_", "Pers_").replace("LightGBM_TelemetryOnly", "LGBM_Tel"),
            f"{p['delta_rmse_W']:+.4f}",
            f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
            f"{p_mse:.2e}" if p_mse < 1e-3 else f"{p_mse:.4f}",
            f"{p_mae:.2e}" if p_mae < 1e-3 else f"{p_mae:.4f}",
            f"{p['cohens_d_abs_loss']:+.3f}",
        ])
    add_styled_table(
        slide,
        5.42,
        1.02,
        7.41,
        2.34,
        ["Pairwise Test (n=1,439)", "dRMSE (W)", "95% Block Boot CI", "DM MSE p", "DM MAE p", "Cohen d"],
        dm_rows,
        [2.32, 0.90, 1.48, 0.98, 0.98, 0.75],
        font_size=9.0,
        header_size=9.0,
        highlight_rows={4: RGBColor(0xFE, 0xF3, 0xC7)},
        right_align_cols={1, 2, 3, 4, 5},
    )

    add_figure_card(slide, MARGIN, 3.44, CONTENT_W, 3.60, FIGS / "fig07_shap_and_stat_validation.png")


def build_slide_11_bonus_storm(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Bonus Investigation: May 2024 G5 Storm vs. Solar Power", "SEC 7 · BONUS INVESTIGATION", 11)

    bn = rep["bonus_report"]
    meta = bn["investigation_metadata"]["orbit_aggregation"]
    cc = bn["confounder_control_comparison"]
    rp = bn["regime_and_panel_analysis"]
    reg = rp["regime_summary_sym_h_min"]
    kw_sun = rp["kruskal_wallis_sym_h_min"]["sunlit_mean_power_W"]
    pw_sev = rp["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]
    pw_p10 = rp["pairwise_comparisons"]["p10_high_ge10_vs_baseline"]["sunlit_mean_power_W"]
    sec = meta["secular_linear_trends_may1_27"]["sunlit_mean_power_W"]

    tf_trap = add_card_with_header(slide, MARGIN, 1.02, 4.92, 2.70, "Defeating the Eclipse-Confounder Trap", AMBER)
    add_rich_bullets(
        tf_trap,
        [
            ("Autocorrelation Trap:", f"Raw 5-min lag-1 autocorrelation is r = {cc['autocorrelation_lag1']['raw_5min_all_samples']:.4f} (eclipse cycling) vs r = {cc['autocorrelation_lag1']['orbit_sunlit_mean_power']:.4f} across complete orbits."),
            ("Naive Pooling Fallacy:", f"All-sample means ({cc['naive_all_5min_with_eclipse']['Quiet']['mean']:.3f} vs {cc['naive_all_5min_with_eclipse']['Severe']['mean']:.3f} W) distort stats via bimodal 0 W / 4.4 W eclipse fractions."),
            ("Orbit-Level Solution:", f"Segmented 1-min data into N = {meta['n_complete_orbits']} complete ~90-min orbits (duty {meta['duty_fraction_mean']*100:.2f}%); zero secular drift (p = {sec['p_value']:.3f})."),
        ],
        size=10.2,
        space_after=5,
    )

    add_rect(slide, MARGIN, 3.84, 4.92, 3.20, WHITE, line_color=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, MARGIN + 0.04, 3.85, 4.84, 0.05, EMERALD)
    add_textbox(slide, MARGIN + 0.10, 3.92, 4.72, 0.28, "Orbit-Level Geomagnetic & SEP Comparisons", size=11.5, bold=True, color=NAVY)
    b_rows = [
        ["Quiet (SYM_H > -30)", f"{reg['Quiet']['n_orbits']}", f"{reg['Quiet']['sunlit_mean_power_W']:.4f}", f"{reg['Quiet']['peak_power_mean_W']:.4f}", f"{reg['Quiet']['sunlit_energy_mean_Wh']:.4f}"],
        ["Moderate (-100..-30)", f"{reg['Moderate']['n_orbits']}", f"{reg['Moderate']['sunlit_mean_power_W']:.4f}", f"{reg['Moderate']['peak_power_mean_W']:.4f}", f"{reg['Moderate']['sunlit_energy_mean_Wh']:.4f}"],
        ["Severe (<= -100 nT)", f"{reg['Severe']['n_orbits']}", f"{reg['Severe']['sunlit_mean_power_W']:.4f}", f"{reg['Severe']['peak_power_mean_W']:.4f}", f"{reg['Severe']['sunlit_energy_mean_Wh']:.4f}"],
    ]
    add_styled_table(
        slide,
        MARGIN + 0.10,
        4.26,
        4.72,
        1.22,
        ["Storm Regime", "Orbits", "Sun Mean W", "Peak W", "Energy Wh"],
        b_rows,
        [1.72, 0.58, 0.84, 0.78, 0.80],
        font_size=9.2,
        header_size=9.0,
        highlight_rows={2: RGBColor(0xEC, 0xFD, 0xF5)},
        right_align_cols={1, 2, 3, 4},
    )
    tf_stat = add_textbox(slide, MARGIN + 0.10, 5.56, 4.72, 1.42)
    add_rich_bullets(
        tf_stat,
        [
            ("Severe vs Quiet (MWU):", f"{pw_sev['mean_diff']:+.4f} W ({pw_sev['mean_diff_pct']:+.3f}%, 95% CI [{pw_sev['mean_diff_pct_ci95_low']:+.2f}%, {pw_sev['mean_diff_pct_ci95_high']:+.2f}%]), p = {pw_sev['p_value']:.4f}, Cliff d = {pw_sev['cliffs_delta']:+.4f}."),
            ("Kruskal-Wallis (3 Groups):", f"H = {kw_sun['H']:.2f}, p = {kw_sun['p_value']:.4f} (no shift across Quiet / Mod / Severe)."),
            ("High Proton P10 >= 10 pfu:", f"n=86 vs 346 orbits: {pw_p10['mean_diff']:+.4f} W ({pw_p10['mean_diff_pct']:+.3f}%), p = {pw_p10['p_value']:.4f}."),
        ],
        size=9.8,
        space_after=4,
    )

    add_figure_card(
        slide,
        5.56,
        1.02,
        7.27,
        6.02,
        FIGS / "fig08_bonus_storm_regimes.png",
        caption="Fig 08: Orbit-level sunlit mean power & energy across May 1-27 showing complete stability through the May 10-12 G5 storm (SYM_H = -497 nT) and P10/E2_0 enhancements.",
        cap_h=0.64,
    )


def build_slide_12_bonus_deepdive(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Bonus Deep-Dive: Panel 1 vs. 2, V/I/P & 0-48h Lags", "SEC 7 · PANEL & LAG DEEP-DIVE", 12)

    bn = rep["bonus_report"]
    rp = bn["regime_and_panel_analysis"]
    reg = rp["regime_summary_sym_h_min"]
    pw_asym = rp["pairwise_comparisons"]["sym_severe_vs_quiet"]["panel_asymmetry_ratio"]
    vip = rp["vip_consistency_pct_shifts"]
    lags_orb = bn["lagged_cross_correlation_analysis"]["orbit_level_0_to_48h"]
    lags_fine = bn["lagged_cross_correlation_analysis"]["fine_5min_sunlit_0_to_6h"]

    tf_p = add_card_with_header(slide, MARGIN, 1.02, 4.92, 1.72, "1. Invariant Panel 1 vs. Panel 2 Asymmetry", CYAN, title_size=11.5)
    add_rich_bullets(
        tf_p,
        [
            ("Stable Power Split:", f"P1/(P1+P2) = {reg['Quiet']['panel_asymmetry_ratio']:.4f} (Quiet), {reg['Moderate']['panel_asymmetry_ratio']:.4f} (Mod), {reg['Severe']['panel_asymmetry_ratio']:.4f} (Severe)."),
            ("Zero Differential Degradation:", f"Severe vs Quiet diff = {pw_asym['mean_diff_pct']:+.3f}%, MWU p = {pw_asym['p_value']:.4f}, KW p = {rp['kruskal_wallis_sym_h_min']['panel_asymmetry_ratio']['p_value']:.4f}."),
        ],
        size=10.0,
        space_after=4,
    )

    tf_vip = add_card_with_header(slide, MARGIN, 2.84, 4.92, 2.02, "2. V-I-P Operating Point Shifts Within +/-0.20%", EMERALD, title_size=11.5)
    add_rich_bullets(
        tf_vip,
        [
            ("Severe G5 vs Quiet:", f"P1 dV {vip['sym_severe_vs_quiet']['panel1_dV_pct']:+.3f}%, dI {vip['sym_severe_vs_quiet']['panel1_dI_pct']:+.3f}% | P2 dV {vip['sym_severe_vs_quiet']['panel2_dV_pct']:+.3f}%, dI {vip['sym_severe_vs_quiet']['panel2_dI_pct']:+.3f}%."),
            ("High E2_0 >= 500 vs Base:", f"P1 dP {vip['e2_high_ge500_vs_baseline']['panel1_dP_pct']:+.3f}%, P2 dP {vip['e2_high_ge500_vs_baseline']['panel2_dP_pct']:+.3f}% (all p > 0.11)."),
            ("Post- vs Pre-Storm:", f"P1 dP {vip['post_storm_vs_pre_storm']['panel1_dP_pct']:+.3f}%, P2 dP {vip['post_storm_vs_pre_storm']['panel2_dP_pct']:+.3f}% (no permanent step drop)."),
        ],
        size=9.8,
        space_after=4,
    )

    tf_lag = add_card_with_header(slide, MARGIN, 4.96, 4.92, 2.08, "3. Lagged Coupling & Honest Null Verdict", CORAL, title_size=11.5)
    add_rich_bullets(
        tf_lag,
        [
            ("0-48h Orbit Lags (1.5h steps):", f"{lags_orb['n_significant_fdr_05']}/{lags_orb['total_tests']} survive BH-FDR (min q = {lags_orb['min_fdr_q_spearman']:.4f}, max |rho| = {lags_orb['max_abs_spearman_rho']:.4f})."),
            ("0-6h Fine 5-Min Sunlit Lags:", f"{lags_fine['n_significant_fdr_05']}/{lags_fine['total_tests']} survive BH-FDR (min q = {lags_fine['min_fdr_q_spearman']:.4f}, max |rho| = {lags_fine['max_abs_spearman_rho']:.4f})."),
            ("Scientific Verdict:", "No statistically or practically meaningful space-weather effect on solar array output in this 27-day telemetry."),
        ],
        size=9.8,
        space_after=4,
    )

    add_figure_card(
        slide,
        5.56,
        1.02,
        7.27,
        6.02,
        FIGS / "fig09_bonus_panels_vip_lags.png",
        caption="Fig 09: Invariant Panel 1/2 asymmetry (top-left), V/I/P % shifts < 0.2% across all 4 triggers (top-right), and flat FDR-null lagged correlation heatmaps across 0-48h & 0-6h.",
        cap_h=0.64,
    )


def build_slide_13_decision_log(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Technical Decision Log & Engineering Trade-Offs", "SEC 9 · DECISION LOG", 13)

    rows = [
        ["1. Causal 5-min Alignment", "Centered bin or linear interpolation across timestamps", "Right-labeled (t-5m, t] -> t mean, std, max; zero lookahead", "5-min quantization smooths sharp 1-min eclipse transitions"],
        ["2. Domain-Aware Sentinels", "Global drop of all negative numbers or forward fill", "Negative->NaN only on positive flux/plasma; preserve real SYM_H/AL", "Assumes extreme negative geomagnetic indices are physically valid"],
        ["3. Explicit Missingness Flags", "Global median/mean imputation before Train/Test split", "Keep NaN + 4 *_is_missing flags; impute strictly inside Train Pipelines", "7 warmup-edge OMNI NaNs remain in raw CSV prior to pipeline imputer"],
        ["4. Train-Only FFT Orbital Period", "Full-dataset FFT or UTC hour features alone", "Verify 90.00-min period on Train only (|r|=0.893) for orb_sin/cos", "Assumes constant 90.0-min orbital period over the 27-day window"],
        ["5. 3-Stage Consensus Selection", "Keep all 118 features or L1 Lasso-only pruning", "Corr/VIF (118->75, VIF 124->8.3) + MI/Gain/Perm consensus -> 30", "Kraskov k-NN MI step dominates feature runtime (~2.0 s)"],
        ["6. Chronological + TS-CV + OOD", "Random 80/20 split or standard shuffled K-Fold", "May 1-18 / 19-22 / 23-27 split + 5-fold TS-CV + May 10-13 G5 OOD", "Smaller test sample (n=1,439) limits power for tiny SW effects"],
        ["7. Tabular GBDT/MLP vs Sequence", "SARIMAX seasonal ARIMA or deep LSTM/GRU", "Tabular lags/rolling + GBDT/MLP: 0.9-4.9 us/row, handles steps", "No explicit state recurrence beyond 3h lookback (lag 36)"],
        ["8. G5 Storm OOD Stress Test", "Select deployment winner purely on quiet Val/Test RMSE", "Re-train May 1-9 & test May 10-13; exposed MLP 4.5x blowup (0.828 W)", "Confirms tree clamping advantage; requires input bounds for NNs"],
        ["9. Orbit-Level Bonus Analysis", "Naive 5-min all-sample mean/correlation tests", "Aggregate N=432 complete 90m orbits + sunlit-only + BH-FDR (1,362 tests)", "27-day window & missing panel temp/beta-angle limit long-term dose"],
    ]

    add_styled_table(
        slide,
        MARGIN,
        1.02,
        CONTENT_W,
        6.02,
        ["Decision", "Alternatives Considered", "Chosen Rationale", "Trade-Off / Limitation"],
        rows,
        [2.30, 2.65, 4.15, 3.233],
        font_size=9.2,
        header_size=9.8,
        highlight_rows={7: RGBColor(0xFE, 0xE2, 0xE2)},
    )


def build_slide_14_conclusions(prs: Presentation, rep: dict) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header_footer(slide, "Engineering Conclusions & Operational Recommendations", "SEC 9 · CONCLUSIONS", 14)

    sv = rep["stat_validation"]
    bn = rep["bonus_report"]
    op = rep["model_results"]["operational_profiling"]
    tm = sv["test_metrics_full"]
    om = sv["storm_window_out_of_sample_check"]["metrics"]
    pw_sev = bn["regime_and_panel_analysis"]["pairwise_comparisons"]["sym_severe_vs_quiet"]["sunlit_mean_power_W"]
    shap_sw = sv["shap_interpretability_lgbm_test"]["category_mean_abs_shap_share_pct"]["Space Weather"]

    # 2x2 Quadrant cards
    cw = 6.04
    ch = 2.90
    gap = 0.25

    tf1 = add_card_with_header(slide, MARGIN, 1.02, cw, ch, "1. Flight-Safe Model Recommendation: XGBoost / LGBM_Tel", EMERALD, title_size=13)
    add_rich_bullets(
        tf1,
        [
            ("Deploy XGBoost (Primary):", f"Test RMSE {tm['XGBoost']['rmse_W']:.4f} W (MAE {tm['XGBoost']['mae_W']:.4f} W), G5 Storm OOD {om['XGBoost']['rmse_W']:.4f} W (R2={om['XGBoost']['r2']:.4f}), {op['XGBoost']['inference_latency_us_per_sample']:.2f} us/row, {op['XGBoost']['model_size_kb']:.0f} KB."),
            ("Zero-Uplink Option (LGBM_Tel):", f"Telemetry-only (23 features): Test RMSE {tm['LightGBM_TelemetryOnly']['rmse_W']:.4f} W, OOD {om['LightGBM_TelemetryOnly']['rmse_W']:.4f} W, removes ground space-weather dependency."),
            ("Reject MLP_Neural for Flight:", f"Lowest quiet-test RMSE ({tm['MLP_Neural']['rmse_W']:.4f} W) masks 4.5x OOD failure during May 10-13 G5 storm ({om['MLP_Neural']['rmse_W']:.4f} W, bias +0.324 W)."),
        ],
        size=10.8,
        space_after=6,
    )

    tf2 = add_card_with_header(slide, MARGIN + cw + gap, 1.02, cw, ch, "2. Power Operations & Anomaly Detection Implications", CYAN, title_size=13)
    add_rich_bullets(
        tf2,
        [
            ("Tight Residual Thresholds:", f"Normal prediction error is {tm['XGBoost']['nmae_pct_peak']:.2f}% of peak (P95 = {tm['XGBoost']['p95_abs_err_W']:.3f} W), enabling +/-0.45 W anomaly bounds for fault/shadowing detection."),
            ("Minimal Space-Weather Gain:", f"Space weather adds only {shap_sw:.2f}% SHAP share and zero DM accuracy gain over telemetry-only (p = 0.270 MSE; LGBM_Tel lower MAE p = 0.0013)."),
            ("Multi-Horizon Planning:", "XGBoost remains stable out to 90 min (1-orbit RMSE 0.1624 W), supporting onboard charge/load scheduling."),
        ],
        size=10.8,
        space_after=6,
    )

    tf3 = add_card_with_header(slide, MARGIN, 1.02 + ch + 0.22, cw, ch, "3. Honest Scientific Conclusions (Bonus Investigation)", AMBER, title_size=13)
    add_rich_bullets(
        tf3,
        [
            ("Null Storm Effect Confirmed:", f"Across N=432 complete orbits, G5 Severe vs Quiet sunlit power shifted by {pw_sev['mean_diff']:+.4f} W ({pw_sev['mean_diff_pct']:+.3f}%, p = {pw_sev['p_value']:.4f})."),
            ("Hardware & V-I Stability:", "Panel 1/2 ratio (0.5430 vs 0.5431) and V/I operating points held within +/-0.20% across SYM_H, P10, P30, E2_0, and post-storm eras."),
            ("No Delayed Response:", "0/924 orbit lags (0-48h) and 0/438 5-min sunlit lags (0-6h) survived BH-FDR correction; May 10-12 storm did not degrade arrays."),
        ],
        size=10.8,
        space_after=6,
    )

    tf4 = add_card_with_header(slide, MARGIN + cw + gap, 1.02 + ch + 0.22, cw, ch, "4. Key Limitations & Engineering Next Steps", CORAL, title_size=13)
    add_rich_bullets(
        tf4,
        [
            ("Bus Plateau & Missing Context:", "Flat ~4.43 W sunlit square-wave suggests power-regulated bus telemetry; lacks cell temperature, sun beta-angle, attitude, and altitude/shielding metadata."),
            ("Short 27-Day Window:", "Insufficient duration to observe multi-month cumulative radiation (TID/displacement) degradation; extend monitoring >= 6-12 months."),
            ("Next Guardrails:", "Add conformal prediction intervals around XGBoost forecasts and enforce feature domain clamping before ever deploying continuous neural predictors."),
        ],
        size=10.8,
        space_after=6,
    )


def main() -> None:
    rep = load_reports()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    builders = [
        build_slide_01_title,
        build_slide_02_problem,
        build_slide_03_data_quality,
        build_slide_04_integration,
        build_slide_05_features,
        build_slide_06_selection_complexity,
        build_slide_07_modeling_strategy,
        build_slide_08_model_comparison,
        build_slide_09_diagnostics_ood,
        build_slide_10_stat_shap,
        build_slide_11_bonus_storm,
        build_slide_12_bonus_deepdive,
        build_slide_13_decision_log,
        build_slide_14_conclusions,
    ]
    for fn in builders:
        fn(prs, rep)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"[presentation] Built {len(prs.slides)} slides -> {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
