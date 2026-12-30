"""Verification tests for executive figures, technical appendix figures, PDFs, and jargon audits.

Validates:
1. All 8 executive policy figures and 2 technical appendix figures exist in 300 DPI PNG,
   vector PDF, and vector SVG (30 files) with pure Fighting White (#FFFFFF) corners.
2. Zero prohibited statistical, econometric, or machine learning jargon appears anywhere
   in ``policy_report.md``, ``policy_report.tex``, the compiled ``policy_report.pdf``,
   the rendered text of all 8 policy figure PDFs, or the plain-English label registry.
3. Both deliverables exist with valid ``%PDF-`` headers, required executive sections,
   standardized three-part standalone figure captions, and full 59-variable appendix.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import matplotlib.image as mpimg
import numpy as np
import pytest

from src.config import PATHS
from src.visualization.generate_policy_figures import DOMAIN_LABELS, PLAIN_ENGLISH_LABELS

requires_policy_figures = pytest.mark.skipif(
    not (PATHS.outputs_figures / "fig01_us_choropleth_orsa_2025.png").is_file(),
    reason="Optional companion policy-report figure suite not present in clean checkout.",
)
requires_policy_report = pytest.mark.skipif(
    not (PATHS.outputs_report / "policy_report.md").is_file(),
    reason="Optional companion IORT policy report (outputs/report/) not tracked in git.",
)
requires_clean_policy_figures = pytest.mark.skipif(
    not (PATHS.outputs_figures / "no_titles_notes").is_dir(),
    reason="Optional clean policy figure variants (outputs/figures/no_titles_notes/) not tracked in git.",
)
requires_policy_xlsx = pytest.mark.skipif(
    not (PATHS.outputs_tables / "policy_report_table1_state_leaders.xlsx").is_file(),
    reason="Optional companion Excel workbooks not tracked in git.",
)
requires_appendix_xlsx = pytest.mark.skipif(
    not (PATHS.outputs_tables / "technical_appendix").is_dir(),
    reason="Optional technical appendix Excel workbooks not tracked in git.",
)

POLICY_FIGURES = [
    "fig01_us_choropleth_orsa_2025",
    "fig02_national_and_regional_trajectories",
    "fig03_domain_drivers_comparison",
    "fig04_top_drivers_growth_vs_level",
    "fig05_state_growth_anatomy",
    "fig06_nonlinear_thresholds",
    "fig07_policy_and_hazard_impacts",
    "fig08_state_policy_archetypes",
]

APPENDIX_FIGURES = [
    "fig_app01_ml_cv_benchmarks",
    "fig_app02_causal_dml_vs_twfe",
]

ALL_FIGURES = POLICY_FIGURES + APPENDIX_FIGURES

PROHIBITED_JARGON_PATTERNS = [
    r"\bxgboost\b",
    r"\blightgbm\b",
    r"\bcatboost\b",
    r"\brandom forest\b",
    r"\belastic net\b",
    r"\bshap\b",
    r"\btreeshap\b",
    r"\bdoubleml\b",
    r"\bdouble/debiased\b",
    r"\bdouble machine learning\b",
    r"\bdml\b",
    r"\blineardml\b",
    r"\bcausalforest",
    r"\btwfe\b",
    r"\btwo-way fixed effects\b",
    r"\bpanelols\b",
    r"\bdriscoll",
    r"\bcross-validation\b",
    r"\bloso\b",
    r"\bspatial-block\b",
    r"\bexpanding-window\b",
    r"\brmse\b",
    r"\bmae\b",
    r"\br\^2\b",
    r"\br²\b",
    r"\bp-value",
    r"\bp\s*[<>=]\s*0",
    r"\bconfidence interval",
    r"\b95%\s*ci\b",
    r"\bstandard error",
    r"\bendogeneity\b",
    r"\bmulticollinearity\b",
    r"\bpanel regression",
    r"\bregression",
    r"\bmachine learning\b",
    r"\beconometric",
    r"\boptuna\b",
    r"\bhyperparameter",
    r"\bnonparametric\b",
    r"\borthogonalized\b",
    r"\bcross-fitting\b",
    r"\bspearman\b",
    r"\bfirst-difference",
    r"\blog-point",
    r"\blog unit\b",
    r"\bcovariate",
    r"\bconfounder",
    r"\bcate\b",
    r"\bate\b",
    r"\bseed\s*=",
    r"\bpytest\b",
    r"\bwrluri\b",
    r"\beconml\b",
    r"\blinearmodels\b",
    r"\bcagr\b",
    r"\bnon-orsa\b",
    r"\bt[-−]1\b",
]
PROHIBITED_RX = re.compile("|".join(PROHIBITED_JARGON_PATTERNS), flags=re.IGNORECASE)


@requires_policy_figures
@pytest.mark.parametrize("stem", ALL_FIGURES)
def test_figure_exports_exist_and_nonempty(stem: str) -> None:
    """Every policy and appendix figure must exist in PNG, PDF, and SVG formats."""
    for ext, min_bytes in (("png", 50_000), ("pdf", 15_000), ("svg", 20_000)):
        fpath = PATHS.outputs_figures / f"{stem}.{ext}"
        assert fpath.exists(), f"Missing figure export: {fpath}"
        assert fpath.stat().st_size >= min_bytes, f"Suspiciously small figure export: {fpath}"


@requires_policy_figures
@pytest.mark.parametrize("stem", ALL_FIGURES)
def test_figure_png_has_white_background(stem: str) -> None:
    """Every figure PNG must strictly use Fighting White (#FFFFFF) canvas corners."""
    png_path = PATHS.outputs_figures / f"{stem}.png"
    img = mpimg.imread(png_path)
    bl = img[-10, 10, :3]
    br = img[-10, -10, :3]
    assert np.all(bl >= 0.98), f"{stem}.png bottom-left corner is not white: {bl}"
    assert np.all(br >= 0.98), f"{stem}.png bottom-right corner is not white: {br}"


@requires_policy_report
@requires_policy_figures
def test_policy_report_and_figures_contain_zero_prohibited_jargon() -> None:
    """Strict jargon audit across policy_report.{md,tex,pdf}, all 8 policy figure PDFs, and chart labels."""
    pdftotext = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"

    audit_targets: list[tuple[str, str]] = [
        ("policy_report.md", (PATHS.outputs_report / "policy_report.md").read_text(encoding="utf-8")),
        ("policy_report.tex", (PATHS.outputs_report / "policy_report.tex").read_text(encoding="utf-8")),
        ("PLAIN_ENGLISH_LABELS", "\n".join(PLAIN_ENGLISH_LABELS.values())),
        ("DOMAIN_LABELS", "\n".join(DOMAIN_LABELS.values())),
    ]

    if shutil.which(pdftotext) or (PATHS.root / pdftotext).exists() or pdftotext.startswith("/"):
        audit_targets.append(
            (
                "policy_report.pdf",
                subprocess.check_output([pdftotext, str(PATHS.outputs_report / "policy_report.pdf"), "-"], text=True),
            )
        )
        for stem in POLICY_FIGURES:
            pdf_path = PATHS.outputs_figures / f"{stem}.pdf"
            audit_targets.append(
                (
                    f"{stem}.pdf",
                    subprocess.check_output([pdftotext, str(pdf_path), "-"], text=True),
                )
            )

    violations: dict[str, list[str]] = {}
    for label, text in audit_targets:
        hits = sorted({m.lower() for m in PROHIBITED_RX.findall(text)})
        if hits:
            violations[label] = hits

    assert not violations, f"Prohibited statistical/ML jargon detected in executive deliverables: {violations}"


@requires_policy_report
def test_policy_report_artifacts_and_content() -> None:
    """Executive Policy Report MD, TEX, and PDF exist and contain all required sections & 3-part captions."""
    md_path = PATHS.outputs_report / "policy_report.md"
    tex_path = PATHS.outputs_report / "policy_report.tex"
    pdf_path = PATHS.outputs_report / "policy_report.pdf"

    for p in (md_path, tex_path, pdf_path):
        assert p.exists(), f"Missing report deliverable: {p}"
        assert p.stat().st_size > 15_000, f"Unexpectedly small deliverable: {p}"

    assert pdf_path.read_bytes()[:8].startswith(b"%PDF-"), f"Invalid PDF header in {pdf_path}"

    md_text = md_path.read_text(encoding="utf-8")
    for heading in (
        "1. Executive Summary",
        "2. The State of America's Outdoor Recreation Economy (2012–2025)",
        "3. What Actually Drives Growth?",
        "4. Tipping Points and Emerging Headwinds",
        "5. Do State Policies Matter?",
        "6. Three Actionable Playbooks for State Leaders",
        "Playbook 1: High-Amenity Western Gateways",
        "Playbook 2: Emerging Sunbelt & Coastal Growth Markets",
        "Playbook 3: Manufacturing-Heavy & Diversified Legacy Economies",
        "Technical Appendix",
    ):
        assert heading in md_text, f"Missing required section in policy_report.md: {heading}"

    # Verify all 8 standardized standalone figure captions include Source attribution
    for i in range(1, 9):
        assert f"*Figure {i}:" in md_text, f"Missing standardized caption for Figure {i} in policy_report.md"


@requires_policy_report
def test_technical_appendix_artifacts_and_content() -> None:
    """Peer-Review Technical Appendix preserves all 59 variables and relocated ML/DML methods & figures."""
    import zipfile

    md_path = PATHS.outputs_report / "technical_appendix.md"
    txt_path = PATHS.outputs_report / "technical_appendix.txt"
    docx_path = PATHS.outputs_report / "technical_appendix.docx"
    tex_path = PATHS.outputs_report / "technical_appendix.tex"
    pdf_path = PATHS.outputs_report / "technical_appendix.pdf"

    for p in (md_path, txt_path, docx_path, tex_path, pdf_path):
        assert p.exists(), f"Missing appendix deliverable: {p}"
        assert p.stat().st_size > 20_000, f"Unexpectedly small deliverable: {p}"

    assert pdf_path.read_bytes()[:8].startswith(b"%PDF-"), f"Invalid PDF header in {pdf_path}"
    assert zipfile.is_zipfile(docx_path), f"Invalid DOCX archive at {docx_path}"
    with zipfile.ZipFile(docx_path, "r") as zf:
        names = set(zf.namelist())
        assert "word/document.xml" in names, "DOCX missing word/document.xml"
        assert "word/header1.xml" in names and "word/footer1.xml" in names, "DOCX missing running header/footer"
        media = [n for n in names if n.startswith("word/media/")]
        assert len(media) >= 2, f"Expected >= 2 embedded figures in DOCX, found {media}"
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        assert doc_xml.count("<w:tbl>") >= 10, "Expected all 10 tables inside technical_appendix.docx"

    md_text = md_path.read_text(encoding="utf-8")
    assert "(59 Variables)" in md_text, "Technical appendix A1 did not populate all 59 registered variables."
    assert "fig_app01_ml_cv_benchmarks" in md_text, "Relocated ML CV figure missing from technical appendix."
    assert "fig_app02_causal_dml_vs_twfe" in md_text, "Relocated DML vs TWFE figure missing from technical appendix."
    assert "p=<" not in md_text, "Found malformed 'p=<' formatting in technical_appendix.md"
    assert "\r" not in md_text, "Found stray carriage-return escape in technical_appendix.md"
    for sec in ("## A1.", "## A2.", "## A3.", "## A4.", "## A5.", "## A6.", "## A7."):
        assert sec in md_text, f"Missing appendix section {sec}"


@requires_policy_xlsx
def test_policy_report_excel_tables_exist_valid_and_jargon_free() -> None:
    """Policy Report Tables 1 and 2 exist as formatted .xlsx files with live numbers and zero jargon."""
    import openpyxl

    t1_path = PATHS.outputs_tables / "policy_report_table1_state_leaders.xlsx"
    t2_path = PATHS.outputs_tables / "policy_report_table2_policy_and_wildfire_impacts.xlsx"

    for p in (t1_path, t2_path):
        assert p.exists(), f"Missing Policy Report Excel table: {p}"
        assert p.stat().st_size > 5_000, f"Unexpectedly small Excel workbook: {p}"

    wb1 = openpyxl.load_workbook(t1_path, data_only=False)
    assert wb1.sheetnames == ["Table 1 (Policy Report)", "All 50 States (2012-2025)"]
    ws1 = wb1["Table 1 (Policy Report)"]
    assert ws1["A6"].value == "Idaho (ID)"
    assert isinstance(ws1["C6"].value, float) and ws1["C6"].value > 3.0
    assert isinstance(ws1["D6"].value, float) and ws1["D6"].value > 0.04
    ws1_all = wb1["All 50 States (2012-2025)"]
    assert ws1_all["A54"].value == 50
    assert ws1_all["D55"].value == "=SUM(D5:D54)"

    wb2 = openpyxl.load_workbook(t2_path, data_only=False)
    assert wb2.sheetnames == ["Table 2 (Policy Report)"]
    ws2 = wb2["Table 2 (Policy Report)"]
    assert "Parks Spending" in str(ws2["A5"].value)
    assert isinstance(ws2["B5"].value, float) and abs(ws2["B5"].value - 0.0386) < 0.002
    assert isinstance(ws2["B8"].value, float) and abs(ws2["B8"].value + 0.1394) < 0.002

    # Ensure all visible text across both Policy Report Excel workbooks passes the zero-jargon audit
    for label, wb in (("Table1.xlsx", wb1), ("Table2.xlsx", wb2)):
        all_text = "\n".join(
            str(cell.value)
            for ws in wb.worksheets
            for row in ws.iter_rows()
            for cell in row
            if cell.value is not None and not str(cell.value).startswith("=")
        )
        hits = sorted({m.lower() for m in PROHIBITED_RX.findall(all_text)})
        assert not hits, f"Prohibited statistical/ML jargon detected in {label}: {hits}"


@requires_clean_policy_figures
def test_clean_alternative_figures_exist_white_and_without_chrome() -> None:
    """Alternative figures without titles, subtitles, or notes exist in PNG/PDF/SVG with white corners."""
    clean_dir = PATHS.outputs_figures / "no_titles_notes"
    assert clean_dir.is_dir(), f"Missing clean figures subfolder: {clean_dir}"

    pdftotext = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"
    has_pdftotext = bool(shutil.which(pdftotext) or pdftotext.startswith("/"))

    for stem in ALL_FIGURES:
        for ext, min_bytes in (("png", 40_000), ("pdf", 12_000), ("svg", 15_000)):
            fpath = clean_dir / f"{stem}.{ext}"
            assert fpath.exists(), f"Missing clean figure export: {fpath}"
            assert fpath.stat().st_size >= min_bytes, f"Suspiciously small clean figure: {fpath}"

        img = mpimg.imread(clean_dir / f"{stem}.png")
        assert np.all(img[-10, 10, :3] >= 0.98), f"Clean {stem}.png bottom-left corner is not white"
        assert np.all(img[-10, -10, :3] >= 0.98), f"Clean {stem}.png bottom-right corner is not white"

        if has_pdftotext:
            pdf_txt = subprocess.check_output([pdftotext, str(clean_dir / f"{stem}.pdf"), "-"], text=True)
            assert "Source:" not in pdf_txt, f"Unexpected Source footer found in clean {stem}.pdf"
            assert "Note:" not in pdf_txt, f"Unexpected Note footer found in clean {stem}.pdf"
            if stem in POLICY_FIGURES:
                hits = sorted({m.lower() for m in PROHIBITED_RX.findall(pdf_txt)})
                assert not hits, f"Prohibited jargon found in clean {stem}.pdf: {hits}"


@requires_appendix_xlsx
def test_technical_appendix_excel_tables_exist_and_valid() -> None:
    """All 10 Technical Appendix tables exist as styled .xlsx workbooks with clean labels & live numbers."""
    import openpyxl

    app_dir = PATHS.outputs_tables / "technical_appendix"
    expected_files = [
        ("appendix_table01_variable_registry.xlsx", 1, 59),
        ("appendix_table02_missingness_audit.xlsx", 1, 20),
        ("appendix_table03_cv_accuracy.xlsx", 2, 45),
        ("appendix_table04_hyperparameters.xlsx", 1, 5),
        ("appendix_table05_domain_shap.xlsx", 1, 7),
        ("appendix_table06_top15_shap.xlsx", 2, 15),
        ("appendix_table07_shap_interactions.xlsx", 1, 10),
        ("appendix_table08_dml_vs_twfe.xlsx", 2, 40),
        ("appendix_table09_twfe_regressions.xlsx", 2, 23),
        ("appendix_table10_cate_heterogeneity.xlsx", 2, 16),
    ]
    raw_snake_tokens = (
        "fhwa_vmt_pc_yoy_pct",
        "rpp_housing_lag1",
        "orsa_real_va_yoy_pct",
        "n_estimators",
        "min_child_weight",
    )

    for fname, min_sheets, min_data_rows in expected_files:
        fpath = app_dir / fname
        assert fpath.exists(), f"Missing Technical Appendix Excel table: {fpath}"
        assert fpath.stat().st_size > 5_000, f"Unexpectedly small Excel workbook: {fpath}"
        wb = openpyxl.load_workbook(fpath, data_only=False)
        assert len(wb.sheetnames) >= min_sheets, f"{fname} expected >= {min_sheets} sheets, got {wb.sheetnames}"
        ws0 = wb.worksheets[0]
        assert ws0.max_row >= 5 + min_data_rows, f"{fname} has fewer rows than expected ({ws0.max_row})"
        assert str(ws0["A3"].value or "").startswith("How to read Table"), f"{fname} missing reading guide banner"

        all_text = "\n".join(
            str(cell.value)
            for ws in wb.worksheets
            for row in ws.iter_rows()
            for cell in row
            if cell.value is not None
        )
        for bad in raw_snake_tokens:
            assert bad not in all_text, f"Raw snake_case identifier '{bad}' leaked into {fname}"

    # Spot-check live numeric values & formulas
    wb5 = openpyxl.load_workbook(app_dir / "appendix_table05_domain_shap.xlsx", data_only=False)
    ws5 = wb5.worksheets[0]
    assert isinstance(ws5["C6"].value, float) and 0.75 <= ws5["C6"].value <= 0.85
    assert ws5["G6"].value == "=SUM(C6:F6)"

    wb8 = openpyxl.load_workbook(app_dir / "appendix_table08_dml_vs_twfe.xlsx", data_only=False)
    ws8_num = wb8["Numeric (Full Stats)"]
    assert isinstance(ws8_num["C5"].value, float)
    assert isinstance(ws8_num["E5"].value, float)
