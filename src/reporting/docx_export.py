"""Styled Microsoft Word (.docx) exporter for IORT/USU report deliverables.

Converts Markdown deliverables to ``.docx`` via Pandoc (preserving native Word OMML
math equations, embedded high-DPI PNG figures, and structured tables), then applies
deterministic OOXML post-processing using Python's standard library so the document
matches the Utah State University / IORT visual identity:
- USU Aggie Blue (#0F2439) and Hunter Green (#124734) typography hierarchy
- Georgia body prose with Helvetica Neue headings and compact sans-serif tables
- Full-width booktabs-style tables with repeating Aggie Blue headers, zebra striping,
  and row split protection (``cantSplit``)
- ``keepNext`` guards on all headings, figure paragraphs, and "How to read Table" guides
- Running headers (suppressed on Page 1) and dynamic ``Page X of Y`` footers
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# USU / IORT Brand Palette & OOXML Namespaces
# ---------------------------------------------------------------------------
AGGIE_BLUE = "0F2439"
HUNTER_GREEN = "124734"
INK = "1A1F24"
FOOTER_GRAY = "59626A"
RULE_GRAY = "D8DFE5"
TABLE_BORDER = "DCE3EA"
ZEBRA_FILL = "F7F9FB"
CODE_BG = "F0F4F8"
CALLOUT_BG = "F4F7FA"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
O_NS = "urn:schemas-microsoft-com:office:office"
V_NS = "urn:schemas-microsoft-com:vml"
W10_NS = "urn:schemas-microsoft-com:office:word"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
DC_NS = "http://purl.org/dc/elements/1.1/"
CP_NS = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DCTERMS_NS = "http://purl.org/dc/terms/"
XML_NS = "http://www.w3.org/XML/1998/namespace"

HEADER_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/header"
FOOTER_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer"
HEADER_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"
FOOTER_CT = "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"

# US Letter (8.5 x 11 in) with 0.75 in left/right margins -> 7.0 in (10080 twips) body width
PAGE_W_DXA = 12240
PAGE_H_DXA = 15840
MARGIN_TB_DXA = 1080
MARGIN_LR_DXA = 1080
BODY_W_DXA = PAGE_W_DXA - 2 * MARGIN_LR_DXA  # 10080 twips = 7.0 in
MAX_IMG_WIDTH_EMU = int(6.85 * 914400)  # 6.85 inches in EMU


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _r(tag: str) -> str:
    return f"{{{R_NS}}}{tag}"


def _m(tag: str) -> str:
    return f"{{{M_NS}}}{tag}"


def _wp(tag: str) -> str:
    return f"{{{WP_NS}}}{tag}"


def _a(tag: str) -> str:
    return f"{{{A_NS}}}{tag}"


def _register_all_namespaces() -> None:
    """Register standard OOXML namespace prefixes so serialization preserves clean tags."""
    prefixes = {
        "w": W_NS,
        "r": R_NS,
        "m": M_NS,
        "wp": WP_NS,
        "a": A_NS,
        "pic": PIC_NS,
        "o": O_NS,
        "v": V_NS,
        "w10": W10_NS,
        "dc": DC_NS,
        "cp": CP_NS,
        "dcterms": DCTERMS_NS,
    }
    for prefix, uri in prefixes.items():
        ET.register_namespace(prefix, uri)


def _get_or_create(parent: ET.Element, tag: str, insert_first: bool = False) -> ET.Element:
    child = parent.find(tag)
    if child is None:
        child = ET.Element(tag)
        if insert_first:
            parent.insert(0, child)
        else:
            parent.append(child)
    return child


def _replace_child(parent: ET.Element, new_el: ET.Element) -> None:
    for old in list(parent.findall(new_el.tag)):
        parent.remove(old)
    parent.append(new_el)


# Strict ECMA-376 OOXML child-element ordering for Word schema compliance
_RPR_ORDER = [
    "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike",
    "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden",
    "color", "spacing", "w", "kern", "position", "sz", "szCs", "highlight", "u", "effect",
    "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em", "lang",
]
_PPR_ORDER = [
    "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
    "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
    "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd",
    "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap",
    "jc", "textDirection", "textAlignment", "textboxTightWrap", "outlineLvl", "divId",
    "cnfStyle", "rPr", "sectPr",
]
_TBLPR_ORDER = [
    "tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
    "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders",
    "shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription",
]
_TCPR_ORDER = [
    "cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap",
    "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark",
]
_SECTPR_ORDER = [
    "headerReference", "footerReference", "footnotePr", "endnotePr", "type", "pgSz",
    "pgMar", "paperSrc", "pgBorders", "lnNumType", "pgNumType", "cols", "formProt",
    "vAlign", "noEndnote", "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid",
]


def _sort_children(parent: ET.Element, order: list[str]) -> None:
    """Sort child elements into exact ECMA-376 schema order, preserving unknown tags at end."""
    rank = {_w(name): idx for idx, name in enumerate(order)}
    children = list(parent)
    children.sort(key=lambda el: rank.get(el.tag, len(order)))
    for child in list(parent):
        parent.remove(child)
    for child in children:
        parent.append(child)


def _set_rfonts(rpr: ET.Element, font_name: str) -> None:
    rf = ET.Element(
        _w("rFonts"),
        {
            _w("ascii"): font_name,
            _w("hAnsi"): font_name,
            _w("cs"): font_name,
            _w("eastAsia"): font_name,
        },
    )
    _replace_child(rpr, rf)


def _set_font_size(rpr: ET.Element, half_pts: int) -> None:
    _replace_child(rpr, ET.Element(_w("sz"), {_w("val"): str(half_pts)}))
    _replace_child(rpr, ET.Element(_w("szCs"), {_w("val"): str(half_pts)}))


def _set_color(rpr: ET.Element, hex_color: str) -> None:
    _replace_child(rpr, ET.Element(_w("color"), {_w("val"): hex_color}))


def _set_bold(rpr: ET.Element, enabled: bool = True) -> None:
    for tag in (_w("b"), _w("bCs")):
        for old in list(rpr.findall(tag)):
            rpr.remove(old)
        if enabled:
            rpr.append(ET.Element(tag))


def _set_italic(rpr: ET.Element, enabled: bool = True) -> None:
    for tag in (_w("i"), _w("iCs")):
        for old in list(rpr.findall(tag)):
            rpr.remove(old)
        if enabled:
            rpr.append(ET.Element(tag))


def _style_styles_xml(raw_xml: bytes) -> bytes:
    """Apply USU/IORT typography hierarchy to Pandoc's word/styles.xml."""
    _register_all_namespaces()
    root = ET.fromstring(raw_xml)

    # 1. Document defaults: Georgia 10pt Ink with comfortable 1.15 leading
    doc_defaults = _get_or_create(root, _w("docDefaults"), insert_first=True)
    rpr_def = _get_or_create(doc_defaults, _w("rPrDefault"))
    rpr = _get_or_create(rpr_def, _w("rPr"))
    _set_rfonts(rpr, "Georgia")
    _set_font_size(rpr, 20)  # 10pt
    _set_color(rpr, INK)

    ppr_def = _get_or_create(doc_defaults, _w("pPrDefault"))
    ppr = _get_or_create(ppr_def, _w("pPr"))
    _replace_child(
        ppr,
        ET.Element(
            _w("spacing"),
            {_w("before"): "0", _w("after"): "110", _w("line"): "276", _w("lineRule"): "auto"},
        ),
    )
    _sort_children(rpr, _RPR_ORDER)
    _sort_children(ppr, _PPR_ORDER)

    styles_by_id = {
        s.attrib.get(_w("styleId")): s for s in root.findall(_w("style"))
    }

    def configure_style(
        style_id: str,
        *,
        font: str | None = None,
        half_pts: int | None = None,
        color: str | None = None,
        bold: bool | None = None,
        italic: bool | None = None,
        space_before: int | None = None,
        space_after: int | None = None,
        line: int | None = None,
        keep_next: bool | None = None,
        bottom_border: tuple[str, int, int] | None = None,
        shading: str | None = None,
    ) -> None:
        st = styles_by_id.get(style_id)
        if st is None:
            return
        if any(x is not None for x in (font, half_pts, color, bold, italic, shading)):
            srpr = _get_or_create(st, _w("rPr"))
            if font is not None:
                _set_rfonts(srpr, font)
            if half_pts is not None:
                _set_font_size(srpr, half_pts)
            if color is not None:
                _set_color(srpr, color)
            if bold is not None:
                _set_bold(srpr, bold)
            if italic is not None:
                _set_italic(srpr, italic)
            if shading is not None:
                _replace_child(
                    srpr,
                    ET.Element(
                        _w("shd"),
                        {_w("val"): "clear", _w("color"): "auto", _w("fill"): shading},
                    ),
                )
            _sort_children(srpr, _RPR_ORDER)
        if any(x is not None for x in (space_before, space_after, line, keep_next, bottom_border)):
            sppr = _get_or_create(st, _w("pPr"))
            if any(x is not None for x in (space_before, space_after, line)):
                sp_attrib: dict[str, str] = {}
                if space_before is not None:
                    sp_attrib[_w("before")] = str(space_before)
                if space_after is not None:
                    sp_attrib[_w("after")] = str(space_after)
                if line is not None:
                    sp_attrib[_w("line")] = str(line)
                    sp_attrib[_w("lineRule")] = "auto"
                _replace_child(sppr, ET.Element(_w("spacing"), sp_attrib))
            if keep_next:
                _replace_child(sppr, ET.Element(_w("keepNext")))
                _replace_child(sppr, ET.Element(_w("keepLines")))
            if bottom_border is not None:
                b_color, b_sz, b_space = bottom_border
                pbdr = ET.Element(_w("pBdr"))
                pbdr.append(
                    ET.Element(
                        _w("bottom"),
                        {
                            _w("val"): "single",
                            _w("sz"): str(b_sz),
                            _w("space"): str(b_space),
                            _w("color"): b_color,
                        },
                    )
                )
                _replace_child(sppr, pbdr)
            _sort_children(sppr, _PPR_ORDER)

    # Body styles
    for sid in ("Normal", "BodyText", "FirstParagraph"):
        configure_style(
            sid, font="Georgia", half_pts=20, color=INK, space_before=0, space_after=110, line=276
        )
    configure_style(
        "Compact", font="Georgia", half_pts=20, color=INK, space_before=0, space_after=60, line=268
    )

    # Headings (matching PDF USU Aggie Blue + Hunter Green visual hierarchy)
    configure_style(
        "Heading1",
        font="Helvetica Neue",
        half_pts=34,  # 17pt
        color=AGGIE_BLUE,
        bold=True,
        space_before=0,
        space_after=140,
        line=260,
        keep_next=True,
        bottom_border=(AGGIE_BLUE, 16, 6),
    )
    configure_style(
        "Heading2",
        font="Helvetica Neue",
        half_pts=26,  # 13pt
        color=AGGIE_BLUE,
        bold=True,
        space_before=260,
        space_after=110,
        line=260,
        keep_next=True,
        bottom_border=(AGGIE_BLUE, 10, 4),
    )
    configure_style(
        "Heading3",
        font="Helvetica Neue",
        half_pts=22,  # 11pt
        color=HUNTER_GREEN,
        bold=True,
        space_before=200,
        space_after=80,
        line=260,
        keep_next=True,
    )
    configure_style(
        "Heading4",
        font="Helvetica Neue",
        half_pts=20,  # 10pt
        color=AGGIE_BLUE,
        bold=True,
        space_before=150,
        space_after=60,
        line=250,
        keep_next=True,
    )
    configure_style("Heading1Char", font="Helvetica Neue", half_pts=34, color=AGGIE_BLUE, bold=True)
    configure_style("Heading2Char", font="Helvetica Neue", half_pts=26, color=AGGIE_BLUE, bold=True)
    configure_style("Heading3Char", font="Helvetica Neue", half_pts=22, color=HUNTER_GREEN, bold=True)
    configure_style("Heading4Char", font="Helvetica Neue", half_pts=20, color=AGGIE_BLUE, bold=True)

    # Captions & Inline Code
    for cap_id in ("Caption", "ImageCaption", "TableCaption"):
        configure_style(
            cap_id,
            font="Helvetica Neue",
            half_pts=18,  # 9pt
            color=FOOTER_GRAY,
            italic=True,
            space_before=60,
            space_after=160,
            line=250,
        )
    configure_style(
        "VerbatimChar",
        font="Menlo",
        half_pts=17,  # 8.5pt
        color=AGGIE_BLUE,
        shading=CODE_BG,
    )

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _paragraph_plain_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.iter(_w("t"))).strip()


def _is_standalone_hr_paragraph(p: ET.Element) -> bool:
    """Detect Pandoc's empty horizontal-rule divider paragraphs (--- in Markdown)."""
    if _paragraph_plain_text(p):
        return False
    if p.find(f".//{_w('drawing')}") is not None:
        return False
    ppr = p.find(_w("pPr"))
    return bool(ppr is not None and ppr.find(_w("pBdr")) is not None)


def _style_table(tbl: ET.Element) -> None:
    """Format a Word table with USU Aggie Blue booktabs styling, zebra striping, and full width."""
    rows = tbl.findall(_w("tr"))
    if not rows:
        return

    n_cols = len(rows[0].findall(_w("tc")))
    # Use crisp 8pt for dense 6-7 column econometric tables, 8.5pt for 4-5 column tables
    body_half_pts = 16 if n_cols >= 6 else 17
    hdr_half_pts = 16 if n_cols >= 6 else 17
    cell_lr_pad = 70 if n_cols >= 6 else 90

    # Table-level properties
    tbl_pr = _get_or_create(tbl, _w("tblPr"), insert_first=True)
    _replace_child(tbl_pr, ET.Element(_w("tblW"), {_w("w"): str(BODY_W_DXA), _w("type"): "dxa"}))
    _replace_child(tbl_pr, ET.Element(_w("tblLayout"), {_w("type"): "autofit"}))
    _replace_child(tbl_pr, ET.Element(_w("jc"), {_w("val"): "center"}))

    # Clean booktabs borders (Aggie Blue top/bottom, light inner horizontal rules, zero vertical clutter)
    borders = ET.Element(_w("tblBorders"))
    borders.append(ET.Element(_w("top"), {_w("val"): "single", _w("sz"): "10", _w("space"): "0", _w("color"): AGGIE_BLUE}))
    borders.append(ET.Element(_w("bottom"), {_w("val"): "single", _w("sz"): "10", _w("space"): "0", _w("color"): AGGIE_BLUE}))
    borders.append(ET.Element(_w("insideH"), {_w("val"): "single", _w("sz"): "4", _w("space"): "0", _w("color"): TABLE_BORDER}))
    for side in ("left", "right", "insideV"):
        borders.append(ET.Element(_w(side), {_w("val"): "none", _w("sz"): "0", _w("space"): "0", _w("color"): "auto"}))
    _replace_child(tbl_pr, borders)

    # Comfortable cell padding
    cell_mar = ET.Element(_w("tblCellMar"))
    cell_mar.append(ET.Element(_w("top"), {_w("w"): "65", _w("type"): "dxa"}))
    cell_mar.append(ET.Element(_w("bottom"), {_w("w"): "65", _w("type"): "dxa"}))
    cell_mar.append(ET.Element(_w("left"), {_w("w"): str(cell_lr_pad), _w("type"): "dxa"}))
    cell_mar.append(ET.Element(_w("right"), {_w("w"): str(cell_lr_pad), _w("type"): "dxa"}))
    _replace_child(tbl_pr, cell_mar)
    _sort_children(tbl_pr, _TBLPR_ORDER)

    # Scale tblGrid columns proportionally to full BODY_W_DXA (10080 twips = 7.0 in)
    tbl_grid = tbl.find(_w("tblGrid"))
    if tbl_grid is not None:
        grid_cols = tbl_grid.findall(_w("gridCol"))
        orig_widths = [int(gc.attrib.get(_w("w"), "1000")) for gc in grid_cols]
        total_orig = sum(orig_widths) or 1
        scaled = [max(450, int(round(w * BODY_W_DXA / total_orig))) for w in orig_widths]
        diff = BODY_W_DXA - sum(scaled)
        if scaled:
            scaled[0] += diff
        for gc, new_w in zip(grid_cols, scaled, strict=False):
            gc.attrib[_w("w")] = str(new_w)
    else:
        scaled = [BODY_W_DXA // max(1, n_cols)] * n_cols

    # Style every row and cell
    for r_idx, tr in enumerate(rows):
        is_header = r_idx == 0
        tr_pr = _get_or_create(tr, _w("trPr"), insert_first=True)
        _replace_child(tr_pr, ET.Element(_w("cantSplit")))
        if is_header:
            _replace_child(tr_pr, ET.Element(_w("tblHeader")))

        cells = tr.findall(_w("tc"))
        row_fill = AGGIE_BLUE if is_header else (ZEBRA_FILL if r_idx % 2 == 0 else "FFFFFF")

        for c_idx, tc in enumerate(cells):
            tc_pr = _get_or_create(tc, _w("tcPr"), insert_first=True)
            if c_idx < len(scaled):
                _replace_child(tc_pr, ET.Element(_w("tcW"), {_w("w"): str(scaled[c_idx]), _w("type"): "dxa"}))
            _replace_child(
                tc_pr,
                ET.Element(_w("shd"), {_w("val"): "clear", _w("color"): "auto", _w("fill"): row_fill}),
            )
            _replace_child(tc_pr, ET.Element(_w("vAlign"), {_w("val"): "center"}))
            _sort_children(tc_pr, _TCPR_ORDER)

            for p in tc.findall(_w("p")):
                ppr = _get_or_create(p, _w("pPr"), insert_first=True)
                _replace_child(
                    ppr,
                    ET.Element(
                        _w("spacing"),
                        {_w("before"): "20", _w("after"): "20", _w("line"): "230", _w("lineRule"): "auto"},
                    ),
                )
                # Ensure paragraph-level default rPr matches table font
                prpr = _get_or_create(ppr, _w("rPr"))
                _set_rfonts(prpr, "Helvetica Neue")
                _set_font_size(prpr, hdr_half_pts if is_header else body_half_pts)
                _set_color(prpr, "FFFFFF" if is_header else INK)
                if is_header:
                    _set_bold(prpr, True)
                _sort_children(prpr, _RPR_ORDER)
                _sort_children(ppr, _PPR_ORDER)

                # Style standard text runs
                for run in p.iter(_w("r")):
                    rpr = _get_or_create(run, _w("rPr"), insert_first=True)
                    # Strip any light inline-code shading inside dark table headers
                    if is_header:
                        for shd in list(rpr.findall(_w("shd"))):
                            rpr.remove(shd)
                    _set_rfonts(rpr, "Helvetica Neue")
                    _set_font_size(rpr, hdr_half_pts if is_header else body_half_pts)
                    _set_color(rpr, "FFFFFF" if is_header else INK)
                    if is_header:
                        _set_bold(rpr, True)
                    _sort_children(rpr, _RPR_ORDER)

                # Also style Word OMML math runs inside cells (e.g., ρ, p, N, R^2)
                for mrun in p.iter(_m("r")):
                    rpr = _get_or_create(mrun, _w("rPr"))
                    _set_font_size(rpr, hdr_half_pts if is_header else body_half_pts)
                    _set_color(rpr, "FFFFFF" if is_header else INK)
                    if is_header:
                        _set_bold(rpr, True)
                    _sort_children(rpr, _RPR_ORDER)


def _scale_embedded_images(body: ET.Element) -> int:
    """Scale embedded figures to crisp full-width (<= 6.85 in), center them, and keep with captions."""
    img_count = 0
    for p in body.findall(_w("p")):
        drawings = p.findall(f".//{_w('drawing')}")
        if not drawings:
            continue
        img_count += len(drawings)
        ppr = _get_or_create(p, _w("pPr"), insert_first=True)
        _replace_child(ppr, ET.Element(_w("jc"), {_w("val"): "center"}))
        _replace_child(ppr, ET.Element(_w("keepNext")))
        _replace_child(
            ppr,
            ET.Element(_w("spacing"), {_w("before"): "160", _w("after"): "60"}),
        )
        _sort_children(ppr, _PPR_ORDER)
        for drawing in drawings:
            extents = list(drawing.iter(_wp("extent"))) + list(drawing.iter(_a("ext")))
            # Read original width/height from wp:extent first
            wp_ext = drawing.find(f".//{_wp('extent')}")
            if wp_ext is None:
                continue
            cx = int(wp_ext.attrib.get("cx", "0"))
            cy = int(wp_ext.attrib.get("cy", "0"))
            if cx > 0 and cy > 0 and cx != MAX_IMG_WIDTH_EMU:
                scale = MAX_IMG_WIDTH_EMU / cx
                new_cx = MAX_IMG_WIDTH_EMU
                new_cy = int(round(cy * scale))
                for ext in extents:
                    if "cx" in ext.attrib and "cy" in ext.attrib:
                        ext.attrib["cx"] = str(new_cx)
                        ext.attrib["cy"] = str(new_cy)
    return img_count


def _build_header_xml(left_text: str, right_text: str) -> bytes:
    """Generate a clean USU/IORT running header XML part."""
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="{W_NS}" xmlns:r="{R_NS}">
  <w:p>
    <w:pPr>
      <w:pBdr>
        <w:bottom w:val="single" w:sz="4" w:space="4" w:color="{RULE_GRAY}"/>
      </w:pBdr>
      <w:tabs>
        <w:tab w:val="right" w:pos="{BODY_W_DXA}"/>
      </w:tabs>
      <w:spacing w:before="0" w:after="60"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:t>{left_text}</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:tab/>
      <w:t>{right_text}</w:t>
    </w:r>
  </w:p>
</w:hdr>""".encode()


def _build_footer_xml(left_text: str) -> bytes:
    """Generate a crisp running footer with dynamic Word 'Page X of Y' fields."""
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}" xmlns:r="{R_NS}">
  <w:p>
    <w:pPr>
      <w:pBdr>
        <w:top w:val="single" w:sz="4" w:space="4" w:color="{RULE_GRAY}"/>
      </w:pBdr>
      <w:tabs>
        <w:tab w:val="right" w:pos="{BODY_W_DXA}"/>
      </w:tabs>
      <w:spacing w:before="60" w:after="0"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:t>{left_text}</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:tab/>
      <w:t xml:space="preserve">Page </w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="begin"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:instrText xml:space="preserve"> PAGE </w:instrText>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="separate"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:t>1</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:b/>
        <w:color w:val="{AGGIE_BLUE}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="end"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:t xml:space="preserve"> of </w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="begin"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:instrText xml:space="preserve"> NUMPAGES </w:instrText>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="separate"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:t>1</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Helvetica Neue" w:hAnsi="Helvetica Neue" w:cs="Helvetica Neue"/>
        <w:color w:val="{FOOTER_GRAY}"/>
        <w:sz w:val="15"/>
        <w:szCs w:val="15"/>
      </w:rPr>
      <w:fldChar w:fldCharType="end"/>
    </w:r>
  </w:p>
</w:ftr>""".encode()


def _style_document_xml(
    raw_xml: bytes,
    *,
    header_rid: str,
    footer_rid: str,
) -> tuple[bytes, int, int]:
    """Apply margins, headers/footers, callout accents, image sizing, and table formatting."""
    _register_all_namespaces()
    root = ET.fromstring(raw_xml)
    body = root.find(_w("body"))
    assert body is not None, "Invalid DOCX: missing w:body"

    # 1. Remove redundant standalone horizontal rules (Heading2 already carries an Aggie Blue rule)
    children = list(body)
    for _idx, el in enumerate(children):
        if el.tag == _w("p") and _is_standalone_hr_paragraph(el):
            body.remove(el)

    # 2. Style "How to read Table ..." guide paragraphs as subtle callout banners glued to tables
    for p in body.findall(_w("p")):
        txt = _paragraph_plain_text(p)
        if txt.startswith("How to read Table"):
            ppr = _get_or_create(p, _w("pPr"), insert_first=True)
            _replace_child(ppr, ET.Element(_w("keepNext")))
            _replace_child(ppr, ET.Element(_w("keepLines")))
            _replace_child(
                ppr,
                ET.Element(
                    _w("spacing"),
                    {_w("before"): "140", _w("after"): "80", _w("line"): "252", _w("lineRule"): "auto"},
                ),
            )
            _replace_child(
                ppr,
                ET.Element(_w("shd"), {_w("val"): "clear", _w("color"): "auto", _w("fill"): CALLOUT_BG}),
            )
            pbdr = ET.Element(_w("pBdr"))
            pbdr.append(
                ET.Element(
                    _w("left"),
                    {_w("val"): "single", _w("sz"): "18", _w("space"): "8", _w("color"): HUNTER_GREEN},
                )
            )
            _replace_child(ppr, pbdr)
            _replace_child(ppr, ET.Element(_w("ind"), {_w("left"): "120", _w("right"): "80"}))
            _sort_children(ppr, _PPR_ORDER)
            for run in p.iter(_w("r")):
                rpr = _get_or_create(run, _w("rPr"), insert_first=True)
                _set_font_size(rpr, 18)  # 9pt clean callout note
                _sort_children(rpr, _RPR_ORDER)

    # 3. Style all tables
    tables = body.findall(_w("tbl"))
    for tbl in tables:
        _style_table(tbl)

    # 4. Scale embedded figures to crisp full width and keep attached to captions
    img_count = _scale_embedded_images(body)

    # 5. Configure US Letter page size, clean 0.75 in margins, running header & footer
    sect_pr = _get_or_create(body, _w("sectPr"))
    # Attach header (pages 2+) and footer (default + first page)
    for old_ref in list(sect_pr.findall(_w("headerReference"))) + list(sect_pr.findall(_w("footerReference"))):
        sect_pr.remove(old_ref)
    sect_pr.insert(0, ET.Element(_w("footerReference"), {_w("type"): "first", _r("id"): footer_rid}))
    sect_pr.insert(0, ET.Element(_w("footerReference"), {_w("type"): "default", _r("id"): footer_rid}))
    sect_pr.insert(0, ET.Element(_w("headerReference"), {_w("type"): "default", _r("id"): header_rid}))

    _replace_child(sect_pr, ET.Element(_w("titlePg")))
    _replace_child(
        sect_pr,
        ET.Element(_w("pgSz"), {_w("w"): str(PAGE_W_DXA), _w("h"): str(PAGE_H_DXA)}),
    )
    _replace_child(
        sect_pr,
        ET.Element(
            _w("pgMar"),
            {
                _w("top"): str(MARGIN_TB_DXA),
                _w("right"): str(MARGIN_LR_DXA),
                _w("bottom"): str(MARGIN_TB_DXA),
                _w("left"): str(MARGIN_LR_DXA),
                _w("header"): "540",
                _w("footer"): "540",
                _w("gutter"): "0",
            },
        ),
    )
    _sort_children(sect_pr, _SECTPR_ORDER)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True), len(tables), img_count


def _update_rels_and_content_types(
    rels_xml: bytes,
    ctypes_xml: bytes,
) -> tuple[bytes, bytes, str, str]:
    """Register header1.xml and footer1.xml in document.xml.rels and [Content_Types].xml."""
    ET.register_namespace("", REL_NS)
    rels_root = ET.fromstring(rels_xml)
    existing_ids = {el.attrib.get("Id", "") for el in rels_root}
    next_idx = 1
    while f"rId{next_idx}" in existing_ids:
        next_idx += 1
    header_rid = f"rId{next_idx}"
    next_idx += 1
    while f"rId{next_idx}" in existing_ids:
        next_idx += 1
    footer_rid = f"rId{next_idx}"

    rels_root.append(
        ET.Element(
            f"{{{REL_NS}}}Relationship",
            {"Id": header_rid, "Type": HEADER_REL_TYPE, "Target": "header1.xml"},
        )
    )
    rels_root.append(
        ET.Element(
            f"{{{REL_NS}}}Relationship",
            {"Id": footer_rid, "Type": FOOTER_REL_TYPE, "Target": "footer1.xml"},
        )
    )
    new_rels = ET.tostring(rels_root, encoding="utf-8", xml_declaration=True)

    ET.register_namespace("", CT_NS)
    ct_root = ET.fromstring(ctypes_xml)
    existing_parts = {el.attrib.get("PartName", "") for el in ct_root}
    if "/word/header1.xml" not in existing_parts:
        ct_root.append(
            ET.Element(
                f"{{{CT_NS}}}Override",
                {"PartName": "/word/header1.xml", "ContentType": HEADER_CT},
            )
        )
    if "/word/footer1.xml" not in existing_parts:
        ct_root.append(
            ET.Element(
                f"{{{CT_NS}}}Override",
                {"PartName": "/word/footer1.xml", "ContentType": FOOTER_CT},
            )
        )
    new_ctypes = ET.tostring(ct_root, encoding="utf-8", xml_declaration=True)
    return new_rels, new_ctypes, header_rid, footer_rid


def _update_core_props(core_xml: bytes, title: str, creator: str) -> bytes:
    """Populate Word document metadata (title and author)."""
    _register_all_namespaces()
    root = ET.fromstring(core_xml)
    title_el = _get_or_create(root, f"{{{DC_NS}}}title")
    title_el.text = title
    creator_el = _get_or_create(root, f"{{{DC_NS}}}creator")
    creator_el.text = creator
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def export_styled_docx(
    md_path: Path,
    docx_path: Path | None = None,
    *,
    resource_dirs: list[Path] | None = None,
    doc_title: str = "Peer-Review Technical Appendix: Drivers of U.S. Outdoor Recreation Industry Growth (2012–2025)",
    header_left: str = "INSTITUTE OF OUTDOOR RECREATION AND TOURISM  |  UTAH STATE UNIVERSITY",
    header_right: str = "Peer-Review Technical Appendix",
    footer_left: str = "Drivers of U.S. Outdoor Recreation Industry Growth (2012–2025)",
) -> Path:
    """Convert a Markdown report to a publication-styled USU/IORT ``.docx`` file."""
    pandoc = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
    out_path = docx_path or md_path.with_suffix(".docx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    search_dirs = resource_dirs or [md_path.parent, md_path.parent.parent / "figures"]
    resource_path = ":".join(str(p.resolve()) for p in search_dirs)

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_docx = Path(tmpdir) / "raw.docx"
        cmd = [
            pandoc,
            str(md_path),
            "-f",
            "markdown+smart",
            "-t",
            "docx",
            f"--resource-path={resource_path}",
            "-o",
            str(raw_docx),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Pandoc DOCX export failed on {md_path.name}:\n{res.stderr}")
        if res.stderr.strip():
            logger.warning("Pandoc DOCX warnings for %s: %s", md_path.name, res.stderr.strip())

        # Post-process OOXML archive
        with zipfile.ZipFile(raw_docx, "r") as zin:
            entries = {name: zin.read(name) for name in zin.namelist()}

        new_rels, new_ctypes, header_rid, footer_rid = _update_rels_and_content_types(
            entries["word/_rels/document.xml.rels"],
            entries["[Content_Types].xml"],
        )
        entries["word/_rels/document.xml.rels"] = new_rels
        entries["[Content_Types].xml"] = new_ctypes
        entries["word/header1.xml"] = _build_header_xml(header_left, header_right)
        entries["word/footer1.xml"] = _build_footer_xml(footer_left)
        entries["word/styles.xml"] = _style_styles_xml(entries["word/styles.xml"])
        new_doc, n_tables, n_imgs = _style_document_xml(
            entries["word/document.xml"],
            header_rid=header_rid,
            footer_rid=footer_rid,
        )
        entries["word/document.xml"] = new_doc
        if "docProps/core.xml" in entries:
            entries["docProps/core.xml"] = _update_core_props(
                entries["docProps/core.xml"],
                title=doc_title,
                creator="Institute of Outdoor Recreation and Tourism (IORT), Utah State University",
            )

        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, payload in entries.items():
                zout.writestr(name, payload)

    logger.info(
        "Exported styled DOCX: %s (%.1f KB, %d tables, %d embedded figures)",
        out_path.name,
        out_path.stat().st_size / 1024.0,
        n_tables,
        n_imgs,
    )
    return out_path
