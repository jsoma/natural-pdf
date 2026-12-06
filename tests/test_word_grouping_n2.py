"""Regression tests for Natural PDF N2 spatial sweep-line word grouping (s4)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import pytest

from natural_pdf import PDF
from natural_pdf.core.element_manager import disable_text_sync
from natural_pdf.core.word_engine import DEFAULT_FONT_ATTRS, WordEngine, WordEngineOptions
from natural_pdf.elements.text import TextElement


def _make_char(
    text: str,
    x0: float,
    top: float,
    *,
    width: float = 6.0,
    size: float = 10.0,
    fontname: str = "TestFont",
    bold: bool = False,
    italic: bool = False,
    strike: bool = False,
    underline: bool = False,
    highlight: bool = False,
    angle_deg: float = 0.0,
    page_height: float = 792.0,
) -> Dict[str, Any]:
    """Build a synthetic char dict matching pdfplumber's top-down + matrix conventions."""
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    # Place origin at (x0, top + size) for upright; general affine for rotated text
    if angle_deg == 0.0:
        x1 = x0 + width
        bottom = top + size
        ox, oy = x0, bottom
        upright = True
    elif angle_deg == 90.0:
        # Reading bottom->top: width along -y, em along +x
        x1 = x0 + size
        bottom = top + width
        ox, oy = x1, bottom
        upright = False
    elif angle_deg == 180.0:
        x1 = x0 + width
        bottom = top + size
        ox, oy = x1, top
        upright = False
    elif angle_deg == 270.0:
        # Reading top->bottom: width along +y, em along -x
        x1 = x0 + size
        bottom = top + width
        ox, oy = x0, top
        upright = False
    else:
        # Diagonal glyph bounding box around origin
        ox, oy = x0, top + size
        ux, uy = dx, -dy
        vx, vy = dy, dx
        corners = [
            (ox, oy),
            (ox + width * ux, oy + width * uy),
            (ox - size * vx, oy - size * vy),
            (ox + width * ux - size * vx, oy + width * uy - size * vy),
        ]
        x0 = min(p[0] for p in corners)
        x1 = max(p[0] for p in corners)
        top = min(p[1] for p in corners)
        bottom = max(p[1] for p in corners)
        upright = dx > 0.0

    # PDF matrix (a, b, c, d, e, f) with y-up f = page_height - oy
    matrix = (dx, dy, -dy, dx, ox, page_height - oy)
    return {
        "text": text,
        "x0": float(x0),
        "top": float(top),
        "x1": float(x1),
        "bottom": float(bottom),
        "doctop": float(top),
        "width": float(x1 - x0),
        "height": float(bottom - top),
        "adv": float(width),
        "matrix": matrix,
        "fontname": fontname,
        "size": float(bottom - top),
        "upright": upright,
        "bold": bold,
        "italic": italic,
        "non_stroking_color": (0, 0, 0),
        "strike": strike,
        "underline": underline,
        "highlight": highlight,
        "highlight_color": None,
        "object_type": "char",
        "source": "native",
    }


def _make_word_chars(
    word: str,
    x0: float,
    top: float,
    *,
    char_width: float = 6.0,
    size: float = 10.0,
    angle_deg: float = 0.0,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    chars: List[Dict[str, Any]] = []
    rad = math.radians(angle_deg)
    ux, uy = math.cos(rad), -math.sin(rad)
    for i, ch in enumerate(word):
        cx = x0 + i * char_width * ux
        cy = top + i * char_width * uy
        chars.append(
            _make_char(
                ch,
                cx,
                cy,
                width=char_width,
                size=size,
                angle_deg=angle_deg,
                **kwargs,
            )
        )
    return chars


def _run_engine(
    chars: List[Dict[str, Any]],
    *,
    split_attrs: List[str] | None = None,
    keep_blank_chars: bool = True,
    x_tolerance: float = 3.0,
    y_tolerance: float = 3.0,
    x_tolerance_ratio: float | None = None,
    y_tolerance_ratio: float | None = None,
    explicit_x_tolerance: bool = False,
    explicit_y_tolerance: bool = False,
    space_gap_ratio: float | None = None,
    page_height: float = 792.0,
) -> List[TextElement]:
    engine = WordEngine(
        list(DEFAULT_FONT_ATTRS) if split_attrs is None else split_attrs,
        load_text=True,
    )
    options = WordEngineOptions(
        page_number=1,
        x_tolerance=x_tolerance,
        y_tolerance=y_tolerance,
        keep_blank_chars=keep_blank_chars,
        x_tolerance_ratio=x_tolerance_ratio,
        y_tolerance_ratio=y_tolerance_ratio,
        space_gap_ratio=space_gap_ratio,
        explicit_x_tolerance=explicit_x_tolerance,
        explicit_y_tolerance=explicit_y_tolerance,
        page_height=page_height,
    )

    class _DummyPage:
        number = 1

    dummy_page = _DummyPage()

    def create_word(wd: Dict[str, Any]) -> TextElement:
        data = wd.copy()
        data.setdefault("object_type", "word")
        data.setdefault("source", "native")
        return TextElement(data, dummy_page)  # type: ignore[arg-type]

    return engine.generate_words(
        chars,
        options=options,
        create_word_element=create_word,
        propagate_decorations=lambda _w, _c: None,
        disable_text_sync=disable_text_sync,
    )


def _lines_text(words: List[TextElement]) -> List[str]:
    by_line: Dict[int, List[str]] = {}
    for w in words:
        lid = int(w._obj.get("_line_id", 0))
        by_line.setdefault(lid, []).append(w.text)
    return [" ".join(parts) for parts in by_line.values()]


# ---------------------------------------------------------------------------
# 1. Paired test: stepped column-header chain vs sloped OCR rows
# ---------------------------------------------------------------------------


def test_stepped_column_headers_do_not_chain_into_one_line():
    """Three 10pt column headers stepping 3.75pt each (7.5pt total drift) must NOT chain."""
    chars = (
        _make_word_chars("Date", 50.0, 100.0, size=10.0)
        + _make_word_chars("Description", 200.0, 103.75, size=10.0)
        + _make_word_chars("Amount", 400.0, 107.5, size=10.0)
    )
    words = _run_engine(chars)
    by_text = {w.text: w._obj["_line_id"] for w in words}
    assert set(by_text) == {"Date", "Description", "Amount"}
    assert by_text["Date"] != by_text["Amount"], (
        "Anchor-baseline drift guard must prevent 7.5pt stepped headers from chaining into one line"
    )


def test_synthetic_sloped_ocr_row_stays_on_single_line():
    """A genuinely sloped 12pt OCR row drifting ~2.5pt gradually across the page stays intact."""
    tokens = ["Committee", "on", "Ethics", "Disclosure", "Form", "2015"]
    chars: List[Dict[str, Any]] = []
    x = 50.0
    for idx, tok in enumerate(tokens):
        # 0.5pt drop per word => 2.5pt total drift (~0.21 * 12pt)
        top = 200.0 + idx * 0.5
        chars.extend(_make_word_chars(tok, x, top, char_width=6.0, size=12.0))
        x += len(tok) * 6.0 + 3.0

    words = _run_engine(chars)
    line_ids = {w._obj["_line_id"] for w in words}
    assert len(line_ids) == 1
    assert _lines_text(words) == ["Committee on Ethics Disclosure Form 2015"]


def test_real_sloped_ocr_rows_on_24640152_p1_stay_intact():
    """Real sloped OCR rows on pdfs/24640152.pdf p1 keep verified phrases on single lines."""
    pdf = PDF("pdfs/24640152.pdf")
    try:
        page = pdf.pages[0]
        lines = _lines_text(page.words)
        for phrase in (
            "Committee on Ethics",
            "EMPLOYEE POST-TRAVEL DISCLOSURE FORM",
            "for disclosing the receipt",
            "Willful or knowing misrepresentations",
            "must compete",
        ):
            assert any(phrase in line for line in lines), f"Expected phrase {phrase!r} on one line"
    finally:
        pdf.close()


# ---------------------------------------------------------------------------
# 2. Paired test: explicit same-line space vs neighbouring-line stray space
# ---------------------------------------------------------------------------


def test_explicit_same_line_space_with_backward_overlap_never_glues():
    """Courier-style explicit space where next word overlaps backward over the space glyph."""
    # Exact geometry: 'Illinois' ends at 162.68, explicit ' ' spans 162.68..168.68,
    # 'Freedom' starts at 166.09 (overlapping backward over the space box).
    left_chars = _make_word_chars("Illinois", 114.68, 100.0, char_width=6.0, size=12.0)
    assert math.isclose(left_chars[-1]["x1"], 162.68, abs_tol=1e-6)
    space_char = _make_char(" ", 162.68, 100.0, width=6.0, size=12.0)
    assert math.isclose(space_char["x1"], 168.68, abs_tol=1e-6)
    right_chars = _make_word_chars("Freedom", 166.09, 100.0, char_width=6.0, size=12.0)
    chars = left_chars + [space_char] + right_chars

    # Single-word mode (keep_blank_chars=False): must split into ["Illinois", "Freedom"]
    words_split = _run_engine(chars, keep_blank_chars=False)
    assert [w.text for w in words_split] == ["Illinois", "Freedom"]

    # Default phrase mode (keep_blank_chars=True): must preserve space, never glue
    words_phrase = _run_engine(chars, keep_blank_chars=True)
    joined = " ".join(w.text for w in words_phrase)
    assert joined == "Illinois Freedom"
    assert "IllinoisFreedom" not in joined

    # Even narrower negative ink gap (-0.5pt) with explicit space between them
    tight_right = _make_word_chars("Freedom", 162.18, 100.0, char_width=6.0, size=12.0)
    tight_chars = left_chars + [space_char] + tight_right
    tight_words = _run_engine(tight_chars, keep_blank_chars=False)
    assert [w.text for w in tight_words] == ["Illinois", "Freedom"]


def test_neighbouring_line_stray_space_does_not_split_word():
    """A stray space from a neighbouring row (8pt away or tiny) must NOT split RESOLVED."""
    resolved_chars = _make_word_chars("RESOLVED", 340.0, 86.0, char_width=8.0, size=12.0)
    # Stray space 8pt above overlapping x-span of RESOLVED
    stray_above = _make_char(" ", 356.0, 78.0, width=4.0, size=12.0)
    # Stray space 8pt below overlapping x-span of RESOLVED
    stray_below = _make_char(" ", 372.0, 94.0, width=4.0, size=12.0)
    # Tiny 0.5pt stray space above RESOLVED (like mr_1448470)
    stray_tiny = _make_char(" ", 348.0, 79.5, width=0.2, size=0.5)

    chars = resolved_chars + [stray_above, stray_below, stray_tiny]
    words_split = _run_engine(chars, keep_blank_chars=False)
    assert [w.text for w in words_split] == ["RESOLVED"]
    words_phrase = _run_engine(chars, keep_blank_chars=True)
    assert [w.text for w in words_phrase] == ["RESOLVED"]


# ---------------------------------------------------------------------------
# 3. Bucket straddle fix + explicit tolerance overrides
# ---------------------------------------------------------------------------


def test_y_bucket_boundary_straddle_stays_on_one_line():
    """Words differing by 0.2pt across an old y-bucket boundary (702.9 vs 703.1) stay on one line."""
    chars = _make_word_chars("Invoice", 50.0, 702.9, size=10.0) + _make_word_chars(
        "Total", 95.0, 703.1, size=10.0
    )
    words = _run_engine(chars)
    assert len({w._obj["_line_id"] for w in words}) == 1
    assert _lines_text(words) == ["Invoice Total"]


def test_explicit_y_tolerance_overrides_baseline_grouping():
    """Explicit y_tolerance tightly splits offset words and loosely merges neighbouring lines."""
    # Two words 2.5pt apart vertically (within default 0.40 * 10 = 4.0pt)
    chars = _make_word_chars("Alpha", 50.0, 100.0, size=10.0) + _make_word_chars(
        "Beta", 100.0, 102.5, size=10.0
    )
    default_words = _run_engine(chars)
    assert len({w._obj["_line_id"] for w in default_words}) == 1

    # Tight explicit y_tolerance=1.0 splits them onto separate lines
    tight_words = _run_engine(chars, y_tolerance=1.0, explicit_y_tolerance=True)
    assert len({w._obj["_line_id"] for w in tight_words}) == 2

    # Two lines 8pt apart vertically (outside default 4.0pt), merged by explicit y_tolerance=10.0
    far_chars = _make_word_chars("Top", 50.0, 100.0, size=10.0) + _make_word_chars(
        "Bottom", 100.0, 108.0, size=10.0
    )
    far_default = _run_engine(far_chars)
    assert len({w._obj["_line_id"] for w in far_default}) == 2
    far_merged = _run_engine(far_chars, y_tolerance=10.0, explicit_y_tolerance=True)
    assert len({w._obj["_line_id"] for w in far_merged}) == 1


def test_explicit_x_tolerance_and_ratio_override_grouping():
    """Explicit x_tolerance and x_tolerance_ratio control element splitting."""
    # Gap between 'Foo' (x1=68) and 'Bar' (x0=80) is 12pt (1.2em > default 0.35em)
    chars = _make_word_chars("Foo", 50.0, 100.0, size=10.0) + _make_word_chars(
        "Bar", 80.0, 100.0, size=10.0
    )
    default_words = _run_engine(chars)
    assert [w.text for w in default_words] == ["Foo", "Bar"]

    merged_pt = _run_engine(chars, x_tolerance=15.0, explicit_x_tolerance=True)
    assert [w.text for w in merged_pt] == ["Foo Bar"]

    merged_ratio = _run_engine(chars, x_tolerance_ratio=1.5)
    assert [w.text for w in merged_ratio] == ["Foo Bar"]


# ---------------------------------------------------------------------------
# 4. Rotations, mixed orientations, diagonal watermarks, BiDi, split attributes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_practice_pdf_rotated_views_preserve_words(angle):
    """0/90/180/270 rotated pages preserve whole words and table headers without shattering."""
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0] if angle == 0 else pdf.pages[0].rotate(angle)
        assert page.find('text:contains("Jungle Health")') is not None
        assert page.find('text:contains("Worst of any")') is not None
        assert page.find('text:contains("Statute")') is not None
        assert page.find('text:contains("Description")') is not None
        assert page.find('text:contains("Repeat?")') is not None
    finally:
        pdf.close()


def test_mixed_orientation_page_keeps_all_three_directions_readable():
    """Horizontal (0°), vertical upward (90°), and vertical downward (270°) coexist cleanly."""
    horiz = _make_word_chars("Horizontal", 50.0, 50.0, size=12.0, angle_deg=0.0)
    up = _make_word_chars("Upward", 100.0, 300.0, size=12.0, angle_deg=90.0)
    down = _make_word_chars("Downward", 200.0, 100.0, size=12.0, angle_deg=270.0)
    words = _run_engine(horiz + up + down)
    texts = {w.text for w in words}
    assert texts == {"Horizontal", "Upward", "Downward"}


def test_diagonal_watermark_isolated_on_sample_bop():
    """315° diagonal watermark on sample-bop-policy-restaurant.pdf does not corrupt body lines."""
    pdf = PDF("pdfs/sample-bop-policy-restaurant.pdf")
    try:
        p0 = pdf.pages[0]
        p1 = pdf.pages[1]
        assert p0.find('text:contains("DECLARATIONS")') is not None
        assert p0.find('text:contains("PAYMENT")') is not None
        assert p1.find('text:contains("Employment-Related")') is not None
        diag_p0 = [w for w in p0.words if abs(w._obj.get("_angle", 0.0) % 90.0) > 5.0]
        assert any("Sample Policy" in w.text for w in diag_p0)
    finally:
        pdf.close()


def test_arabic_bidi_logical_order_and_bracket_mirroring():
    """Arabic RTL text produces logical order with mirrored brackets and intact numbers."""
    pdf = PDF("pdfs/arabic.pdf")
    try:
        page = pdf.pages[0]
        texts = [w.text for w in page.words]
        assert any("قانون رقم 8 لسنة 2022" in t for t in texts)
        assert any("(المادة" in t for t in texts)
        assert not any("2202" in t for t in texts)
    finally:
        pdf.close()


def test_word_split_attributes_split_font_style_and_decorations():
    """Fontname, size, bold, italic, strike, underline, and highlight split words cleanly."""
    chars = (
        _make_word_chars("Plain", 50.0, 100.0, size=10.0)
        + _make_word_chars("Bold", 80.0, 100.0, size=10.0, bold=True)
        + _make_word_chars("Struck", 104.0, 100.0, size=10.0, strike=True)
        + _make_word_chars("Under", 140.0, 100.0, size=10.0, underline=True)
        + _make_word_chars("High", 170.0, 100.0, size=10.0, highlight=True)
    )
    words = _run_engine(chars)
    assert [w.text for w in words] == ["Plain", "Bold", "Struck", "Under", "High"]


def test_combining_marks_attach_to_base_glyph():
    """Combining diacritics attach onto their base glyph without splitting words."""
    base = _make_word_chars("cafe", 50.0, 100.0, char_width=6.0, size=10.0)
    # Combining acute accent U+0301 positioned over 'e' (x0=68..74)
    accent = _make_char("\u0301", 69.0, 100.0, width=0.0, size=10.0)
    words = _run_engine(base + [accent], keep_blank_chars=False)
    assert [w.text for w in words] == ["cafe\u0301"]


def _write_minimal_helvetica_pdf(
    path,
    placements: List[Tuple[str, float, float, float]],
    *,
    lines: List[Tuple[float, float, float, float]] | None = None,
) -> None:
    """Write a minimal single-page Helvetica PDF placing `(text, x, y_pdf, font_size)` items
    and optional horizontal vector strokes `(x0, y0_pdf, x1, y1_pdf)`."""
    stream_lines = []
    for text, x, y, size in placements:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_lines.append(f"BT /F1 {size:g} Tf 1 0 0 1 {x:g} {y:g} Tm ({escaped}) Tj ET")
    for x0, y0, x1, y1 in lines or ():
        stream_lines.append(f"0.6 w {x0:g} {y0:g} m {x1:g} {y1:g} l S")
    stream = "\n".join(stream_lines).encode("ascii")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    path.write_bytes(bytes(buf))


def test_explicit_page_y_tolerance_override_before_after_default_and_restore(tmp_path):
    """Explicit text_tolerance={'y_tolerance': 6} works even when 6 == 0.6 * median_size,
    both before and after a default query, and restores defaults cleanly afterwards.
    """
    pdf_path = tmp_path / "override_y6.pdf"
    # 10pt Helvetica 'A' at (40, 180) and 'B' at (47, 175): 5pt baseline delta (> 0.40*10=4pt, <= 6pt)
    _write_minimal_helvetica_pdf(pdf_path, [("A", 40, 180, 10), ("B", 47, 175, 10)])

    # Case 1: Default read first, then explicit override matching auto 0.6*10=6, then restore default
    pdf = PDF(str(pdf_path))
    try:
        page = pdf.pages[0]
        assert [el.text for el in page.find_all("text")] == ["A", "B"]
        assert "y_tolerance" not in page._config

        joined = page.find_all("text", text_tolerance={"y_tolerance": 6})
        assert [el.text for el in joined] == ["AB"]

        restored = page.find_all("text")
        assert [el.text for el in restored] == ["A", "B"]
    finally:
        pdf.close()

    # Case 2: Explicit override BEFORE any default read, then default query restores s4 behavior
    pdf = PDF(str(pdf_path))
    try:
        page = pdf.pages[0]
        joined_first = page.find_all("text", text_tolerance={"y_tolerance": 6})
        assert [el.text for el in joined_first] == ["AB"]

        after_default = page.find_all("text")
        assert [el.text for el in after_default] == ["A", "B"]
    finally:
        pdf.close()

    # Case 3: PDF-level text_tolerance={'y_tolerance': 6} also joins
    pdf = PDF(str(pdf_path), text_tolerance={"y_tolerance": 6})
    try:
        assert [el.text for el in pdf.pages[0].find_all("text")] == ["AB"]
    finally:
        pdf.close()


def test_explicit_page_x_tolerance_override_equal_to_auto_value(tmp_path):
    """Explicit text_tolerance={'x_tolerance': 3.5} works after a default read even when 3.5 == 0.35 * 10."""
    pdf_path = tmp_path / "override_x35.pdf"
    # 'A' at x=40 (width ~6.67 -> x1=46.67); 'B' at x=49.5 -> gap ~2.83pt (< 3.5pt explicit x_tolerance,
    # > s4 default ~1.5pt with keep_blank_chars=False).
    _write_minimal_helvetica_pdf(pdf_path, [("A", 40, 180, 10), ("B", 49.5, 180, 10)])

    pdf = PDF(str(pdf_path))
    try:
        page = pdf.pages[0]
        # Default query first (computes auto x_tolerance=3.5 internally, must not pollute page._config)
        assert [el.text for el in page.find_all("text")] == ["A B"]
        assert "x_tolerance" not in page._config
        # Default keep_blank_chars=False splits A and B on ~2.83pt gap (> 1.5pt)
        assert [
            el.text for el in page.find_all("text", text_tolerance={"keep_blank_chars": False})
        ] == ["A", "B"]
        # Explicit x_tolerance=3.5 (matching 0.35 * 10) with keep_blank_chars=False joins into one element
        joined = page.find_all("text", text_tolerance={"x_tolerance": 3.5, "keep_blank_chars": False})
        assert [el.text for el in joined] == ["A B"]
        # Default restored afterwards
        assert [
            el.text for el in page.find_all("text", text_tolerance={"keep_blank_chars": False})
        ] == ["A", "B"]
    finally:
        pdf.close()


def test_fontname_subset_prefix_does_not_split_word():
    """6-uppercase-letter PDF subset tags (e.g. RVPZFF+ArialMT vs ArialMT) are the same font."""
    ple = _make_word_chars("Ple", 67.0, 219.6, char_width=6.67, size=12.0, fontname="RVPZFF+ArialMT")
    ase = _make_word_chars("ase", 87.01, 219.6, char_width=6.67, size=12.0, fontname="ArialMT")
    other = _make_word_chars(
        "Bold", 107.02, 219.6, char_width=6.67, size=12.0, fontname="XYZABC+Arial-BoldMT"
    )
    words = _run_engine(ple + ase + other)
    assert [w.text for w in words] == ["Please", "Bold"]


def test_skip_ink_underline_bridges_descender_cutouts():
    """Skip-ink underlines broken briefly around descenders (y, g) keep the word underlined and intact."""
    from types import SimpleNamespace

    from natural_pdf.core.decoration_detector import DecorationDetector

    # Exact mr_26758 p1 geometry: "Mary Connaughton" underlined at top=125.5 with
    # skip-ink gaps under 'y' (202.2..208.1) and 'g' (247.6..253.4).
    chars: List[Dict[str, Any]] = []
    # "Mar" ends at 202.2, "y" at 202.2..208.1, space at 208.1..211.6, "Connau" 211.6..247.6,
    # "g" 247.6..253.4, "hton" 253.4..274.3.
    specs = [
        ("M", 180.0, 188.0),
        ("a", 188.0, 195.0),
        ("r", 195.0, 202.2),
        ("y", 202.2, 208.1),
        (" ", 208.1, 211.6),
        ("C", 211.6, 218.6),
        ("o", 218.6, 224.4),
        ("n", 224.4, 230.2),
        ("n", 230.2, 236.0),
        ("a", 236.0, 241.8),
        ("u", 241.8, 247.6),
        ("g", 247.6, 253.4),
        ("h", 253.4, 259.0),
        ("t", 259.0, 263.0),
        ("o", 263.0, 268.6),
        ("n", 268.6, 274.3),
        # Non-underlined word separated from underlined text, followed by another underlined word
        (" ", 274.3, 278.0),
        ("b", 278.0, 284.0),
        ("u", 284.0, 290.0),
        ("t", 290.0, 294.0),
        (" ", 294.0, 298.0),
        ("O", 298.0, 305.0),
        ("K", 305.0, 312.0),
    ]
    for text, x0, x1 in specs:
        chars.append(_make_char(text, x0, 114.5, width=x1 - x0, size=11.0))

    raw_lines = [
        {"x0": 147.4, "x1": 202.2, "top": 125.5, "bottom": 125.5},
        {"x0": 206.0, "x1": 247.6, "top": 125.5, "bottom": 125.5},
        {"x0": 253.6, "x1": 274.3, "top": 125.5, "bottom": 125.5},
        {"x0": 298.0, "x1": 312.0, "top": 125.5, "bottom": 125.5},
    ]
    fake_page = SimpleNamespace(
        height=792.0,
        _page=SimpleNamespace(lines=raw_lines, rects=[]),
        _parent=SimpleNamespace(_config={}),
    )
    detector = DecorationDetector(fake_page)
    detector.annotate_chars(chars)

    # Every letter of "Mary" and "Connaughton" (including 'y' and 'g') is underlined,
    # while "but" between two underlined runs stays non-underlined.
    by_text = [(c["text"], c["underline"]) for c in chars if not c["text"].isspace()]
    mary_conn = by_text[:15]
    assert all(ul for _, ul in mary_conn), mary_conn
    but_chars = by_text[15:18]
    assert all(not ul for _, ul in but_chars), but_chars
    ok_chars = by_text[18:]
    assert all(ul for _, ul in ok_chars), ok_chars

    words = _run_engine(chars, keep_blank_chars=False)
    assert [(w.text, bool(w._obj.get("underline"))) for w in words] == [
        ("Mary", True),
        ("Connaughton", True),
        ("but", False),
        ("OK", True),
    ]


def _measure_char_spans(pdf_path, line_y_top_hint: float) -> List[Dict[str, Any]]:
    """Return non-space pdfplumber char dicts near `line_y_top_hint` sorted left-to-right."""
    pdf = PDF(str(pdf_path))
    try:
        chars = [
            c
            for c in pdf.pages[0]._page.chars
            if not c["text"].isspace() and abs(c["top"] - line_y_top_hint) < 10.0
        ]
        return sorted(chars, key=lambda c: c["x0"])
    finally:
        pdf.close()


def test_generated_pdf_strike_word_and_partial_word_boundaries(tmp_path):
    """Generated PDF with `I ~did not~ go` and `un~believ~able` splits on strike boundaries."""
    probe_path = tmp_path / "strike_probe.pdf"
    placements = [
        ("I did not go", 40.0, 240.0, 12.0),
        ("unbelievable", 40.0, 200.0, 12.0),
    ]
    _write_minimal_helvetica_pdf(probe_path, placements)

    # MediaBox height is 300; y_pdf = 300 - y_top.
    line1_chars = _measure_char_spans(probe_path, 300.0 - 240.0 - 9.0)
    # "did not" spans chars index 1 ('d') through 6 ('t') in non-space order: I d i d n o t g o
    did_start = line1_chars[1]["x0"]
    not_end = line1_chars[6]["x1"]
    mid_y1 = 300.0 - (line1_chars[1]["top"] + line1_chars[1]["bottom"]) / 2.0

    line2_chars = _measure_char_spans(probe_path, 300.0 - 200.0 - 9.0)
    # "believ" spans chars index 2 ('b') through 7 ('v') in: u n b e l i e v a b l e
    believ_start = line2_chars[2]["x0"]
    believ_end = line2_chars[7]["x1"]
    mid_y2 = 300.0 - (line2_chars[2]["top"] + line2_chars[2]["bottom"]) / 2.0

    pdf_path = tmp_path / "strike_boundaries.pdf"
    _write_minimal_helvetica_pdf(
        pdf_path,
        placements,
        lines=[
            (did_start, mid_y1, not_end, mid_y1),
            (believ_start, mid_y2, believ_end, mid_y2),
        ],
    )

    pdf = PDF(str(pdf_path))
    try:
        page = pdf.pages[0]
        words = page.find_all("text")
        by_line = sorted(
            [(w.top, w.x0, w.text, bool(w._obj.get("strike"))) for w in words],
            key=lambda item: (round(item[0], 1), item[1]),
        )
        got = [(text, struck) for _, _, text, struck in by_line]
        assert got == [
            ("I", False),
            ("did not", True),
            ("go", False),
            ("un", False),
            ("believ", True),
            ("able", False),
        ]
        extracted_lines = page.extract_text().splitlines()
        assert extracted_lines == ["I did not go", "unbelievable"]
    finally:
        pdf.close()


def test_generated_pdf_underlined_plain_underlined_and_skip_ink_span(tmp_path):
    """Underlined-plain-underlined lines (including a narrow 1-letter plain word) stay split,
    partial-word underlines split, and skip-ink single-glyph cutouts in `Connaughton` stay whole."""
    probe_path = tmp_path / "underline_probe.pdf"
    placements = [
        ("Hello and world", 40.0, 250.0, 12.0),
        ("Hello I world", 40.0, 220.0, 12.0),
        ("Mary Connaughton", 40.0, 190.0, 12.0),
        ("unbelievable", 40.0, 160.0, 12.0),
    ]
    _write_minimal_helvetica_pdf(probe_path, placements)

    l1 = _measure_char_spans(probe_path, 300.0 - 250.0 - 9.0)
    ul_y1 = 300.0 - (l1[0]["bottom"] - 0.5)
    # "Hello" = 0..4, "and" = 5..7, "world" = 8..12
    l1_lines = [
        (l1[0]["x0"], ul_y1, l1[4]["x1"], ul_y1),
        (l1[8]["x0"], ul_y1, l1[12]["x1"], ul_y1),
    ]

    l2 = _measure_char_spans(probe_path, 300.0 - 220.0 - 9.0)
    ul_y2 = 300.0 - (l2[0]["bottom"] - 0.5)
    # "Hello" = 0..4, "I" = 5, "world" = 6..10 (tight gap around narrow 'I' < 0.75 * height)
    l2_lines = [
        (l2[0]["x0"], ul_y2, l2[4]["x1"] + 1.0, ul_y2),
        (l2[6]["x0"] - 1.0, ul_y2, l2[10]["x1"], ul_y2),
    ]

    l3 = _measure_char_spans(probe_path, 300.0 - 190.0 - 9.0)
    ul_y3 = 300.0 - (l3[0]["bottom"] - 0.5)
    # "MaryConnaughton": M(0)a(1)r(2)y(3) C(4)o(5)n(6)n(7)a(8)u(9)g(10)h(11)t(12)o(13)n(14)
    # Skip-ink cutouts right under 'y' and 'g' (single-glyph span).
    l3_lines = [
        (l3[0]["x0"], ul_y3, l3[3]["x0"], ul_y3),
        (l3[3]["x1"] - 1.5, ul_y3, l3[10]["x0"], ul_y3),
        (l3[10]["x1"] + 0.2, ul_y3, l3[14]["x1"], ul_y3),
    ]

    l4 = _measure_char_spans(probe_path, 300.0 - 160.0 - 9.0)
    ul_y4 = 300.0 - (l4[0]["bottom"] - 0.5)
    l4_lines = [(l4[2]["x0"], ul_y4, l4[7]["x1"], ul_y4)]

    pdf_path = tmp_path / "underline_boundaries.pdf"
    _write_minimal_helvetica_pdf(
        pdf_path,
        placements,
        lines=l1_lines + l2_lines + l3_lines + l4_lines,
    )

    pdf = PDF(str(pdf_path))
    try:
        page = pdf.pages[0]
        words = page.find_all("text")
        by_line = sorted(
            [(w.top, w.x0, w.text, bool(w._obj.get("underline"))) for w in words],
            key=lambda item: (round(item[0], 1), item[1]),
        )
        got = [(text, ul) for _, _, text, ul in by_line]
        assert got == [
            ("Hello", True),
            ("and", False),
            ("world", True),
            ("Hello", True),
            ("I", False),
            ("world", True),
            ("Mary Connaughton", True),
            ("un", False),
            ("believ", True),
            ("able", False),
        ]
        assert page.extract_text().splitlines() == [
            "Hello and world",
            "Hello I world",
            "Mary Connaughton",
            "unbelievable",
        ]
    finally:
        pdf.close()


def test_font_attrs_controls_decoration_word_boundaries(tmp_path):
    """`font_attrs` controls decoration word splits; char-level decoration flags stay populated."""
    probe_path = tmp_path / "font_attrs_probe.pdf"
    # "Big" at 16pt Helvetica starts at x=40.0 and ends at ~63.1; placing the
    # space right after "Big" gives a normal 3.33pt word space (< 0.35 * 12pt).
    placements = [
        ("See important details", 40.0, 240.0, 12.0),
        ("Big", 40.0, 190.0, 16.0),
        (" important details", 63.1, 190.0, 12.0),
    ]
    _write_minimal_helvetica_pdf(probe_path, placements)

    l1 = _measure_char_spans(probe_path, 300.0 - 240.0 - 9.0)
    ul_y1 = 300.0 - (l1[0]["bottom"] - 0.5)
    # "See" = 0..2, "important" = 3..11, "details" = 12..18
    l1_ul = (l1[3]["x0"], ul_y1, l1[11]["x1"], ul_y1)

    l2 = _measure_char_spans(probe_path, 300.0 - 190.0 - 9.0)
    # "Big" = 0..2, "important" = 3..11, "details" = 12..18
    ul_y2 = 300.0 - (l2[3]["bottom"] - 0.5)
    l2_ul = (l2[3]["x0"], ul_y2, l2[11]["x1"], ul_y2)

    pdf_path = tmp_path / "font_attrs_decorations.pdf"
    _write_minimal_helvetica_pdf(pdf_path, placements, lines=[l1_ul, l2_ul])

    # 1. Default PDF(path): splits on both font/size and decorations.
    pdf_default = PDF(str(pdf_path))
    try:
        words = sorted(
            pdf_default.pages[0].find_all("text"),
            key=lambda w: (round(w.top, 0), w.x0),
        )
        assert [(w.text, bool(w._obj.get("underline"))) for w in words] == [
            ("See", False),
            ("important", True),
            ("details", False),
            ("Big", False),
            ("important", True),
            ("details", False),
        ]
    finally:
        pdf_default.close()

    # 2. Custom font_attrs omitting decorations: ignores underline boundaries, keeps size splits,
    #    and still annotates char-level underline flags.
    pdf_no_decor = PDF(str(pdf_path), font_attrs=["fontname", "size", "bold", "italic"])
    try:
        page = pdf_no_decor.pages[0]
        words = sorted(page.find_all("text"), key=lambda w: (round(w.top, 0), w.x0))
        assert [w.text for w in words] == [
            "See important details",
            "Big",
            "important details",
        ]
        line1_chars = [c for c in words[0]._char_dicts if not c["text"].isspace()]
        assert [bool(c.get("underline")) for c in line1_chars[:3]] == [False, False, False]
        assert all(bool(c.get("underline")) for c in line1_chars[3:12])
        assert all(not bool(c.get("underline")) for c in line1_chars[12:])
    finally:
        pdf_no_decor.close()

    # 3. font_attrs=[]: splits only at spaces and spatial gaps (ignores both size and decorations),
    #    while char-level underline flags are still set.
    pdf_empty = PDF(str(pdf_path), font_attrs=[])
    try:
        page = pdf_empty.pages[0]
        words = sorted(page.find_all("text"), key=lambda w: (round(w.top, 0), w.x0))
        assert [w.text for w in words] == [
            "See important details",
            "Big important details",
        ]
        line1_chars = [c for c in words[0]._char_dicts if not c["text"].isspace()]
        assert [bool(c.get("underline")) for c in line1_chars[:3]] == [False, False, False]
        assert all(bool(c.get("underline")) for c in line1_chars[3:12])
        assert all(not bool(c.get("underline")) for c in line1_chars[12:])
    finally:
        pdf_empty.close()


