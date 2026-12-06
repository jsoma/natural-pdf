"""Regression tests for preserving explicit PDF space glyphs in extract_text().

Covers the 0.8 regression where ink-first word boxes dropped explicit PDF space
characters between split TextElements (e.g. ``pdfs/cia-doc.pdf`` stamps),
causing ``extract_text()`` and ``extract_text(layout=True)`` to glue adjacent
words together when their ink gap fell below ``x_tolerance``.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from natural_pdf import PDF
from natural_pdf.core.decoration_detector import DecorationDetector
from natural_pdf.core.word_engine import DEFAULT_FONT_ATTRS, WordEngine, WordEngineOptions
from natural_pdf.elements.text import TextElement
from natural_pdf.text.contracts import SpatialTextInput
from natural_pdf.text.operations import (
    _expand_word_chars_for_injected_spaces,
    word_elements_to_textmap_char_dicts,
)
from natural_pdf.text.pipeline import extract_spatial_text

CIA_DOC_PDF = "pdfs/cia-doc.pdf"
HEBREW_TABLE_PDF = "pdfs/hebrew-table.pdf"
VOL52_PDF = "pdfs/en_68f5d334eb339_Vol_52_no_36-english.pdf"
SERBIAN_2020_PDF = "pdfs/2020.pdf"
STATS_2019_PDF = "pdfs/2019 Statistics.pdf"


def _make_char(
    text: str,
    x0: float,
    top: float,
    *,
    width: float,
    size: float = 10.0,
    fontname: str = "Helvetica",
    bold: bool = False,
    underline: bool = False,
    page_height: float = 792.0,
) -> Dict[str, Any]:
    bottom = top + size
    return {
        "text": text,
        "x0": x0,
        "x1": x0 + width,
        "top": top,
        "bottom": bottom,
        "doctop": top,
        "width": width,
        "height": size,
        "adv": width,
        "size": size,
        "fontname": fontname,
        "bold": bold,
        "italic": False,
        "strike": False,
        "underline": underline,
        "highlight": False,
        "upright": True,
        "matrix": (1.0, 0.0, 0.0, 1.0, x0, page_height - bottom),
        "non_stroking_color": (0, 0, 0),
        "object_type": "char",
    }


def _make_word_chars(
    text: str,
    x0: float,
    top: float,
    *,
    char_width: float,
    size: float = 10.0,
    fontname: str = "Helvetica",
    bold: bool = False,
    underline: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cur_x = x0
    for ch in text:
        out.append(
            _make_char(
                ch,
                cur_x,
                top,
                width=char_width,
                size=size,
                fontname=fontname,
                bold=bold,
                underline=underline,
            )
        )
        cur_x += char_width
    return out


def _run_word_engine(
    chars: List[Dict[str, Any]],
    *,
    keep_blank_chars: bool = True,
    x_tolerance: float = 5.0,
    y_tolerance: float = 5.0,
    propagate_decorations: bool = False,
) -> List[TextElement]:
    fake_page = SimpleNamespace(
        number=1,
        height=792.0,
        _page=SimpleNamespace(lines=[], rects=[]),
        _parent=SimpleNamespace(_config={}),
        get_elements_by_type=lambda _: [],
    )
    engine = WordEngine(list(DEFAULT_FONT_ATTRS))
    options = WordEngineOptions(
        page_number=1,
        x_tolerance=x_tolerance,
        y_tolerance=y_tolerance,
        keep_blank_chars=keep_blank_chars,
        x_tolerance_ratio=None,
        y_tolerance_ratio=None,
        page_height=792.0,
    )
    detector = DecorationDetector(fake_page)
    prop = detector.propagate_to_words if propagate_decorations else (lambda words, c: None)
    return engine.generate_words(
        chars,
        options=options,
        create_word_element=lambda wd: TextElement(wd, fake_page),
        propagate_decorations=prop,
        disable_text_sync=contextlib.nullcontext,
    )


def _extract_from_words(
    words: List[TextElement],
    *,
    layout: bool = False,
    x_tolerance: float = 5.0,
    y_tolerance: float = 5.0,
) -> str:
    char_dicts = word_elements_to_textmap_char_dicts(words)
    spatial = SpatialTextInput(
        chars=tuple(char_dicts),
        source=object(),
        bbox=(0.0, 0.0, 612.0, 792.0),
        page_number=1,
        words=tuple(words),
        layout_defaults={"x_tolerance": x_tolerance, "y_tolerance": y_tolerance},
    )
    return extract_spatial_text(spatial, layout=layout).text.strip()


class TestCIADocExplicitSpaces:
    """Real-PDF regression tests on pdfs/cia-doc.pdf (all 17 pages)."""

    def test_page3_stamp_plain_layout_and_region_preserve_spaces(self):
        pdf = PDF(CIA_DOC_PDF)
        try:
            p3 = pdf.pages[2]

            plain_line0 = p3.extract_text().splitlines()[0]
            assert "Approved for Release: 2019/07/30 C06408441" in plain_line0
            assert "forRelease" not in plain_line0
            assert "Approvedfor" not in plain_line0

            layout_line0 = p3.extract_text(layout=True).splitlines()[0]
            assert "Approved for Release: 2019/07/30 C06408441" in layout_line0
            assert "forRelease" not in layout_line0

            stamp_region = p3.create_region(200, 15, 420, 32)
            assert "Approved for Release: 2019/07/30 C06408441" in stamp_region.extract_text()
            assert "Approved for Release: 2019/07/30 C06408441" in stamp_region.extract_text(
                layout=True
            )

            # Ink-first word boxes stay tightly fitted to ink glyphs
            stamp_words = {w.text: w for w in p3.words[:5]}
            assert stamp_words["for"].x0 == pytest.approx(254.64, abs=0.05)
            assert stamp_words["for"].x1 == pytest.approx(266.52, abs=0.05)
            assert stamp_words["Release:"].x0 == pytest.approx(270.00, abs=0.05)
            assert stamp_words["Release:"].x1 == pytest.approx(307.44, abs=0.05)
        finally:
            pdf.close()

    def test_all_17_pages_preserve_stamps_and_space_count(self):
        pdf = PDF(CIA_DOC_PDF)
        try:
            total_spaces = 0
            exact_plain = 0
            exact_layout = 0
            glued_plain: List[tuple[int, str]] = []
            glued_layout: List[tuple[int, str]] = []

            for page_index, page in enumerate(pdf.pages, start=1):
                plain = page.extract_text()
                laid_out = page.extract_text(layout=True)
                total_spaces += plain.count(" ")

                for line in plain.splitlines():
                    if "Approved for Release: 2019/07/30 C0" in line:
                        exact_plain += 1
                    if any(bad in line for bad in ("Approvedfor", "forRelease", "30C0")):
                        glued_plain.append((page_index, line))

                for line in laid_out.splitlines():
                    if "Approved for Release: 2019/07/30 C0" in line:
                        exact_layout += 1
                    if any(bad in line for bad in ("Approvedfor", "forRelease", "30C0")):
                        glued_layout.append((page_index, line.strip()))

            assert glued_plain == []
            assert glued_layout == []
            # Plain text merges engine lines that share a row; on one page that
            # pulls 1-4 pt scan-noise glyphs into the stamp's row.
            assert exact_plain == 22
            assert exact_layout == 23
            # Plain text no longer interleaves overlapping scan-noise lines
            # letter by letter, which accounted for about 430 of the spaces.
            assert total_spaces >= 1660
        finally:
            pdf.close()

    def test_page3_stamp_preserves_spaces_with_keep_blank_chars_false(self):
        pdf = PDF(CIA_DOC_PDF, text_tolerance={"keep_blank_chars": False})
        try:
            p3 = pdf.pages[2]
            assert "Approved for Release: 2019/07/30 C06408441" in p3.extract_text().splitlines()[0]
            assert (
                "Approved for Release: 2019/07/30 C06408441"
                in p3.extract_text(layout=True).splitlines()[0]
            )
            for_word = p3.find('text:contains("for")')
            assert for_word is not None
            assert "".join(c.text for c in for_word.chars) == "for"
        finally:
            pdf.close()


class TestExplicitBoundarySpaceEdgeCases:
    """Synthetic edge cases for explicit boundary whitespace between TextElements."""

    @pytest.mark.parametrize("keep_blank_chars", [True, False])
    def test_exact_06em_and_wide_space_glyphs_never_drop_under_x_tolerance(
        self, keep_blank_chars: bool
    ):
        # Mimics OCR stamps: different font sizes per word trigger attr_split,
        # space adv >= 0.6 * size, and ink gap (3.0pt) < x_tolerance (5.0pt).
        w1 = _make_word_chars("for", 100.0, 20.0, char_width=3.96, size=6.60)
        # Exact 0.6 * 6.60 = 3.96 space (hits IEEE-754 float boundary)
        s1 = _make_char(" ", w1[-1]["x1"], 20.0, width=3.96, size=6.60)
        # Ink gap is 3.0pt (< x_tolerance 5.0pt); space overlaps R by 0.96pt
        w2 = _make_word_chars("Release:", w1[-1]["x1"] + 3.0, 19.6, char_width=4.68, size=7.80)
        # Wide 0.85 * size space glyph
        s2 = _make_char(" ", w2[-1]["x1"], 19.6, width=0.85 * 7.80, size=7.80)
        w3 = _make_word_chars("2019", w2[-1]["x1"] + 3.2, 19.5, char_width=4.92, size=8.20)

        words = _run_word_engine(w1 + [s1] + w2 + [s2] + w3, keep_blank_chars=keep_blank_chars)
        assert [w.text for w in words] == ["for", "Release:", "2019"]
        assert words[0].x1 == pytest.approx(w1[-1]["x1"], abs=1e-6)

        assert _extract_from_words(words, layout=False, x_tolerance=5.0) == "for Release: 2019"
        assert "for Release: 2019" in _extract_from_words(words, layout=True, x_tolerance=5.0)

    def test_style_mismatched_space_preserves_space_without_diluting_decoration(self):
        # Single-char underlined word "A" followed by an un-underlined space
        # and regular "B" with a tight 2.5pt gap (< x_tolerance 5.0pt).
        a = _make_char("A", 100.0, 50.0, width=7.0, size=10.0, bold=True, underline=True)
        sp = _make_char(" ", 107.0, 50.0, width=3.0, size=10.0, bold=False, underline=False)
        b = _make_char("B", 109.5, 50.0, width=7.0, size=10.0, bold=False, underline=False)

        words = _run_word_engine(
            [a, sp, b],
            keep_blank_chars=True,
            propagate_decorations=True,
        )
        assert [w.text for w in words] == ["A", "B"]
        assert words[0]._obj["underline"] is True
        assert words[1]._obj["underline"] is False
        assert _extract_from_words(words, layout=False, x_tolerance=5.0) == "A B"
        assert "A B" in _extract_from_words(words, layout=True, x_tolerance=5.0)

    @pytest.mark.parametrize("keep_blank_chars", [True, False])
    def test_backward_overlapping_space_preserves_letter_order(self, keep_blank_chars: bool):
        # Next word starts before the space glyph's x0 (tight Courier overlap).
        left = _make_word_chars("Illinois", 114.68, 100.0, char_width=6.0, size=12.0)
        # left ends at 162.68; space at 162.68..168.68; 'F' starts at 162.18 (< 162.68)
        space = _make_char(" ", 162.68, 100.0, width=6.0, size=12.0)
        right = _make_word_chars("Freedom", 162.18, 100.0, char_width=6.0, size=12.0)

        words = _run_word_engine(left + [space] + right, keep_blank_chars=keep_blank_chars)
        assert _extract_from_words(words, layout=False, x_tolerance=5.0) == "Illinois Freedom"
        assert "Illinois Freedom" in _extract_from_words(words, layout=True, x_tolerance=5.0)

    def test_style_split_without_space_glyph_does_not_invent_space(self):
        # Bold "Un" immediately adjacent to regular "der" with no space char.
        left = _make_word_chars("Un", 100.0, 50.0, char_width=6.0, size=10.0, bold=True)
        right = _make_word_chars("der", 112.0, 50.0, char_width=6.0, size=10.0, bold=False)

        words = _run_word_engine(left + right, keep_blank_chars=True)
        assert [w.text for w in words] == ["Un", "der"]
        assert _extract_from_words(words, layout=False, x_tolerance=5.0) == "Under"

    def test_expand_word_chars_handles_mixed_explicit_and_injected_spaces(self):
        # Single word containing an explicit space char between A and B,
        # an injected space (no char) between B and C, plus a trailing space char.
        chars = [
            _make_char("A", 10.0, 20.0, width=6.0),
            _make_char(" ", 16.0, 20.0, width=3.0),
            _make_char("B", 19.0, 20.0, width=6.0),
            _make_char("C", 28.0, 20.0, width=6.0),
            _make_char(" ", 34.0, 20.0, width=3.0),
        ]
        expanded = _expand_word_chars_for_injected_spaces(chars, "A B C")
        assert expanded is not None
        assert "".join(c["text"] for c in expanded) == "A B C "

    @pytest.mark.parametrize("keep_blank_chars", [True, False])
    def test_generated_gap_space_across_attr_split_preserved(self, keep_blank_chars: bool):
        # Bold "Foo" + regular "Bar" with NO space glyph, gap=2.5pt (> space_thresh, < x_tolerance=5.0).
        left = _make_word_chars("Foo", 100.0, 50.0, char_width=6.0, size=10.0, bold=True)
        right = _make_word_chars(
            "Bar", left[-1]["x1"] + 2.5, 50.0, char_width=6.0, size=10.0, bold=False
        )

        words = _run_word_engine(left + right, keep_blank_chars=keep_blank_chars)
        assert [w.text for w in words] == ["Foo", "Bar"]
        assert _extract_from_words(words, layout=False, x_tolerance=5.0) == "Foo Bar"
        assert "Foo Bar" in _extract_from_words(words, layout=True, x_tolerance=5.0)

    def test_wide_cross_column_synthetic_space_never_splits_adjacent_row_word(self):
        # Row A has Col1 at x=10..40 and Col3 at x=200..230 (wide 160pt gap).
        # Row B (offset by 3pt, within y_tolerance=5pt) has Col2 "MIDDLE" at x=100..136
        # right across the midpoint (120) of Row A's gap.
        col1 = _make_word_chars("LEFT", 10.0, 100.0, char_width=6.0, size=8.0)
        col3 = _make_word_chars("RIGHT", 200.0, 100.0, char_width=6.0, size=8.0)
        col2 = _make_word_chars("MIDDLE", 100.0, 103.0, char_width=6.0, size=8.0)

        words = _run_word_engine(col1 + col3 + col2, keep_blank_chars=True)
        extracted = _extract_from_words(words, layout=False, x_tolerance=5.0, y_tolerance=5.0)
        assert "MIDDLE" in extracted
        assert "MID DLE" not in extracted


class TestGeneratedSpacesRealPDFs:
    """Real-PDF regression tests for generated and cross-size spaces (#11749)."""

    def test_hebrew_table_page1_preserves_all_generated_rtl_spaces(self):
        pdf = PDF(HEBREW_TABLE_PDF)
        try:
            p1 = pdf.pages[0]
            plain = p1.extract_text()
            laid_out = p1.extract_text(layout=True)

            assert len(plain.split()) == 302
            assert len(laid_out.split()) == 302
            # Plain text keeps the word engine's logical order; layout text
            # runs the visual-to-logical BiDi pass over the char map, which
            # leaves this footnote marker's brackets reversed.
            assert "סך כל ההוצאה לצריכה סופית לנפש(2)" in plain
            assert "סך כל ההוצאה לצריכה סופית לנפש)2(" in laid_out
            for text in (plain, laid_out):
                assert "סך הכל" in text
                assert "תוצר מקומי גולמי" in text
                assert "בתי מגורים: סך הכל" in text
                assert "סךהכל" not in text
                assert "תוצרמקומיגולמי" not in text
        finally:
            pdf.close()

    def test_vol52_heading_keeps_space_between_larger_and_smaller_words(self):
        pdf = PDF(VOL52_PDF)
        try:
            for page_idx in (1, 2):
                page = pdf.pages[page_idx]
                for layout in (False, True):
                    text = page.extract_text(layout=layout)
                    assert "WER Sri Lanka" in " ".join(text.split())
                    assert "WERSri" not in text
        finally:
            pdf.close()

    def test_multi_column_pdfs_do_not_split_words_from_wide_gap_spaces(self):
        pdf_2020 = PDF(SERBIAN_2020_PDF)
        try:
            text_2020 = pdf_2020.pages[0].extract_text()
            assert "ДАН ГРАДА" in text_2020
            assert "ГРА ДА" not in text_2020
        finally:
            pdf_2020.close()

        pdf_2019 = PDF(STATS_2019_PDF)
        try:
            text_2019 = pdf_2019.pages[0].extract_text()
            assert "SEXUAL" in text_2019
            assert "SE X UAL" not in text_2019
        finally:
            pdf_2019.close()
