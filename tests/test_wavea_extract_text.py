from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from pdfplumber.utils.geometry import get_bbox_overlap, merge_bboxes

from natural_pdf import PDF
from natural_pdf.elements.region import Region
from natural_pdf.elements.text import TextElement
from natural_pdf.exceptions import TextExtractionError
from natural_pdf.text.contracts import SpatialTextInput
from natural_pdf.text.operations import (
    apply_bidi_processing,
    filter_chars_spatially,
    word_elements_to_textmap_char_dicts,
)
from natural_pdf.text.pipeline import extract_spatial_text


def _brute_force_filter_chars_spatially(
    char_dicts: List[Dict[str, Any]],
    exclusion_regions: List[Any],
    target_region: Any = None,
) -> List[Dict[str, Any]]:
    if not char_dicts:
        return []
    filtered = char_dicts
    if target_region is not None:
        tb = target_region.bbox
        is_poly = target_region.has_polygon
        out = []
        for c in filtered:
            if not all(k in c for k in ("x0", "top", "x1", "bottom")):
                continue
            cb = (c["x0"], c["top"], c["x1"], c["bottom"])
            if get_bbox_overlap(cb, tb) is None:
                continue
            cx = (c["x0"] + c["x1"]) / 2
            cy = (c["top"] + c["bottom"]) / 2
            if is_poly:
                if target_region.is_point_inside(cx, cy):
                    out.append(c)
            elif tb[0] <= cx < tb[2] and tb[1] <= cy < tb[3]:
                out.append(c)
        filtered = out
        if not filtered:
            return []
    if exclusion_regions:
        out = []
        union_bbox = merge_bboxes(excl.bbox for excl in exclusion_regions)
        for c in filtered:
            if not all(k in c for k in ("x0", "top", "x1", "bottom")):
                continue
            cb = (c["x0"], c["top"], c["x1"], c["bottom"])
            if get_bbox_overlap(cb, union_bbox) is None:
                out.append(c)
                continue
            cx = (c["x0"] + c["x1"]) / 2
            cy = (c["top"] + c["bottom"]) / 2
            excluded = False
            for excl in exclusion_regions:
                if get_bbox_overlap(cb, excl.bbox) is not None and excl.is_point_inside(cx, cy):
                    excluded = True
                    break
            if not excluded:
                out.append(c)
        filtered = out
    return filtered


@pytest.fixture
def practice_pdf():
    pdf = PDF("pdfs/01-practice.pdf")
    yield pdf
    pdf.close()


# ---------------------------------------------------------------------------
# #11860: filter_chars_spatially row-bucket prefilter
# ---------------------------------------------------------------------------


def test_filter_chars_spatially_row_buckets_match_brute_force(practice_pdf):
    page = practice_pdf.pages[0]

    # Build synthetic chars including negative coords, edge-touching, zero-area,
    # zero-width on edge, and missing-geometry entries.
    chars: List[Dict[str, Any]] = []
    for y in range(-40, 820, 7):
        for x in range(-20, 600, 19):
            chars.append({"text": "a", "x0": float(x), "top": float(y), "x1": x + 6.0, "bottom": y + 8.0})
    # Edge-touching, zero-area point, zero-width line, missing key
    chars.extend(
        [
            {"text": "pt", "x0": 50.0, "top": 50.0, "x1": 50.0, "bottom": 50.0},
            {"text": "zw", "x0": 40.0, "top": 40.0, "x1": 40.0, "bottom": 50.0},
            {"text": "edge", "x0": 95.0, "top": 40.0, "x1": 105.0, "bottom": 50.0},
            {"text": "bad", "x0": 10.0, "top": 10.0},
        ]
    )

    # 350+ exclusions: row-level, multi-bucket tall, negative coords, huge >256-bucket tall,
    # degenerate inverted bbox, plus polygon exclusion.
    exclusions: List[Any] = []
    for i in range(340):
        ey = -35.0 + (i * 2.5)
        ex = -15.0 + ((i * 37) % 540)
        exclusions.append(Region(page, (ex, ey, ex + 25.0, ey + 11.0)))
    # Multi-bucket tall exclusion spanning ~120pt
    exclusions.append(Region(page, (100.0, 100.0, 130.0, 220.0)))
    # Very tall (>256 buckets = >5120pt) exclusion exercising wide_rect_exclusions
    exclusions.append(Region(page, (500.0, -2000.0, 520.0, 4000.0)))
    # Negative-coord exclusion
    exclusions.append(Region(page, (-25.0, -45.0, 10.0, -10.0)))
    # Degenerate inverted exclusion
    exclusions.append(Region(page, (200.0, 200.0, 190.0, 210.0)))

    # 1. Pure rectangular exclusions (row-bucket path)
    got = filter_chars_spatially(chars, exclusions)
    expected = _brute_force_filter_chars_spatially(chars, exclusions)
    assert got == expected

    # 2. With target region (rectangular) + exclusions
    target_rect = Region(page, (-10.0, -20.0, 450.0, 600.0))
    got_t = filter_chars_spatially(chars, exclusions, target_region=target_rect)
    exp_t = _brute_force_filter_chars_spatially(chars, exclusions, target_region=target_rect)
    assert got_t == exp_t

    # 3. Mixed rectangular + polygon exclusion + polygon target region
    poly_excl = Region(
        page,
        (200.0, 200.0, 320.0, 320.0),
        polygon=[(200.0, 200.0), (320.0, 200.0), (260.0, 320.0)],
    )
    poly_target = Region(
        page,
        (0.0, 0.0, 550.0, 700.0),
        polygon=[(0.0, 0.0), (550.0, 0.0), (550.0, 700.0), (100.0, 700.0)],
    )
    mixed = exclusions + [poly_excl]
    got_p = filter_chars_spatially(chars, mixed, target_region=poly_target)
    exp_p = _brute_force_filter_chars_spatially(chars, mixed, target_region=poly_target)
    assert got_p == exp_p

    # 4. Empty exclusions
    assert filter_chars_spatially(chars, [], target_region=target_rect) == _brute_force_filter_chars_spatially(
        chars, [], target_region=target_rect
    )


# ---------------------------------------------------------------------------
# A11: Full-page char filter skip, _expand_word_chars_for_injected_spaces,
#      ASCII BiDi fast path, and SpatialTextInput validation
# ---------------------------------------------------------------------------


def test_full_page_skip_clips_out_of_bounds_chars_on_cropped_pages():
    # multi-page-table.pdf p0 and 2019 Statistics.pdf p0 have glyphs outside page._bounds
    for path in ("pdfs/multi-page-table.pdf", "pdfs/2019 Statistics.pdf", "pdfs/arabic.pdf"):
        pdf = PDF(path)
        try:
            page = pdf.pages[0]
            bx0, btop, bx1, bbot = page._bounds
            full_region = Region(page, page._bounds)
            spatial = full_region._spatial_text_input(apply_exclusions=True, source=page)
            # Every returned char must satisfy target-region containment
            for c in spatial.chars:
                cx = (c["x0"] + c["x1"]) / 2
                cy = (c["top"] + c["bottom"]) / 2
                assert bx0 <= cx < bx1
                assert btop <= cy < bbot
            if path in ("pdfs/multi-page-table.pdf", "pdfs/2019 Statistics.pdf"):
                assert page._element_mgr._all_chars_inside_bounds_bbox is None
        finally:
            pdf.close()


def test_word_engine_marker_skips_expand_scan_but_runs_on_manual_or_edited_words(practice_pdf):
    page = practice_pdf.pages[0]
    words = page.words
    assert words
    assert all(getattr(w, "_from_word_engine", False) for w in words)

    # Native WordEngine words do not invoke _expand_word_chars_for_injected_spaces
    with patch("natural_pdf.text.operations._expand_word_chars_for_injected_spaces") as mock_expand:
        chars = word_elements_to_textmap_char_dicts(words)
        assert chars
        assert mock_expand.call_count == 0

    # Manual TextElement (not from WordEngine) with space in text still gets synthetic space injected
    c1 = {"text": "A", "x0": 10.0, "top": 10.0, "x1": 15.0, "bottom": 20.0, "size": 10.0}
    c2 = {"text": "B", "x0": 16.0, "top": 10.0, "x1": 21.0, "bottom": 20.0, "size": 10.0}
    manual_word = TextElement(
        {
            "text": "A B",
            "x0": 10.0,
            "top": 10.0,
            "x1": 21.0,
            "bottom": 20.0,
            "object_type": "word",
            "_char_dicts": [c1, c2],
        },
        page,
    )
    assert manual_word._from_word_engine is False
    expanded = word_elements_to_textmap_char_dicts([manual_word])
    assert [c["text"] for c in expanded] == ["A", " ", "B"]

    # Editing a WordEngine word clears _from_word_engine
    target = words[0]
    assert target._from_word_engine is True
    target.text = "EDITED WORD"
    assert target._from_word_engine is False


def test_apply_bidi_processing_ascii_fast_path_and_rtl_unchanged():
    with patch("natural_pdf.text.operations.unicodedata.bidirectional") as mock_bidi:
        assert apply_bidi_processing("Hello, ASCII world!\nLine 2 (123)") == (
            "Hello, ASCII world!\nLine 2 (123)"
        )
        assert mock_bidi.call_count == 0

    # Hebrew & Arabic RTL text still runs full BiDi processing
    hebrew_visual = "םולש (123)"
    arabic_visual = "ابحرم"
    assert apply_bidi_processing(hebrew_visual) != hebrew_visual
    assert apply_bidi_processing(arabic_visual) != arabic_visual


def test_spatial_text_input_validation_contracts_preserved():
    with pytest.raises(TypeError, match="must be a mapping"):
        SpatialTextInput(chars=("not-a-dict",), source="test")  # type: ignore[arg-type]

    bad_text = SpatialTextInput(chars=({"text": 123, "top": 0, "x0": 0},), source="test")
    assert bad_text._all_text_str is False
    with pytest.raises(TextExtractionError, match="no string text value"):
        extract_spatial_text(bad_text, layout=False)

    good = SpatialTextInput(chars=({"text": "x", "top": 0, "x0": 0},), source="test")
    assert good._all_text_str is True


def test_filter_chars_spatially_handles_decimal_region_bounds(practice_pdf):
    from decimal import Decimal

    page = practice_pdf.pages[0]
    chars = [
        {"text": "a", "x0": 10.0, "top": 12.0, "x1": 18.0, "bottom": 18.0},
        {"text": "b", "x0": 30.0, "top": 52.0, "x1": 38.0, "bottom": 58.0},
    ]
    target = Region(page, (Decimal("0"), Decimal("0"), Decimal("200"), Decimal("200")))
    # >4 exclusions so the row-bucket prefilter is active
    exclusions = [
        Region(page, (Decimal("0"), Decimal("10"), Decimal("100"), Decimal("20"))),
        Region(page, (Decimal("0"), Decimal("100"), Decimal("100"), Decimal("110"))),
        Region(page, (Decimal("0"), Decimal("120"), Decimal("100"), Decimal("130"))),
        Region(page, (Decimal("0"), Decimal("140"), Decimal("100"), Decimal("150"))),
        Region(page, (Decimal("0"), Decimal("160"), Decimal("100"), Decimal("170"))),
    ]
    kept = filter_chars_spatially(chars, target_region=target, exclusion_regions=exclusions)
    assert [c["text"] for c in kept] == ["b"]

    # Exact Decimal edge semantics (no float rounding): center at Decimal('0.3')
    # must stay included in inclusive exclusion [0, 0.3] and excluded from half-open target [0, 0.3).
    edge_char = {
        "text": "edge",
        "x0": Decimal(".2"),
        "x1": Decimal(".4"),
        "top": Decimal(".1"),
        "bottom": Decimal(".3"),
    }
    excl_edge = Region(page, (Decimal("0"), Decimal("0"), Decimal(".3"), Decimal("1")))
    assert filter_chars_spatially([edge_char], exclusion_regions=[excl_edge]) == []
    # Same check with >4 exclusions (row-bucket path active)
    many_excls = [excl_edge] + [
        Region(page, (Decimal("0"), Decimal(str(100 + i * 20)), Decimal("10"), Decimal(str(110 + i * 20))))
        for i in range(5)
    ]
    assert filter_chars_spatially([edge_char], exclusion_regions=many_excls) == []
    # Half-open target [0, 0.3) excludes center == 0.3, while [0, 0.30000000000000001) includes it
    assert filter_chars_spatially([edge_char], exclusion_regions=[], target_region=excl_edge) == []
    target_just_above = Region(
        page, (Decimal("0"), Decimal("0"), Decimal("0.30000000000000001"), Decimal("1"))
    )
    assert (
        filter_chars_spatially([edge_char], exclusion_regions=[], target_region=target_just_above)
        == [edge_char]
    )


def test_extract_text_result_returns_fresh_textmap_and_observes_alt_text(practice_pdf):
    page = practice_pdf.pages[0]
    first = page.extract_text_result()
    expected_tuples = len(first.segments[0].textmap.tuples)
    assert expected_tuples > 0
    first.segments[0].textmap.tuples.clear()

    second = page.extract_text_result()
    assert len(second.segments[0].textmap.tuples) == expected_tuples

    reg = Region(page, (10, 10, 40, 25))
    reg.alt_text = "ALT_ONE"
    page.add_region(reg, source="test")
    assert "ALT_ONE" in page.extract_text()
    reg.alt_text = "ALT_TWO"
    after_mut = page.extract_text()
    assert "ALT_TWO" in after_mut
    assert "ALT_ONE" not in after_mut
