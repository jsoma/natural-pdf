"""Focused tests for page.table_builder() and region.table_builder() (Milestone 1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from natural_pdf import PDF
from natural_pdf.guides import Guides
from natural_pdf.widgets import TableBuilder
from natural_pdf.widgets.table_builder import propose_table_guides

PDFS_DIR = Path(__file__).resolve().parent.parent / "pdfs"


def _exec_builder_code(code: str, **namespace):
    ns = dict(namespace)
    exec(code, ns)  # noqa: S102
    return ns


def _assert_code_roundtrip(builder: TableBuilder, **namespace) -> None:
    """Acceptance test: exec(builder.code) returns the exact same rows as the preview."""
    ns = _exec_builder_code(builder.code, **namespace)
    assert "table" in ns
    assert "df" in ns

    exec_rows = [[None if c is None else str(c) for c in row] for row in ns["table"]]
    direct_rows = [
        [None if c is None else str(c) for c in row] for row in builder.extract_table()
    ]
    assert exec_rows == builder.preview_rows
    assert direct_rows == builder.preview_rows

    pd.testing.assert_frame_equal(ns["df"], builder.to_df())


def test_ruled_page_table_builder_initial_proposal_and_roundtrip():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)

        assert isinstance(builder, TableBuilder)
        assert builder.image_uri.startswith("data:image/png;base64,")
        assert builder.bounds == {
            "x0": 0.0,
            "top": 0.0,
            "x1": round(page.width, 1),
            "bottom": round(page.height, 1),
        }
        assert len(builder.words) > 0
        assert len(builder.verticals) == 5
        assert len(builder.horizontals) >= 6
        assert builder.preview_rows[0] == ["RECIPE", "INGREDIENTS", "CATEGORY", "DESCRIPTION"]
        assert isinstance(builder.guides, Guides)
        assert list(builder.guides.vertical) == builder.verticals
        assert list(builder.guides.horizontal) == builder.horizontals

        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_borderless_page_table_builder_initial_proposal_and_roundtrip():
    pdf = PDF(str(PDFS_DIR / "guides-expenses-sample.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)

        assert len(builder.verticals) >= 8
        assert len(builder.horizontals) >= 10
        assert len(builder.preview_rows) >= 10
        assert len(builder.preview_rows[0]) == len(builder.verticals) - 1
        assert sum(builder.crossing_counts) == 0

        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_add_move_delete_and_reset_lines_reextract_and_roundtrip():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)

        orig_v = list(builder.verticals)
        orig_h = list(builder.horizontals)
        orig_rows = [list(r) for r in builder.preview_rows]
        orig_cols = len(orig_rows[0])

        # Add a vertical line cutting through the INGREDIENTS column
        builder.add_vertical(240.0)
        assert len(builder.verticals) == len(orig_v) + 1
        assert 240.0 in builder.verticals
        assert len(builder.preview_rows[0]) == orig_cols + 1
        assert sum(builder.crossing_counts) > 0
        _assert_code_roundtrip(builder, page=page)

        # Move that vertical line to a new position
        added_idx = builder.verticals.index(240.0)
        builder.move_vertical(added_idx, 255.4)
        assert 255.4 in builder.verticals
        assert 240.0 not in builder.verticals
        _assert_code_roundtrip(builder, page=page)

        # Delete the added vertical line -> restores original column count
        moved_idx = builder.verticals.index(255.4)
        builder.remove_vertical(moved_idx)
        assert builder.verticals == orig_v
        assert len(builder.preview_rows[0]) == orig_cols
        _assert_code_roundtrip(builder, page=page)

        # Add and delete a horizontal line
        builder.add_horizontal(180.0)
        assert len(builder.horizontals) == len(orig_h) + 1
        assert len(builder.preview_rows) == len(orig_rows) + 1
        _assert_code_roundtrip(builder, page=page)

        h_idx = builder.horizontals.index(180.0)
        builder.move_horizontal(h_idx, 195.0)
        assert 195.0 in builder.horizontals
        _assert_code_roundtrip(builder, page=page)

        builder.remove_horizontal(builder.horizontals.index(195.0))
        assert builder.horizontals == orig_h

        # Mutate both axes, then reset() restores initial state
        builder.set_verticals([72.0, 297.8, 540.0])
        builder.set_horizontals([72.7, 97.4, 241.2])
        assert len(builder.preview_rows) == 2
        assert len(builder.preview_rows[0]) == 2
        _assert_code_roundtrip(builder, page=page)

        builder.reset()
        assert builder.verticals == orig_v
        assert builder.horizontals == orig_h
        assert builder.preview_rows == orig_rows
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_region_table_builder_bounds_and_roundtrip():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        region = page.region(left=65, top=65, right=545, bottom=400)
        builder = region.table_builder(resolution=72)

        assert builder.bounds == {"x0": 65.0, "top": 65.0, "x1": 545.0, "bottom": 400.0}
        assert all(65.0 <= v <= 545.0 for v in builder.verticals)
        assert all(65.0 <= h <= 400.0 for h in builder.horizontals)
        assert "region.guides(" in builder.code
        assert builder.preview_rows[0] == ["RECIPE", "INGREDIENTS", "CATEGORY", "DESCRIPTION"]

        _assert_code_roundtrip(builder, region=region)

        # Custom target_name flows cleanly into generated code
        named = region.table_builder(resolution=72, target_name="my_area")
        assert "my_area.guides(" in named.code
        _assert_code_roundtrip(named, my_area=region)
    finally:
        pdf.close()


def test_header_mode_and_sparse_line_edge_cases():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)

        # header_mode = "none" propagates to code and to_df()
        builder.header_mode = "none"
        assert "table.to_df(header=None)" in builder.code
        _assert_code_roundtrip(builder, page=page)

        # Single vertical line with multiple horizontals uses outer boundaries
        builder.set_verticals([297.8])
        assert "include_outer_boundaries=True" in builder.code
        assert len(builder.preview_rows) > 0
        assert len(builder.preview_rows[0]) == 2
        _assert_code_roundtrip(builder, page=page)

        # Verticals only (0 horizontals)
        builder.set_verticals([72.0, 180.5, 297.8, 389.0, 540.0])
        builder.set_horizontals([])
        assert "horizontals=" not in builder.code
        _assert_code_roundtrip(builder, page=page)

        # Empty lines (0 verticals, 0 horizontals) -> graceful empty result
        builder.set_verticals([])
        builder.set_horizontals([])
        assert builder.preview_rows == []
        assert builder.to_df().empty
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_coordinate_normalization_clamping_and_deduplication():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(
            resolution=72,
            verticals=[540.04, -10.0, 180.51, 180.52, 9999.0],
            horizontals=[241.2, 72.7, 97.4],
        )
        assert builder.verticals == [0.0, 180.5, 540.0, round(page.width, 1)]
        assert builder.horizontals == [72.7, 97.4, 241.2]
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_widget_frontend_assets_loaded():
    assert isinstance(TableBuilder._esm, str) and len(TableBuilder._esm) > 0
    assert isinstance(TableBuilder._css, str) and len(TableBuilder._css) > 0
    assert "render" in TableBuilder._esm
    assert ".npdf-tb" in TableBuilder._css


def test_multipage_table_encloses_bottom_row():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)
        first_col = [row[0] for row in builder.preview_rows if row]
        assert "MOI MOI" in first_col
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_additional_sparse_and_single_axis_combinations():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72)

        # Horizontals only (0 verticals, >= 2 horizontals)
        builder.set_verticals([])
        builder.set_horizontals([72.7, 97.4, 241.2, 334.1])
        assert "verticals=" not in builder.code
        assert "horizontals=" in builder.code
        _assert_code_roundtrip(builder, page=page)

        # Multiple verticals + single horizontal (include_outer_boundaries=True)
        builder.set_verticals([72.0, 180.5, 292.6, 389.0, 540.0])
        builder.set_horizontals([241.2])
        assert "include_outer_boundaries=True" in builder.code
        _assert_code_roundtrip(builder, page=page)

        # Single vertical + single horizontal (1, 1) -> 2x2 grid via outer boundaries
        builder.set_verticals([292.6])
        builder.set_horizontals([241.2])
        assert "include_outer_boundaries=True" in builder.code
        assert len(builder.preview_rows) == 2
        assert len(builder.preview_rows[0]) == 2
        _assert_code_roundtrip(builder, page=page)

        # Degenerate (1, 0) and (0, 1) -> empty TableResult and matching exec
        builder.set_verticals([292.6])
        builder.set_horizontals([])
        assert builder.preview_rows == []
        _assert_code_roundtrip(builder, page=page)

        builder.set_verticals([])
        builder.set_horizontals([241.2])
        assert builder.preview_rows == []
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_region_sparse_and_init_header_none():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        region = page.region(left=65, top=65, right=545, bottom=400)
        builder = region.table_builder(resolution=72, header_mode="none")
        assert builder.header_mode == "none"
        assert "table.to_df(header=None)" in builder.code
        _assert_code_roundtrip(builder, region=region)

        # Single vertical line on region -> include_outer_boundaries=True
        builder.set_verticals([292.6])
        assert "region.guides(" in builder.code
        assert "include_outer_boundaries=True" in builder.code
        _assert_code_roundtrip(builder, region=region)

        # Verticals only on region
        builder.set_verticals([72.0, 180.5, 292.6, 389.0, 540.0])
        builder.set_horizontals([])
        assert "horizontals=" not in builder.code
        _assert_code_roundtrip(builder, region=region)
    finally:
        pdf.close()


def test_target_name_validation_and_leading_blank_row_offset():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        for bad_name in ("page\nimport os", "class", "page.def", "for.item", "None"):
            with pytest.raises(ValueError, match="Invalid target_name"):
                page.table_builder(resolution=72, target_name=bad_name)

        # Valid dotted attribute name compiles cleanly
        dotted = page.table_builder(resolution=72, target_name="doc.first_page")
        compile(dotted.code, "builder", "exec")

        # Place two empty horizontal bands in top margin above the table
        builder = page.table_builder(
            resolution=72,
            verticals=[72.0, 180.5, 292.6, 389.0, 540.0],
            horizontals=[10.0, 30.0, 50.0, 72.7, 97.4, 241.2],
        )
        assert builder.preview_row_offset == 3
        _assert_code_roundtrip(builder, page=page)
    finally:
        pdf.close()


def test_propose_ignores_full_page_rect_and_booktabs_frame():
    class _FakeRawPage:
        lines = [
            {"x0": 50.0, "x1": 550.0, "top": 100.0, "bottom": 100.0},
            {"x0": 50.0, "x1": 550.0, "top": 120.0, "bottom": 120.0},
            {"x0": 50.0, "x1": 550.0, "top": 300.0, "bottom": 300.0},
        ]
        rects = [
            {"x0": 0.0, "x1": 600.0, "top": 0.0, "bottom": 800.0},
        ]

    class _FakePage:
        width = 600.0
        height = 800.0
        _page = _FakeRawPage()

    # 8 body lines inside a 3-rule booktabs table + full-page background rect
    words = []
    for row_idx in range(8):
        y = 104.0 + row_idx * 22.0
        words.append({"text": f"Name{row_idx}", "x0": 60.0, "x1": 140.0, "top": y, "bottom": y + 10.0})
        words.append({"text": f"Val{row_idx}", "x0": 260.0, "x1": 320.0, "top": y, "bottom": y + 10.0})

    bounds = {"x0": 0.0, "top": 0.0, "x1": 600.0, "bottom": 800.0}
    vs, hs = propose_table_guides(_FakePage(), bounds=bounds, words=words)
    # Full-page background rect must not add x=0/x=600 or collapse 8 lines into 2 rows
    assert 0.0 not in vs
    assert 600.0 not in vs
    assert len(vs) == 3  # left, gutter cut, right
    assert len(hs) == 9  # 8 text rows -> 9 horizontal boundaries


def test_fallback_html_escaping_and_header_mode():
    pdf = PDF(str(PDFS_DIR / "multipage-table.pdf"))
    try:
        page = pdf.pages[0]
        builder = page.table_builder(resolution=72, header_mode="none")
        builder.preview_rows = [["<script>alert(1)</script>", "safe"]]
        rendered = builder._render_fallback_html()
        assert "<script>" not in rendered
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
        assert "<thead>" not in rendered
    finally:
        pdf.close()

