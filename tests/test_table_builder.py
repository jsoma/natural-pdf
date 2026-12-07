"""Focused tests for page.table_builder() and region.table_builder() (Milestone 1)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from natural_pdf import PDF
from natural_pdf.guides import Guides
from natural_pdf.widgets import TableBuilder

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
