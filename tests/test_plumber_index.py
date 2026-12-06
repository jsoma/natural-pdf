"""The indexed table helpers must return exactly what pdfplumber returns."""

import pdfplumber
import pytest
from pdfplumber.table import TableFinder

from natural_pdf.tables.utils import plumber_index

SETTINGS = [
    {},
    {"vertical_strategy": "text", "horizontal_strategy": "text"},
    {"vertical_strategy": "lines", "horizontal_strategy": "text"},
    {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "text_x_tolerance": 1,
        "text_y_tolerance": 1,
    },
    {
        "vertical_strategy": "explicit",
        "horizontal_strategy": "text",
        "explicit_vertical_lines": [60, 150, 300, 450, 560],
    },
]

PAGES = [
    ("pdfs/01-practice.pdf", 0),
    ("pdfs/multi-page-table.pdf", 0),
    ("pdfs/guides-ruled-sample.pdf", 0),
    ("pdfs/hebrew-table.pdf", 0),
]


@pytest.mark.parametrize("path,page_index", PAGES)
@pytest.mark.parametrize("settings", SETTINGS)
def test_indexed_extraction_matches_pdfplumber(path, page_index, settings):
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[page_index]
        cropped = page.crop((10, 10, page.width - 10, page.height - 10))
        for target in (page, cropped):
            expected_cells = TableFinder(target, settings).cells
            assert plumber_index.IndexedTableFinder(target, settings).cells == expected_cells
            assert [t.cells for t in plumber_index.find_tables(target, settings)] == [
                t.cells for t in target.find_tables(settings)
            ]
            assert plumber_index.extract_tables(target, settings) == target.extract_tables(
                settings
            )
