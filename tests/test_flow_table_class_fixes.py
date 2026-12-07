"""Multi-page tables: mixed header repeats, empty pages, and pdf.extract_tables(merge_across_pages=True)."""

import warnings
from unittest.mock import Mock

import pytest

from natural_pdf import PDF
from natural_pdf.flows.region import FlowRegion
from natural_pdf.services.table_service import TableService
from natural_pdf.tables import TableResult


def _flow_region(pages):
    segments = []
    for rows in pages:
        seg = Mock()
        if rows:
            seg.extract_table.return_value = TableResult(rows)
        else:

            def empty(*_a, **_k):
                warnings.warn("No table found.", UserWarning)
                return TableResult([])

            seg.extract_table.side_effect = empty
        segments.append(seg)
    fr = FlowRegion(flow=Mock(), constituent_regions=segments, source_flow_element=None)
    fr.services = Mock()
    fr.services.table = TableService(context=Mock())
    return fr


MIXED = [
    [["Name", "Age"], ["Alice", "25"]],
    [["Name", "Age"], ["Bob", "30"]],
    [["Charlie", "35"], ["David", "40"]],
]


def test_merge_headers_true_keeps_first_row_of_pages_without_a_header():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = list(_flow_region(MIXED).extract_table(merge_headers=True))
    assert rows == [
        ["Name", "Age"],
        ["Alice", "25"],
        ["Bob", "30"],
        ["Charlie", "35"],
        ["David", "40"],
    ]


def test_inconsistent_header_error_names_the_options():
    with pytest.raises(ValueError, match="merge_headers=True") as exc:
        _flow_region(MIXED).extract_table()
    assert "merge_headers=False" in str(exc.value)


def test_empty_pages_in_a_flow_do_not_warn_once_per_page():
    pages = [[["A", "B"], ["1", "2"]]] + [[]] * 5 + [[["3", "4"]]]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rows = list(_flow_region(pages).extract_table(merge_headers=False))
    assert rows == [["A", "B"], ["1", "2"], ["3", "4"]]
    assert not [x for x in w if "No table found" in str(x.message)]


def test_flow_with_no_table_anywhere_warns_once():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rows = list(_flow_region([[]] * 4).extract_table())
    assert rows == []
    assert len([x for x in w if "No table found" in str(x.message)]) == 1


def test_pdf_extract_tables_merge_across_pages_returns_one_flow_table():
    pdf = PDF("pdfs/multipage-table-african-recipes.pdf")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            merged = pdf.extract_tables(merge_across_pages=True)
            flow = pdf.pages.to_flow().extract_table(merge_headers=True)
        assert len(merged) == 1
        assert list(merged[0]) == list(flow)
        assert len(merged[0]) > max(len(t) for t in pdf.extract_tables())
    finally:
        pdf.close()
