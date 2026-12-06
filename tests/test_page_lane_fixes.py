"""Exclusion memo versioning, Decimal exclusion bounds, and reads after close()."""

from decimal import Decimal
from pathlib import Path

import pytest

import natural_pdf as npdf
from natural_pdf.elements.region import Region

PDFS = Path(__file__).resolve().parent.parent / "pdfs"
PRACTICE = PDFS / "01-practice.pdf"


@pytest.fixture
def practice_page():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        yield pdf.pages[0]
    finally:
        pdf.close()


def _site_and_date_bands(page):
    # "Site: Durham's Meatpacking ..." sits at top 84-94, "Date: February 3,
    # 1905" at 104-114.
    return page.region(top=80, bottom=97), page.region(top=100, bottom=117)


def _swap_on_first_call(page, swap):
    site, date = _site_and_date_bands(page)
    state = {"calls": 0}

    def exclusion(current_page):
        state["calls"] += 1
        if state["calls"] == 1:
            swap(current_page, date)
        return site

    return exclusion


def _replace_in_place(page, date):
    page._exclusions[0] = (date, None, "region")


def _clear_and_add(page, date):
    # Two cycles: the second fresh list can reuse the first list's freed
    # address, which an id()-based memo key cannot tell apart.
    for _ in range(2):
        page.clear_exclusions()
        page.add_exclusion(date)


@pytest.mark.parametrize("swap", [_replace_in_place, _clear_and_add])
def test_exclusion_changes_inside_one_extract_are_not_served_stale(practice_page, swap):
    page = practice_page
    page.add_exclusion(_swap_on_first_call(page, swap))
    area = page.region(top=0, bottom=150)

    # Words are filtered by the callable's region ("Site" line); the callable
    # then swaps in the "Date" band, which the char-level pass must apply.
    text = area.extract_text()
    assert "Durham" not in text
    assert "February" not in text
    assert "Violation" in text

    # The new exclusion list is what later top-level calls see.
    found = [w.text for w in page.find_all("text")]
    assert "February 3, 1905" not in found
    assert "Site:" in found
    assert "February" not in page.extract_text()


def test_decimal_bounds_region_exclusion(practice_page):
    page = practice_page
    page.add_exclusion(
        Region(page, (Decimal("0"), Decimal("80"), Decimal("612"), Decimal("97")))
    )
    texts = [w.text for w in page.find_all("text")]
    assert "Site:" not in texts
    assert "Date:" in texts
    remaining = page.get_elements()
    assert remaining
    assert all(not (80 <= (e.top + e.bottom) / 2 <= 97) for e in remaining if hasattr(e, "top"))


def test_unloaded_page_after_close_raises_clear_error():
    pdf = npdf.PDF(str(PRACTICE))
    page = pdf.pages[0]
    pdf.close()
    with pytest.raises(RuntimeError, match="never loaded before the parent PDF was closed"):
        page.words
    with pytest.raises(RuntimeError, match="never loaded before the parent PDF was closed"):
        page.extract_text()
    with pytest.raises(RuntimeError, match="never loaded before the parent PDF was closed"):
        page.find_all("text")


def test_page_loaded_before_close_still_reads_after_close():
    pdf = npdf.PDF(str(PRACTICE))
    page = pdf.pages[0]
    words_before = [w.text for w in page.words]
    text_before = page.extract_text()
    pdf.close()
    assert [w.text for w in page.words] == words_before
    assert page.extract_text() == text_before
    assert len(page.find_all("text")) == len(words_before)


def test_pdf_level_exclusion_replaced_in_place_inside_one_extract(practice_page):
    page = practice_page
    pdf = page.pdf
    site, date = _site_and_date_bands(page)
    state = {"calls": 0}

    def exclusion(current_page):
        state["calls"] += 1
        if state["calls"] == 1:
            pdf._exclusions[0] = (lambda p: date, None, "region")
        return site

    pdf.add_exclusion(exclusion)
    text = page.region(top=0, bottom=150).extract_text()
    assert "Durham" not in text
    assert "February" not in text
    assert "Violation" in text
