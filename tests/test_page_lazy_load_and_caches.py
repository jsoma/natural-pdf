"""Lazy page parsing, per-call exclusion evaluation and reading-order caching."""

from pathlib import Path

import pytest

import natural_pdf as npdf
from natural_pdf.core.element_manager import ElementManager
from natural_pdf.elements.element_collection import ElementCollection
from natural_pdf.elements.text import TextElement

PRACTICE = Path(__file__).resolve().parent.parent / "pdfs" / "01-practice.pdf"


@pytest.fixture
def load_counter(monkeypatch):
    calls = {"count": 0}
    real = ElementManager._populate_store

    def counting(self):
        calls["count"] += 1
        return real(self)

    monkeypatch.setattr(ElementManager, "_populate_store", counting)
    return calls


def test_geometry_and_render_do_not_parse_text(load_counter):
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        assert page.width > 0 and page.height > 0
        assert page.number == 1
        repr(page)
        image = page.render(resolution=36)
        assert image.size[0] > 0
        assert load_counter["count"] == 0
    finally:
        pdf.close()


def test_elements_load_on_first_find_all(load_counter):
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        assert load_counter["count"] == 0
        words = page.find_all("text")
        assert len(words) > 0
        assert load_counter["count"] == 1
        page.find_all("rect")
        page.extract_text()
        assert load_counter["count"] == 1
    finally:
        pdf.close()


def test_lazy_page_text_matches_eagerly_loaded_page():
    lazy_pdf = npdf.PDF(str(PRACTICE))
    eager_pdf = npdf.PDF(str(PRACTICE))
    try:
        lazy = lazy_pdf.pages[0]
        eager = eager_pdf.pages[0]
        eager.ensure_elements_loaded()
        assert lazy.extract_text() == eager.extract_text()
        assert [(w.text, w.bbox) for w in lazy.words] == [(w.text, w.bbox) for w in eager.words]
    finally:
        lazy_pdf.close()
        eager_pdf.close()


def test_callable_exclusion_runs_once_per_top_level_call():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        calls = {"count": 0}

        def numbers(p):
            calls["count"] += 1
            return p.find_all(r'text:regex("^\d+$")')

        page.add_exclusion(numbers)
        page.extract_text()
        assert calls["count"] == 1
        page.extract_text()
        assert calls["count"] == 2

        calls["count"] = 0
        page.extract_table()
        assert calls["count"] == 1
    finally:
        pdf.close()


def test_exclusion_prefilter_matches_exact_check():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        words = list(page.words)
        top_band = page.region(top=0, bottom=page.height / 3)
        page.add_exclusion(top_band)
        page.add_exclusion(lambda p: p.find_all(r'text:regex("^\d+$")'))
        regions = page._get_exclusion_regions()
        expected = [w for w in words if not any(r._is_element_in_region(w) for r in regions)]
        assert page._filter_elements_by_exclusions(words) == expected
        assert 0 < len(expected) < len(words)
    finally:
        pdf.close()


def _reference_next(element, prev=False):
    ordered = sorted(
        element.page.get_elements(apply_exclusions=True),
        key=lambda e: (getattr(e, "top", 0), getattr(e, "x0", 0), id(e)),
    )
    idx = next(i for i, e in enumerate(ordered) if e is element)
    if prev:
        return ordered[idx - 1] if idx > 0 else None
    return ordered[idx + 1] if idx + 1 < len(ordered) else None


def test_next_and_prev_follow_added_and_removed_elements():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        words = list(page.words)
        first = words[0]
        for word in words[:10]:
            assert word.next() is _reference_next(word)
            assert word.prev() is _reference_next(word, prev=True)

        # Insert a word directly after ``first`` in reading order.
        x0 = first.x0 + 0.001
        added = TextElement(
            {
                "text": "INSERTED",
                "x0": x0,
                "x1": x0 + 5,
                "top": first.top,
                "bottom": first.bottom,
                "source": "manual",
            },
            page,
        )
        assert page.add_element(added, "words")
        assert first.next() is _reference_next(first)
        assert added.next() is _reference_next(added)
        assert added.prev() is _reference_next(added, prev=True)
        assert added in (first.next(), first.next().next())

        assert page.remove_element(added, "words")
        assert added.next() is None
        assert first.next() is _reference_next(first)
    finally:
        pdf.close()


def test_next_respects_exclusions_after_cache_is_warm():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        words = list(page.words)
        target = words[3]
        assert target.next() is _reference_next(target)
        page.add_exclusion(page.region(top=0, bottom=target.bottom + 1))
        assert target.next() is None
        later = words[-1]
        assert later.prev() is _reference_next(later, prev=True)
    finally:
        pdf.close()


def _counting_number_exclusion(calls):
    def numbers(p):
        calls["count"] += 1
        return p.find_all(r'text:regex("^\d+$")')

    return numbers


def test_region_and_collection_extracts_run_callable_once_per_page():
    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        calls = {"count": 0}
        page.add_exclusion(_counting_number_exclusion(calls))
        region = page.region(top=0, bottom=page.height / 2)

        region.extract_text()
        assert calls["count"] == 1

        calls["count"] = 0
        region.extract_table()
        assert calls["count"] == 1

        calls["count"] = 0
        halves = ElementCollection(
            [region, page.region(top=page.height / 2, bottom=page.height)]
        )
        halves.extract_text()
        assert calls["count"] == 1

        # Each top-level call re-runs the callable.
        calls["count"] = 0
        region.extract_text()
        region.extract_text()
        assert calls["count"] == 2
    finally:
        pdf.close()


def test_guides_extract_table_runs_callable_once_per_page():
    from natural_pdf.guides import Guides

    pdf = npdf.PDF(str(Path(__file__).resolve().parent.parent / "pdfs" / "24480polcompleted.pdf"))
    try:
        pages = pdf.pages[4:6]
        calls = {"count": 0}
        pdf.add_exclusion(_counting_number_exclusion(calls))
        guide = Guides(pages[0])
        guide.vertical.from_content(["Number", "Location", "Main Officer"], outer="last")
        guide.horizontal.from_content(pages[0].find_all("text:starts-with(NF-)"))

        calls["count"] = 0
        guide.extract_table()
        assert calls["count"] == 1

        guide.horizontal.data = []
        guide.horizontal.from_content(lambda p: p.find_all("text:starts-with(NF-)"))
        calls["count"] = 0
        guide.extract_table(pages)
        # One run per page for table extraction, plus the per-page guide
        # detection queries (a find_all per page).
        assert calls["count"] == 2 * len(pages)
    finally:
        pdf.close()
