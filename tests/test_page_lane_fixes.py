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


def test_lazy_load_and_add_region_on_unloaded_page_do_not_deadlock():
    """``page.words`` and ``add_element(region)`` race on an unloaded page.

    Thread A starts the deferred load and pauses just before taking the
    element-store transaction; thread B then takes that transaction in
    ``add_element`` and needs the load itself. Both must finish.
    """

    import contextlib
    import threading

    pdf = npdf.PDF(str(PRACTICE))
    try:
        page = pdf.pages[0]
        store = page._element_mgr._store
        real_transaction = store.transaction
        a_waiting = threading.Event()
        b_holds_store = threading.Event()
        first_call = {"A": True, "B": True}

        @contextlib.contextmanager
        def paced_transaction():
            name = threading.current_thread().name
            if name == "A" and first_call["A"]:
                first_call["A"] = False
                a_waiting.set()
                b_holds_store.wait(timeout=5)
                with real_transaction():
                    yield
                return
            if name == "B" and first_call["B"]:
                first_call["B"] = False
                with real_transaction():
                    b_holds_store.set()
                    yield
                return
            with real_transaction():
                yield

        store.transaction = paced_transaction
        region = page.region(top=0, bottom=50)
        results = {}

        def read_words():
            results["words"] = len(page.words)

        def add_region():
            a_waiting.wait(timeout=5)
            results["added"] = page.add_element(region, "regions")

        threads = [
            threading.Thread(target=read_words, name="A", daemon=True),
            threading.Thread(target=add_region, name="B", daemon=True),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        assert not any(thread.is_alive() for thread in threads), "threads deadlocked"
        assert results["words"] > 0
        assert results["added"] is True
        assert any(r is region for r in page.get_elements_by_type("regions"))
    finally:
        # A deadlocked daemon thread must not hold up close().
        if not any(t.is_alive() for t in threading.enumerate() if t.name in ("A", "B")):
            pdf.close()
