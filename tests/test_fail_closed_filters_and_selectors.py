"""Regression tests for correctness-sensitive filters and selectors."""

from __future__ import annotations

from typing import Any

import pytest

from natural_pdf.elements.region import Region
from natural_pdf.exceptions import (
    ContentFilterError,
    ExclusionError,
    SelectorParseError,
)


def _public_text_hosts(page: Any) -> list[Any]:
    """Return representative Page, Region, and TextElement extraction hosts."""
    return [
        page,
        Region(page, (0, 0, page.width, page.height)),
        page.words[0],
    ]


def test_public_content_filters_raise_for_invalid_regex(practice_pdf):
    page = practice_pdf.pages[0]

    for host in _public_text_hosts(page):
        with pytest.raises(ContentFilterError, match="Invalid content_filter") as caught:
            host.extract_text(content_filter="[")

        assert isinstance(caught.value.__cause__, Exception)


def test_empty_text_hosts_still_validate_content_filter(needs_ocr_pdf_fresh):
    page = needs_ocr_pdf_fresh.pages[0]
    assert not page.words
    empty_region = Region(page, (0, 0, 1, 1))

    for host in (page, empty_region, page.find_all("text")):
        with pytest.raises(ContentFilterError, match="Invalid content_filter"):
            host.extract_text(content_filter="[")


def test_public_content_filters_raise_for_failing_callable(practice_pdf):
    page = practice_pdf.pages[0]

    def broken_filter(_character: str) -> bool:
        raise LookupError("filter configuration is missing")

    for host in _public_text_hosts(page):
        with pytest.raises(ContentFilterError, match="callable failed") as caught:
            host.extract_text(content_filter=broken_filter)

        assert isinstance(caught.value.__cause__, LookupError)


def test_region_content_filter_errors_are_not_data_dependent(practice_pdf):
    page = practice_pdf.pages[0]
    region = Region(page, (0, 0, page.width, page.height))

    with pytest.raises(ContentFilterError, match="Invalid content_filter"):
        region.extract_text(content_filter="[")


def test_region_alt_text_applies_content_filter(practice_pdf):
    page = practice_pdf.pages[0]
    region = Region(page, (0, 0, 10, 10))
    region.alt_text = "account 1234"

    assert region.extract_text(content_filter=r"\d") == "account"

    with pytest.raises(ContentFilterError, match="Invalid content_filter"):
        region.extract_text(content_filter="[")


def test_page_alt_text_only_applies_content_filter(needs_ocr_pdf_fresh):
    page = needs_ocr_pdf_fresh.pages[0]
    assert not page.words

    region = page.create_region(10, 10, 100, 30)
    region.alt_text = "account 1234"
    page.add_region(region, source="user")

    filtered = page.extract_text(content_filter=r"\d")
    assert filtered == "account"
    assert "1234" not in filtered


@pytest.mark.parametrize("method_name", ["get_children", "get_descendants"])
def test_region_hierarchy_methods_raise_for_malformed_selector(practice_pdf, method_name):
    page = practice_pdf.pages[0]
    region = Region(page, (0, 0, page.width, page.height))

    with pytest.raises(SelectorParseError, match="region selector") as caught:
        getattr(region, method_name)("text[")

    assert isinstance(caught.value.__cause__, ValueError)


def test_raising_exclusion_callable_is_skipped_with_one_warning(practice_pdf_fresh):
    pdf = practice_pdf_fresh
    page = pdf.pages[0]
    expected = page.extract_text()

    # The pattern from class: [-1] on a page where nothing matches.
    pdf.add_exclusion(
        lambda p: p.find_all("line:horizontal[width=99]")[-1].below(),
        label="below last thick line",
    )

    with pytest.warns(UserWarning, match="below last thick line.*page 1.*IndexError") as caught:
        assert page.extract_text() == expected
        page.find_all("text")
        page.find_all("rect")
    assert len([w for w in caught if "below last thick line" in str(w.message)]) == 1
    assert page._computing_exclusions is False


@pytest.mark.parametrize(
    "result",
    [object(), [object()]],
    ids=["unsupported-value", "partially-unconvertible-iterable"],
)
def test_invalid_exclusion_callable_result_aborts_extraction(practice_pdf_fresh, result):
    page = practice_pdf_fresh.pages[0]
    page.add_exclusion(lambda _page: result, label="confidential area")

    with pytest.raises(ExclusionError, match="unsupported|Unable to convert"):
        page.extract_text()


def test_exclusion_callable_none_remains_an_explicit_noop(practice_pdf_fresh):
    page = practice_pdf_fresh.pages[0]
    expected = page.extract_text()
    page.add_exclusion(lambda _page: None, label="optional area")

    assert page.extract_text() == expected


def test_exclusion_expansion_failure_aborts_extraction(practice_pdf_fresh):
    page = practice_pdf_fresh.pages[0]
    element = page.words[0]

    def broken_expand():
        raise RuntimeError("cannot determine boundary")

    element.expand = broken_expand
    page._exclusions.append((element, "confidential word", "region"))

    with pytest.raises(ExclusionError, match="confidential word") as caught:
        page.extract_text()

    assert isinstance(caught.value.__cause__, RuntimeError)


def test_malformed_relational_reference_selector_raises(practice_pdf_fresh):
    page = practice_pdf_fresh.pages[0]

    with pytest.raises(SelectorParseError, match="relational reference") as caught:
        page.find_all("text:above(text[)")

    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("selector", ["text:nth(foo)", "text:slice(foo)", "text:limit(foo)"])
def test_invalid_collection_pseudo_arguments_do_not_broaden_results(practice_pdf_fresh, selector):
    page = practice_pdf_fresh.pages[0]

    with pytest.raises(ValueError, match="requires"):
        page.find_all(selector)


def test_failing_exclusion_still_applies_on_other_pages():
    from natural_pdf import PDF

    pdf = PDF("pdfs/multipage-table-african-recipes.pdf")
    try:
        first, second = pdf.pages[0], pdf.pages[1]
        second_before = len(second.find_all("text"))

        def top_half_after_page_one(page):
            if page.index == 0:
                return page.find_all("line:horizontal[width=99]")[-1].below()
            return page.region(top=0, bottom=page.height / 2)

        pdf.add_exclusion(top_half_after_page_one, label="top half")

        with pytest.warns(UserWarning, match="top half.*page 1"):
            assert len(first.find_all("text")) > 0
        second_after = len(second.find_all("text"))
        assert 0 < second_after < second_before
    finally:
        pdf.close()


def test_exclusion_error_raised_by_the_callable_is_skipped_too(practice_pdf_fresh):
    page = practice_pdf_fresh.pages[0]
    expected = page.extract_text()

    def callback(_page):
        raise ExclusionError("no matching boundary")

    practice_pdf_fresh.add_exclusion(callback, label="boundary")

    with pytest.warns(UserWarning, match="boundary.*ExclusionError"):
        assert page.extract_text() == expected
