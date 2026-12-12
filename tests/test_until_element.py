"""until= accepts an element or region found earlier, and wrong types raise instead of matching row 1."""

import pytest

from natural_pdf import PDF


@pytest.fixture
def page():
    pdf = PDF("pdfs/01-practice.pdf")
    yield pdf.pages[0]
    pdf.close()


def test_below_until_element_stops_at_that_element(page):
    site = page.find("text:contains('Site:')")
    summary = page.find("text:contains('Summary:')")
    by_element = site.below(until=summary)
    by_selector = site.below(until="text:contains('Summary:')")
    assert by_element.bbox == by_selector.bbox
    text = by_element.extract_text()
    assert "February 3, 1905" in text and "Violation Count" in text


def test_until_element_respects_include_endpoint(page):
    site = page.find("text:contains('Site:')")
    summary = page.find("text:contains('Summary:')")
    assert site.below(until=summary, include_endpoint=False).bottom <= summary.top
    assert site.below(until=summary).bottom == pytest.approx(summary.bottom)


def test_until_region_stops_at_region_edge(page):
    site = page.find("text:contains('Site:')")
    date_band = page.find("text:contains('Date:')").below(height=10)
    assert site.below(until=date_band).bottom == pytest.approx(date_band.bottom)


def test_right_until_element(page):
    site = page.find("text:contains('Site:')")
    city = page.find("text:contains('Chicago')")
    assert (
        site.right(until=city, include_endpoint=False).extract_text().strip()
        == "Durham’s Meatpacking"
    )


def test_until_rejects_other_types(page):
    site = page.find("text:contains('Site:')")
    for bad in (5, 0, False, []):
        with pytest.raises(TypeError, match="until= takes"):
            site.below(until=bad)
    # Empty selector strings and empty collections keep their old meaning: no boundary.
    assert site.below(until="").bbox == site.below().bbox
    assert (
        site.below(until=page.find_all("text:contains('nothing like this')")).bbox
        == site.below().bbox
    )


def test_find_rejects_an_element_with_a_hint(page):
    summary = page.find("text:contains('Summary:')")
    with pytest.raises(TypeError, match="pass the element as until="):
        page.find(summary)
    with pytest.raises(TypeError, match="selector string"):
        page.find_all(7)


def test_y0_points_to_top_and_spatial_navigation(page):
    site = page.find("text:contains('Site:')")
    with pytest.raises(AttributeError, match=r"use \.top"):
        site.y0
    with pytest.raises(AttributeError, match=r"use \.bottom"):
        site.below(height=5).y1
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        site.nonsense


def test_create_region_y0_hint(page):
    with pytest.raises(TypeError, match="takes x0, top, x1, bottom"):
        page.create_region(x0=0, y0=0, x1=10, y1=10)
    assert page.create_region(0, 0, 10, 10).bbox == (0, 0, 10, 10)


def test_table_result_rows(page):
    table = page.extract_table()
    assert table.rows[0] == ["Statute", "Description", "Level", "Repeat?"]
    assert len(table.rows) == len(table)


def test_collection_to_df_points_to_tables(page):
    with pytest.raises(AttributeError, match=r"extract_table\(\)\.to_df\(\)"):
        page.find_all("text").to_df()


def test_y0_hint_names_all_edges_and_left_is_a_method(page):
    site = page.find("text:contains('Site:')")
    with pytest.raises(AttributeError) as exc:
        site.y0
    assert ".x0, .top, .x1, .bottom" in str(exc.value) and "are methods" in str(exc.value)


def test_subscript_hint_and_elements_stay_non_iterable(page):
    site = page.find("text:contains('Site:')")
    with pytest.raises(TypeError, match=r"use \.top instead of \['top'\]"):
        site["top"]
    with pytest.raises(TypeError) as exc:
        site["y0"]
    assert ".y0" not in str(exc.value) and ".top" in str(exc.value)
    with pytest.raises(TypeError, match="not iterable"):
        iter(site)
    with pytest.raises(TypeError, match="not iterable"):
        iter(site.below(height=5))
