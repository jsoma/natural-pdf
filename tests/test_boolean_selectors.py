"""Boolean attributes in selectors: `[underline]`, `[underline=true]` and `[underline=True]`."""

import pytest

from natural_pdf import PDF
from natural_pdf.exceptions import SelectorMatchError

# The decoration flag behind the `highlight` selector attribute; `.highlight` is a drawing method.
FLAG = {"highlight": "is_highlighted"}


@pytest.fixture(scope="module")
def page():
    pdf = PDF("pdfs/types-of-type.pdf")
    yield pdf.pages[0]
    pdf.close()


@pytest.mark.parametrize("attr", ["underline", "bold", "italic", "strike", "highlight"])
def test_bare_true_and_lowercase_true_match_the_same_words(page, attr):
    expected = [w for w in page.words if getattr(w, FLAG.get(attr, attr), False) is True]
    if attr in ("underline", "bold", "highlight"):
        assert expected, f"fixture has no {attr} words"
    for selector in (f"text[{attr}]", f"text[{attr}=true]", f"text[{attr}=True]"):
        found = page.find_all(selector)
        assert [w.text for w in found] == [w.text for w in expected], selector


@pytest.mark.parametrize("attr", ["underline", "bold"])
def test_false_and_not_equal_true_match_the_rest(page, attr):
    rest = [w.text for w in page.words if not getattr(w, attr, False)]
    assert [w.text for w in page.find_all(f"text[{attr}=false]")] == rest
    assert [w.text for w in page.find_all(f"text[{attr}!=true]")] == rest


def test_underlined_words_found_by_selector(page):
    assert "underlined" in " ".join(w.text for w in page.find_all("text[underline=true]")).lower()


@pytest.mark.parametrize(
    "selector", ["text[underline=tru]", "text[bold=ture]", "text[strike!=flase]"]
)
def test_misspelled_boolean_is_an_error(page, selector):
    with pytest.raises(SelectorMatchError, match="not a boolean"):
        page.find_all(selector)
