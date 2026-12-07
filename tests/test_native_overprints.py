import pytest

pikepdf = pytest.importorskip("pikepdf")

from natural_pdf import PDF
from natural_pdf.guides import Guides


@pytest.fixture
def overprints(tmp_path):
    path = tmp_path / "overprints.pdf"
    with pikepdf.Pdf.new() as pdf:
        font = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name.Font,
                Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
            )
        )
        for draws in (
            [("LABEL", 20, 70), ("LABEL", 20.72, 70.72), ("LABEL", 20.3, 70.3)],
            [("X", 20, 70), ("X", 20.2, 70), ("X", 20.4, 70), ("X", 40, 70)],
            [("Mill", 20, 70), ("Mill", 20.2, 70), ("100", 100, 70)],
            [("RATE", 20, 70), ("ROAD", 20, 70)],
            [("AC327", 20, 70), ("AC328", 20.1, 70)],
        ):
            page = pdf.add_blank_page(page_size=(200, 100))
            page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
            ops = [f"BT /F1 16 Tf {x} {y} Td ({text}) Tj ET" for text, x, y in draws]
            page.Contents = pdf.make_stream("\n".join(ops).encode("ascii"))
        rotated = pdf.add_blank_page(page_size=(200, 100))
        rotated.Rotate = 180
        rotated.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
        rotated.Contents = pdf.make_stream(b"BT /F1 8 Tf 30 40 Td (mill) Tj ET")
        pdf.save(path)
    with PDF(path) as doc:
        yield doc.pages


def test_words_chars_and_table_share_native_overprint_filter(overprints):
    page = overprints[0]
    assert page.extract_text() == "LABEL"
    assert [word.text for word in page.find_all("text")] == ["LABEL"]
    assert len(page.chars) == 5
    assert list(
        Guides(context=page, verticals=[10, 120], horizontals=[5, 55]).extract_table()
    ) == [["LABEL"]]
    assert (
        list(
            page.extract_table(
                table_settings={
                    "vertical_strategy": "explicit",
                    "explicit_vertical_lines": [10, 120, 180],
                    "horizontal_strategy": "explicit",
                    "explicit_horizontal_lines": [5, 55],
                }
            )
        )[0][0]
        == "LABEL"
    )
    assert page._page.overprint_count == 10


def test_same_glyph_at_different_positions_survives(overprints):
    assert [word.text for word in overprints[1].find_all("text")] == ["X", "X"]


def test_repeated_letters_and_digits_survive(overprints):
    assert overprints[2].extract_text().split() == ["Mill", "100"]


def test_words_crossing_at_one_letter_keep_both_impressions(overprints):
    page = overprints[3]
    assert sum(char.text == "R" for char in page.chars) == 2


def test_distinct_overlaid_identifiers_keep_shared_digits(overprints):
    assert "".join(char.text for char in overprints[4].chars) == "AC327AC328"


def test_rotated_narrow_letters_survive(overprints):
    assert "".join(char.text for char in overprints[5].chars) == "mill"
