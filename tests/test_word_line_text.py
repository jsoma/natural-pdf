"""Plain ``extract_text()`` reads the word engine's lines.

Fixtures are built in code with pikepdf (the ``export`` extra), like
``tests/fixtures/page_frame``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pdfplumber.utils.text import LIGATURES

from natural_pdf import PDF

pikepdf = pytest.importorskip("pikepdf")

from tests.fixtures.page_frame import make_fixtures  # noqa: E402


def _page_pdf(path: Path, ops: str) -> Path:
    """One Letter page with Helvetica text drawn by ``ops`` (font /FNPF)."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    make_fixtures._add_text(pdf, pdf.pages[0], ops)
    pdf.save(path, deterministic_id=True)
    return path


def test_rtl_page_reads_in_logical_order():
    pdf = PDF("pdfs/arabic.pdf")
    try:
        lines = pdf.pages[0].extract_text().splitlines()
        assert "قانون رقم 8 لسنة 2022" in lines
        assert "باسم الشعب" in lines
        assert not any("2202" in line for line in lines)
    finally:
        pdf.close()


def test_no_space_at_zero_gap_style_split():
    pdf = PDF("pdfs/types-of-type.pdf")
    try:
        text = pdf.pages[0].extract_text()
        assert "Bold text and italic text" in text.splitlines()
        assert "i talic" not in text
    finally:
        pdf.close()


def test_exclusion_through_a_word_keeps_only_the_unexcluded_chars(tmp_path):
    path = _page_pdf(
        tmp_path / "phrase.pdf",
        "BT /FNPF 12 Tf 1 0 0 1 72 700 Tm (Jungle Health and Safety Inspection Service) Tj ET\n"
        "BT /FNPF 12 Tf 1 0 0 1 72 600 Tm (Second line stays) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        page = pdf.pages[0]
        phrase = page.find('text:contains("Jungle")')
        assert phrase is not None
        # The cut runs through the phrase; its centre stays outside the
        # exclusion, so the word survives and only its left chars go.
        cut = phrase.x0 + 0.3 * phrase.width
        page.add_exclusion(page.region(0, 0, cut, phrase.bottom + 5))
        kept = "".join(
            c.text
            for c in page.chars
            if c.top < phrase.bottom and (c.x0 + c.x1) / 2 >= cut and c.text != " "
        )

        lines = page.extract_text().splitlines()
        assert lines[1] == "Second line stays"
        assert lines[0].replace(" ", "") == kept
        assert "Jungle" not in lines[0]
        assert lines[0].endswith("Safety Inspection Service")
        assert page.extract_text(apply_exclusions=False).startswith("Jungle Health")
    finally:
        pdf.close()


def test_region_through_a_word_keeps_only_the_chars_inside(tmp_path):
    path = _page_pdf(
        tmp_path / "phrase.pdf",
        "BT /FNPF 12 Tf 1 0 0 1 72 700 Tm (Jungle Health and Safety Inspection Service) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        page = pdf.pages[0]
        phrase = page.find('text:contains("Jungle")')
        cut = phrase.x0 + 0.6 * phrase.width
        text = page.region(0, 0, cut, page.height).extract_text()
        kept = "".join(c.text for c in page.chars if (c.x0 + c.x1) / 2 < cut and c.text != " ")
        assert text.replace(" ", "") == kept
        assert text.startswith("Jungle Health and")
    finally:
        pdf.close()


def test_text_outside_the_cropbox_stays_in_page_text(tmp_path):
    path = make_fixtures.cropbox_hidden_text(tmp_path / "cropbox_hidden_text.pdf")
    pdf = PDF(str(path))
    try:
        lines = pdf.pages[0].extract_text().splitlines()
        assert "HiddenBelow" in lines
        assert any(line.startswith("HidLeft") or line.endswith("HidLeft") for line in lines)
    finally:
        pdf.close()


def test_superscript_stays_in_its_row(tmp_path):
    path = _page_pdf(
        tmp_path / "sup.pdf",
        "BT /FNPF 10 Tf 1 0 0 1 72 700 Tm (Body line above here) Tj ET\n"
        "BT /FNPF 10 Tf 1 0 0 1 72 680 Tm (Open Records Unit, 4) Tj"
        " /FNPF 6 Tf 5 Ts (th) Tj /FNPF 10 Tf 0 Ts ( Floor) Tj ET\n"
        "BT /FNPF 10 Tf 1 0 0 1 72 660 Tm (Body line below here) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        assert pdf.pages[0].extract_text().splitlines() == [
            "Body line above here",
            "Open Records Unit, 4th Floor",
            "Body line below here",
        ]
    finally:
        pdf.close()


def test_overlapping_lines_do_not_interleave_letters(tmp_path):
    # Two lines 4 pt apart: within y_tolerance, so a char map sorts their
    # letters together by x ("GeAnxeorna tEev ...").
    path = _page_pdf(
        tmp_path / "overlap.pdf",
        "BT /FNPF 10 Tf 1 0 0 1 72 700 Tm (Generate a narrative draft) Tj ET\n"
        "BT /FNPF 10 Tf 1 0 0 1 80 696 Tm (Axon Evidence Inc) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        text = pdf.pages[0].extract_text()
        assert "Generate a narrative draft" in text
        assert "Axon Evidence Inc" in text
        # Layout text still uses the char map.
        assert "Generate a narrative draft" not in pdf.pages[0].extract_text(layout=True)
    finally:
        pdf.close()


def test_plain_text_source_map_points_at_word_chars():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        result = page.extract_text_result()
        (segment,) = result.segments
        assert segment.textmap.as_string == result.text
        assert len(segment.textmap.tuples) == len(result.text)
        word_chars = {id(c) for w in page.words for c in w._char_dicts}
        mapped = [c for _, c in segment.textmap.tuples if c is not None]
        assert mapped and all(id(c) in word_chars for c in mapped)
        for letter, char in segment.textmap.tuples:
            if char is not None:
                assert letter in LIGATURES.get(char["text"], char["text"])
        assert page.extract_text() == result.text.strip()
    finally:
        pdf.close()


def test_tall_label_joins_one_row_and_does_not_merge_stacked_lines(tmp_path):
    # A 20 pt redaction label beside two stacked 7 pt labels overlaps both.
    path = _page_pdf(
        tmp_path / "from_to.pdf",
        "BT /FNPF 7 Tf 1 0 0 1 78 723 Tm (From:) Tj ET\n"
        "BT /FNPF 7 Tf 1 0 0 1 78 714 Tm (To:) Tj ET\n"
        "BT /FNPF 7 Tf 1 0 0 1 78 705 Tm (Cc:) Tj ET\n"
        "BT /FNPF 20 Tf 1 0 0 1 145 714 Tm (\\(b\\) \\(6\\)) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        lines = pdf.pages[0].extract_text().splitlines()
        assert not any("From:" in line and "To:" in line for line in lines)
        assert [line.split()[0] for line in lines] == ["From:", "To:", "Cc:"]
        assert sum("(b) (6)" in line for line in lines) == 1
    finally:
        pdf.close()


def test_large_title_does_not_join_two_address_lines(tmp_path):
    path = _page_pdf(
        tmp_path / "address.pdf",
        "BT /FNPF 14 Tf 1 0 0 1 252 732 Tm (City Of Laredo) Tj ET\n"
        "BT /FNPF 5.5 Tf 1 0 0 1 470 741 Tm (1110 HOUSTON STREET) Tj ET\n"
        "BT /FNPF 5.5 Tf 1 0 0 1 470 732 Tm (LAREDO, TEXAS 78040) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        lines = pdf.pages[0].extract_text().splitlines()
        assert any(line.endswith("1110 HOUSTON STREET") for line in lines)
        assert any(line.endswith("LAREDO, TEXAS 78040") for line in lines)
        assert not any("HOUSTON" in line and "LAREDO," in line for line in lines)
    finally:
        pdf.close()


def test_superscript_inside_a_phrase_follows_its_letter(tmp_path):
    path = _page_pdf(
        tmp_path / "sup_in_phrase.pdf",
        "BT /FNPF 10 Tf 1 0 0 1 72 700 Tm (Volume in 1.000 m) Tj"
        " /FNPF 6 Tf 4 Ts (3) Tj /FNPF 10 Tf 0 Ts (. Next) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        assert pdf.pages[0].extract_text() == "Volume in 1.000 m3 . Next"
    finally:
        pdf.close()


def test_value_on_an_offset_baseline_stays_with_its_label(tmp_path):
    # The value sits 4.3 pt above its label's baseline, overlapping it by
    # less than half the line height.
    path = _page_pdf(
        tmp_path / "offset.pdf",
        "BT /FNPF 8 Tf 1 0 0 1 72 700 Tm (Ballots Cast - Total) Tj ET\n"
        "BT /FNPF 8 Tf 1 0 0 1 300 700 Tm (655) Tj ET\n"
        "BT /FNPF 8 Tf 1 0 0 1 72 688 Tm (Voter Turnout - Total) Tj ET\n"
        "BT /FNPF 8 Tf 1 0 0 1 300 692.3 Tm (78.35%) Tj ET\n"
        "BT /FNPF 8 Tf 1 0 0 1 72 676 Tm (PRESIDENTIAL ELECTORS) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        assert pdf.pages[0].extract_text().splitlines() == [
            "Ballots Cast - Total 655",
            "Voter Turnout - Total 78.35%",
            "PRESIDENTIAL ELECTORS",
        ]
    finally:
        pdf.close()


def test_rtl_item_number_reads_in_logical_order():
    # The engine stores "- 3" as one word with no letters; in a right-to-left
    # line it must read "3 -" like the line's other item numbers.
    pdf = PDF("pdfs/arabic.pdf")
    try:
        lines = pdf.pages[20].extract_text().splitlines()
        assert any(line.startswith("3 - إذا أصبحت") for line in lines)
        assert any(line.startswith("2 - ممارسة") for line in lines)
        assert not any(line.startswith("- 3") for line in lines)
    finally:
        pdf.close()


def test_bidi_defaults_off_for_plain_text_and_on_for_layout():
    """bidi=None resolves per mode; an explicit value still wins."""
    from natural_pdf.text.pipeline import resolve_bidi
    from natural_pdf.text.contracts import TextLayoutOptions

    assert resolve_bidi(None, False) is False
    assert resolve_bidi(None, True) is True
    assert resolve_bidi(None, TextLayoutOptions(enabled=True)) is True
    assert resolve_bidi(False, True) is False
    assert resolve_bidi(True, False) is True
