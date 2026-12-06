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


def test_title_beside_two_lines_joins_the_line_its_top_is_level_with(tmp_path):
    # The title's top is 2.7 pt below the first address line's top and 4.3 pt
    # above the second's, but its centre is nearer the second line's centre.
    path = _page_pdf(
        tmp_path / "address_level.pdf",
        "BT /FNPF 11 Tf 1 0 0 1 252 734 Tm (City Of Laredo) Tj ET\n"
        "BT /FNPF 5.5 Tf 1 0 0 1 470 741 Tm (1110 HOUSTON STREET) Tj ET\n"
        "BT /FNPF 5.5 Tf 1 0 0 1 470 734 Tm (LAREDO, TEXAS 78040) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        assert pdf.pages[0].extract_text().splitlines() == [
            "City Of Laredo 1110 HOUSTON STREET",
            "LAREDO, TEXAS 78040",
        ]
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
    from natural_pdf.text.contracts import TextLayoutOptions
    from natural_pdf.text.pipeline import resolve_bidi

    assert resolve_bidi(None, False) is False
    assert resolve_bidi(None, True) is True
    assert resolve_bidi(None, TextLayoutOptions(enabled=True)) is True
    assert resolve_bidi(False, True) is False
    assert resolve_bidi(True, False) is True


def _hebrew_pdf(path: Path, lines: list[tuple[int, str]]) -> Path:
    """One page of text in a font that encodes Hebrew as ISO-8859-8.

    Each ``(y, visual)`` string is drawn left to right as given, so Hebrew
    words are written in visual (reversed) order, as a PDF stores them.
    """
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    cmap = (
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
        "/CMapName /NPF-Hebrew def /CMapType 2 def\n"
        "1 begincodespacerange <00> <FF> endcodespacerange\n"
        "2 beginbfrange <20> <7E> <0020> <E0> <FA> <05D0> endbfrange\n"
        "endcmap CMapName currentdict /CMap defineresource pop end end\n"
    )
    font = pikepdf.Dictionary(
        Type=pikepdf.Name.Font,
        Subtype=pikepdf.Name.Type1,
        BaseFont=pikepdf.Name("/NPFHebrew"),
        FirstChar=32,
        LastChar=255,
        Widths=pikepdf.Array([556] * 224),
        FontDescriptor=pikepdf.Dictionary(
            Type=pikepdf.Name.FontDescriptor,
            FontName=pikepdf.Name("/NPFHebrew"),
            Flags=32,
            FontBBox=[0, -200, 1000, 900],
            ItalicAngle=0,
            Ascent=718,
            Descent=-207,
            CapHeight=718,
            StemV=80,
        ),
        ToUnicode=pikepdf.Stream(pdf, cmap.encode()),
    )
    page = pdf.pages[0]
    page.obj.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(FHEB=pdf.make_indirect(font)))
    ops = b""
    for y, visual in lines:
        ops += b"BT /FHEB 12 Tf 1 0 0 1 72 %d Tm (" % y + visual.encode("iso-8859-8") + b") Tj ET\n"
    page.contents_add(pikepdf.Stream(pdf, ops))
    pdf.save(path, deterministic_id=True)
    return path


def _runs(tuples):
    """Split mapped output into runs of RTL letters and of LTR letters/digits."""
    runs, current, kind = [], [], None
    for letter, char in tuples:
        if char is None:
            if current:
                runs.append((kind, current))
            current, kind = [], None
            continue
        k = "rtl" if "֐" <= letter <= "ۿ" else "ltr"
        if current and k != kind:
            runs.append((kind, current))
            current = []
        current.append((letter, char))
        kind = k
    if current:
        runs.append((kind, current))
    return runs


def test_rtl_source_map_points_each_letter_at_its_own_glyph(tmp_path):
    # Visual strings; in logical order they read "בית אגבא",
    # "Shalom אבגא world" and "מחיר 1121 אבא". Every word repeats a letter.
    path = _hebrew_pdf(
        tmp_path / "hebrew.pdf",
        [(700, "אבגא תיב"), (650, "Shalom אגבא world"), (600, "אבא 1121 ריחמ")],
    )
    pdf = PDF(str(path))
    try:
        page = pdf.pages[0]
        result = page.extract_text_result()
        assert result.text.splitlines() == [
            "בית אגבא",
            "Shalom אבגא world",
            "מחיר 1121 אבא",
        ]
        tuples = result.segments[0].textmap.tuples
        word_of = {id(c): w for w in page.words for c in w._char_dicts}
        mapped = [c for _, c in tuples if c is not None]
        # One output letter per glyph: no glyph is used twice or skipped.
        assert (
            len({id(c) for c in mapped})
            == len(mapped)
            == len(page.chars) - sum(1 for c in page.chars if c.text == " ")
        )
        for letter, char in tuples:
            if char is None:
                continue
            word = word_of[id(char)]
            assert char["text"] == letter
            assert word.x0 - 0.01 <= char["x0"] and char["x1"] <= word.x1 + 0.01
        # Reading order runs right to left through Hebrew letters and left to
        # right through Latin letters and digits, so the first logical letter
        # of a Hebrew word is its rightmost glyph.
        runs = _runs(tuples)
        assert len(runs) == 8
        for kind, run in runs:
            xs = [char["x0"] for _, char in run]
            assert xs == sorted(xs, reverse=(kind == "rtl")), (kind, "".join(t for t, _ in run))
    finally:
        pdf.close()


def test_arabic_source_map_starts_each_word_at_its_rightmost_glyph():
    pdf = PDF("pdfs/arabic.pdf")
    try:
        page = pdf.pages[0]
        result = page.extract_text_result()
        tuples = result.segments[0].textmap.tuples
        start = result.text.index("باسم الشعب")
        first_word = tuples[start : start + 4]
        assert "".join(t for t, _ in first_word) == "باسم"
        xs = [char["x0"] for _, char in first_word]
        assert xs == sorted(xs, reverse=True)
        (word,) = [w for w in page.words if id(first_word[0][1]) in {id(c) for c in w._char_dicts}]
        assert first_word[0][1]["x1"] == pytest.approx(max(c["x1"] for c in word._char_dicts))
    finally:
        pdf.close()


def _comma_pdf(tmp_path: Path) -> Path:
    return _page_pdf(
        tmp_path / "comma.pdf",
        "BT /FNPF 12 Tf 1 0 0 1 72 700 Tm (One,two three) Tj ET\n"
        "BT /FNPF 12 Tf 1 0 0 1 72 680 Tm (Next) Tj ET\n",
    )


@pytest.mark.parametrize(
    "name, value",
    [("split_at_punctuation", True), ("line_dir_render", "btt"), ("char_dir_render", "rtl")],
)
def test_layout_only_options_raise_on_plain_text(tmp_path, name, value):
    from natural_pdf.text.contracts import TextLayoutOptions

    pdf = PDF(str(_comma_pdf(tmp_path)))
    try:
        page = pdf.pages[0]
        options = TextLayoutOptions(enabled=False, **{name: value})
        with pytest.raises(
            ValueError, match=f"{name} only applies to layout text; pass layout=True"
        ):
            page.extract_text(layout=options)
        with pytest.raises(ValueError, match=name):
            page.extract_text_result(layout=options)
        assert page.extract_text() == "One,two three\nNext"
    finally:
        pdf.close()


def test_layout_only_options_work_with_layout_enabled(tmp_path):
    from natural_pdf.text.contracts import TextLayoutOptions

    pdf = PDF(str(_comma_pdf(tmp_path)))
    try:
        page = pdf.pages[0]

        def lines(**options):
            text = page.extract_text(layout=TextLayoutOptions(enabled=True, **options))
            return [" ".join(line.split()) for line in text.splitlines() if line.strip()]

        assert lines() == ["One,two three", "Next"]
        assert lines(split_at_punctuation=True) == ["One , two three", "Next"]
        assert lines(line_dir_render="btt") == ["Next", "One,two three"]
        assert lines(char_dir_render="rtl")[0] == "eerht owt,enO"
    finally:
        pdf.close()


def test_ocr_phrase_keeps_its_spaces_beside_native_words():
    # An OCR result is one char dict holding a whole phrase. Merged into a row
    # with the native words under it, it must not be split into parts that
    # share its box and lose their spaces.
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        page.create_text_elements_from_ocr(
            [
                {
                    "text": "Violation Count: 7",
                    "bbox": (50.0, 124.1, 135.6, 134.1),
                    "confidence": 0.9,
                }
            ],
            scale_x=1.0,
            scale_y=1.0,
        )
        (line,) = [line for line in page.extract_text().splitlines() if "Count" in line]
        assert "ViolationCount" not in line and "Count:7" not in line
        assert line.count("Violation Count:") == 2
    finally:
        pdf.close()


def test_phrase_split_around_a_mark_keeps_spaces_when_words_overhang(tmp_path):
    # Negative word spacing makes each word start before the previous one
    # ends, as italic overhang does.
    path = _page_pdf(
        tmp_path / "overhang.pdf",
        "BT /FNPF 10 Tf -3 Tw 1 0 0 1 72 700 Tm (Volume in 1.000 m) Tj"
        " /FNPF 6 Tf 0 Tw 4 Ts (3) Tj /FNPF 10 Tf 0 Ts (. Next) Tj ET\n",
    )
    pdf = PDF(str(path))
    try:
        assert pdf.pages[0].extract_text().startswith("Volume in 1.000 m")
    finally:
        pdf.close()


def test_plain_text_rejects_unexpanded_ligatures_and_maps_one_codepoint_per_tuple():
    from natural_pdf.text.contracts import TextLayoutOptions

    pdf = PDF("pdfs/multipage-table.pdf")
    try:
        page = pdf.pages[0]
        # The region cuts through "crayﬁsh," so the word is rebuilt from the
        # chars inside it, ligature included.
        region = page.region(200, 290, 400, 310)
        with pytest.raises(ValueError, match="expand_ligatures only applies to layout text"):
            region.extract_text_result(
                layout=TextLayoutOptions(enabled=False, expand_ligatures=False)
            )
        textmap = region.extract_text_result().segments[0].textmap
        assert all(len(letter) == 1 for letter, _ in textmap.tuples)
        assert "fish" in textmap.as_string
        assert textmap.search("fish")
    finally:
        pdf.close()


def test_ocr_words_without_line_ids_follow_the_row_rules():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        page.create_text_elements_from_ocr(
            [
                {"text": "From:", "bbox": (78, 62, 98, 69), "confidence": 0.9},
                {"text": "To:", "bbox": (78, 71, 90, 78), "confidence": 0.9},
                {"text": "Cc:", "bbox": (78, 80, 90, 87), "confidence": 0.9},
                {"text": "(b) (6)", "bbox": (145, 62, 200, 82), "confidence": 0.9},
            ],
            scale_x=1.0,
            scale_y=1.0,
        )
        lines = page.region(0, 55, 300, 95).extract_text().splitlines()
        assert [line.split()[0] for line in lines[:3]] == ["From:", "To:", "Cc:"]
        assert sum("(b) (6)" in line for line in lines) == 1
    finally:
        pdf.close()


def test_clipped_word_with_decimal_coordinates():
    from decimal import Decimal
    from types import SimpleNamespace

    from natural_pdf.text.contracts import SpatialTextInput
    from natural_pdf.text.pipeline import extract_spatial_text

    chars = []
    x = Decimal("72")
    for letter in "Hello":
        chars.append(
            {
                "text": letter,
                "x0": x,
                "x1": x + Decimal("6"),
                "top": Decimal("100"),
                "bottom": Decimal("110"),
                "size": 10.0,
            }
        )
        x += Decimal("6")
    word = SimpleNamespace(
        text="Hello",
        x0=72.0,
        x1=102.0,
        top=100.0,
        bottom=110.0,
        _char_dicts=chars,
        _obj={"_line_id": 0, "size": 10.0},
    )
    # The first "l" is clipped away; the gap it leaves is wider than x_tolerance.
    spatial = SpatialTextInput(chars=tuple(chars[:2] + chars[3:]), source="test", words=(word,))
    assert extract_spatial_text(spatial).text == "He lo"


def test_rtl_word_beside_an_ltr_line_keeps_the_english_order(tmp_path):
    # The Hebrew word sits on a raised baseline, so it is its own engine line
    # and the row is merged.
    path = _hebrew_pdf(tmp_path / "mixed.pdf", [(700, "Hello big world")])
    with pikepdf.open(path, allow_overwriting_input=True) as doc:
        doc.pages[0].contents_add(
            pikepdf.Stream(
                doc,
                b"BT /FHEB 8 Tf 1 0 0 1 190 706 Tm (" + "םולש".encode("iso-8859-8") + b") Tj ET\n",
            )
        )
        doc.save(path)
    pdf = PDF(str(path))
    try:
        page = pdf.pages[0]
        assert len({w._obj.get("_line_id") for w in page.words}) == 2
        assert page.extract_text() == "Hello big world שלום"
    finally:
        pdf.close()


def test_alt_text_keeps_its_own_spaces_and_newlines():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        box = page.create_region(400, 300, 500, 340)
        box.alt_text = "[CHECKED]\nsecond  line"
        page.add_region(box)
        lines = page.region(0, 0, page.width, page.height).extract_text().splitlines()
        assert "[CHECKED]" in lines
        assert "second  line" in lines
    finally:
        pdf.close()
