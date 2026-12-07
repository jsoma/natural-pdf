import pytest

pikepdf = pytest.importorskip("pikepdf")

from natural_pdf import PDF
from natural_pdf.flows import Flow
from natural_pdf.guides import Guides


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "ledger.pdf"
    with pikepdf.Pdf.new() as pdf:
        font = pdf.make_indirect(
            pikepdf.Dictionary(
                Type=pikepdf.Name.Font,
                Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
            )
        )
        for number in (1, 2):
            page = pdf.add_blank_page(page_size=(300, 200))
            page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
            ops = []
            for i, cells in enumerate([("Name", "Qty"), (f"Apple{number}", "2"), ("Pear", "3")]):
                for x, value in zip((30, 170), cells):
                    ops.append(f"BT /F1 12 Tf {x} {160 - i * 30} Td ({value}) Tj ET")
            page.Contents = pdf.make_stream("\n".join(ops).encode("ascii"))
        pdf.save(path)
    with PDF(path) as doc:
        yield doc


@pytest.mark.parametrize("multi_page", [True, False])
def test_flow_reuses_page_local_guides_and_cleans_every_page(ledger, multi_page):
    flow = Flow([p.region(15, 15, 245, 115) for p in ledger.pages], arrangement="vertical")
    guides = Guides(
        context=flow._analysis_region(), verticals=[15, 130, 245], horizontals=[15, 50, 80, 115]
    )
    rows = guides.extract_table(multi_page=multi_page)
    assert list(rows) == [
        ["Name", "Qty"],
        ["Apple1", "2"],
        ["Pear", "3"],
        ["Apple2", "2"],
        ["Pear", "3"],
    ]
    repeated = guides.extract_table(multi_page=multi_page, skip_repeating_headers=False)
    assert list(repeated).count(["Name", "Qty"]) == 2
    assert all(not list(page.iter_regions()) for page in ledger.pages)


def test_collection_keeps_outer_columns_and_existing_grid(ledger):
    page = ledger.pages[0]
    guides = Guides(context=page, verticals=[130], horizontals=[50, 80])
    guides.build_grid(include_outer_boundaries=True, source="my_grid")
    saved = list(page.iter_regions())
    assert saved
    rows = guides.extract_table(ledger.pages, include_outer_boundaries=True, source="my_grid")
    assert list(rows) == [
        ["Name", "Qty"],
        ["Apple1", "2"],
        ["Pear", "3"],
        ["Apple2", "2"],
        ["Pear", "3"],
    ]
    assert list(page.iter_regions()) == saved


def test_unruled_page_uses_auto_by_default(ledger):
    page = ledger.pages[0]
    auto = list(page.extract_table(method="auto"))
    assert auto
    assert list(page.extract_table()) == auto
    assert list(page.extract_table(method="lattice")) == []


def test_one_axis_guides_preserve_custom_header_and_first_row(ledger):
    guides = Guides(context=ledger[0], verticals=[15, 130, 245])
    result = guides.extract_table(
        header=["Fruit", "Count"], table_settings={"horizontal_strategy": "text"}
    )
    assert result.headers == ["Fruit", "Count"]
    assert result[0] == ["Name", "Qty"]


def test_collection_replays_dynamic_alignment(ledger):
    page = ledger[0]
    guides = Guides(context=page, verticals=[15, 130, 245])
    guides.horizontal.from_content(
        lambda current: current.find_all("text[x0<100]"), align="bottom", outer=False
    )
    rows = list(guides.extract_table(header=None))
    assert rows
    assert list(guides.extract_table([page], header=None)) == rows


def test_auto_keeps_words_whole_in_borderless_table(ledger):
    page = ledger.pages[0]
    assert list(page.extract_table()) == [["Name", "Qty"], ["Apple1", "2"], ["Pear", "3"]]
    word = next(w for w in page.words if w.text == "Pear")
    replacement = page.region(*word.bbox)
    replacement.alt_text = "Green pear"
    page.add_region(replacement, source="test")
    assert page.extract_table()[-1] == ["Green pear", "3"]


def test_auto_does_not_extract_prose_as_table():
    from pathlib import Path

    with PDF(Path(__file__).parents[1] / "pdfs" / "cia-doc.pdf") as pdf:
        with pytest.warns(UserWarning, match="No table found"):
            assert list(pdf[0].extract_table()) == []


def test_auto_preserves_licensee_name_in_m27():
    from pathlib import Path

    with PDF(Path(__file__).parents[1] / "pdfs" / "m27.pdf") as pdf:
        assert any("ALLEGIANT AIR LLC" in row for row in pdf[0].extract_table())


def test_flow_skips_repeated_header_after_blank_top_margin(ledger):
    flow = Flow([p.region(15, 0, 245, 115) for p in ledger.pages], arrangement="vertical")
    guides = Guides(
        context=flow._analysis_region(), verticals=[15, 130, 245], horizontals=[15, 50, 80, 115]
    )
    assert list(guides.extract_table()) == [
        ["Name", "Qty"],
        ["Apple1", "2"],
        ["Pear", "3"],
        ["Apple2", "2"],
        ["Pear", "3"],
    ]


@pytest.mark.parametrize(("filename", "shape"), [
    ("multi-page-table.pdf", (6, 5)),
    ("2020.pdf", (17, 10)),
    ("2019 Statistics.pdf", (4, 8)),
])
def test_auto_preserves_ruled_tables_with_touching_text(filename, shape):
    with PDF(f"pdfs/{filename}") as pdf:
        tables = pdf[0].extract_tables()
        assert shape in [(len(table), max(map(len, table))) for table in tables]



@pytest.mark.parametrize("name", ["multipage-multicol", "multipage-table"])
def test_auto_preserves_recipe_table(name):
    with PDF(f"pdfs/{name}.pdf") as pdf:
        page = pdf[0]
        ruled = list(page.extract_table(method="lattice"))
        assert len(ruled) == 8
        assert list(page.extract_table()) == ruled
