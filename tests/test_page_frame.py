"""Page geometry on CropBox, offset-MediaBox, negative-origin and rotated pages.

Element coordinates are in the visible frame: the origin is the top-left of
the visible area (CropBox clipped to MediaBox, after ``/Rotate``) and
``page.width``/``page.height`` are its size, so they match ``render()``.

The test PDFs are built at session start from ``pdfs/01-practice.pdf`` by
``tests/fixtures/page_frame/make_fixtures.py``: page 1 with one page-box or
``/Rotate`` change. Their content is identical, so a render or crop of a
variant can be checked against the same render of the original page.
"""

from pathlib import Path

import numpy as np
import pdfplumber
import pytest
from PIL import Image

from natural_pdf import PDF
from natural_pdf.elements.region import Region

# pikepdf is in the ``export`` extra; it builds the variants.
pikepdf = pytest.importorskip("pikepdf")

from tests.fixtures.page_frame import make_fixtures  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "pdfs" / "01-practice.pdf"
ARABIC = ROOT / "pdfs" / "arabic.pdf"
TINY_OCR = ROOT / "pdfs" / "tiny-ocr.pdf"
PAK = ROOT / "pdfs" / "pak-ks-expenses.pdf"

PAGE_W, PAGE_H = 612.0, 792.0

BOX_VARIANTS = ["cropbox", "mediabox_offset", "negative_origin"]
ROTATED_VARIANTS = ["rotate90", "rotate180", "rotate270", "cropbox_rotate90"]
ALL_VARIANTS = BOX_VARIANTS + ROTATED_VARIANTS

# Element-space translation of each box variant relative to the original page.
# cropbox: CropBox [50, 100, 562, 742] starts 50 pt in and 50 pt down.
# mediabox_offset: MediaBox [0, -100, 612, 792] keeps the top edge at y=792.
# negative_origin: MediaBox [-50, -20, 600, 792] starts 50 pt left of x=0.
SHIFT = {"cropbox": (-50.0, -50.0), "mediabox_offset": (0.0, 0.0), "negative_origin": (50.0, 0.0)}
ROTATION = {"rotate90": 90, "rotate180": 180, "rotate270": 270, "cropbox_rotate90": 90}
# Top-left of the visible area in the raw pdfplumber page's coordinates, which
# start at the MediaBox. Element space starts here.
RAW_VISIBLE_ORIGIN = {
    "cropbox": (50.0, 50.0),
    "mediabox_offset": (0.0, 100.0),
    "negative_origin": (-50.0, 20.0),
    "rotate90": (0.0, 0.0),
    "rotate180": (0.0, 0.0),
    "rotate270": (0.0, 0.0),
    # CropBox [50, 100, 562, 742] seen with /Rotate 90.
    "cropbox_rotate90": (100.0, 50.0),
}
# Variants whose visible area does not start at the raw MediaBox origin.
SHIFTED_VARIANTS = ["cropbox", "mediabox_offset", "negative_origin", "cropbox_rotate90"]
# A line of body text that lies inside the CropBox of every variant.
LINE = "Worst of any"


_VARIANT_PATHS = {}


@pytest.fixture(scope="session", autouse=True)
def page_frame_pdfs(tmp_path_factory):
    """Build every variant once per session (once per xdist worker)."""
    _VARIANT_PATHS.update(make_fixtures.build_all(tmp_path_factory.mktemp("page_frame")))
    return dict(_VARIANT_PATHS)


def _open(name):
    return PDF(str(ORIGINAL if name == "original" else _VARIANT_PATHS[name]))


def _map_bbox(bbox, variant):
    """Map an original-page bbox to the variant's element space."""
    x0, top, x1, bottom = bbox
    if variant in SHIFT:
        dx, dy = SHIFT[variant]
        return (x0 + dx, top + dy, x1 + dx, bottom + dy)
    rotation = ROTATION[variant]
    if rotation == 90:
        rotated = (PAGE_H - bottom, x0, PAGE_H - top, x1)
    elif rotation == 180:
        rotated = (PAGE_W - x1, PAGE_H - bottom, PAGE_W - x0, PAGE_H - top)
    else:
        rotated = (top, PAGE_W - x1, bottom, PAGE_W - x0)
    ox, oy = RAW_VISIBLE_ORIGIN[variant]
    return (rotated[0] - ox, rotated[1] - oy, rotated[2] - ox, rotated[3] - oy)


def _rotate_image(image, rotation):
    transpose = {
        0: None,
        90: Image.Transpose.ROTATE_270,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }[rotation]
    return image if transpose is None else image.transpose(transpose)


def _gray(image):
    return np.asarray(image.convert("L")).astype(int)


def _assert_same_pixels(actual, expected, min_ink=0.05):
    a, e = _gray(actual), _gray(expected)
    assert abs(a.shape[0] - e.shape[0]) <= 1 and abs(a.shape[1] - e.shape[1]) <= 1, (
        a.shape,
        e.shape,
    )
    h, w = min(a.shape[0], e.shape[0]), min(a.shape[1], e.shape[1])
    assert (e[:h, :w] < 128).mean() > min_ink, "reference image has no ink"
    diff = np.abs(a[:h, :w] - e[:h, :w]).mean()
    assert diff < 12, f"mean pixel difference {diff:.1f}"


def _line_bbox():
    """bbox of LINE on the original page."""
    line = _open("original").pages[0].find(f'text:contains("{LINE}")')
    assert line is not None
    return line.bbox


# -- highlights ----------------------------------------------------------


def _highlight_ink_coverage(page):
    """Share of dark ink pixels that the text highlights cover."""
    plain = np.asarray(page.render(resolution=72).convert("RGB")).astype(int)
    shown = page.find_all("text").show(resolution=72, labels=False)
    shown = np.asarray(shown.convert("RGB"))[: plain.shape[0], : plain.shape[1]].astype(int)
    ink = plain.mean(axis=2) < 100
    changed = np.abs(shown - plain).max(axis=2) > 10
    return changed[ink].mean()


@pytest.mark.parametrize("variant", ["original"] + ALL_VARIANTS)
def test_text_highlights_land_on_ink(variant):
    page = _open(variant).pages[0]
    # On the unmodified page the text highlights cover about 83% of the dark
    # pixels; the rest are table rules.
    assert _highlight_ink_coverage(page) > 0.75


def test_arabic_cropbox_highlights_land_on_ink():
    # pdfs/arabic.pdf has CropBox [27, 18, 454.89, 671.315] inside a
    # [0, 0, 481.89, 680.315] MediaBox.
    page = PDF(str(ARABIC)).pages[0]
    assert _highlight_ink_coverage(page) > 0.75


# -- visible frame -------------------------------------------------------


def _open_page(name):
    """Page 1 of a fixture variant, or page 1 of a file in pdfs/."""
    if name in _VARIANT_PATHS or name == "original":
        return _open(name).pages[0]
    return PDF(str(ROOT / "pdfs" / name)).pages[0]


def _box_mask(shape, bboxes):
    """Mask of 72 dpi pixels inside any element bbox, drawn with no offset."""
    mask = np.zeros(shape, dtype=bool)
    h, w = shape
    for x0, top, x1, bottom in bboxes:
        c0, r0 = max(0, int(np.floor(x0))), max(0, int(np.floor(top)))
        c1, r1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(bottom)))
        if c1 > c0 and r1 > r0:
            mask[r0:r1, c0:c1] = True
    return mask


@pytest.mark.parametrize("name", ["cropbox", "cropbox_rotate90", "arabic.pdf", "tiny-ocr.pdf"])
def test_page_size_matches_render(name):
    page = _open_page(name)
    width, height = page.render(resolution=72).size
    assert abs(width - page.width) <= 1 and abs(height - page.height) <= 1, (
        (width, height),
        (page.width, page.height),
    )


@pytest.mark.parametrize("name", SHIFTED_VARIANTS + ["arabic.pdf"])
def test_naive_overlay_lands_on_ink(name):
    # Char boxes drawn straight onto render() output, with no offset, cover
    # the page's dark pixels. The unmodified page reaches about 0.84; table
    # rules are ink with no char box.
    page = _open_page(name)
    ink = _gray(page.render(resolution=72)) < 128
    covered = _box_mask(ink.shape, [c.bbox for c in page.chars])
    assert covered[ink].mean() > 0.75


@pytest.mark.parametrize("name", ["pak-ks-expenses.pdf", "arabic.pdf", "cropbox_rotate90"])
def test_naive_overlay_matches_show(name):
    # Word boxes drawn with no offset mark the same pixels show() highlights.
    page = _open_page(name)
    plain = np.asarray(page.render(resolution=72).convert("RGB")).astype(int)
    words = page.find_all("text")
    shown = words.show(resolution=72, labels=False)
    shown = np.asarray(shown.convert("RGB"))[: plain.shape[0], : plain.shape[1]].astype(int)
    changed = np.abs(shown - plain).max(axis=2) > 10
    naive = _box_mask(changed.shape, [w.bbox for w in words])
    iou = (changed & naive).sum() / (changed | naive).sum()
    assert iou > 0.5, iou


def _pts(obj):
    return [coord for point in obj.get("pts") or [] for coord in point]


@pytest.mark.parametrize("variant", SHIFTED_VARIANTS)
def test_visible_page_matches_raw_page(variant):
    # Pins the pdfminer and pdfplumber behaviour the visible frame relies on:
    # every object equals the raw pdfplumber object minus the visible origin.
    ox, oy = RAW_VISIBLE_ORIGIN[variant]
    page = _open(variant).pages[0]
    with pdfplumber.open(_VARIANT_PATHS[variant]) as raw_pdf:
        raw = raw_pdf.pages[0]
        assert page.width == pytest.approx(raw.cropbox[2] - raw.cropbox[0])
        assert page.height == pytest.approx(raw.cropbox[3] - raw.cropbox[1])
        for kind in ("chars", "rects", "lines", "curves"):
            ours, theirs = getattr(page._page, kind), getattr(raw, kind)
            assert len(ours) == len(theirs) and (kind != "chars" or ours)
            for a, b in zip(ours, theirs):
                assert a.get("text") == b.get("text")
                assert (a["x0"], a["top"], a["x1"], a["bottom"], a["doctop"]) == pytest.approx(
                    (b["x0"] - ox, b["top"] - oy, b["x1"] - ox, b["bottom"] - oy, b["doctop"] - oy),
                    abs=1e-6,
                )
                shift = [ox, oy] * (len(_pts(b)) // 2)
                assert _pts(a) == pytest.approx([v - d for v, d in zip(_pts(b), shift)], abs=1e-6)
        ours_chars = page.find_all("text").extract_each_text()
        assert LINE in " ".join(ours_chars)


def test_content_outside_cropbox_is_kept_outside_the_page():
    page = _open("cropbox_hidden_text").pages[0]
    assert (page.width, page.height) == (512, 642)

    below = page.find('text:contains("HiddenBelow")')
    left = page.find('text:contains("HidLeft")')
    assert below is not None and left is not None
    # The baseline at user y=60 is 40 pt under the CropBox's bottom edge
    # (user y=100); the box bottom adds the font's descent.
    assert below.top > page.height
    assert below.bottom == pytest.approx(642 + 40, abs=3)
    # User x=5 is 45 pt left of the CropBox's left edge (user x=50).
    assert left.x1 < 0
    assert left.x0 == pytest.approx(-45, abs=0.01)

    text = page.extract_text()
    assert "HiddenBelow" in text and "HidLeft" in text


# -- crops ---------------------------------------------------------------


@pytest.mark.parametrize("variant", BOX_VARIANTS)
def test_region_crop_matches_original_crop(variant):
    bbox = _line_bbox()
    expected = _open("original").pages[0].region(*bbox).render(resolution=72, crop=True)

    page = _open(variant).pages[0]
    region = page.create_region(*_map_bbox(bbox, variant))
    _assert_same_pixels(region.render(resolution=72, crop=True), expected)


@pytest.mark.parametrize("variant", ROTATED_VARIANTS)
def test_rotated_region_crop_matches_full_render(variant):
    # Rotated glyphs rasterize differently from a transposed upright render,
    # so compare against the same page's full render, cut at the expected spot.
    bbox = _map_bbox(_line_bbox(), variant)
    page = _open(variant).pages[0]
    full = page.render(resolution=72)
    expected = full.crop(tuple(int(v) for v in bbox))

    _assert_same_pixels(page.create_region(*bbox).render(resolution=72, crop=True), expected)


@pytest.mark.parametrize("variant", BOX_VARIANTS)
def test_word_crop_contains_the_word(variant):
    original_word = _open("original").pages[0].find(f'text:contains("{LINE}")')
    expected = original_word.render(resolution=72, crop=True)

    word = _open(variant).pages[0].find(f'text:contains("{LINE}")')
    assert word.bbox == pytest.approx(_map_bbox(original_word.bbox, variant))
    _assert_same_pixels(word.render(resolution=72, crop=True), expected)


# -- rotation ------------------------------------------------------------


def test_rotate_composes_with_existing_rotate():
    rotated = _open("rotate90").pages[0].rotate(90)
    reference = _open("rotate180").pages[0]

    assert (rotated.width, rotated.height) == (reference.width, reference.height)
    assert rotated.render(resolution=72).size == reference.render(resolution=72).size
    _assert_same_pixels(
        rotated.render(resolution=72), reference.render(resolution=72), min_ink=0.01
    )
    for char, expected in zip(rotated.chars[:20], reference.chars[:20]):
        assert char.bbox == pytest.approx(expected.bbox)


def test_rotate_back_to_upright_matches_original():
    upright = _open("rotate90").pages[0].rotate(270)
    original = _open("original").pages[0]

    _assert_same_pixels(upright.render(resolution=72), original.render(resolution=72), min_ink=0.01)
    heading = upright.find('text:contains("Jungle Health")')
    assert heading is not None


def test_crop_render_of_rotated_view_matches_full_render():
    bbox = _line_bbox()
    page = _open("original").pages[0].rotate(180)
    region = page.create_region(*_map_bbox(bbox, "rotate180"))
    expected = _open("rotate180").pages[0].create_region(*region.bbox)

    _assert_same_pixels(
        region.render(resolution=72, crop=True), expected.render(resolution=72, crop=True)
    )


# -- negative origin -----------------------------------------------------


def test_page_text_keeps_words_near_negative_mediabox_origin():
    page = _open("negative_origin").pages[0]
    word = page.find('text:contains("NegXText")')
    # Drawn at user x=-45 on a MediaBox that starts at x=-50.
    assert word is not None and word.x0 == pytest.approx(5, abs=0.01)

    assert "NegXText" in page.extract_text()
    assert "NegXText" in page.extract_text(layout=True)


def test_region_on_negative_origin_page_extracts_text():
    page = _open("negative_origin").pages[0]

    # NegXText spans x 5..67 on the line at top 381.
    assert Region(page, (0, 380, 68, 396)).extract_text() == "NegXText"
    assert page.region(0, 380, 68, 396).bbox == (0, 380, 68, 396)
    assert page.region(0, 380, 68, 396).extract_text() == "NegXText"
    assert page.to_region().bbox == (0, 0, 650, 812)


def test_negative_x_word_expands_and_crops_past_zero():
    page = _open("negative_origin").pages[0]
    word = page.find('text:contains("NegXText")')

    assert word.expand(2).extract_text() == "NegXText"
    crop = word.render(resolution=72, crop=True)
    assert crop.width == pytest.approx(word.width, abs=1)
    padded = word.render(resolution=72, crop=2)
    assert padded.width == pytest.approx(word.width + 4, abs=1)


# -- OCR -----------------------------------------------------------------


def _ocr_offsets(page):
    """Median (dx, dy) between OCR words and native words with the same text."""
    native = {}
    for word in page._page.extract_words():
        native.setdefault(word["text"], []).append(word)
    page.apply_ocr(engine="rapidocr", resolution=144, replace="none")
    dxs, dys = [], []
    for element in page.find_all("text[source=ocr]"):
        tokens = element.text.split()
        candidates = native.get(tokens[0]) if tokens else None
        if not candidates or len(candidates) > 1:
            continue
        word = candidates[0]
        dxs.append(element.x0 - word["x0"])
        dys.append(element.top - word["top"])
    assert len(dxs) >= 5, f"only {len(dxs)} OCR words matched native text"
    return float(np.median(dxs)), float(np.median(dys))


@pytest.mark.ocr
@pytest.mark.parametrize(
    "variant", ["original"] + [pytest.param(v, marks=pytest.mark.slow) for v in BOX_VARIANTS]
)
def test_ocr_words_land_on_native_words(variant):
    pytest.importorskip("rapidocr")
    dx, dy = _ocr_offsets(_open(variant).pages[0])
    assert abs(dx) <= 4 and abs(dy) <= 4, (dx, dy)


@pytest.mark.ocr
@pytest.mark.slow
def test_ocr_on_upright_view_of_rotated_page():
    pytest.importorskip("rapidocr")
    dx, dy = _ocr_offsets(_open("rotate90").pages[0].rotate(270))
    assert abs(dx) <= 4 and abs(dy) <= 4, (dx, dy)


# -- exporters -----------------------------------------------------------


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_region_pdf_export_crops_to_the_region(variant, tmp_path):
    bbox = _line_bbox()
    page = _open(variant).pages[0]
    region = page.create_region(*_map_bbox(bbox, variant))
    out = tmp_path / "region.pdf"
    region.save_pdf(str(out))

    # Every fixture draws the same content at the same PDF user-space
    # coordinates, so the exported CropBox is the line's box on the original.
    x0, top, x1, bottom = bbox
    with pikepdf.open(out) as exported:
        cropbox = [float(v) for v in exported.pages[0].obj.CropBox]
    assert cropbox == pytest.approx([x0, PAGE_H - bottom, x1, PAGE_H - top], abs=0.01)

    if variant in BOX_VARIANTS:
        with pdfplumber.open(out) as exported, pdfplumber.open(ORIGINAL) as original:
            exported_page = exported.pages[0]
            chars = exported_page.crop(exported_page.cropbox).chars
            expected = original.pages[0].crop(bbox).chars
        assert [c["text"] for c in chars] == [c["text"] for c in expected]


def _render_saved_pdf(path):
    pypdfium2 = pytest.importorskip("pypdfium2")
    document = pypdfium2.PdfDocument(str(path))
    try:
        # Same rasterizer options as natural-pdf's renders (no antialiasing).
        bitmap = document[0].render(
            scale=1, no_smoothtext=True, no_smoothpath=True, no_smoothimage=True
        )
        return bitmap.to_pil().convert("RGB")
    finally:
        document.close()


def test_region_pdf_export_does_not_reveal_cropped_margins(tmp_path):
    # The full-page region extends past the CropBox [50, 100, 562, 742]; the
    # export must show what the preview shows, not the hidden margins.
    page = _open("cropbox").pages[0]
    region = page.to_region()
    preview = region.render(resolution=72, crop=True)
    out = tmp_path / "clipped.pdf"
    region.save_pdf(str(out))

    saved = _render_saved_pdf(out)
    assert saved.size == preview.size == (512, 642)
    _assert_same_pixels(saved, preview, min_ink=0.01)


@pytest.mark.parametrize("whole_page", [True, False])
def test_region_pdf_export_keeps_view_rotation(whole_page, tmp_path):
    page = _open("cropbox").pages[0].rotate(90)
    if whole_page:
        region = page.to_region()
    else:
        # Whole-point edges: the preview snaps crops to the pixel grid, the
        # saved CropBox does not, and a sub-pixel shift dominates a 10 px strip.
        x0, top, x1, bottom = _map_bbox(_line_bbox(), "rotate90")
        region = page.create_region(int(x0), int(top), int(x1) + 1, int(bottom) + 1)
    preview = region.render(resolution=72, crop=True)
    out = tmp_path / "rotated.pdf"
    region.save_pdf(str(out))

    saved = _render_saved_pdf(out)
    assert saved.size == preview.size
    _assert_same_pixels(saved, preview, min_ink=0.01)


def test_region_pdf_export_outside_visible_area_raises(tmp_path):
    page = _open("cropbox").pages[0]
    # Above the CropBox's top edge (element top 0).
    region = page.create_region(100, -40, 200, -10)
    with pytest.raises(ValueError, match="Invalid crop bounds"):
        region.render(resolution=72, crop=True)
    with pytest.raises(ValueError, match="Invalid crop bounds"):
        region.save_pdf(str(tmp_path / "empty.pdf"))


@pytest.mark.parametrize("variant", BOX_VARIANTS)
def test_region_pdf_whiteout_keeps_the_region_visible(variant, tmp_path):
    bbox = _line_bbox()
    page = _open(variant).pages[0]
    region = page.create_region(*_map_bbox(bbox, variant))
    out = tmp_path / "whiteout.pdf"
    region.save_pdf(str(out), method="whiteout")

    expected = _open("original").pages[0].region(*bbox).render(resolution=72, crop=True)
    exported = PDF(str(out)).pages[0]
    _assert_same_pixels(
        exported.create_region(*region.bbox).render(resolution=72, crop=True), expected
    )
    # Everything outside the region is white.
    outside = _gray(exported.render(resolution=72))
    assert (outside < 128).sum() < 1.2 * (_gray(expected) < 128).sum()


@pytest.mark.ocr
@pytest.mark.slow
@pytest.mark.parametrize("variant", BOX_VARIANTS)
def test_searchable_pdf_text_layer_matches_ocr_words(variant, tmp_path):
    pytest.importorskip("rapidocr")
    page = _open(variant).pages[0]
    page.apply_ocr(engine="rapidocr", resolution=144)
    ocr_words = {}
    for element in page.find_all("text[source=ocr]"):
        ocr_words.setdefault(element.text.split()[0], []).append(element)
    out = tmp_path / "searchable.pdf"
    page.save_searchable(str(out), dpi=72)

    # The output page is the rendered (visible) area at 72 dpi, which is
    # element space.
    offsets = []
    with pdfplumber.open(out) as searchable:
        for word in searchable.pages[0].extract_words():
            matches = ocr_words.get(word["text"])
            if not matches or len(matches) > 1:
                continue
            element = matches[0]
            offsets.append((word["x0"] - element.x0, word["top"] - element.top))
    assert len(offsets) >= 5
    dx = float(np.median([o[0] for o in offsets]))
    dy = float(np.median([o[1] for o in offsets]))
    assert abs(dx) <= 3 and abs(dy) <= 3, (dx, dy)


def test_region_layout_text_measures_from_the_region_origin_once():
    """Moving a region's left edge by 10pt shifts layout text by about one column."""
    from natural_pdf import PDF

    page = PDF(str(ORIGINAL)).pages[0]

    def indents(x0):
        text = page.region(x0, 150, page.width, 230).extract_text(layout=True)
        return [len(ln) - len(ln.lstrip()) for ln in text.splitlines()[1:4] if ln.strip()]

    at_zero, at_ten = indents(0), indents(10)
    assert at_zero and len(at_zero) == len(at_ten)
    # pdfplumber's default x_density is 7.25pt per column, so 10pt is one column.
    assert [a - b for a, b in zip(at_zero, at_ten)] == [1] * len(at_zero)


def test_default_ocr_keeps_text_outside_the_cropbox():
    """Full-page OCR replaces text centred on the visible page; text outside survives."""
    pytest.importorskip("rapidocr")
    page = _open("cropbox_hidden_text").pages[0]

    def centred_inside(w):
        cx, cy = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
        return 0 <= cx <= page.width and 0 <= cy <= page.height

    before = page.find_all("text")
    hidden = sorted(w.text for w in before if not centred_inside(w))
    assert {"HidLeft", "HiddenBelow"} <= set(hidden)
    assert any(centred_inside(w) for w in before)

    for _ in range(2):
        page.apply_ocr(engine="rapidocr")
        words = page.find_all("text")
        native = [w for w in words if getattr(w, "source", None) != "ocr"]
        assert sorted(w.text for w in native) == hidden
        assert any(getattr(w, "source", None) == "ocr" for w in words)
        text = page.extract_text()
        assert "HidLeft" in text and "HiddenBelow" in text


def test_tables_stop_at_the_visible_page_unless_a_region_reaches_outside():
    """Page tables match the screen; a region placed past the CropBox reads there."""
    from natural_pdf import PDF
    from natural_pdf.elements.region import Region

    expected = [list(row) for row in PDF(str(ORIGINAL)).pages[0].extract_table()]
    assert expected and expected[0][0] == "Statute"

    page = _open("cropbox_hides_table").pages[0]
    assert page.height < 400
    page_cells = {cell for row in page.extract_table() for cell in row if cell}
    assert "Statute" not in page_cells

    below = Region(page, (0, page.height, page.width, 792))
    assert [list(row) for row in below.extract_table()] == expected
