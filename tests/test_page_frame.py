"""Page geometry on CropBox, offset-MediaBox, negative-origin and rotated pages.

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

PAGE_W, PAGE_H = 612.0, 792.0

BOX_VARIANTS = ["cropbox", "mediabox_offset", "negative_origin"]
ROTATED_VARIANTS = ["rotate90", "rotate180", "rotate270", "cropbox_rotate90"]
ALL_VARIANTS = BOX_VARIANTS + ROTATED_VARIANTS

# Element-space translation of each box variant relative to the original page.
SHIFT = {"cropbox": (0.0, 0.0), "mediabox_offset": (0.0, 100.0), "negative_origin": (0.0, 20.0)}
ROTATION = {"rotate90": 90, "rotate180": 180, "rotate270": 270, "cropbox_rotate90": 90}
# Top-left of the rendered (visible) area in element space.
VISIBLE_ORIGIN = {
    "cropbox": (50.0, 50.0),
    "mediabox_offset": (0.0, 100.0),
    "negative_origin": (-50.0, 20.0),
    "rotate90": (0.0, 0.0),
    "rotate180": (0.0, 0.0),
    "rotate270": (0.0, 0.0),
    # CropBox [50, 100, 562, 742] seen with /Rotate 90.
    "cropbox_rotate90": (100.0, 50.0),
}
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
        return (PAGE_H - bottom, x0, PAGE_H - top, x1)
    if rotation == 180:
        return (PAGE_W - x1, PAGE_H - bottom, PAGE_W - x0, PAGE_H - top)
    return (top, PAGE_W - x1, bottom, PAGE_W - x0)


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
    ox, oy = VISIBLE_ORIGIN[variant]
    full = page.render(resolution=72)
    expected = full.crop(
        (int(bbox[0] - ox), int(bbox[1] - oy), int(bbox[2] - ox), int(bbox[3] - oy))
    )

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


def test_page_text_keeps_words_at_negative_x():
    page = _open("negative_origin").pages[0]
    word = page.find('text:contains("NegXText")')
    assert word is not None and word.x0 < 0

    assert "NegXText" in page.extract_text()
    assert "NegXText" in page.extract_text(layout=True)


def test_region_at_negative_x_extracts_text():
    page = _open("negative_origin").pages[0]

    # NegXText spans x -45..17 on the line at top 401.
    assert Region(page, (-50, 400, 18, 416)).extract_text() == "NegXText"
    assert page.region(-50, 400, 18, 416).bbox == (-50, 400, 18, 416)
    assert page.region(-50, 400, 18, 416).extract_text() == "NegXText"
    assert page.to_region().bbox == (-50, 20, 600, 832)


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
    # Above the CropBox's top edge (element top 50).
    region = page.create_region(100, 10, 200, 40)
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

    # The output page is the rendered (visible) area at 72 dpi.
    ox, oy = VISIBLE_ORIGIN[variant]
    offsets = []
    with pdfplumber.open(out) as searchable:
        for word in searchable.pages[0].extract_words():
            matches = ocr_words.get(word["text"])
            if not matches or len(matches) > 1:
                continue
            element = matches[0]
            offsets.append((word["x0"] - (element.x0 - ox), word["top"] - (element.top - oy)))
    assert len(offsets) >= 5
    dx = float(np.median([o[0] for o in offsets]))
    dy = float(np.median([o[1] for o in offsets]))
    assert abs(dx) <= 3 and abs(dy) <= 3, (dx, dy)
