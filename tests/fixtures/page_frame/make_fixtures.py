"""Build the page-geometry test PDFs from ``pdfs/01-practice.pdf``.

Each variant is page 1 of ``pdfs/01-practice.pdf`` with one page-box or
``/Rotate`` change; ``vertical_text`` is a synthetic page. Nothing is
committed: tests call these functions and write into a temporary directory.

    from tests.fixtures.page_frame import make_fixtures
    path = make_fixtures.vertical_text(tmp_dir / "vertical_text.pdf")

Requires pikepdf (the ``export`` extra).
"""

from pathlib import Path
from typing import Callable, Dict, Union

import pikepdf

SOURCE = Path(__file__).resolve().parents[3] / "pdfs" / "01-practice.pdf"

PathLike = Union[str, Path]


def _add_text(pdf: pikepdf.Pdf, page: pikepdf.Page, ops: str) -> None:
    """Append text drawn in Helvetica (resource /FNPF) to ``page``."""
    if pikepdf.Name.Resources not in page.obj:
        page.obj[pikepdf.Name.Resources] = pikepdf.Dictionary()
    resources = page.obj[pikepdf.Name.Resources]
    if pikepdf.Name.Font not in resources:
        resources[pikepdf.Name.Font] = pikepdf.Dictionary()
    fonts = resources[pikepdf.Name.Font]
    fonts[pikepdf.Name("/FNPF")] = pdf.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding,
        )
    )
    # Isolate the original content's graphics state from the added text.
    page.contents_add(pikepdf.Stream(pdf, b"q\n"), prepend=True)
    page.contents_add(pikepdf.Stream(pdf, b"Q\n" + ops.encode("latin-1")))


def _variant(path: PathLike, **boxes) -> Path:
    """Save page 1 of the source PDF with the given page entries set."""
    with pikepdf.open(SOURCE) as pdf:
        del pdf.pages[1:]
        page = pdf.pages[0]
        for key, value in boxes.items():
            page.obj[pikepdf.Name("/" + key)] = (
                pikepdf.Array(value) if isinstance(value, list) else value
            )
        pdf.save(path, deterministic_id=True)
    return Path(path)


def cropbox(path: PathLike) -> Path:
    """CropBox inset with asymmetric top/bottom margins."""
    return _variant(path, CropBox=[50, 100, 562, 742])


def mediabox_offset(path: PathLike) -> Path:
    """MediaBox with a non-zero origin, extended 100 pt below y=0.

    All original content stays on the page; pdfplumber reports the page bbox
    as (0, 100, 612, 992).
    """
    return _variant(path, MediaBox=[0, -100, 612, 792])


def negative_origin(path: PathLike) -> Path:
    """MediaBox starting at negative x and y, plus the word NegXText at x=-45."""
    with pikepdf.open(SOURCE) as pdf:
        del pdf.pages[1:]
        page = pdf.pages[0]
        page.obj[pikepdf.Name.MediaBox] = pikepdf.Array([-50, -20, 600, 792])
        _add_text(pdf, page, "BT /FNPF 14 Tf 1 0 0 1 -45 400 Tm (NegXText) Tj ET\n")
        pdf.save(path, deterministic_id=True)
    return Path(path)


def rotate90(path: PathLike) -> Path:
    return _variant(path, Rotate=90)


def rotate180(path: PathLike) -> Path:
    return _variant(path, Rotate=180)


def rotate270(path: PathLike) -> Path:
    return _variant(path, Rotate=270)


def cropbox_rotate90(path: PathLike) -> Path:
    """The cropbox() inset seen with /Rotate 90."""
    return _variant(path, CropBox=[50, 100, 562, 742], Rotate=90)


def cropbox_hidden_text(path: PathLike) -> Path:
    """The cropbox() inset plus two words drawn wholly outside the CropBox.

    HiddenBelow sits under the CropBox's bottom edge (user y=60) and HidLeft
    left of its left edge (user x=5..about 35).
    """
    with pikepdf.open(SOURCE) as pdf:
        del pdf.pages[1:]
        page = pdf.pages[0]
        page.obj[pikepdf.Name.CropBox] = pikepdf.Array([50, 100, 562, 742])
        _add_text(
            pdf,
            page,
            "BT /FNPF 12 Tf 1 0 0 1 200 60 Tm (HiddenBelow) Tj ET\n"
            "BT /FNPF 8 Tf 1 0 0 1 5 400 Tm (HidLeft) Tj ET\n",
        )
        pdf.save(path, deterministic_id=True)
    return Path(path)


def cropbox_hides_table(path: PathLike) -> Path:
    """Page 1 with a CropBox over its top half, leaving the violations table out.

    The table sits below user y=400, so in the visible frame it lies past the
    page's bottom edge (element top > height).
    """
    with pikepdf.open(SOURCE) as pdf:
        del pdf.pages[1:]
        pdf.pages[0].obj[pikepdf.Name.CropBox] = pikepdf.Array([0, 400, 612, 792])
        pdf.save(path, deterministic_id=True)
    return Path(path)


def vertical_text(path: PathLike) -> Path:
    """One Letter page with a horizontal line and two vertical lines of text."""
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    _add_text(
        pdf,
        pdf.pages[0],
        "BT /FNPF 14 Tf 1 0 0 1 72 720 Tm (Horizontal heading text) Tj ET\n"
        # Text matrix rotated +90 degrees: reads bottom to top.
        "BT /FNPF 14 Tf 0 1 -1 0 300 200 Tm (Vertical upward words) Tj ET\n"
        # Text matrix rotated -90 degrees: reads top to bottom.
        "BT /FNPF 14 Tf 0 -1 1 0 400 600 Tm (Vertical downward words) Tj ET\n",
    )
    pdf.save(path, deterministic_id=True)
    return Path(path)


VARIANTS: Dict[str, Callable[[PathLike], Path]] = {
    "cropbox": cropbox,
    "mediabox_offset": mediabox_offset,
    "negative_origin": negative_origin,
    "rotate90": rotate90,
    "rotate180": rotate180,
    "rotate270": rotate270,
    "cropbox_rotate90": cropbox_rotate90,
    "cropbox_hidden_text": cropbox_hidden_text,
    "cropbox_hides_table": cropbox_hides_table,
    "vertical_text": vertical_text,
}


def build_all(out_dir: PathLike) -> Dict[str, Path]:
    """Write every variant to ``out_dir/<name>.pdf`` and return the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {name: make(out / f"{name}.pdf") for name, make in VARIANTS.items()}
