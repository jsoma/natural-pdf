"""One coordinate frame per page.

Natural PDF works in three coordinate spaces:

* **Element space**: ``(x0, top, x1, bottom)`` with the y axis pointing down,
  ``/Rotate`` applied and the origin at the top-left of the visible area
  (the CropBox clipped to the MediaBox). ``page.width`` and ``page.height``
  are the visible size. Objects that lie partly or wholly outside the visible
  area keep their position, so their coordinates can be negative or exceed
  the page size.
* **Image space**: pixels of a rendered page. A render covers the visible area
  with ``/Rotate`` applied, which is what pdfium and
  ``pdfplumber.Page.to_image`` produce, so a full-page render's pixels are
  element coordinates times ``resolution / 72``.
* **User space**: the PDF's own unrotated coordinates (y axis up). Exporters
  write in this space.

:func:`visible_plumber_page` builds the pdfplumber page that puts elements in
element space; :class:`PageFrame` holds the mapping between the three spaces
for one page.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

Bounds = Tuple[float, float, float, float]

# Linear part of the user -> element map for each clockwise /Rotate value:
# element_x = a * user_x + b * user_y, element_y = c * user_x + d * user_y.
_LINEAR = {
    0: (1.0, 0.0, 0.0, -1.0),
    90: (0.0, 1.0, 1.0, 0.0),
    180: (-1.0, 0.0, 0.0, 1.0),
    270: (0.0, -1.0, -1.0, 0.0),
}


def _rect(values: Sequence[Any]) -> Bounds:
    x0, y0, x1, y1 = (float(v) for v in values)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _intersect(a: Bounds, b: Bounds) -> Optional[Bounds]:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


# Set on a pdfminer page object cloned by visible_plumber_page(): the visible
# area and the file's MediaBox, both in user space.
_VISIBLE_RECT_ATTR = "_npdf_visible_rect"
_MEDIA_RECT_ATTR = "_npdf_media_rect"


def visible_plumber_page(page: Any) -> Any:
    """Return a pdfplumber page whose coordinates start at the visible area.

    pdfplumber places objects relative to the MediaBox, so on a page with a
    CropBox, or a MediaBox that does not start at (0, 0), element coordinates
    and ``page.width``/``page.height`` disagree with what a render shows. This
    rebuilds the page from a copy of its pdfminer page object whose MediaBox
    is the visible rectangle (CropBox clipped to MediaBox): pdfminer builds
    its device transform from that box and ``/Rotate``, so every char, rect,
    line, curve and image comes out relative to the visible top-left. Nothing
    is parsed here, and no object is dropped: content outside the visible
    area keeps coordinates outside ``(0, 0, width, height)``.

    The copy's ``attrs`` carry a synthetic ``MediaBox`` ``[0, 0, w, h]`` and no
    other page boxes, because pdfplumber reads its boxes from ``attrs`` and
    would otherwise shift objects back by the MediaBox origin. pdfplumber's
    ``annots`` and ``hyperlinks`` on the returned page still use the file's
    coordinates; natural-pdf does not read them.

    Pages that are already visible copies (for example a ``Page.rotate()``
    view), cropped pdfplumber pages and objects without a pdfminer page are
    returned unchanged.
    """
    page_obj = getattr(page, "page_obj", None)
    attrs = getattr(page_obj, "attrs", None)
    if (
        not isinstance(attrs, dict)
        or "MediaBox" not in attrs
        or getattr(page_obj, _VISIBLE_RECT_ATTR, None) is not None
        or not getattr(page, "is_original", True)
    ):
        return page

    from pdfplumber.utils import resolve_all

    from natural_pdf.core.native_page import NativePage

    media = _rect(resolve_all(attrs["MediaBox"]))
    raw_crop = resolve_all(attrs.get("CropBox"))
    visible = (_intersect(_rect(raw_crop), media) if raw_crop is not None else None) or media

    clone = copy.copy(page_obj)
    clone_attrs = dict(attrs)
    clone_attrs["MediaBox"] = [0, 0, visible[2] - visible[0], visible[3] - visible[1]]
    for key in ("CropBox", "TrimBox", "BleedBox", "ArtBox"):
        clone_attrs.pop(key, None)
    clone.attrs = clone_attrs
    clone.mediabox = list(visible)
    clone.cropbox = list(visible)
    setattr(clone, _VISIBLE_RECT_ATTR, visible)
    setattr(clone, _MEDIA_RECT_ATTR, media)
    return NativePage(
        page.pdf,
        clone,
        page_number=page.page_number,
        initial_doctop=page.initial_doctop,
    )


@dataclass(frozen=True)
class PageFrame:
    """Maps one page between element, image and PDF user space.

    Attributes:
        rotation: Effective clockwise ``/Rotate`` (0, 90, 180 or 270).
        offset: Translation of the user -> element map.
        bounds: Page bounds in element space (pdfplumber ``page.bbox``).
        visible: The rendered area in element space.
    """

    rotation: int
    offset: Tuple[float, float]
    bounds: Bounds
    visible: Bounds

    @classmethod
    def from_boxes(
        cls,
        mediabox: Sequence[float],
        cropbox: Optional[Sequence[float]] = None,
        rotation: int = 0,
        *,
        element_mediabox: Sequence[float],
        bounds: Optional[Sequence[float]] = None,
    ) -> "PageFrame":
        """Build a frame from user-space page boxes.

        ``element_mediabox`` is the MediaBox as pdfplumber reports it
        (``page.mediabox``); it fixes where pdfplumber puts the origin.
        """
        rotation = int(rotation or 0) % 360
        if rotation not in _LINEAR:
            raise ValueError(f"Unsupported page rotation: {rotation}")
        media = _rect(mediabox)
        target = _rect(element_mediabox)
        a, b, c, d = _LINEAR[rotation]
        corners = [(a * x + b * y, c * x + d * y) for x in media[::2] for y in media[1::2]]
        offset = (
            target[0] - min(p[0] for p in corners),
            target[1] - min(p[1] for p in corners),
        )
        frame = cls(rotation, offset, _rect(bounds) if bounds else target, target)
        crop = _intersect(_rect(cropbox), media) if cropbox is not None else None
        visible = frame.from_user(crop or media)
        return cls(rotation, offset, frame.bounds, visible)

    @classmethod
    def for_page(cls, page: Any) -> "PageFrame":
        """Return the frame of a natural-pdf ``Page`` or a pdfplumber page."""
        plumber_page = getattr(page, "_page", page)
        bounds = tuple(float(v) for v in plumber_page.bbox)
        page_obj = getattr(plumber_page, "page_obj", None)
        attrs = getattr(page_obj, "attrs", None)
        mediabox = getattr(plumber_page, "mediabox", None)
        visible_rect = getattr(page_obj, _VISIBLE_RECT_ATTR, None)
        if visible_rect is not None and mediabox is not None:
            # A visible_plumber_page() copy: its attrs boxes are synthetic.
            return cls.from_boxes(
                visible_rect,
                None,
                int(getattr(plumber_page, "rotation", 0) or 0),
                element_mediabox=mediabox,
                bounds=bounds,
            )
        if isinstance(attrs, dict) and "MediaBox" in attrs and mediabox is not None:
            from pdfplumber.utils import resolve_all

            raw_media = resolve_all(attrs.get("MediaBox"))
            raw_crop = resolve_all(attrs.get("CropBox"))
            return cls.from_boxes(
                raw_media,
                raw_crop,
                int(getattr(plumber_page, "rotation", 0) or 0),
                element_mediabox=mediabox,
                bounds=bounds,
            )
        # Derived pages (for example a rotated Region view) carry no PDF boxes:
        # their render covers their own bounds.
        return cls(0, (0.0, 0.0), bounds, bounds)

    @classmethod
    def content_bounds(cls, page: Any) -> Bounds:
        """Element-space box of everything the page's content can place.

        This is the file's MediaBox, which reaches past the visible page on a
        page with a CropBox. Page-wide text extraction reads this box so that
        content outside the CropBox is still extracted.
        """
        plumber_page = getattr(page, "_page", page)
        frame = cls.for_page(page)
        media = getattr(getattr(plumber_page, "page_obj", None), _MEDIA_RECT_ATTR, None)
        if media is None:
            return frame.bounds
        x0, top, x1, bottom = frame.from_user(media)
        b = frame.bounds
        return (min(x0, b[0]), min(top, b[1]), max(x1, b[2]), max(bottom, b[3]))

    # -- element <-> PDF user space -------------------------------------

    def to_user(self, bbox: Sequence[float]) -> Bounds:
        """Map an element-space bbox to a user-space rect ``(x0, y0, x1, y1)``."""
        a, b, c, d = _LINEAR[self.rotation]
        x0, top, x1, bottom = (float(v) for v in bbox)
        points = []
        for ex in (x0, x1):
            for ey in (top, bottom):
                u, v = ex - self.offset[0], ey - self.offset[1]
                # The linear maps are orthogonal, so the inverse is the transpose.
                points.append((a * u + c * v, b * u + d * v))
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return (min(xs), min(ys), max(xs), max(ys))

    def from_user(self, rect: Sequence[float]) -> Bounds:
        """Map a user-space rect ``(x0, y0, x1, y1)`` to an element-space bbox."""
        a, b, c, d = _LINEAR[self.rotation]
        x0, y0, x1, y1 = (float(v) for v in rect)
        points = [
            (a * x + b * y + self.offset[0], c * x + d * y + self.offset[1])
            for x in (x0, x1)
            for y in (y0, y1)
        ]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return (min(xs), min(ys), max(xs), max(ys))

    # -- element <-> image ----------------------------------------------

    def clip_to_visible(self, bbox: Sequence[float]) -> Optional[Bounds]:
        """Clip an element-space bbox to the rendered area, or None if outside."""
        return _intersect(_rect(bbox), self.visible)

    def to_pixels(
        self,
        bbox: Sequence[float],
        scale: float,
        origin: Optional[Sequence[float]] = None,
    ) -> Bounds:
        """Map an element-space bbox to pixels of a render at ``scale`` px/pt.

        ``origin`` is the element-space top-left of the rendered image; it
        defaults to the visible area (a full-page render). Pass the crop box's
        top-left for a cropped render.
        """
        ox, oy = (origin or self.visible)[:2]
        x0, top, x1, bottom = bbox
        return (
            (x0 - ox) * scale,
            (top - oy) * scale,
            (x1 - ox) * scale,
            (bottom - oy) * scale,
        )

    def from_pixels(
        self,
        bbox: Sequence[float],
        scale: float,
        origin: Optional[Sequence[float]] = None,
    ) -> Bounds:
        """Inverse of :meth:`to_pixels`."""
        ox, oy = (origin or self.visible)[:2]
        x0, top, x1, bottom = bbox
        return (
            x0 / scale + ox,
            top / scale + oy,
            x1 / scale + ox,
            bottom / scale + oy,
        )


__all__ = ["Bounds", "PageFrame", "visible_plumber_page"]
