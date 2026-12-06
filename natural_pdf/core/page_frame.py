"""One coordinate frame per page.

Natural PDF works in three coordinate spaces:

* **Element space**: pdfplumber coordinates ``(x0, top, x1, bottom)``. The y
  axis points down and ``/Rotate`` is already applied. The origin follows the
  MediaBox, so a page's bounds can start at a non-zero or negative point.
* **Image space**: pixels of a rendered page. A render covers the visible area
  (CropBox clipped to the MediaBox) with ``/Rotate`` applied, which is what
  pdfium and ``pdfplumber.Page.to_image`` produce.
* **User space**: the PDF's own unrotated coordinates (y axis up). Exporters
  write in this space.

:class:`PageFrame` holds the mapping between them for one page.
"""

from __future__ import annotations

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


__all__ = ["Bounds", "PageFrame"]
