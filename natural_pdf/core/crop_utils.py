from __future__ import annotations

from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Tuple, Union

from natural_pdf.core.interfaces import SupportsBBox
from natural_pdf.elements.base import extract_bbox

Bounds = Tuple[float, float, float, float]


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def _clamp_bbox(
    bbox: Bounds,
    width: float,
    height: float,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> Bounds:
    x0, y0, x1, y1 = bbox
    ox, oy = origin
    return (
        _clamp(x0, ox, ox + width),
        _clamp(y0, oy, oy + height),
        _clamp(x1, ox, ox + width),
        _clamp(y1, oy, oy + height),
    )


def resolve_crop_bbox(
    *,
    width: float,
    height: float,
    crop: Union[
        bool,
        int,
        float,
        SupportsBBox,
        Sequence[float],
        Mapping[str, Any],
        Literal["content", "wide"],
        None,
    ] = False,
    crop_bbox: Optional[Bounds] = None,
    content_bbox_fn: Optional[Callable[[], Optional[Bounds]]] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Bounds]:
    """Resolve a crop bounding box shared by pages/regions/flow regions.

    The result is clamped to the page bounds ``(origin, origin + size)``;
    ``origin`` is non-zero on pages whose MediaBox does not start at 0.
    """
    ox, oy = origin

    if crop_bbox is not None:
        return _clamp_bbox(crop_bbox, width, height, origin)

    if isinstance(crop, bool):
        if crop:
            content_bbox = content_bbox_fn() if content_bbox_fn else None
            if content_bbox:
                return _clamp_bbox(content_bbox, width, height, origin)
            return (ox, oy, ox + width, oy + height)
        return None

    content_bbox = content_bbox_fn() if content_bbox_fn else None

    if isinstance(crop, (int, float)):
        if content_bbox:
            padding = float(crop)
            x0, y0, x1, y1 = content_bbox
            return _clamp_bbox(
                (x0 - padding, y0 - padding, x1 + padding, y1 + padding), width, height, origin
            )
        return None

    if crop == "content" and content_bbox:
        return _clamp_bbox(content_bbox, width, height, origin)

    if crop == "wide" and content_bbox:
        _, y0, _, y1 = content_bbox
        return _clamp_bbox((ox, y0, ox + width, y1), width, height, origin)

    if crop not in (False, None, "content", "wide"):
        bbox = extract_bbox(crop)
        if bbox:
            return _clamp_bbox(bbox, width, height, origin)

    return None
