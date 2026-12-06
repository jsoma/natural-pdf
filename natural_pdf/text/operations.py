# natural_pdf/utils/text_extraction.py
import logging
import math
import re
import unicodedata
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
)

from natural_pdf.text.contracts import ContentFilter
from natural_pdf.text.pipeline import filter_text
from natural_pdf.utils.bidi_mirror import mirror_brackets

if TYPE_CHECKING:
    from natural_pdf.elements.region import Region  # Use type hint

logger = logging.getLogger(__name__)

_MULTI_SPACE = re.compile(r"[^\S\n]+")  # runs of whitespace that aren't newlines
_MULTI_NEWLINE = re.compile(r"\n{3,}")  # 3+ consecutive newlines
_EXCLUSION_BUCKET_HEIGHT = 20
_EXCLUSION_MAX_BUCKETS_PER_REGION = 256


def normalize_whitespace(text: str) -> str:
    """Collapse redundant whitespace for feeding into NLI / classification models.

    - Runs of spaces/tabs (but not newlines) → single space
    - 3+ consecutive newlines → double newline
    - Strip leading/trailing whitespace
    """
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


def filter_chars_spatially(
    char_dicts: List[Dict[str, Any]],
    exclusion_regions: List["Region"],
    target_region: Optional["Region"] = None,
    debug: bool = False,
) -> List[Dict[str, Any]]:
    """
    Filters a list of character dictionaries spatially based on exclusions
    and an optional target region.

    Args:
        char_dicts: List of character dictionaries to filter.
        exclusion_regions: List of Region objects to exclude characters from.
        target_region: Optional Region object. If provided, only characters within
                       this region (respecting polygons) are kept.
        debug: Enable debug logging.

    Returns:
        Filtered list of character dictionaries.
    """
    if not char_dicts:
        return []

    initial_count = len(char_dicts)
    filtered_chars = char_dicts

    # 1. Filter by Target Region (if provided)
    if target_region:
        tx0, ttop, tx1, tbot = target_region.bbox
        target_is_polygon = target_region.has_polygon  # Check once
        region_filtered_chars: List[Dict[str, Any]] = []
        append = region_filtered_chars.append
        if target_is_polygon:
            is_point_inside = target_region.is_point_inside
            for char_dict in filtered_chars:
                try:
                    x0 = char_dict["x0"]
                    top = char_dict["top"]
                    x1 = char_dict["x1"]
                    bottom = char_dict["bottom"]
                except KeyError:
                    if debug:
                        logger.warning(
                            f"Skipping char due to missing geometry: {char_dict.get('text', '?')}"
                        )
                    continue
                ol = x0 if x0 > tx0 else tx0
                or_ = x1 if x1 < tx1 else tx1
                if ol > or_:
                    continue
                ot = top if top > ttop else ttop
                ob = bottom if bottom < tbot else tbot
                if ot > ob or (ol == or_ and ot == ob):
                    continue
                if is_point_inside((x0 + x1) / 2, (top + bottom) / 2):
                    append(char_dict)
        else:
            # Rectangular region - check center is inside bbox using strict upper
            # inequality to exclude characters that merely touch the region edge.
            for char_dict in filtered_chars:
                try:
                    x0 = char_dict["x0"]
                    top = char_dict["top"]
                    x1 = char_dict["x1"]
                    bottom = char_dict["bottom"]
                except KeyError:
                    if debug:
                        logger.warning(
                            f"Skipping char due to missing geometry: {char_dict.get('text', '?')}"
                        )
                    continue
                ol = x0 if x0 > tx0 else tx0
                or_ = x1 if x1 < tx1 else tx1
                if ol > or_:
                    continue
                ot = top if top > ttop else ttop
                ob = bottom if bottom < tbot else tbot
                if ot > ob or (ol == or_ and ot == ob):
                    continue
                if tx0 <= (x0 + x1) / 2 < tx1 and ttop <= (top + bottom) / 2 < tbot:
                    append(char_dict)
        filtered_chars = region_filtered_chars
        if debug:
            logger.debug(
                f"filter_chars_spatially: {len(filtered_chars)}/{initial_count} chars remaining after target region filter."
            )
        if not filtered_chars:
            return []

    # 2. Filter by Exclusions (if any)
    if exclusion_regions:
        from natural_pdf.core.geometry_mixin import RegionGeometryMixin
        from natural_pdf.elements.base import Element

        rect_point_methods = (RegionGeometryMixin.is_point_inside, Element.is_point_inside)
        rect_exclusions: List[Tuple[float, float, float, float, Any]] = []
        custom_exclusions: List[Tuple[float, float, float, float, Any, Any]] = []
        ux0 = float("inf")
        utop = float("inf")
        ux1 = float("-inf")
        ubot = float("-inf")

        for exclusion in exclusion_regions:
            ex0, etop, ex1, ebot = exclusion.bbox
            if ex0 > ex1 or etop > ebot:
                continue
            if ex0 < ux0:
                ux0 = ex0
            if etop < utop:
                utop = etop
            if ex1 > ux1:
                ux1 = ex1
            if ebot > ubot:
                ubot = ebot
            if (
                not getattr(exclusion, "has_polygon", False)
                and getattr(type(exclusion), "is_point_inside", None) in rect_point_methods
            ):
                rect_exclusions.append((ex0, etop, ex1, ebot, exclusion))
            else:
                custom_exclusions.append(
                    (ex0, etop, ex1, ebot, exclusion.is_point_inside, exclusion)
                )

        final_chars: List[Dict[str, Any]] = []
        append = final_chars.append

        if not rect_exclusions and not custom_exclusions:
            for char_dict in filtered_chars:
                if (
                    "x0" in char_dict
                    and "top" in char_dict
                    and "x1" in char_dict
                    and "bottom" in char_dict
                ):
                    append(char_dict)
        else:
            use_buckets = len(rect_exclusions) > 4
            buckets: Dict[int, List[Tuple[float, float, float, float, Any]]] = {}
            wide_rect_exclusions: List[Tuple[float, float, float, float, Any]] = []
            bucket_h = _EXCLUSION_BUCKET_HEIGHT
            bucket_min_y = float("inf")
            bucket_max_y = float("-inf")
            if use_buckets:
                floor = math.floor
                isfinite = math.isfinite
                for entry in rect_exclusions:
                    etop = entry[1]
                    ebot = entry[3]
                    if not (isfinite(etop) and isfinite(ebot)):
                        wide_rect_exclusions.append(entry)
                        continue
                    b_start = floor(etop / bucket_h)
                    b_end = floor(ebot / bucket_h)
                    if b_end - b_start > _EXCLUSION_MAX_BUCKETS_PER_REGION:
                        wide_rect_exclusions.append(entry)
                    else:
                        if etop < bucket_min_y:
                            bucket_min_y = etop
                        if ebot > bucket_max_y:
                            bucket_max_y = ebot
                        for b in range(b_start, b_end + 1):
                            bucket = buckets.get(b)
                            if bucket is None:
                                buckets[b] = [entry]
                            else:
                                bucket.append(entry)

            has_custom = bool(custom_exclusions)
            floor = math.floor
            buckets_get = buckets.get

            for char_dict in filtered_chars:  # Process only chars within target
                try:
                    x0 = char_dict["x0"]
                    top = char_dict["top"]
                    x1 = char_dict["x1"]
                    bottom = char_dict["bottom"]
                except KeyError:
                    continue

                if not has_custom:
                    cx = (x0 + x1) / 2
                    cy = (top + bottom) / 2
                    if not (ux0 <= cx <= ux1 and utop <= cy <= ubot):
                        append(char_dict)
                        continue
                else:
                    ul = x0 if x0 > ux0 else ux0
                    ur = x1 if x1 < ux1 else ux1
                    if ul > ur:
                        append(char_dict)
                        continue
                    ut = top if top > utop else utop
                    ub = bottom if bottom < ubot else ubot
                    if ut > ub or (ul == ur and ut == ub):
                        append(char_dict)
                        continue
                    cx = (x0 + x1) / 2
                    cy = (top + bottom) / 2

                is_excluded = False

                if use_buckets:
                    if buckets and bucket_min_y <= cy <= bucket_max_y:
                        candidates = buckets_get(floor(cy / bucket_h))
                        if candidates is not None:
                            for ex0, etop, ex1, ebot, _excl in candidates:
                                if ex0 <= cx <= ex1 and etop <= cy <= ebot:
                                    ol = x0 if x0 > ex0 else ex0
                                    or_ = x1 if x1 < ex1 else ex1
                                    if ol <= or_:
                                        ot = top if top > etop else etop
                                        ob = bottom if bottom < ebot else ebot
                                        if ot <= ob and (ol < or_ or ot < ob):
                                            is_excluded = True
                                            if debug:
                                                char_text = char_dict.get("text", "?")
                                                logger.debug(
                                                    f"  - Excluding char '{char_text}' at {(x0, top, x1, bottom)} due to overlap with exclusion {(ex0, etop, ex1, ebot)}"
                                                )
                                            break
                    if not is_excluded and wide_rect_exclusions:
                        for ex0, etop, ex1, ebot, _excl in wide_rect_exclusions:
                            if ex0 <= cx <= ex1 and etop <= cy <= ebot:
                                ol = x0 if x0 > ex0 else ex0
                                or_ = x1 if x1 < ex1 else ex1
                                if ol <= or_:
                                    ot = top if top > etop else etop
                                    ob = bottom if bottom < ebot else ebot
                                    if ot <= ob and (ol < or_ or ot < ob):
                                        is_excluded = True
                                        if debug:
                                            char_text = char_dict.get("text", "?")
                                            logger.debug(
                                                f"  - Excluding char '{char_text}' at {(x0, top, x1, bottom)} due to overlap with exclusion {(ex0, etop, ex1, ebot)}"
                                            )
                                        break
                elif rect_exclusions:
                    for ex0, etop, ex1, ebot, _excl in rect_exclusions:
                        if ex0 <= cx <= ex1 and etop <= cy <= ebot:
                            ol = x0 if x0 > ex0 else ex0
                            or_ = x1 if x1 < ex1 else ex1
                            if ol <= or_:
                                ot = top if top > etop else etop
                                ob = bottom if bottom < ebot else ebot
                                if ot <= ob and (ol < or_ or ot < ob):
                                    is_excluded = True
                                    if debug:
                                        char_text = char_dict.get("text", "?")
                                        logger.debug(
                                            f"  - Excluding char '{char_text}' at {(x0, top, x1, bottom)} due to overlap with exclusion {(ex0, etop, ex1, ebot)}"
                                        )
                                    break

                if not is_excluded and has_custom:
                    for ex0, etop, ex1, ebot, point_inside, _excl in custom_exclusions:
                        ol = x0 if x0 > ex0 else ex0
                        or_ = x1 if x1 < ex1 else ex1
                        if ol <= or_:
                            ot = top if top > etop else etop
                            ob = bottom if bottom < ebot else ebot
                            if ot <= ob and (ol < or_ or ot < ob) and point_inside(cx, cy):
                                is_excluded = True
                                if debug:
                                    char_text = char_dict.get("text", "?")
                                    logger.debug(
                                        f"  - Excluding char '{char_text}' at {(x0, top, x1, bottom)} due to overlap with exclusion {(ex0, etop, ex1, ebot)}"
                                    )
                                break

                if not is_excluded:
                    append(char_dict)

        filtered_chars = final_chars
        if debug:
            logger.debug(
                f"filter_chars_spatially: {len(filtered_chars)}/{initial_count} chars remaining after exclusion filter."
            )
        if not filtered_chars:
            return []

    return filtered_chars


def apply_content_filter_to_text(
    text: str,
    content_filter: Optional[ContentFilter],
) -> str:
    """Apply the public content-filter contract to a string.

    Regex filters remove matching spans. Callable filters receive one character
    at a time and return truthy values for characters that should be kept.
    Invalid filters raise instead of returning potentially sensitive,
    unfiltered text.
    """
    return filter_text(text, content_filter)


def _create_alt_text_char_dict(region, source_label: str = "alt_text") -> Dict[str, Any]:
    """Create a char_dict from a region's alt_text and bbox.

    Produces a single character dictionary suitable for the canonical spatial
    text pipeline. The format mirrors what ``Region.to_text_element`` builds.
    """
    page = region.page
    initial_doctop = getattr(getattr(page, "_page", None), "initial_doctop", 0)
    return {
        "text": region.alt_text,
        "x0": region.x0,
        "top": region.top,
        "x1": region.x1,
        "bottom": region.bottom,
        "doctop": region.top + initial_doctop,
        "width": region.x1 - region.x0,
        "height": region.bottom - region.top,
        "object_type": "char",
        "page_number": getattr(page, "page_number", 0),
        "fontname": "AltText",
        "size": 10.0,
        "upright": True,
        "direction": 1,
        "adv": region.x1 - region.x0,
        "source": source_label,
        # Keep the object that introduced synthetic text available to the
        # provenance resolver.  ``source`` above is intentionally a stable
        # public label; this private marker retains the concrete Region for
        # citations without changing the public char schema.
        "_natural_pdf_text_source": region,
        "confidence": 1.0,
        "stroking_color": (0, 0, 0),
        "non_stroking_color": (0, 0, 0),
    }


def _synthetic_space_char(
    prev_char: Dict[str, Any],
    next_char: Dict[str, Any],
) -> Dict[str, Any]:
    """Create a positioned space char between two native character dicts."""
    px0 = float(prev_char.get("x0", 0) or 0)
    px1 = float(prev_char.get("x1", px0) or px0)
    nx0 = float(next_char.get("x0", next_char.get("x1", px1)) or px1)
    size = float(prev_char.get("size", 0) or next_char.get("size", 0) or 0)
    if px1 < nx0:
        half_gap = (nx0 - px1) / 2
        # Keep wide cross-column spaces immediately after prev_char so they never
        # land inside text from an intermediate column on a visually adjacent row.
        offset = min(half_gap, 0.25 * size) if size > 0 else half_gap
        x = px1 + offset
        epsilon = min(1e-6, offset / 4) if offset > 0 else 1e-6
    elif px0 < nx0:
        x = (px0 + nx0) / 2
        epsilon = min(1e-6, (nx0 - px0) / 4)
    else:
        x = (px1 + nx0) / 2
        epsilon = 1e-6

    top = min(float(prev_char.get("top", 0) or 0), float(next_char.get("top", 0) or 0))
    bottom = max(
        float(prev_char.get("bottom", top) or top),
        float(next_char.get("bottom", top) or top),
    )

    space = dict(prev_char)
    space.update(
        {
            "text": " ",
            "x0": x - epsilon,
            "x1": x + epsilon,
            "top": top,
            "bottom": bottom,
            "width": 2 * epsilon,
            "height": bottom - top,
            "adv": 0,
            "object_type": "char",
        }
    )
    if "doctop" in prev_char:
        space["doctop"] = (
            float(prev_char.get("doctop", top) or top)
            - float(prev_char.get("top", top) or top)
            + top
        )
    return space


def _expand_word_chars_for_injected_spaces(
    char_dicts: List[Dict[str, Any]], word_text: str
) -> Optional[List[Dict[str, Any]]]:
    """Return chars plus synthetic spaces when word_text only adds spaces."""
    raw_text = "".join(c.get("text", "") for c in char_dicts)
    if not raw_text or word_text == raw_text:
        return char_dicts
    raw_non_ws = "".join(ch for ch in raw_text if not ch.isspace())
    if word_text.replace(" ", "") != raw_non_ws:
        return None

    expanded: List[Dict[str, Any]] = []
    raw_index = 0
    # Preserve any leading whitespace chars already present in char_dicts
    while raw_index < len(char_dicts) and (char_dicts[raw_index].get("text", "") or "").isspace():
        expanded.append(char_dicts[raw_index])
        raw_index += 1

    for char in word_text:
        if char == " ":
            if raw_index < len(char_dicts) and (
                char_dicts[raw_index].get("text", "") or ""
            ).isspace():
                while raw_index < len(char_dicts) and (
                    char_dicts[raw_index].get("text", "") or ""
                ).isspace():
                    expanded.append(char_dicts[raw_index])
                    raw_index += 1
                continue
            if raw_index <= 0 or raw_index >= len(char_dicts):
                return None
            expanded.append(_synthetic_space_char(char_dicts[raw_index - 1], char_dicts[raw_index]))
            continue

        if raw_index >= len(char_dicts) or char_dicts[raw_index].get("text", "") != char:
            return None
        expanded.append(char_dicts[raw_index])
        raw_index += 1

    # Preserve any trailing whitespace chars already present in char_dicts
    while raw_index < len(char_dicts) and (char_dicts[raw_index].get("text", "") or "").isspace():
        expanded.append(char_dicts[raw_index])
        raw_index += 1

    if raw_index != len(char_dicts):
        return None
    return expanded


def word_elements_to_textmap_char_dicts(word_elements: Iterable[Any]) -> List[Dict[str, Any]]:
    """Collect word chars while preserving word-engine-injected and boundary spaces.

    The word engine can merge tightly spaced glyphs and inject spaces into the
    word text, or record an explicit boundary space separating adjacent word
    elements without expanding ink-first word boxes. Feeding only the ink glyph
    chars back into chars_to_textmap loses those spaces, so we reinsert them
    here.
    """
    all_char_dicts: List[Dict[str, Any]] = []
    extend = all_char_dicts.extend
    append = all_char_dicts.append
    for word in word_elements:
        char_dicts = getattr(word, "_char_dicts", None)
        if not char_dicts:
            continue

        injected_ws = getattr(word, "_injected_ws", None)
        if isinstance(injected_ws, list) and injected_ws:
            extend(char_dicts)
            extend(injected_ws)
        elif getattr(word, "_from_word_engine", False):
            extend(char_dicts)
        else:
            char_dicts_list = list(char_dicts)
            word_obj = getattr(word, "_obj", {})
            word_text = word_obj.get("text") if isinstance(word_obj, dict) else None
            if not isinstance(word_text, str):
                word_text = getattr(word, "text", None)
            if isinstance(word_text, str):
                expanded = _expand_word_chars_for_injected_spaces(char_dicts_list, word_text)
                if expanded is not None:
                    extend(expanded)
                else:
                    extend(char_dicts_list)
            else:
                extend(char_dicts_list)

        trailing_ws = getattr(word, "_trailing_ws", None)
        if isinstance(trailing_ws, dict):
            append(trailing_ws)
    return all_char_dicts


def apply_bidi_processing(text: str) -> str:
    """Convert visual-order RTL text into logical order when needed."""

    if not text or text.isascii() or not text.strip():
        return text

    def _contains_rtl(s: str) -> bool:
        return any(unicodedata.bidirectional(ch) in ("R", "AL", "AN") for ch in s)

    if not _contains_rtl(text):
        return text

    from bidi.algorithm import get_display  # type: ignore

    processed_lines = []
    for line in text.split("\n"):
        if line.strip():
            base_dir = "R" if _contains_rtl(line) else "L"
            logical_line = get_display(line, base_dir=base_dir)
            if isinstance(logical_line, bytes):
                logical_line = logical_line.decode("utf-8", errors="ignore")
            processed_lines.append(mirror_brackets(logical_line))
        else:
            processed_lines.append(line)

    return "\n".join(processed_lines)


__all__ = [
    "filter_chars_spatially",
    "word_elements_to_textmap_char_dicts",
    "apply_content_filter_to_text",
    "apply_bidi_processing",
]
