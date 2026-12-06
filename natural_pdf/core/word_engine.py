from __future__ import annotations

import bisect
import logging
import math
import statistics
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from operator import itemgetter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pdfplumber.utils.text import LIGATURES

from natural_pdf.core.decoration_detector import DecorationDetector
from natural_pdf.elements.text import TextElement
from natural_pdf.text.operations import _synthetic_space_char
from natural_pdf.utils.bidi_mirror import mirror_brackets

logger = logging.getLogger(__name__)

CharDirection = str

# S4 spatial sweep-line parameters
ANGLE_TOL_DEG = 5.0
CARDINAL_SNAP_DEG = 0.05
BASELINE_RATIO = 0.40
ANCHOR_BASELINE_RATIO = 0.55
SIZE_RATIO_MAX = 1.60
CROSS_OVERLAP_SLACK = 0.15
WORD_GAP_MAX_EM = 0.15
WORD_GAP_MIN_EM = 0.07
WORD_GAP_ADV_RATIO = 0.35
DEFAULT_PHRASE_GAP_RATIO = 0.35
DEFAULT_FONT_ATTRS: Tuple[str, ...] = (
    "fontname",
    "size",
    "bold",
    "italic",
    "strike",
    "underline",
    "highlight",
)

# Compact tuple layout for projected glyphs (avoids 15-key dict allocation per glyph)
_G_SORT_KEY = 0  # Optional[Tuple[float, float, float]]
_G_C = 1  # Dict[str, Any]
_G_TEXT = 2  # str
_G_X0 = 3  # float
_G_TOP = 4  # float
_G_X1 = 5  # float
_G_BOTTOM = 6  # float
_G_U0 = 7  # float
_G_U1 = 8  # float
_G_ADV = 9  # float
_G_BASELINE = 10  # float
_G_V0 = 11  # float
_G_V1 = 12  # float
_G_SIZE = 13  # float (em)
_G_SPLIT_SIZE = 14  # float
_G_COMB = 15  # bool

_Glyph = Tuple[
    Optional[Tuple[float, float, float]],
    Dict[str, Any],
    str,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    bool,
]

_KEY_SORT = itemgetter(_G_SORT_KEY)
_KEY_LINE_ORDER = itemgetter(_G_U0, _G_BASELINE, _G_U1)
_KEY_U0 = itemgetter(_G_U0)
_ANCHOR_TO_BASELINE_SCALE = ANCHOR_BASELINE_RATIO / BASELINE_RATIO
_DEFAULT_SPLIT_ATTRS_SET = frozenset(DEFAULT_FONT_ATTRS)


class _SweepLine:
    __slots__ = (
        "glyphs",
        "first_baseline",
        "first_size",
        "last_baseline",
        "last_size",
        "last_u0",
        "last_u1",
        "last_adv",
        "last_v0",
        "last_v1",
        "bucket",
        "ordered_glyphs",
        "u0s",
        "ws_glyphs",
    )

    def __init__(self, first_glyph: _Glyph, bucket: int) -> None:
        self.glyphs: List[_Glyph] = [first_glyph]
        self.first_baseline: float = first_glyph[_G_BASELINE]
        self.first_size: float = first_glyph[_G_SIZE]
        self.last_baseline: float = first_glyph[_G_BASELINE]
        self.last_size: float = first_glyph[_G_SIZE]
        self.last_u0: float = first_glyph[_G_U0]
        self.last_u1: float = first_glyph[_G_U1]
        self.last_adv: float = first_glyph[_G_ADV]
        self.last_v0: float = first_glyph[_G_V0]
        self.last_v1: float = first_glyph[_G_V1]
        self.bucket: int = bucket
        self.ordered_glyphs: List[_Glyph] = []
        self.u0s: List[float] = []
        self.ws_glyphs: List[_Glyph] = []


@dataclass(frozen=True)
class WordEngineOptions:
    page_number: int
    x_tolerance: float
    y_tolerance: float
    keep_blank_chars: bool
    x_tolerance_ratio: Optional[float]
    y_tolerance_ratio: Optional[float]
    space_gap_ratio: Optional[float] = None
    explicit_x_tolerance: bool = False
    explicit_y_tolerance: bool = False
    mediabox_x0: float = 0.0
    mediabox_top: float = 0.0
    page_height: float = 0.0


def _has_rtl(text: str) -> bool:
    if text.isascii():
        return False
    return any(unicodedata.bidirectional(ch) in ("R", "AL", "AN") for ch in text)


def _has_strong_rtl(text: str) -> bool:
    if text.isascii():
        return False
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def _is_strong_ltr(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) == "L" for ch in text) and not _has_strong_rtl(text)


def _is_combining(text: str) -> bool:
    return bool(text) and not text.isascii() and unicodedata.combining(text[0]) != 0


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _glyph_angle(char_dict: Dict[str, Any]) -> float:
    matrix = char_dict.get("matrix")
    if matrix and len(matrix) >= 2:
        a = float(matrix[0])
        b = float(matrix[1])
        if b == 0.0 and a > 1e-9:
            return 0.0
        if abs(a) > 1e-9 or abs(b) > 1e-9:
            return math.degrees(math.atan2(b, a)) % 360.0
    return 0.0 if char_dict.get("upright", True) else 90.0


def _cluster_angles(
    items: List[Tuple[float, Dict[str, Any]]],
) -> List[Tuple[float, List[Dict[str, Any]]]]:
    """Cluster glyphs into continuous angle groups within ANGLE_TOL_DEG (circular)."""
    if not items:
        return []
    if all(ang == 0.0 for ang, _ in items):
        return [(0.0, [c for _, c in items])]

    items_sorted = sorted(items, key=itemgetter(0))
    clusters: List[List[Tuple[float, Dict[str, Any]]]] = []
    for ang, char_dict in items_sorted:
        if not clusters or _angle_diff_deg(ang, clusters[-1][-1][0]) > ANGLE_TOL_DEG:
            clusters.append([(ang, char_dict)])
        else:
            clusters[-1].append((ang, char_dict))

    # Wrap-around merge between last cluster near 360 and first near 0
    if (
        len(clusters) > 1
        and _angle_diff_deg(clusters[0][0][0], clusters[-1][-1][0]) <= ANGLE_TOL_DEG
    ):
        clusters[0] = clusters[-1] + clusters[0]
        clusters.pop()

    out: List[Tuple[float, List[Dict[str, Any]]]] = []
    for cluster in clusters:
        sx = sum(math.cos(math.radians(a)) for a, _ in cluster)
        sy = sum(math.sin(math.radians(a)) for a, _ in cluster)
        mean_ang = math.degrees(math.atan2(sy, sx)) % 360.0
        card = int(round(mean_ang / 90.0) * 90) % 360
        if _angle_diff_deg(mean_ang, float(card)) <= CARDINAL_SNAP_DEG:
            mean_ang = float(card)
        else:
            mean_ang = round(mean_ang, 2) % 360.0
        out.append((mean_ang, [c for _, c in cluster]))

    out.sort(key=lambda pair: (0 if pair[0] == 0.0 else 1, pair[0]))
    return out


def _direction_label(ang: float) -> CharDirection:
    if ang == 0.0:
        return "ltr"
    card = int(round(ang / 90.0) * 90) % 360
    if _angle_diff_deg(ang, float(card)) <= ANGLE_TOL_DEG:
        if card == 0:
            return "ltr"
        if card == 90:
            return "btt"
        if card == 180:
            return "rtl"
        if card == 270:
            return "ttb"
    return "ltr"


def _project_glyph_zero(
    char_dict: Dict[str, Any],
    mb_x0: float,
    mb_top: float,
    page_height: float,
    *,
    include_sort_key: bool = True,
) -> _Glyph:
    """Specialized 0-degree upright projection (ux=1, uy=0, vx=0, vy=1)."""
    x0 = float(char_dict.get("x0", 0.0))
    top = float(char_dict.get("top", 0.0))
    x1 = float(char_dict.get("x1", x0))
    bottom = float(char_dict.get("bottom", top))
    h = bottom - top
    if h < 0.0:
        h = 0.0

    matrix = char_dict.get("matrix")
    if matrix and len(matrix) >= 6 and page_height > 0.0:
        a = float(matrix[0])
        b = float(matrix[1])
        n = a if (b == 0.0 and a > 0.0) else math.hypot(a, b)
        u0 = float(matrix[4]) + mb_x0
        baseline = (page_height - float(matrix[5])) + mb_top
        raw_adv = char_dict.get("adv")
        adv = (float(raw_adv) if raw_adv else 0.0) * (n if n > 1e-9 else 1.0)
        em = h
        if em <= 1e-3:
            em = max(math.hypot(float(matrix[2]), float(matrix[3])), h, 1.0)
    else:
        u0 = x0
        baseline = bottom
        w = x1 - x0
        adv = w if w > 0.0 else 0.0
        if h > 1e-3:
            em = h
        else:
            raw_size = char_dict.get("size")
            if isinstance(raw_size, (int, float)) and float(raw_size) > 1e-3:
                em = float(raw_size)
            else:
                em = 1.0

    text = char_dict.get("text") or ""
    comb = bool(text) and not text.isascii() and unicodedata.combining(text[0]) != 0
    if adv <= 1e-6 and not comb:
        adv = abs(x1 - x0)
    if adv < 0.0:
        adv = 0.0
    u1 = u0 + adv

    if top <= bottom:
        v0, v1 = top, bottom
    else:
        v0, v1 = bottom, top

    raw_size = char_dict.get("size")
    if isinstance(raw_size, (int, float)) and float(raw_size) > 1e-3:
        split_size = round(float(raw_size), 2)
    else:
        split_size = round(em, 2)

    sort_key = (round(u0, 4), round(baseline, 4), round(u1, 4)) if include_sort_key else None
    return (
        sort_key,
        char_dict,
        text,
        x0,
        top,
        x1,
        bottom,
        u0,
        u1,
        adv,
        baseline,
        v0,
        v1,
        em,
        split_size,
        comb,
    )


def _project_glyph(
    char_dict: Dict[str, Any],
    ang: float,
    ux: float,
    uy: float,
    vx: float,
    vy: float,
    mb_x0: float,
    mb_top: float,
    page_height: float,
    *,
    include_sort_key: bool = True,
) -> _Glyph:
    if ang == 0.0:
        return _project_glyph_zero(
            char_dict, mb_x0, mb_top, page_height, include_sort_key=include_sort_key
        )

    x0 = float(char_dict.get("x0", 0.0))
    top = float(char_dict.get("top", 0.0))
    x1 = float(char_dict.get("x1", x0))
    bottom = float(char_dict.get("bottom", top))
    w = max(x1 - x0, 0.0)
    h = max(bottom - top, 0.0)

    matrix = char_dict.get("matrix")
    if matrix and len(matrix) >= 6 and page_height > 0.0:
        a = float(matrix[0])
        b = float(matrix[1])
        cc = float(matrix[2])
        d = float(matrix[3])
        e = float(matrix[4])
        f = float(matrix[5])
        n = math.hypot(a, b)
        ox = e + mb_x0
        oy = (page_height - f) + mb_top
        adv = float(char_dict.get("adv") or 0.0) * (n if n > 1e-9 else 1.0)
        co = abs(ux)
        si = abs(uy)
        em = (h - adv * si) / co if co >= si else (w - adv * co) / si
        if em <= 1e-3:
            em = max(math.hypot(cc, d), h if co >= si else w, 1.0)
    else:
        # Bbox fallback when matrix or page_height is absent
        if ux >= 0.5:  # ~0 deg (left-to-right)
            ox, oy = x0, bottom
        elif uy <= -0.5:  # ~90 deg (bottom-to-top)
            ox, oy = x1, bottom
        elif ux <= -0.5:  # ~180 deg (right-to-left)
            ox, oy = x1, top
        else:  # ~270 deg (top-to-bottom)
            ox, oy = x0, top
        adv = w if abs(ux) >= abs(uy) else h
        raw_size = char_dict.get("size")
        bbox_em = h if abs(ux) >= abs(uy) else w
        if bbox_em > 1e-3:
            em = bbox_em
        elif isinstance(raw_size, (int, float)) and float(raw_size) > 1e-3:
            em = float(raw_size)
        else:
            em = 1.0

    u0 = ox * ux + oy * uy
    baseline = ox * vx + oy * vy

    text = char_dict.get("text") or ""
    comb = _is_combining(text)
    if adv <= 1e-6 and not comb:
        us = (
            x0 * ux + top * uy,
            x1 * ux + top * uy,
            x0 * ux + bottom * uy,
            x1 * ux + bottom * uy,
        )
        adv = max(max(us) - min(us), 0.0)
    if adv < 0.0:
        adv = 0.0
    u1 = u0 + adv

    if abs(ux) > 0.99 or abs(uy) > 0.99:
        vs = (
            x0 * vx + top * vy,
            x1 * vx + top * vy,
            x0 * vx + bottom * vy,
            x1 * vx + bottom * vy,
        )
        v0, v1 = min(vs), max(vs)
    else:
        v0 = baseline - 0.85 * em
        v1 = baseline + 0.25 * em

    raw_size = char_dict.get("size")
    if ang in (0.0, 180.0) and isinstance(raw_size, (int, float)) and float(raw_size) > 1e-3:
        split_size = round(float(raw_size), 2)
    else:
        split_size = round(em, 2)

    sort_key = (round(u0, 4), round(baseline, 4), round(u1, 4)) if include_sort_key else None
    return (
        sort_key,
        char_dict,
        text,
        x0,
        top,
        x1,
        bottom,
        u0,
        u1,
        adv,
        baseline,
        v0,
        v1,
        em,
        split_size,
        comb,
    )


def _max_baseline_dv(options: WordEngineOptions, glyph_size: float) -> float:
    """Upper bound on allowed baseline delta for a glyph of ``glyph_size``."""
    if options.y_tolerance_ratio is not None:
        return options.y_tolerance_ratio * glyph_size
    if options.explicit_y_tolerance:
        return options.y_tolerance
    return BASELINE_RATIO * glyph_size


def _line_y_gates(
    options: WordEngineOptions,
    min_s: float,
    min_anchor_s: float,
) -> Tuple[float, float, float]:
    """Return (y_limit, anchor_limit, cross_slack) for line membership tests."""
    if options.y_tolerance_ratio is not None:
        y_limit = options.y_tolerance_ratio * min_s
        anchor_limit = options.y_tolerance_ratio * _ANCHOR_TO_BASELINE_SCALE * min_anchor_s
        cross_slack = max(CROSS_OVERLAP_SLACK * min_s, y_limit)
    elif options.explicit_y_tolerance:
        y_limit = options.y_tolerance
        anchor_limit = options.y_tolerance * _ANCHOR_TO_BASELINE_SCALE
        cross_slack = max(CROSS_OVERLAP_SLACK * min_s, options.y_tolerance)
    else:
        y_limit = BASELINE_RATIO * min_s
        anchor_limit = ANCHOR_BASELINE_RATIO * min_anchor_s
        cross_slack = CROSS_OVERLAP_SLACK * min_s
    return y_limit, anchor_limit, cross_slack


@lru_cache(maxsize=2048)
def _normalize_fontname_str(value: str) -> str:
    """Strip leading 6-uppercase-letter PDF subset prefix (e.g. 'RVPZFF+ArialMT' -> 'ArialMT')."""
    if len(value) > 7 and value[6] == "+" and value[:6].isalpha() and value[:6].isupper():
        return value[7:]
    return value


def _normalize_fontname(value: Any) -> Any:
    """Strip leading 6-uppercase-letter PDF subset prefix (e.g. 'RVPZFF+ArialMT' -> 'ArialMT')."""
    if isinstance(value, str):
        return _normalize_fontname_str(value)
    return value


def _norm_fontname_cached(value: Any, font_cache: Dict[str, str]) -> Any:
    if isinstance(value, str):
        norm = font_cache.get(value)
        if norm is None:
            norm = _normalize_fontname_str(value)
            font_cache[value] = norm
        return norm
    return value


def _attrs_match(
    prev_g: _Glyph,
    curr_g: _Glyph,
    split_attrs: Sequence[str],
    font_cache: Optional[Dict[str, str]] = None,
) -> bool:
    prev_c = prev_g[_G_C]
    curr_c = curr_g[_G_C]
    for attr in split_attrs:
        if attr == "size":
            if abs(prev_g[_G_SPLIT_SIZE] - curr_g[_G_SPLIT_SIZE]) > 0.05:
                return False
        elif attr == "fontname":
            prev_fn = prev_c.get("fontname")
            curr_fn = curr_c.get("fontname")
            if prev_fn == curr_fn:
                continue
            if font_cache is not None:
                if _norm_fontname_cached(prev_fn, font_cache) != _norm_fontname_cached(
                    curr_fn, font_cache
                ):
                    return False
            elif _normalize_fontname(prev_fn) != _normalize_fontname(curr_fn):
                return False
        elif prev_c.get(attr) != curr_c.get(attr):
            return False
    return True


def _ws_inverts_ltr_order(
    ws_c: Dict[str, Any],
    prev_g: _Glyph,
    next_g: _Glyph,
    dir_label: CharDirection,
) -> bool:
    """Return True if a horizontal LTR space char sorts outside (prev_g.x0, next_g.x0)."""
    if dir_label != "ltr" or prev_g[_G_X0] >= next_g[_G_X0]:
        return False
    ws_x0 = float(ws_c.get("x0", 0.0))
    return not (prev_g[_G_X0] < ws_x0 < next_g[_G_X0])


def _boundary_ws_char(
    ws_c: Dict[str, Any],
    prev_g: _Glyph,
    next_g: Optional[_Glyph],
    dir_label: CharDirection,
) -> Dict[str, Any]:
    """Return a char dict for boundary whitespace, clamping x0 on LTR backward overlap."""
    if next_g is None or not _ws_inverts_ltr_order(ws_c, prev_g, next_g, dir_label):
        return ws_c
    px0 = prev_g[_G_X0]
    nx0 = next_g[_G_X0]
    x = (px0 + nx0) / 2.0
    eps = min(1e-6, (nx0 - px0) / 4.0)
    clamped = dict(ws_c)
    clamped.update(
        {
            "x0": x - eps,
            "x1": x + eps,
            "width": 2.0 * eps,
            "adv": 0.0,
        }
    )
    return clamped


def _expand_char_text(text: str) -> str:
    return LIGATURES.get(text, text)


def _is_neutral_number_run(text: str) -> bool:
    """Digits and neutral marks split by a space, with no letters (e.g. ``- 3``).

    In a right-to-left line such a segment is still in visual order, so an item
    number reads ``- 3`` instead of ``3 -`` unless it is converted too.
    """
    return (
        " " in text
        and any(ch.isdigit() for ch in text)
        and not any(unicodedata.bidirectional(ch) in ("L", "R", "AL") for ch in text)
    )


def _reorder_line_segments_bidi(
    segments: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Reorder line segments from visual L->R into logical order when RTL text is present."""
    if not segments:
        return segments, "L"

    has_strong_rtl = False
    for seg in segments:
        seg_text = seg["text"]
        if not seg_text.isascii() and _has_strong_rtl(seg_text):
            has_strong_rtl = True
            break
    if not has_strong_rtl:
        return segments, "L"

    rtl_n = sum(
        1
        for seg in segments
        for ch in seg["text"]
        if unicodedata.bidirectional(ch) in ("R", "AL")
    )
    ltr_n = sum(
        1 for seg in segments for ch in seg["text"] if unicodedata.bidirectional(ch) == "L"
    )
    base_dir = "R" if rtl_n >= ltr_n else "L"

    if base_dir == "R":
        rev = list(reversed(segments))
        reordered: List[Dict[str, Any]] = []
        i = 0
        while i < len(rev):
            if _is_strong_ltr(rev[i]["text"]):
                j = i
                while j < len(rev) and _is_strong_ltr(rev[j]["text"]):
                    j += 1
                reordered.extend(reversed(rev[i:j]))
                i = j
            else:
                reordered.append(rev[i])
                i += 1
        return reordered, base_dir

    reordered = []
    i = 0
    while i < len(segments):
        if _has_strong_rtl(segments[i]["text"]):
            j = i
            while j < len(segments) and _has_strong_rtl(segments[j]["text"]):
                j += 1
            reordered.extend(reversed(segments[i:j]))
            i = j
        else:
            reordered.append(segments[i])
            i += 1
    return reordered, base_dir


class WordEngine:
    """Encapsulates spatial sweep-line word extraction and BiDi/decoration propagation."""

    def __init__(
        self,
        word_split_attributes: Sequence[str],
        *,
        load_text: bool = True,
    ) -> None:
        self._split_attrs = list(word_split_attributes)
        self._load_text = load_text

    def generate_words(
        self,
        prepared_char_dicts: List[Dict[str, Any]],
        *,
        options: WordEngineOptions,
        create_word_element: Callable[[Dict[str, Any]], TextElement],
        propagate_decorations: Callable[[List[TextElement], List[Dict[str, Any]]], None],
        disable_text_sync: Callable[..., Any],
    ) -> List[TextElement]:
        if not self._load_text or not prepared_char_dicts:
            return []

        # Geometry/text tuples are not unique: PDFs can contain coincident
        # duplicate glyphs (for visual weight, overlays, or malformed content).
        char_to_index = {id(char_dict): idx for idx, char_dict in enumerate(prepared_char_dicts)}

        split_attrs = tuple(dict.fromkeys(self._split_attrs))
        attributes_to_preserve = tuple(
            dict.fromkeys(
                self._split_attrs
                + [
                    "fontname",
                    "size",
                    "bold",
                    "italic",
                    "non_stroking_color",
                    "strike",
                    "underline",
                    "highlight",
                    "highlight_color",
                ]
            )
        )

        # Ink-first: build lines exclusively from non-whitespace glyphs so stray
        # spaces never distort line baselines. Explicit whitespace glyphs are
        # retained separately and assigned to at most one ink line afterwards.
        ink_zero: List[Dict[str, Any]] = []
        ws_zero: List[Dict[str, Any]] = []
        ink_angled: Optional[List[Tuple[float, Dict[str, Any]]]] = None
        ws_angled: Optional[List[Tuple[float, Dict[str, Any]]]] = None
        has_any_decoration = False

        atan2 = math.atan2
        degrees = math.degrees
        for char_dict in prepared_char_dicts:
            text = char_dict.get("text")
            if not text:
                continue
            if not has_any_decoration and (
                char_dict.get("strike")
                or char_dict.get("underline")
                or char_dict.get("highlight")
            ):
                has_any_decoration = True

            matrix = char_dict.get("matrix")
            if matrix and len(matrix) >= 2:
                a = float(matrix[0])
                b = float(matrix[1])
                if b == 0.0 and a > 1e-9:
                    ang = 0.0
                elif abs(a) > 1e-9 or abs(b) > 1e-9:
                    ang = degrees(atan2(b, a)) % 360.0
                else:
                    ang = 0.0 if char_dict.get("upright", True) else 90.0
            else:
                ang = 0.0 if char_dict.get("upright", True) else 90.0

            if text.isspace():
                if ws_angled is not None:
                    ws_angled.append((ang, char_dict))
                elif ang == 0.0:
                    ws_zero.append(char_dict)
                else:
                    ws_angled = [(0.0, c) for c in ws_zero]
                    ws_zero = []
                    ws_angled.append((ang, char_dict))
                continue

            if ink_angled is not None:
                ink_angled.append((ang, char_dict))
            elif ang == 0.0:
                ink_zero.append(char_dict)
            else:
                ink_angled = [(0.0, c) for c in ink_zero]
                ink_zero = []
                ink_angled.append((ang, char_dict))

        if ink_angled is None:
            if not ink_zero:
                return []
            angle_groups: List[Tuple[float, List[Dict[str, Any]]]] = [(0.0, ink_zero)]
            if ws_angled is None:
                ws_by_group: List[List[Dict[str, Any]]] = [ws_zero]
            else:
                ws_by_group = [
                    [wc for wang, wc in ws_angled if _angle_diff_deg(wang, 0.0) <= ANGLE_TOL_DEG]
                ]
        else:
            angle_groups = _cluster_angles(ink_angled)
            ws_by_group = [[] for _ in angle_groups]
            if ws_angled is None and ws_zero:
                ws_angled = [(0.0, c) for c in ws_zero]
            if ws_angled:
                group_angles = [ang for ang, _ in angle_groups]
                for wang, wc in ws_angled:
                    best_idx = -1
                    best_diff = ANGLE_TOL_DEG + 1.0
                    for idx, gang in enumerate(group_angles):
                        diff = _angle_diff_deg(wang, gang)
                        if diff <= ANGLE_TOL_DEG and diff < best_diff:
                            best_diff = diff
                            best_idx = idx
                    if best_idx >= 0:
                        ws_by_group[best_idx].append(wc)

        mb_x0 = float(options.mediabox_x0)
        mb_top = float(options.mediabox_top)
        page_height = float(options.page_height)

        # Hoist Y-tolerance gate mode out of per-glyph loops
        y_tol_ratio = options.y_tolerance_ratio
        explicit_y_tol = options.explicit_y_tolerance
        y_tol = options.y_tolerance
        if y_tol_ratio is not None:
            y_mode = 1
            y_ratio_anchor_mult = y_tol_ratio * _ANCHOR_TO_BASELINE_SCALE
            explicit_anchor_limit = 0.0
        elif explicit_y_tol:
            y_mode = 2
            y_ratio_anchor_mult = 0.0
            explicit_anchor_limit = y_tol * _ANCHOR_TO_BASELINE_SCALE
        else:
            y_mode = 0
            y_ratio_anchor_mult = 0.0
            explicit_anchor_limit = 0.0

        skip_default_propagate = (
            not has_any_decoration
            and getattr(propagate_decorations, "__func__", None)
            is DecorationDetector.propagate_to_words
        )
        font_cache: Dict[str, str] = {}

        floor = math.floor
        bisect_left = bisect.bisect_left
        word_elements: List[TextElement] = []
        line_id = 0

        for group_idx, (ang, gchars) in enumerate(angle_groups):
            if ang == 0.0:
                ux, uy, vx, vy = 1.0, 0.0, 0.0, 1.0
                dir_label = "ltr"
                glyphs = [_project_glyph_zero(c, mb_x0, mb_top, page_height) for c in gchars]
            else:
                rad = math.radians(ang)
                dx, dy = math.cos(rad), math.sin(rad)
                # Top-down screen coordinates: u = reading axis, v = downward line-progression axis
                ux, uy = dx, -dy
                vx, vy = dy, dx
                dir_label = _direction_label(ang)
                glyphs = [
                    _project_glyph(c, ang, ux, uy, vx, vy, mb_x0, mb_top, page_height)
                    for c in gchars
                ]

            # Pure spatial sweep order (independent of PDF stream order)
            glyphs.sort(key=_KEY_SORT)

            # Spatial baseline bucket index for exact O(1) candidate lookup
            sizes = [g[_G_SIZE] for g in glyphs if g[_G_SIZE] > 0.0]
            med_size = statistics.median(sizes) if sizes else 10.0
            bucket_w = max(2.0 * med_size, 4.0)
            if explicit_y_tol and y_tol > bucket_w:
                bucket_w = max(bucket_w, y_tol)

            lines: List[_SweepLine] = []
            line_buckets: Dict[int, List[_SweepLine]] = {}

            for g in glyphs:
                g_baseline = g[_G_BASELINE]
                g_size = g[_G_SIZE]
                g_u0 = g[_G_U0]
                g_u1 = g[_G_U1]
                g_v0 = g[_G_V0]
                g_v1 = g[_G_V1]
                g_comb = g[_G_COMB]

                if y_mode == 0:
                    max_dv = BASELINE_RATIO * g_size
                elif y_mode == 1:
                    max_dv = y_tol_ratio * g_size  # type: ignore[operator]
                else:
                    max_dv = y_tol

                b_lo = floor((g_baseline - max_dv) / bucket_w)
                b_hi = floor((g_baseline + max_dv) / bucket_w)
                if b_lo == b_hi:
                    candidates: Sequence[_SweepLine] = line_buckets.get(b_lo) or ()
                elif (b_hi - b_lo) > len(line_buckets):
                    candidates = lines
                else:
                    cand_list: List[_SweepLine] = []
                    for b in range(b_lo, b_hi + 1):
                        bucket_lines = line_buckets.get(b)
                        if bucket_lines:
                            cand_list.extend(bucket_lines)
                    candidates = cand_list

                best_line: Optional[_SweepLine] = None
                best_dv = float("inf")
                best_gap = float("inf")

                for ln in candidates:
                    ln_last_size = ln.last_size
                    if g_size <= ln_last_size:
                        min_s = g_size
                        max_s = ln_last_size
                    else:
                        min_s = ln_last_size
                        max_s = g_size

                    # Poppler 1.6x size-ratio gate
                    if max_s > SIZE_RATIO_MAX * min_s:
                        continue

                    dv = abs(g_baseline - ln.last_baseline)
                    if y_mode == 0:
                        if dv > BASELINE_RATIO * min_s:
                            continue
                        min_anchor_s = min_s if min_s <= ln.first_size else ln.first_size
                        if abs(g_baseline - ln.first_baseline) > ANCHOR_BASELINE_RATIO * min_anchor_s:
                            continue
                        cross_slack = CROSS_OVERLAP_SLACK * min_s
                    elif y_mode == 1:
                        y_limit = y_tol_ratio * min_s  # type: ignore[operator]
                        if dv > y_limit:
                            continue
                        min_anchor_s = min_s if min_s <= ln.first_size else ln.first_size
                        if abs(g_baseline - ln.first_baseline) > y_ratio_anchor_mult * min_anchor_s:
                            continue
                        cross_slack = CROSS_OVERLAP_SLACK * min_s
                        if y_limit > cross_slack:
                            cross_slack = y_limit
                    else:
                        if dv > y_tol:
                            continue
                        if abs(g_baseline - ln.first_baseline) > explicit_anchor_limit:
                            continue
                        cross_slack = CROSS_OVERLAP_SLACK * min_s
                        if y_tol > cross_slack:
                            cross_slack = y_tol

                    # Cross-axis overlap / near-overlap guard
                    v_hi = g_v1 if g_v1 <= ln.last_v1 else ln.last_v1
                    v_lo = g_v0 if g_v0 >= ln.last_v0 else ln.last_v0
                    if (v_hi - v_lo) < -cross_slack:
                        continue

                    # Non-overlapping primary advance (combining marks attach onto base glyph)
                    ln_last_u0 = ln.last_u0
                    ln_last_u1 = ln.last_u1
                    if g_comb:
                        if (
                            g_u0 < ln_last_u0 - 0.6 * min_s
                            or g_u0 > ln_last_u1 + 0.5 * min_s
                        ):
                            continue
                    else:
                        adv_ref = ln.last_adv if ln.last_adv > 1.0 else 1.0
                        back_slack = 0.5 * (min_s if min_s <= adv_ref else adv_ref)
                        if g_u0 < ln_last_u1 - back_slack:
                            continue
                        if g_u0 < ln_last_u0 - 0.1 * min_s:
                            continue

                    gap = g_u0 - ln_last_u1
                    if gap < 0.0:
                        gap = 0.0
                    if best_line is None or dv < best_dv or (dv == best_dv and gap < best_gap):
                        best_dv = dv
                        best_gap = gap
                        best_line = ln

                if best_line is None:
                    b_key = floor(g_baseline / bucket_w)
                    new_line = _SweepLine(g, b_key)
                    lines.append(new_line)
                    bucket_list = line_buckets.get(b_key)
                    if bucket_list is None:
                        line_buckets[b_key] = [new_line]
                    else:
                        bucket_list.append(new_line)
                else:
                    best_line.glyphs.append(g)
                    if not g_comb:
                        old_bucket = best_line.bucket
                        new_bucket = floor(g_baseline / bucket_w)
                        if new_bucket != old_bucket:
                            line_buckets[old_bucket].remove(best_line)
                            bucket_list = line_buckets.get(new_bucket)
                            if bucket_list is None:
                                line_buckets[new_bucket] = [best_line]
                            else:
                                bucket_list.append(best_line)
                            best_line.bucket = new_bucket
                        best_line.last_baseline = g_baseline
                        best_line.last_size = g_size
                        best_line.last_u0 = g_u0
                        if g_u1 > best_line.last_u1:
                            best_line.last_u1 = g_u1
                        best_line.last_adv = g[_G_ADV]
                        best_line.last_v0 = g_v0
                        best_line.last_v1 = g_v1

            # Reading order of lines within orientation group: top-to-bottom along v, then left-to-right
            lines.sort(
                key=lambda ln: (
                    statistics.median(g[_G_BASELINE] for g in ln.glyphs),
                    min(g[_G_U0] for g in ln.glyphs),
                )
            )

            # Pre-sort each line's ink glyphs along reading axis and attach
            # same-line explicit whitespace glyphs without mutating line geometry.
            group_ws = ws_by_group[group_idx]
            for ln in lines:
                ordered_g = sorted(ln.glyphs, key=_KEY_LINE_ORDER)
                ln.ordered_glyphs = ordered_g
                if group_ws:
                    ln.u0s = [g[_G_U0] for g in ordered_g]

            if group_ws:
                # Index lines by their baseline range so skewed lines are always found.
                ws_line_buckets: Dict[int, List[_SweepLine]] = {}
                for ln in lines:
                    ordered_g = ln.ordered_glyphs
                    b_min = ordered_g[0][_G_BASELINE]
                    b_max = b_min
                    for g in ordered_g[1:]:
                        gb = g[_G_BASELINE]
                        if gb < b_min:
                            b_min = gb
                        elif gb > b_max:
                            b_max = gb
                    b_start = floor(b_min / bucket_w)
                    b_end = floor(b_max / bucket_w)
                    for b in range(b_start, b_end + 1):
                        bucket_list = ws_line_buckets.get(b)
                        if bucket_list is None:
                            ws_line_buckets[b] = [ln]
                        else:
                            bucket_list.append(ln)

                is_zero_angle = ang == 0.0
                for wc in group_ws:
                    if is_zero_angle:
                        wg = _project_glyph_zero(
                            wc, mb_x0, mb_top, page_height, include_sort_key=False
                        )
                    else:
                        wg = _project_glyph(
                            wc,
                            ang,
                            ux,
                            uy,
                            vx,
                            vy,
                            mb_x0,
                            mb_top,
                            page_height,
                            include_sort_key=False,
                        )
                    wg_base = wg[_G_BASELINE]
                    wg_size = wg[_G_SIZE]
                    wg_u0 = wg[_G_U0]
                    wg_u1 = wg[_G_U1]
                    wg_v0 = wg[_G_V0]
                    wg_v1 = wg[_G_V1]

                    if y_mode == 0:
                        max_dv = BASELINE_RATIO * wg_size
                    elif y_mode == 1:
                        max_dv = y_tol_ratio * wg_size  # type: ignore[operator]
                    else:
                        max_dv = y_tol

                    b_lo = floor((wg_base - max_dv) / bucket_w)
                    b_hi = floor((wg_base + max_dv) / bucket_w)
                    if b_lo == b_hi:
                        cand_lines: Sequence[_SweepLine] = ws_line_buckets.get(b_lo) or ()
                    elif (b_hi - b_lo) > len(ws_line_buckets):
                        cand_lines = lines
                    else:
                        seen_line_ids: set[int] = set()
                        cand_ws_list: List[_SweepLine] = []
                        for b in range(b_lo, b_hi + 1):
                            for ln in ws_line_buckets.get(b, ()):
                                lid = id(ln)
                                if lid not in seen_line_ids:
                                    seen_line_ids.add(lid)
                                    cand_ws_list.append(ln)
                        cand_lines = cand_ws_list

                    best_ws_line: Optional[_SweepLine] = None
                    best_ws_dv = float("inf")
                    best_ws_du = float("inf")

                    for ln in cand_lines:
                        ordered_g = ln.ordered_glyphs
                        n_ord = len(ordered_g)
                        pos = bisect_left(ln.u0s, wg_u0)
                        # Check both adjacent ink neighbors along u so a smaller space
                        # between a larger heading glyph and a body glyph still matches.
                        for cand_pos in (pos - 1, pos):
                            if cand_pos < 0 or cand_pos >= n_ord:
                                continue
                            ref = ordered_g[cand_pos]
                            ref_size = ref[_G_SIZE]
                            if wg_size <= ref_size:
                                min_s = wg_size
                                max_s = ref_size
                            else:
                                min_s = ref_size
                                max_s = wg_size

                            vert_contained = (
                                wg_v0 >= ref[_G_V0] - 0.15 * ref_size
                                and wg_v1 <= ref[_G_V1] + 0.15 * ref_size
                            )
                            size_ratio_limit = 2.5 if vert_contained else SIZE_RATIO_MAX
                            if max_s > size_ratio_limit * min_s:
                                continue

                            dv = abs(wg_base - ref[_G_BASELINE])
                            if y_mode == 0:
                                if dv > BASELINE_RATIO * min_s:
                                    continue
                                min_anchor_s = min_s if min_s <= ln.first_size else ln.first_size
                                if (
                                    abs(wg_base - ln.first_baseline)
                                    > ANCHOR_BASELINE_RATIO * min_anchor_s
                                ):
                                    continue
                                cross_slack = CROSS_OVERLAP_SLACK * min_s
                            elif y_mode == 1:
                                y_limit = y_tol_ratio * min_s  # type: ignore[operator]
                                if dv > y_limit:
                                    continue
                                min_anchor_s = min_s if min_s <= ln.first_size else ln.first_size
                                if (
                                    abs(wg_base - ln.first_baseline)
                                    > y_ratio_anchor_mult * min_anchor_s
                                ):
                                    continue
                                cross_slack = CROSS_OVERLAP_SLACK * min_s
                                if y_limit > cross_slack:
                                    cross_slack = y_limit
                            else:
                                if dv > y_tol:
                                    continue
                                if abs(wg_base - ln.first_baseline) > explicit_anchor_limit:
                                    continue
                                cross_slack = CROSS_OVERLAP_SLACK * min_s
                                if y_tol > cross_slack:
                                    cross_slack = y_tol

                            v_hi = wg_v1 if wg_v1 <= ref[_G_V1] else ref[_G_V1]
                            v_lo = wg_v0 if wg_v0 >= ref[_G_V0] else ref[_G_V0]
                            if (v_hi - v_lo) < -cross_slack:
                                continue

                            ref_u0 = ref[_G_U0]
                            ref_u1 = ref[_G_U1]
                            if ref_u0 <= wg_u0 <= ref_u1:
                                d_u = 0.0
                            else:
                                d1 = abs(wg_u0 - ref_u1)
                                d2 = abs(ref_u0 - wg_u1)
                                d_u = d1 if d1 <= d2 else d2

                            if (
                                best_ws_line is None
                                or dv < best_ws_dv
                                or (dv == best_ws_dv and d_u < best_ws_du)
                            ):
                                best_ws_dv = dv
                                best_ws_du = d_u
                                best_ws_line = ln

                    if best_ws_line is not None:
                        best_ws_line.ws_glyphs.append(wg)

            for ln in lines:
                line_words = self._build_line_word_dicts(
                    ln.ordered_glyphs,
                    ln.ws_glyphs,
                    line_id=line_id,
                    ang=ang,
                    dir_label=dir_label,
                    options=options,
                    split_attrs=split_attrs,
                    attributes_to_preserve=attributes_to_preserve,
                    char_to_index=char_to_index,
                    font_cache=font_cache,
                    force_no_decorations=skip_default_propagate,
                )
                if not line_words:
                    continue

                reordered, base_dir = _reorder_line_segments_bidi(line_words)
                for seg in reordered:
                    word_dict = seg["word_dict"]
                    word_element = create_word_element(word_dict)

                    # WordEngine's text is authoritative (respects rotation,
                    # ink-first spacing, and ligature expansion) without marking
                    # the word as user-edited.
                    word_element._text_manually_set = True
                    word_element._layout_text_cache = None

                    seg_text = seg["text"]
                    if (not seg_text.isascii() and _has_rtl(seg_text)) or (
                        base_dir == "R" and _is_neutral_number_run(seg_text)
                    ):
                        try:
                            from bidi.algorithm import get_display  # type: ignore

                            with disable_text_sync():
                                seg_dir = "L" if _is_strong_ltr(seg_text) else base_dir
                                logical_text = get_display(seg_text, base_dir=seg_dir)
                                if isinstance(logical_text, bytes):
                                    logical_text = logical_text.decode("utf-8", errors="ignore")
                                word_element.text = mirror_brackets(str(logical_text))
                        except Exception:
                            pass

                    word_element._from_word_engine = True
                    word_elements.append(word_element)

                line_id += 1

        if not skip_default_propagate:
            propagate_decorations(word_elements, prepared_char_dicts)
        return word_elements

    @staticmethod
    def _find_line_ws_between(
        line_ws: List[_Glyph],
        ws_u0s: List[float],
        used_ws_ids: set[int],
        prev_g: _Glyph,
        curr_g: _Glyph,
        min_s: float,
        char_to_index: Dict[int, int],
    ) -> Optional[_Glyph]:
        """Find an unused explicit whitespace glyph on this line separating prev_g and curr_g."""
        if not line_ws:
            return None

        prev_u0 = prev_g[_G_U0]
        prev_u1 = prev_g[_G_U1]
        prev_adv = prev_g[_G_ADV]
        curr_u0 = curr_g[_G_U0]
        curr_u1 = curr_g[_G_U1]
        curr_adv = curr_g[_G_ADV]

        prev_idx = char_to_index.get(id(prev_g[_G_C]))
        curr_idx = char_to_index.get(id(curr_g[_G_C]))

        u_lo_a = prev_u1 - 0.25 * min_s
        u_lo = (prev_u0 if prev_u0 < u_lo_a else u_lo_a) - 0.25 * min_s
        u_hi_a = curr_u0 + 0.25 * (curr_adv if curr_adv > min_s else min_s)
        u_hi_b = curr_u1 + 0.25 * min_s
        u_hi = u_hi_a if u_hi_a > u_hi_b else u_hi_b
        lo_pos = bisect.bisect_left(ws_u0s, u_lo)
        hi_pos = bisect.bisect_right(ws_u0s, u_hi)
        if lo_pos >= hi_pos:
            return None

        sp_u_min_1 = prev_u1 - 0.25 * min_s
        sp_u_max_1 = curr_u0 + 0.15 * min_s
        sp_u_min_2 = prev_u0 + 0.25 * prev_adv
        sp_u_max_2 = curr_u0 + 0.25 * (curr_adv if curr_adv > 1e-3 else 1e-3)
        have_stream_idx = prev_idx is not None and curr_idx is not None

        best: Optional[_Glyph] = None
        best_priority = 2
        best_dist = float("inf")

        for i in range(lo_pos, hi_pos):
            wg = line_ws[i]
            wid = id(wg[_G_C])
            if wid in used_ws_ids:
                continue

            if have_stream_idx:
                ws_idx = char_to_index.get(wid)
                stream_between = ws_idx is not None and (
                    (prev_idx < ws_idx < curr_idx) or (curr_idx < ws_idx < prev_idx)  # type: ignore[operator]
                )
            else:
                stream_between = False

            wg_u0 = wg[_G_U0]
            spatial_between = (
                wg_u0 >= sp_u_min_1
                and wg_u0 <= sp_u_max_1
                and wg_u0 > sp_u_min_2
                and wg_u0 < sp_u_max_2
            )
            if not (stream_between or spatial_between):
                continue

            # Prefer stream-adjacent spaces, then closest u0 to prev_g.u1
            priority = 0 if stream_between else 1
            dist = abs(wg_u0 - prev_u1)
            if priority < best_priority or (priority == best_priority and dist < best_dist):
                best_priority = priority
                best_dist = dist
                best = wg

        return best

    def _build_line_word_dicts(
        self,
        ordered: List[_Glyph],
        line_ws: List[_Glyph],
        *,
        line_id: int,
        ang: float,
        dir_label: CharDirection,
        options: WordEngineOptions,
        split_attrs: Sequence[str],
        attributes_to_preserve: Sequence[str],
        char_to_index: Dict[int, int],
        font_cache: Optional[Dict[str, str]] = None,
        force_no_decorations: bool = False,
    ) -> List[Dict[str, Any]]:
        advs = [g[_G_ADV] for g in ordered if not g[_G_COMB] and g[_G_ADV] > 1e-3]
        med_adv = statistics.median(advs) if advs else 0.0
        has_med_adv = med_adv > 0.0
        adv_cap_const = WORD_GAP_ADV_RATIO * med_adv if has_med_adv else 0.0

        sorted_ws = sorted(line_ws, key=_KEY_U0) if line_ws else []
        ws_u0s = [wg[_G_U0] for wg in sorted_ws] if sorted_ws else []
        used_ws_ids: set[int] = set()

        # Hoist options out of per-glyph loop
        keep_blank_chars = options.keep_blank_chars
        space_gap_ratio = options.space_gap_ratio
        has_sgr = space_gap_ratio is not None
        inject_spaces = (space_gap_ratio > 0) if has_sgr else True  # type: ignore[operator]
        x_tol_ratio = options.x_tolerance_ratio
        explicit_x_tol = options.explicit_x_tolerance
        x_tol = options.x_tolerance
        has_xtr = x_tol_ratio is not None
        is_default_split = (
            len(split_attrs) == len(DEFAULT_FONT_ATTRS)
            and frozenset(split_attrs) == _DEFAULT_SPLIT_ATTRS_SET
        )
        local_font_cache = font_cache if font_cache is not None else {}

        # Group ordered glyphs into TextElement segments.
        # Each entry is (glyph, insert_space_before, attached_ws_glyph).
        segments_raw: List[List[Tuple[_Glyph, bool, Optional[_Glyph]]]] = []
        segment_trailing_ws: List[Optional[Tuple[Optional[_Glyph], _Glyph, _Glyph]]] = []
        cur: List[Tuple[_Glyph, bool, Optional[_Glyph]]] = []
        prev: Optional[_Glyph] = None

        for g in ordered:
            if g[_G_COMB]:
                if cur:
                    cur.append((g, False, None))
                elif segments_raw:
                    segments_raw[-1].append((g, False, None))
                else:
                    cur = [(g, False, None)]
                continue

            if prev is not None:
                g_size = g[_G_SIZE]
                prev_size = prev[_G_SIZE]
                min_s = g_size if g_size <= prev_size else prev_size
                gap = g[_G_U0] - prev[_G_U1]

                max_em_gap = WORD_GAP_MAX_EM * min_s
                adv_cap = adv_cap_const if has_med_adv else max_em_gap
                s4_space_thresh = max_em_gap if max_em_gap <= adv_cap else adv_cap
                min_em_gap = WORD_GAP_MIN_EM * min_s
                if min_em_gap > s4_space_thresh:
                    s4_space_thresh = min_em_gap

                if has_sgr:
                    space_thresh = space_gap_ratio * min_s  # type: ignore[operator]
                else:
                    space_thresh = s4_space_thresh

                explicit_ws = (
                    self._find_line_ws_between(
                        sorted_ws, ws_u0s, used_ws_ids, prev, g, min_s, char_to_index
                    )
                    if sorted_ws
                    else None
                )

                if not keep_blank_chars:
                    if has_xtr:
                        element_gap_thresh = x_tol_ratio * min_s  # type: ignore[operator]
                    elif explicit_x_tol:
                        element_gap_thresh = x_tol
                    else:
                        element_gap_thresh = s4_space_thresh
                    # An explicit same-line space always ends a word when keep_blank_chars=False
                    gap_split = (explicit_ws is not None) or (gap > element_gap_thresh)
                else:
                    if has_xtr:
                        element_gap_thresh = x_tol_ratio * min_s  # type: ignore[operator]
                    elif explicit_x_tol:
                        element_gap_thresh = x_tol
                    else:
                        element_gap_thresh = DEFAULT_PHRASE_GAP_RATIO * min_s
                    gap_split = gap > element_gap_thresh

                if gap_split:
                    should_split = True
                elif not split_attrs:
                    should_split = False
                elif is_default_split:
                    prev_c = prev[_G_C]
                    curr_c = g[_G_C]
                    if (
                        abs(prev[_G_SPLIT_SIZE] - g[_G_SPLIT_SIZE]) > 0.05
                        or prev_c.get("bold") != curr_c.get("bold")
                        or prev_c.get("italic") != curr_c.get("italic")
                        or prev_c.get("strike") != curr_c.get("strike")
                        or prev_c.get("underline") != curr_c.get("underline")
                        or prev_c.get("highlight") != curr_c.get("highlight")
                    ):
                        should_split = True
                    else:
                        pfn = prev_c.get("fontname")
                        cfn = curr_c.get("fontname")
                        should_split = pfn != cfn and (
                            _norm_fontname_cached(pfn, local_font_cache)
                            != _norm_fontname_cached(cfn, local_font_cache)
                        )
                else:
                    should_split = not _attrs_match(prev, g, split_attrs, local_font_cache)

                if should_split:
                    if cur:
                        segments_raw.append(cur)
                        if explicit_ws is not None:
                            used_ws_ids.add(id(explicit_ws[_G_C]))
                            segment_trailing_ws.append((explicit_ws, prev, g))
                        elif inject_spaces and (
                            gap >= space_thresh if has_sgr else gap > space_thresh
                        ):
                            segment_trailing_ws.append((None, prev, g))
                        else:
                            segment_trailing_ws.append(None)
                    cur = [(g, False, None)]
                    prev = g
                    continue

                # Same TextElement: an explicit same-line space always separates words
                # regardless of narrow or negative ink gap; otherwise use gap rule.
                if explicit_ws is not None:
                    is_space = True
                    used_ws_ids.add(id(explicit_ws[_G_C]))
                    attached_ws = (
                        explicit_ws
                        if (
                            _attrs_match(prev, explicit_ws, split_attrs, local_font_cache)
                            and not _ws_inverts_ltr_order(
                                explicit_ws[_G_C], prev, g, dir_label
                            )
                        )
                        else None
                    )
                elif inject_spaces:
                    is_space = gap >= space_thresh if has_sgr else gap > space_thresh
                    attached_ws = None
                else:
                    is_space = False
                    attached_ws = None

                cur.append((g, is_space, attached_ws))
                prev = g
                continue

            cur.append((g, False, None))
            prev = g

        if cur:
            segments_raw.append(cur)
            segment_trailing_ws.append(None)

        out: List[Dict[str, Any]] = []
        ligatures_get = LIGATURES.get
        n_segments = len(segments_raw)
        is_cardinal_horiz = ang == 0.0 or ang == 180.0
        ang_float = float(ang)

        for seg_idx, seg_items in enumerate(segments_raw):
            text_parts: List[str] = []
            char_dicts: List[Dict[str, Any]] = []
            injected_ws: List[Dict[str, Any]] = []
            first_g = seg_items[0][0]
            last_g = first_g
            x0 = first_g[_G_X0]
            top = first_g[_G_TOP]
            x1 = first_g[_G_X1]
            bottom = first_g[_G_BOTTOM]
            has_ink = False

            for g, space_before, ws_g in seg_items:
                gc = g[_G_C]
                if space_before:
                    text_parts.append(" ")
                    if ws_g is not None:
                        char_dicts.append(ws_g[_G_C])
                    elif has_ink:
                        injected_ws.append(_synthetic_space_char(last_g[_G_C], gc))
                g_text = g[_G_TEXT]
                text_parts.append(ligatures_get(g_text, g_text))
                char_dicts.append(gc)
                gx0 = g[_G_X0]
                if gx0 < x0:
                    x0 = gx0
                gtop = g[_G_TOP]
                if gtop < top:
                    top = gtop
                gx1 = g[_G_X1]
                if gx1 > x1:
                    x1 = gx1
                gbot = g[_G_BOTTOM]
                if gbot > bottom:
                    bottom = gbot
                last_g = g
                has_ink = True

            text = "".join(text_parts).strip()
            if not text:
                continue

            # Preserve explicit and gap-generated boundary whitespace for spatial text
            # extraction without expanding ink-first word boxes or diluting decorations.
            trailing_ws_char: Optional[Dict[str, Any]] = None
            split_ws_info = segment_trailing_ws[seg_idx]
            ws_g: Optional[_Glyph] = None
            ws_prev_g: _Glyph = last_g
            ws_next_g: Optional[_Glyph] = None
            if split_ws_info is not None:
                ws_g, ws_prev_g, ws_next_g = split_ws_info
                if ws_g is None:
                    trailing_ws_char = _synthetic_space_char(ws_prev_g[_G_C], ws_next_g[_G_C])
            elif seg_idx + 1 == n_segments and sorted_ws and has_ink:
                # End of this WordEngine line: another WordEngine line (e.g. a
                # different font size in OCR text) may still follow on the same
                # visual textmap line, so retain an immediately trailing space.
                last_u1 = last_g[_G_U1]
                last_size = last_g[_G_SIZE]
                u_min = last_u1 - 0.15 * last_size
                u_max = last_u1 + 0.25 * last_size
                lo_pos = bisect.bisect_left(ws_u0s, u_min)
                hi_pos = bisect.bisect_right(ws_u0s, u_max)
                best_dist = float("inf")
                u1_limit = last_u1 + 2.0 * last_size
                for i in range(lo_pos, hi_pos):
                    wg = sorted_ws[i]
                    if id(wg[_G_C]) in used_ws_ids:
                        continue
                    if wg[_G_U1] > u1_limit:
                        continue
                    dist = abs(wg[_G_U0] - last_u1)
                    if dist < best_dist:
                        best_dist = dist
                        ws_g = wg
                if ws_g is not None:
                    used_ws_ids.add(id(ws_g[_G_C]))

            if ws_g is not None:
                inverts_ltr = ws_next_g is not None and _ws_inverts_ltr_order(
                    ws_g[_G_C], ws_prev_g, ws_next_g, dir_label
                )
                if (
                    keep_blank_chars
                    and not inverts_ltr
                    and _attrs_match(last_g, ws_g, split_attrs, local_font_cache)
                ):
                    char_dicts.append(ws_g[_G_C])
                else:
                    trailing_ws_char = _boundary_ws_char(
                        ws_g[_G_C], ws_prev_g, ws_next_g, dir_label
                    )

            first_c = first_g[_G_C]
            doctop_adj = (
                float(first_c["doctop"]) - float(first_c.get("top", 0.0))
                if "doctop" in first_c
                else 0.0
            )

            char_indices: List[int] = []
            for cd in char_dicts:
                idx = char_to_index.get(id(cd))
                if idx is not None:
                    char_indices.append(idx)

            word_dict: Dict[str, Any] = {
                "text": text,
                "x0": x0,
                "x1": x1,
                "top": top,
                "doctop": top + doctop_adj,
                "bottom": bottom,
                "upright": bool(first_c.get("upright", ang == 0.0)),
                "height": bottom - top,
                "width": x1 - x0,
                "direction": dir_label,
                "_line_id": line_id,
                "_angle": ang_float,
                "_char_indices": char_indices,
                "_char_dicts": char_dicts,
            }
            if trailing_ws_char is not None:
                word_dict["_trailing_ws"] = trailing_ws_char
            if injected_ws:
                word_dict["_injected_ws"] = injected_ws

            for key in attributes_to_preserve:
                if key == "size" and not is_cardinal_horiz:
                    word_dict[key] = round(first_g[_G_SIZE], 4)
                elif key in first_c:
                    word_dict[key] = first_c[key]

            if force_no_decorations:
                word_dict["strike"] = False
                word_dict["underline"] = False
                word_dict["highlight"] = False

            out.append({"text": text, "word_dict": word_dict})

        return out
