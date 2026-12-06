from __future__ import annotations

import bisect
import logging
import math
import statistics
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pdfplumber.utils.text import LIGATURES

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
    return any(unicodedata.bidirectional(ch) in ("R", "AL", "AN") for ch in text)


def _has_strong_rtl(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


def _is_strong_ltr(text: str) -> bool:
    return any(unicodedata.bidirectional(ch) == "L" for ch in text) and not _has_strong_rtl(text)


def _is_combining(text: str) -> bool:
    return bool(text) and unicodedata.combining(text[0]) != 0


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _glyph_angle(char_dict: Dict[str, Any]) -> float:
    matrix = char_dict.get("matrix")
    if matrix and len(matrix) >= 2:
        a = float(matrix[0])
        b = float(matrix[1])
        if abs(a) > 1e-9 or abs(b) > 1e-9:
            return math.degrees(math.atan2(b, a)) % 360.0
    return 0.0 if char_dict.get("upright", True) else 90.0


def _cluster_angles(
    items: List[Tuple[float, Dict[str, Any]]],
) -> List[Tuple[float, List[Dict[str, Any]]]]:
    """Cluster glyphs into continuous angle groups within ANGLE_TOL_DEG (circular)."""
    items_sorted = sorted(items, key=lambda it: it[0])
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
) -> Dict[str, Any]:
    x0 = float(char_dict.get("x0", 0.0))
    top = float(char_dict.get("top", 0.0))
    x1 = float(char_dict.get("x1", x0))
    bottom = float(char_dict.get("bottom", top))
    w = max(x1 - x0, 0.0)
    h = max(bottom - top, 0.0)

    matrix = char_dict.get("matrix")
    if matrix and len(matrix) >= 6 and page_height > 0.0:
        a, b, cc, d, e, f = (float(v) for v in matrix[:6])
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
    u1 = u0 + max(adv, 0.0)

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

    return {
        "c": char_dict,
        "text": text,
        "x0": x0,
        "top": top,
        "x1": x1,
        "bottom": bottom,
        "u0": u0,
        "u1": u1,
        "adv": max(adv, 0.0),
        "baseline": baseline,
        "v0": v0,
        "v1": v1,
        "size": em,
        "split_size": split_size,
        "comb": comb,
    }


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
        anchor_limit = (
            options.y_tolerance_ratio * (ANCHOR_BASELINE_RATIO / BASELINE_RATIO) * min_anchor_s
        )
        cross_slack = max(CROSS_OVERLAP_SLACK * min_s, y_limit)
    elif options.explicit_y_tolerance:
        y_limit = options.y_tolerance
        anchor_limit = options.y_tolerance * (ANCHOR_BASELINE_RATIO / BASELINE_RATIO)
        cross_slack = max(CROSS_OVERLAP_SLACK * min_s, options.y_tolerance)
    else:
        y_limit = BASELINE_RATIO * min_s
        anchor_limit = ANCHOR_BASELINE_RATIO * min_anchor_s
        cross_slack = CROSS_OVERLAP_SLACK * min_s
    return y_limit, anchor_limit, cross_slack


def _normalize_fontname(value: Any) -> Any:
    """Strip leading 6-uppercase-letter PDF subset prefix (e.g. 'RVPZFF+ArialMT' -> 'ArialMT')."""
    if (
        isinstance(value, str)
        and len(value) > 7
        and value[6] == "+"
        and value[:6].isalpha()
        and value[:6].isupper()
    ):
        return value[7:]
    return value


def _attrs_match(
    prev_g: Dict[str, Any],
    curr_g: Dict[str, Any],
    split_attrs: Sequence[str],
) -> bool:
    prev_c = prev_g["c"]
    curr_c = curr_g["c"]
    for attr in split_attrs:
        if attr == "size":
            if abs(prev_g["split_size"] - curr_g["split_size"]) > 0.05:
                return False
        elif attr == "fontname":
            if _normalize_fontname(prev_c.get(attr)) != _normalize_fontname(curr_c.get(attr)):
                return False
        elif prev_c.get(attr) != curr_c.get(attr):
            return False
    return True


def _ws_inverts_ltr_order(
    ws_c: Dict[str, Any],
    prev_g: Dict[str, Any],
    next_g: Dict[str, Any],
    dir_label: CharDirection,
) -> bool:
    """Return True if a horizontal LTR space char sorts outside (prev_g.x0, next_g.x0)."""
    if dir_label != "ltr" or prev_g["x0"] >= next_g["x0"]:
        return False
    ws_x0 = float(ws_c.get("x0", 0.0))
    return not (prev_g["x0"] < ws_x0 < next_g["x0"])


def _boundary_ws_char(
    ws_c: Dict[str, Any],
    prev_g: Dict[str, Any],
    next_g: Optional[Dict[str, Any]],
    dir_label: CharDirection,
) -> Dict[str, Any]:
    """Return a char dict for boundary whitespace, clamping x0 on LTR backward overlap."""
    if next_g is None or not _ws_inverts_ltr_order(ws_c, prev_g, next_g, dir_label):
        return ws_c
    px0 = prev_g["x0"]
    nx0 = next_g["x0"]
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


def _reorder_line_segments_bidi(
    segments: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], str]:
    """Reorder line segments from visual L->R into logical order when RTL text is present."""
    if not segments or not any(_has_strong_rtl(seg["text"]) for seg in segments):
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

        split_attrs = list(dict.fromkeys(self._split_attrs))
        attributes_to_preserve = list(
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
        ink_angled: List[Tuple[float, Dict[str, Any]]] = []
        ws_angled: List[Tuple[float, Dict[str, Any]]] = []
        for char_dict in prepared_char_dicts:
            text = char_dict.get("text") or ""
            if not text:
                continue
            ang = _glyph_angle(char_dict)
            if text.isspace():
                ws_angled.append((ang, char_dict))
                continue
            ink_angled.append((ang, char_dict))

        if not ink_angled:
            return []

        mb_x0 = float(options.mediabox_x0)
        mb_top = float(options.mediabox_top)
        page_height = float(options.page_height)

        angle_groups = _cluster_angles(ink_angled)

        # Partition explicit whitespace chars into the nearest matching angle cluster
        ws_by_group: List[List[Dict[str, Any]]] = [[] for _ in angle_groups]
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

        word_elements: List[TextElement] = []
        line_id = 0

        for group_idx, (ang, gchars) in enumerate(angle_groups):
            rad = math.radians(ang)
            dx, dy = math.cos(rad), math.sin(rad)
            # Top-down screen coordinates: u = reading axis, v = downward line-progression axis
            ux, uy = dx, -dy
            vx, vy = dy, dx
            dir_label = _direction_label(ang)

            glyphs = [
                _project_glyph(c, ang, ux, uy, vx, vy, mb_x0, mb_top, page_height) for c in gchars
            ]
            # Pure spatial sweep order (independent of PDF stream order)
            glyphs.sort(key=lambda g: (round(g["u0"], 4), round(g["baseline"], 4), round(g["u1"], 4)))

            # Spatial baseline bucket index for exact O(1) candidate lookup
            sizes = [g["size"] for g in glyphs if g["size"] > 0.0]
            med_size = statistics.median(sizes) if sizes else 10.0
            bucket_w = max(2.0 * med_size, 4.0)
            if options.explicit_y_tolerance and options.y_tolerance > bucket_w:
                bucket_w = max(bucket_w, options.y_tolerance)

            lines: List[Dict[str, Any]] = []
            line_buckets: Dict[int, List[Dict[str, Any]]] = {}

            for g in glyphs:
                g_baseline = g["baseline"]
                g_size = g["size"]
                max_dv = _max_baseline_dv(options, g_size)

                b_lo = math.floor((g_baseline - max_dv) / bucket_w)
                b_hi = math.floor((g_baseline + max_dv) / bucket_w)
                if (b_hi - b_lo) > len(line_buckets):
                    candidates = lines
                else:
                    candidates = []
                    for b in range(b_lo, b_hi + 1):
                        bucket_lines = line_buckets.get(b)
                        if bucket_lines:
                            candidates.extend(bucket_lines)

                best_line: Optional[Dict[str, Any]] = None
                best_score: Optional[Tuple[float, float]] = None

                for ln in candidates:
                    min_s = min(g_size, ln["last_size"])
                    max_s = max(g_size, ln["last_size"])

                    # Poppler 1.6x size-ratio gate
                    if max_s > SIZE_RATIO_MAX * min_s:
                        continue

                    y_limit, anchor_limit, cross_slack = _line_y_gates(
                        options, min_s, min(min_s, ln["first_size"])
                    )

                    # MuPDF trailing local baseline gate
                    dv = abs(g_baseline - ln["last_baseline"])
                    if dv > y_limit:
                        continue

                    # Anchor-baseline drift guard (prevents stepped column-header chains)
                    if abs(g_baseline - ln["first_baseline"]) > anchor_limit:
                        continue

                    # Cross-axis overlap / near-overlap guard
                    cross_overlap = min(g["v1"], ln["last_v1"]) - max(g["v0"], ln["last_v0"])
                    if cross_overlap < -cross_slack:
                        continue

                    # Non-overlapping primary advance (combining marks attach onto base glyph)
                    if g["comb"]:
                        if (
                            g["u0"] < ln["last_u0"] - 0.6 * min_s
                            or g["u0"] > ln["last_u1"] + 0.5 * min_s
                        ):
                            continue
                    else:
                        back_slack = min(0.5 * min_s, 0.5 * max(ln["last_adv"], 1.0))
                        if g["u0"] < ln["last_u1"] - back_slack:
                            continue
                        if g["u0"] < ln["last_u0"] - 0.1 * min_s:
                            continue

                    gap = max(0.0, g["u0"] - ln["last_u1"])
                    score = (dv, gap)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_line = ln

                if best_line is None:
                    b_key = math.floor(g_baseline / bucket_w)
                    new_line = {
                        "glyphs": [g],
                        "first_baseline": g_baseline,
                        "first_size": g_size,
                        "last_baseline": g_baseline,
                        "last_size": g_size,
                        "last_u0": g["u0"],
                        "last_u1": g["u1"],
                        "last_adv": g["adv"],
                        "last_v0": g["v0"],
                        "last_v1": g["v1"],
                        "_bucket": b_key,
                    }
                    lines.append(new_line)
                    line_buckets.setdefault(b_key, []).append(new_line)
                else:
                    best_line["glyphs"].append(g)
                    if not g["comb"]:
                        old_bucket = best_line["_bucket"]
                        new_bucket = math.floor(g_baseline / bucket_w)
                        if new_bucket != old_bucket:
                            line_buckets[old_bucket].remove(best_line)
                            line_buckets.setdefault(new_bucket, []).append(best_line)
                            best_line["_bucket"] = new_bucket
                        best_line["last_baseline"] = g_baseline
                        best_line["last_size"] = g_size
                        best_line["last_u0"] = g["u0"]
                        best_line["last_u1"] = max(best_line["last_u1"], g["u1"])
                        best_line["last_adv"] = g["adv"]
                        best_line["last_v0"] = g["v0"]
                        best_line["last_v1"] = g["v1"]

            # Reading order of lines within orientation group: top-to-bottom along v, then left-to-right
            lines.sort(
                key=lambda ln: (
                    statistics.median(g["baseline"] for g in ln["glyphs"]),
                    min(g["u0"] for g in ln["glyphs"]),
                )
            )

            # Pre-sort each line's ink glyphs along reading axis and attach
            # same-line explicit whitespace glyphs without mutating line geometry.
            for ln in lines:
                ordered_g = sorted(ln["glyphs"], key=lambda g: (g["u0"], g["baseline"], g["u1"]))
                ln["ordered_glyphs"] = ordered_g
                ln["u0s"] = [g["u0"] for g in ordered_g]
                ln["ws_glyphs"] = []

            if ws_by_group[group_idx]:
                # Index lines by their median baseline (and first/last endpoints)
                # so skewed lines are always found in candidate buckets.
                ws_line_buckets: Dict[int, List[Dict[str, Any]]] = {}
                for ln in lines:
                    b_vals = [g["baseline"] for g in ln["ordered_glyphs"]]
                    b_start = math.floor(min(b_vals) / bucket_w)
                    b_end = math.floor(max(b_vals) / bucket_w)
                    for b in range(b_start, b_end + 1):
                        ws_line_buckets.setdefault(b, []).append(ln)

                for wc in ws_by_group[group_idx]:
                    wg = _project_glyph(wc, ang, ux, uy, vx, vy, mb_x0, mb_top, page_height)
                    wg_base = wg["baseline"]
                    wg_size = wg["size"]
                    max_dv = _max_baseline_dv(options, wg_size)

                    b_lo = math.floor((wg_base - max_dv) / bucket_w)
                    b_hi = math.floor((wg_base + max_dv) / bucket_w)
                    if (b_hi - b_lo) > len(ws_line_buckets):
                        cand_lines = lines
                    else:
                        seen_line_ids: set[int] = set()
                        cand_lines = []
                        for b in range(b_lo, b_hi + 1):
                            for ln in ws_line_buckets.get(b, ()):
                                lid = id(ln)
                                if lid not in seen_line_ids:
                                    seen_line_ids.add(lid)
                                    cand_lines.append(ln)

                    best_ws_line: Optional[Dict[str, Any]] = None
                    best_ws_score: Optional[Tuple[float, float]] = None

                    for ln in cand_lines:
                        ordered_g = ln["ordered_glyphs"]
                        u0s = ln["u0s"]
                        pos = bisect.bisect_left(u0s, wg["u0"])
                        # Check both adjacent ink neighbors along u so a smaller space
                        # between a larger heading glyph and a body glyph still matches.
                        for cand_pos in (pos - 1, pos):
                            if not (0 <= cand_pos < len(ordered_g)):
                                continue
                            ref = ordered_g[cand_pos]
                            if ref["u0"] <= wg["u0"] <= ref["u1"]:
                                d_u = 0.0
                            else:
                                d_u = min(
                                    abs(wg["u0"] - ref["u1"]),
                                    abs(ref["u0"] - wg["u1"]),
                                )

                            min_s = min(wg_size, ref["size"])
                            max_s = max(wg_size, ref["size"])
                            vert_contained = (
                                wg["v0"] >= ref["v0"] - 0.15 * ref["size"]
                                and wg["v1"] <= ref["v1"] + 0.15 * ref["size"]
                            )
                            size_ratio_limit = 2.5 if vert_contained else SIZE_RATIO_MAX
                            if max_s > size_ratio_limit * min_s:
                                continue

                            y_limit, anchor_limit, cross_slack = _line_y_gates(
                                options, min_s, min(min_s, ln["first_size"])
                            )
                            dv = abs(wg_base - ref["baseline"])
                            if dv > y_limit:
                                continue
                            if abs(wg_base - ln["first_baseline"]) > anchor_limit:
                                continue
                            cross_overlap = min(wg["v1"], ref["v1"]) - max(wg["v0"], ref["v0"])
                            if cross_overlap < -cross_slack:
                                continue

                            score = (dv, d_u)
                            if best_ws_score is None or score < best_ws_score:
                                best_ws_score = score
                                best_ws_line = ln

                    if best_ws_line is not None:
                        best_ws_line["ws_glyphs"].append(wg)

            for ln in lines:
                line_words = self._build_line_word_dicts(
                    ln["ordered_glyphs"],
                    ln["ws_glyphs"],
                    line_id=line_id,
                    ang=ang,
                    dir_label=dir_label,
                    options=options,
                    split_attrs=split_attrs,
                    attributes_to_preserve=attributes_to_preserve,
                    char_to_index=char_to_index,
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

                    if _has_rtl(seg["text"]):
                        try:
                            from bidi.algorithm import get_display  # type: ignore

                            with disable_text_sync():
                                seg_dir = "L" if _is_strong_ltr(seg["text"]) else base_dir
                                logical_text = get_display(seg["text"], base_dir=seg_dir)
                                if isinstance(logical_text, bytes):
                                    logical_text = logical_text.decode("utf-8", errors="ignore")
                                word_element.text = mirror_brackets(str(logical_text))
                        except Exception:
                            pass

                    word_elements.append(word_element)

                line_id += 1

        propagate_decorations(word_elements, prepared_char_dicts)
        return word_elements

    @staticmethod
    def _find_line_ws_between(
        line_ws: List[Dict[str, Any]],
        ws_u0s: List[float],
        used_ws_ids: set[int],
        prev_g: Dict[str, Any],
        curr_g: Dict[str, Any],
        min_s: float,
        char_to_index: Dict[int, int],
    ) -> Optional[Dict[str, Any]]:
        """Find an unused explicit whitespace glyph on this line separating prev_g and curr_g."""
        if not line_ws:
            return None

        prev_idx = char_to_index.get(id(prev_g["c"]))
        curr_idx = char_to_index.get(id(curr_g["c"]))

        u_lo = min(prev_g["u0"], prev_g["u1"] - 0.25 * min_s) - 0.25 * min_s
        u_hi = max(curr_g["u0"] + 0.25 * max(curr_g["adv"], min_s), curr_g["u1"] + 0.25 * min_s)
        lo_pos = bisect.bisect_left(ws_u0s, u_lo)
        hi_pos = bisect.bisect_right(ws_u0s, u_hi)

        best: Optional[Dict[str, Any]] = None
        best_key: Optional[Tuple[int, float]] = None

        for i in range(lo_pos, hi_pos):
            wg = line_ws[i]
            wid = id(wg["c"])
            if wid in used_ws_ids:
                continue

            ws_idx = char_to_index.get(wid)
            stream_between = (
                prev_idx is not None
                and curr_idx is not None
                and ws_idx is not None
                and (
                    (prev_idx < ws_idx < curr_idx)
                    or (curr_idx < ws_idx < prev_idx)
                )
            )
            spatial_between = (
                wg["u0"] >= prev_g["u1"] - 0.25 * min_s
                and wg["u0"] <= curr_g["u0"] + 0.15 * min_s
                and wg["u0"] > prev_g["u0"] + 0.25 * prev_g["adv"]
                and wg["u0"] < curr_g["u0"] + 0.25 * max(curr_g["adv"], 1e-3)
            )
            if not (stream_between or spatial_between):
                continue

            # Prefer stream-adjacent spaces, then closest u0 to prev_g["u1"]
            key = (0 if stream_between else 1, abs(wg["u0"] - prev_g["u1"]))
            if best_key is None or key < best_key:
                best_key = key
                best = wg

        return best

    def _build_line_word_dicts(
        self,
        ordered: List[Dict[str, Any]],
        line_ws: List[Dict[str, Any]],
        *,
        line_id: int,
        ang: float,
        dir_label: CharDirection,
        options: WordEngineOptions,
        split_attrs: Sequence[str],
        attributes_to_preserve: Sequence[str],
        char_to_index: Dict[int, int],
    ) -> List[Dict[str, Any]]:
        advs = [g["adv"] for g in ordered if not g["comb"] and g["adv"] > 1e-3]
        med_adv = statistics.median(advs) if advs else 0.0

        sorted_ws = sorted(line_ws, key=lambda wg: wg["u0"]) if line_ws else []
        ws_u0s = [wg["u0"] for wg in sorted_ws]
        used_ws_ids: set[int] = set()

        # Group ordered glyphs into TextElement segments.
        # Each entry is (glyph, insert_space_before, attached_ws_glyph).
        segments_raw: List[List[Tuple[Dict[str, Any], bool, Optional[Dict[str, Any]]]]] = []
        segment_trailing_ws: List[
            Optional[Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]]
        ] = []
        cur: List[Tuple[Dict[str, Any], bool, Optional[Dict[str, Any]]]] = []
        prev: Optional[Dict[str, Any]] = None

        for g in ordered:
            if g["comb"]:
                if cur:
                    cur.append((g, False, None))
                elif segments_raw:
                    segments_raw[-1].append((g, False, None))
                else:
                    cur = [(g, False, None)]
                continue

            if prev is not None:
                min_s = min(g["size"], prev["size"])
                gap = g["u0"] - prev["u1"]

                adv_cap = (
                    WORD_GAP_ADV_RATIO * med_adv if med_adv > 0.0 else WORD_GAP_MAX_EM * min_s
                )
                s4_space_thresh = max(
                    WORD_GAP_MIN_EM * min_s, min(WORD_GAP_MAX_EM * min_s, adv_cap)
                )

                if options.space_gap_ratio is not None:
                    inject_spaces = options.space_gap_ratio > 0
                    space_thresh = options.space_gap_ratio * min_s
                else:
                    inject_spaces = True
                    space_thresh = s4_space_thresh

                explicit_ws = self._find_line_ws_between(
                    sorted_ws, ws_u0s, used_ws_ids, prev, g, min_s, char_to_index
                )

                if not options.keep_blank_chars:
                    if options.x_tolerance_ratio is not None:
                        element_gap_thresh = options.x_tolerance_ratio * min_s
                    elif options.explicit_x_tolerance:
                        element_gap_thresh = options.x_tolerance
                    else:
                        element_gap_thresh = s4_space_thresh
                    # An explicit same-line space always ends a word when keep_blank_chars=False
                    gap_split = (explicit_ws is not None) or (gap > element_gap_thresh)
                else:
                    if options.x_tolerance_ratio is not None:
                        element_gap_thresh = options.x_tolerance_ratio * min_s
                    elif options.explicit_x_tolerance:
                        element_gap_thresh = options.x_tolerance
                    else:
                        element_gap_thresh = DEFAULT_PHRASE_GAP_RATIO * min_s
                    gap_split = gap > element_gap_thresh

                attr_split = not _attrs_match(prev, g, split_attrs)

                if attr_split or gap_split:
                    if cur:
                        segments_raw.append(cur)
                        if explicit_ws is not None:
                            used_ws_ids.add(id(explicit_ws["c"]))
                            segment_trailing_ws.append((explicit_ws, prev, g))
                        elif inject_spaces and (
                            gap >= space_thresh
                            if options.space_gap_ratio is not None
                            else gap > space_thresh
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
                    used_ws_ids.add(id(explicit_ws["c"]))
                    attached_ws = (
                        explicit_ws
                        if (
                            _attrs_match(prev, explicit_ws, split_attrs)
                            and not _ws_inverts_ltr_order(explicit_ws["c"], prev, g, dir_label)
                        )
                        else None
                    )
                elif inject_spaces:
                    is_space = (
                        gap >= space_thresh
                        if options.space_gap_ratio is not None
                        else gap > space_thresh
                    )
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
        for seg_idx, seg_items in enumerate(segments_raw):
            text_parts: List[str] = []
            char_dicts: List[Dict[str, Any]] = []
            ink_glyphs: List[Dict[str, Any]] = []
            injected_ws: List[Dict[str, Any]] = []

            for g, space_before, ws_g in seg_items:
                if space_before:
                    text_parts.append(" ")
                    if ws_g is not None:
                        char_dicts.append(ws_g["c"])
                    elif ink_glyphs:
                        injected_ws.append(_synthetic_space_char(ink_glyphs[-1]["c"], g["c"]))
                text_parts.append(_expand_char_text(g["text"]))
                char_dicts.append(g["c"])
                ink_glyphs.append(g)

            text = "".join(text_parts).strip()
            if not text:
                continue

            # Preserve explicit and gap-generated boundary whitespace for spatial text
            # extraction without expanding ink-first word boxes or diluting decorations.
            trailing_ws_char: Optional[Dict[str, Any]] = None
            last_g = ink_glyphs[-1]
            split_ws_info = segment_trailing_ws[seg_idx]
            ws_g: Optional[Dict[str, Any]] = None
            ws_prev_g: Dict[str, Any] = last_g
            ws_next_g: Optional[Dict[str, Any]] = None
            if split_ws_info is not None:
                ws_g, ws_prev_g, ws_next_g = split_ws_info
                if ws_g is None:
                    trailing_ws_char = _synthetic_space_char(ws_prev_g["c"], ws_next_g["c"])
            elif seg_idx + 1 == len(segments_raw) and sorted_ws and ink_glyphs:
                # End of this WordEngine line: another WordEngine line (e.g. a
                # different font size in OCR text) may still follow on the same
                # visual textmap line, so retain an immediately trailing space.
                u_min = last_g["u1"] - 0.15 * last_g["size"]
                u_max = last_g["u1"] + 0.25 * last_g["size"]
                lo_pos = bisect.bisect_left(ws_u0s, u_min)
                hi_pos = bisect.bisect_right(ws_u0s, u_max)
                best_dist = float("inf")
                for i in range(lo_pos, hi_pos):
                    wg = sorted_ws[i]
                    if id(wg["c"]) in used_ws_ids:
                        continue
                    if wg["u1"] > last_g["u1"] + 2.0 * last_g["size"]:
                        continue
                    dist = abs(wg["u0"] - last_g["u1"])
                    if dist < best_dist:
                        best_dist = dist
                        ws_g = wg
                if ws_g is not None:
                    used_ws_ids.add(id(ws_g["c"]))

            if ws_g is not None:
                inverts_ltr = ws_next_g is not None and _ws_inverts_ltr_order(
                    ws_g["c"], ws_prev_g, ws_next_g, dir_label
                )
                if (
                    options.keep_blank_chars
                    and not inverts_ltr
                    and _attrs_match(last_g, ws_g, split_attrs)
                ):
                    char_dicts.append(ws_g["c"])
                else:
                    trailing_ws_char = _boundary_ws_char(ws_g["c"], ws_prev_g, ws_next_g, dir_label)

            x0 = min(g["x0"] for g in ink_glyphs)
            top = min(g["top"] for g in ink_glyphs)
            x1 = max(g["x1"] for g in ink_glyphs)
            bottom = max(g["bottom"] for g in ink_glyphs)

            first_g = ink_glyphs[0]
            first_c = first_g["c"]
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
                "_angle": float(ang),
                "_char_indices": char_indices,
                "_char_dicts": char_dicts,
            }
            if trailing_ws_char is not None:
                word_dict["_trailing_ws"] = trailing_ws_char
            if injected_ws:
                word_dict["_injected_ws"] = injected_ws

            for key in attributes_to_preserve:
                if key == "size" and ang not in (0.0, 180.0):
                    word_dict[key] = round(first_g["size"], 4)
                elif key in first_c:
                    word_dict[key] = first_c[key]

            out.append({"text": text, "word_dict": word_dict})

        return out
