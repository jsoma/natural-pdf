"""Interactive Jupyter table builder widget for Natural PDF (Milestone 1).

Provides ``TableBuilder``, returned by ``page.table_builder()`` and
``region.table_builder()``. Uses ``anywidget`` for two-way Jupyter sync when
available, and falls back to ``traitlets.HasTraits`` in headless/non-widget
Python environments so the controller API and code generation remain testable
everywhere.
"""

from __future__ import annotations

import base64
import html
import logging
from io import BytesIO
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import traitlets

from natural_pdf.guides import Guides
from natural_pdf.tables.result import TableResult
from natural_pdf.tables.utils.auto import _column_cuts, _table_lines
from natural_pdf.utils.visualization import render_plain_page

if TYPE_CHECKING:
    from natural_pdf.core.page import Page
    from natural_pdf.elements.region import Region

logger = logging.getLogger(__name__)

_ASSETS_DIR = Path(__file__).resolve().parent
_ESM_PATH = _ASSETS_DIR / "_table_builder.js"
_CSS_PATH = _ASSETS_DIR / "_table_builder.css"

try:
    import anywidget as _anywidget

    _WIDGET_BASE: Any = _anywidget.AnyWidget
    _HAS_ANYWIDGET = True
except ImportError:
    _WIDGET_BASE = traitlets.HasTraits
    _HAS_ANYWIDGET = False


def _load_asset_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Missing TableBuilder frontend asset: {path}")
    return path.read_text(encoding="utf-8")


def _round1(value: float) -> float:
    return round(float(value), 1)


def _normalize_coords(
    values: Iterable[float],
    lo: float,
    hi: float,
    *,
    min_spacing: float = 0.5,
) -> List[float]:
    """Clamp, round to 0.1pt, sort ascending, and drop near-duplicates."""
    cleaned = sorted(_round1(max(lo, min(hi, float(v)))) for v in values)
    result: List[float] = []
    for coord in cleaned:
        if not result or abs(coord - result[-1]) >= min_spacing:
            result.append(coord)
    return result


def _target_bounds(target: Union["Page", "Region"]) -> Dict[str, float]:
    if hasattr(target, "page") and getattr(target, "page", None) is not target:
        return {
            "x0": _round1(float(target.x0)),
            "top": _round1(float(target.top)),
            "x1": _round1(float(target.x1)),
            "bottom": _round1(float(target.bottom)),
        }
    return {
        "x0": 0.0,
        "top": 0.0,
        "x1": _round1(float(target.width)),
        "bottom": _round1(float(target.height)),
    }


def _is_region(target: Any) -> bool:
    return hasattr(target, "page") and getattr(target, "page", None) is not target


def _render_target_image_uri(target: Union["Page", "Region"], resolution: int = 150) -> str:
    if _is_region(target):
        img = target.render(crop=True, resolution=resolution)
    else:
        img = render_plain_page(target, resolution=resolution)
    if img is None:
        raise RuntimeError("Could not render image for table builder target.")
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _extract_target_words(
    target: Union["Page", "Region"],
    bounds: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Extract word/text boxes inside target bounds in PDF page coordinates."""
    elements = list(target.find_all("text", apply_exclusions=True))
    x0, top, x1, bottom = bounds["x0"], bounds["top"], bounds["x1"], bounds["bottom"]
    words: List[Dict[str, Any]] = []
    for el in elements:
        text = getattr(el, "text", "") or ""
        if not text.strip():
            continue
        wx0 = float(el.x0)
        wtop = float(el.top)
        wx1 = float(el.x1)
        wbottom = float(el.bottom)
        cx = (wx0 + wx1) / 2.0
        cy = (wtop + wbottom) / 2.0
        if cx < x0 or cx > x1 or cy < top or cy > bottom:
            continue
        words.append(
            {
                "text": text,
                "x0": _round1(wx0),
                "top": _round1(wtop),
                "x1": _round1(wx1),
                "bottom": _round1(wbottom),
            }
        )
    words.sort(key=lambda w: (w["top"], w["x0"]))
    return words


def _group_text_lines(words: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group words into visual horizontal text lines based on Y overlap."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: ((w["top"] + w["bottom"]) / 2.0, w["x0"]))
    lines: List[Dict[str, Any]] = []
    for w in ordered:
        wh = max(1.0, w["bottom"] - w["top"])
        placed = False
        for line in lines:
            lh = max(1.0, line["bottom"] - line["top"])
            overlap = min(line["bottom"], w["bottom"]) - max(line["top"], w["top"])
            if overlap >= 0.4 * min(wh, lh):
                line["words"].append(w)
                line["top"] = min(line["top"], w["top"])
                line["bottom"] = max(line["bottom"], w["bottom"])
                placed = True
                break
        if not placed:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    for line in lines:
        line["words"].sort(key=lambda w: w["x0"])
    lines.sort(key=lambda line: line["top"])
    return lines


def _merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping 1D intervals and return sorted disjoint intervals."""
    if not intervals:
        return []
    ordered = sorted((min(a, b), max(a, b)) for a, b in intervals)
    merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + 2.0:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _cluster_segments_by_coverage(
    segments: Sequence[Tuple[float, float, float]],
    *,
    tol: float,
    min_coverage: float,
) -> List[float]:
    """Cluster collinear 1D segments ``(coord, start, end)`` and keep wide ones."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda item: item[0])
    groups: List[List[Tuple[float, float, float]]] = [[ordered[0]]]
    for seg in ordered[1:]:
        if seg[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(seg)
        else:
            groups.append([seg])

    out: List[float] = []
    for group in groups:
        merged = _merge_intervals([(s, e) for _, s, e in group])
        coverage = sum(e - s for s, e in merged)
        if coverage >= min_coverage:
            coords = [c for c, _, _ in group]
            out.append(_round1(coords[len(coords) // 2]))
    return out


def _pick_header_safe_cut(
    g0: float,
    g1: float,
    header_words: Sequence[Dict[str, Any]],
) -> float:
    """Choose a vertical cut inside ``(g0, g1)`` avoiding header words if possible."""
    if not header_words:
        return _round1((g0 + g1) / 2.0)

    blocked = _merge_intervals(
        [
            (max(g0, w["x0"] - 0.5), min(g1, w["x1"] + 0.5))
            for w in header_words
            if w["x1"] > g0 and w["x0"] < g1
        ]
    )
    if not blocked:
        return _round1((g0 + g1) / 2.0)

    free: List[Tuple[float, float]] = []
    cursor = g0
    for b0, b1 in blocked:
        if b0 > cursor + 0.5:
            free.append((cursor, b0))
        cursor = max(cursor, b1)
    if g1 > cursor + 0.5:
        free.append((cursor, g1))

    if free:
        best = max(free, key=lambda iv: iv[1] - iv[0])
        return _round1((best[0] + best[1]) / 2.0)
    return _round1((g0 + g1) / 2.0)


def _body_word_gutters(
    words: Sequence[Dict[str, Any]],
    *,
    min_gap: float = 3.0,
) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]]]:
    """Find vertical whitespace gutters across body text words plus header words."""
    if not words:
        return [], []
    lines = _group_text_lines(words)
    if len(lines) >= 3:
        header_words = list(lines[0]["words"])
        body_lines = lines[1:]
    else:
        header_words = []
        body_lines = lines

    all_x0 = min(w["x0"] for w in words)
    all_x1 = max(w["x1"] for w in words)
    content_width = max(1.0, all_x1 - all_x0)

    intervals: List[Tuple[float, float]] = []
    for line in body_lines:
        # Ignore full-width single-element banner/title lines.
        if len(line["words"]) == 1:
            only = line["words"][0]
            if (only["x1"] - only["x0"]) > 0.65 * content_width:
                continue
        for w in line["words"]:
            intervals.append((w["x0"] - 0.5, w["x1"] + 0.5))

    if not intervals:
        intervals = [(w["x0"] - 0.5, w["x1"] + 0.5) for w in words]

    intervals.sort()
    merged: List[List[float]] = [[intervals[0][0], intervals[0][1]]]
    for a, b in intervals[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    gutters: List[Tuple[float, float]] = []
    for left_iv, right_iv in zip(merged, merged[1:]):
        gap = right_iv[0] - left_iv[1]
        if gap >= min_gap:
            gutters.append((left_iv[1], right_iv[0]))
    return gutters, header_words


def _collect_vector_rulings(
    target: Union["Page", "Region"],
    bounds: Dict[str, float],
    words: Sequence[Dict[str, Any]],
) -> Tuple[List[float], List[float]]:
    """Extract clustered horizontal and vertical vector rulings inside bounds."""
    page = target.page if _is_region(target) else target
    raw_page = getattr(page, "_page", None)
    if raw_page is None:
        return [], []

    bx0, btop, bx1, bbottom = bounds["x0"], bounds["top"], bounds["x1"], bounds["bottom"]
    if words:
        span_w = max(w["x1"] for w in words) - min(w["x0"] for w in words)
        span_h = max(w["bottom"] for w in words) - min(w["top"] for w in words)
    else:
        span_w = bx1 - bx0
        span_h = bbottom - btop

    min_h_cov = max(40.0, 0.55 * span_w)
    min_v_cov = max(30.0, 0.40 * span_h)

    h_segs: List[Tuple[float, float, float]] = []
    v_segs: List[Tuple[float, float, float]] = []

    def _clip_h(y: float, x0: float, x1: float) -> None:
        if y < btop - 1.0 or y > bbottom + 1.0:
            return
        cx0 = max(bx0, min(x0, x1))
        cx1 = min(bx1, max(x0, x1))
        if (cx1 - cx0) >= 8.0:
            h_segs.append((y, cx0, cx1))

    def _clip_v(x: float, y0: float, y1: float) -> None:
        if x < bx0 - 1.0 or x > bx1 + 1.0:
            return
        cy0 = max(btop, min(y0, y1))
        cy1 = min(bbottom, max(y0, y1))
        if (cy1 - cy0) >= 8.0:
            v_segs.append((x, cy0, cy1))

    for line in getattr(raw_page, "lines", None) or []:
        lx0, lx1 = float(line["x0"]), float(line["x1"])
        ly0, ly1 = float(line["top"]), float(line["bottom"])
        if abs(ly1 - ly0) <= 2.5:
            _clip_h((ly0 + ly1) / 2.0, lx0, lx1)
        elif abs(lx1 - lx0) <= 2.5:
            _clip_v((lx0 + lx1) / 2.0, ly0, ly1)

    for rect in getattr(raw_page, "rects", None) or []:
        rx0, rx1 = float(rect["x0"]), float(rect["x1"])
        ry0, ry1 = float(rect["top"]), float(rect["bottom"])
        rw = rx1 - rx0
        rh = ry1 - ry0
        # Ignore full-page/full-target background fill rectangles.
        if rw >= 0.95 * (bx1 - bx0) and rh >= 0.95 * (bbottom - btop):
            continue
        if rw <= 2.5:
            _clip_v((rx0 + rx1) / 2.0, ry0, ry1)
        elif rh <= 2.5:
            _clip_h((ry0 + ry1) / 2.0, rx0, rx1)
        else:
            # Box/cell rectangle: emit its four edges; coverage clustering drops
            # small interior highlight boxes while preserving full row/col grids.
            _clip_h(ry0, rx0, rx1)
            _clip_h(ry1, rx0, rx1)
            _clip_v(rx0, ry0, ry1)
            _clip_v(rx1, ry0, ry1)

    return (
        _cluster_segments_by_coverage(v_segs, tol=3.0, min_coverage=min_v_cov),
        _cluster_segments_by_coverage(h_segs, tol=3.0, min_coverage=min_h_cov),
    )


def _gutter_splits_words_in_span(
    gx: float,
    existing_verticals: Sequence[float],
    words: Sequence[Dict[str, Any]],
) -> bool:
    """Return True if ``gx`` separates words on both sides within its enclosing ruling span."""
    left_bound = max((v for v in existing_verticals if v < gx), default=float("-inf"))
    right_bound = min((v for v in existing_verticals if v > gx), default=float("inf"))
    has_left = False
    has_right = False
    for w in words:
        cx = (w["x0"] + w["x1"]) / 2.0
        if cx <= left_bound or cx >= right_bound:
            continue
        if w["x1"] <= gx + 0.5:
            has_left = True
        elif w["x0"] >= gx - 0.5:
            has_right = True
        if has_left and has_right:
            return True
    return False


def _drop_empty_slivers(
    coords: Sequence[float],
    words: Sequence[Dict[str, Any]],
    *,
    axis: str,
    max_sliver: float = 8.0,
) -> List[float]:
    """Collapse narrow empty double-border / cell-padding slivers (< max_sliver pt)."""
    ordered = sorted(float(c) for c in coords)
    if len(ordered) < 2 or not words:
        return ordered
    centers = [
        (w["x0"] + w["x1"]) / 2.0 if axis == "v" else (w["top"] + w["bottom"]) / 2.0
        for w in words
    ]

    def _has_word_between(a: float, b: float) -> bool:
        return any(a <= c <= b for c in centers)

    kept: List[float] = [ordered[0]]
    for idx in range(1, len(ordered)):
        prev = kept[-1]
        curr = ordered[idx]
        if (curr - prev) < max_sliver and not _has_word_between(prev, curr):
            # Keep the outer edge if this is the rightmost/bottommost border,
            # otherwise keep the earlier (left/top) ruling.
            if idx == len(ordered) - 1:
                kept[-1] = curr
            continue
        kept.append(curr)
    return kept


_MAX_AUTO_BORDERLESS_HORIZONTALS = 60


def _propose_from_lattice_tables(
    target: Union["Page", "Region"],
    bounds: Dict[str, float],
    words: Sequence[Dict[str, Any]],
) -> Tuple[List[float], List[float]]:
    """Extract guide coordinates from pdfplumber's lattice table finder."""
    page = target.page if _is_region(target) else target
    raw_page = getattr(page, "_page", None)
    if raw_page is None:
        return [], []

    bx0, btop, bx1, bbottom = bounds["x0"], bounds["top"], bounds["x1"], bounds["bottom"]
    try:
        search_page = raw_page
        if _is_region(target):
            search_page = raw_page.crop((bx0, btop, bx1, bbottom))
        tables = search_page.find_tables(
            table_settings={"vertical_strategy": "lines", "horizontal_strategy": "lines"}
        )
    except Exception:
        return [], []

    if not tables:
        return [], []

    # Score candidate tables; keep tables that actually enclose words and form >= 2 cols.
    scored: List[Tuple[int, float, Any, List[float], List[float], List[Any]]] = []
    for tbl in tables:
        cells = getattr(tbl, "cells", None) or []
        if not cells:
            continue
        xs = _drop_empty_slivers(
            _normalize_coords(
                [c[0] for c in cells] + [c[2] for c in cells], bx0, bx1, min_spacing=2.0
            ),
            words,
            axis="v",
            max_sliver=6.0,
        )
        # Keep horizontal cell edges that span across the table width so inner
        # single-column text-highlight rects (e.g. multipage-table.pdf) do not
        # split multi-line cells into extra rows.
        tx0_raw = min(c[0] for c in cells)
        tx1_raw = max(c[2] for c in cells)
        table_w = max(1.0, tx1_raw - tx0_raw)
        h_segs = [
            (y, float(c[0]), float(c[2]))
            for c in cells
            for y in (float(c[1]), float(c[3]))
        ]
        ys_wide = _cluster_segments_by_coverage(
            h_segs, tol=2.5, min_coverage=max(20.0, 0.55 * table_w)
        )
        if len(ys_wide) >= 2:
            ys_raw = [min(c[1] for c in cells), *ys_wide, max(c[3] for c in cells)]
        else:
            ys_raw = [c[1] for c in cells] + [c[3] for c in cells]
        ys = _drop_empty_slivers(
            _normalize_coords(ys_raw, btop, bbottom, min_spacing=2.0),
            words,
            axis="h",
            max_sliver=6.0,
        )
        if len(xs) < 2 or len(ys) < 2:
            continue
        tx0, ttop, tx1, tbottom = xs[0], ys[0], xs[-1], ys[-1]
        n_words = sum(
            1
            for w in words
            if tx0 - 2.0 <= (w["x0"] + w["x1"]) / 2.0 <= tx1 + 2.0
            and ttop - 2.0 <= (w["top"] + w["bottom"]) / 2.0 <= tbottom + 2.0
        )
        if n_words == 0:
            continue
        scored.append((len(xs) - 1, float(n_words), tbl, xs, ys, cells))

    if not scored:
        return [], []

    # Pick primary table by (has >= 2 cols, word count, cell count).
    scored.sort(key=lambda item: (item[0] >= 2, item[1], len(item[3]) * len(item[4])), reverse=True)
    _, _, _, best_xs, best_ys, _ = scored[0]

    # If multiple vertically stacked tables share the same X span (e.g. each
    # shaded row band detected as its own lattice table on multipage-table.pdf),
    # merge their Y boundaries while keeping the common column structure.
    merged_xs = list(best_xs)
    merged_ys = list(best_ys)
    x_tol = max(12.0, 0.05 * (best_xs[-1] - best_xs[0]))
    for _, _, _, xs, ys, _ in scored[1:]:
        if abs(xs[0] - best_xs[0]) <= x_tol and abs(xs[-1] - best_xs[-1]) <= x_tol:
            merged_xs.extend(xs)
            merged_ys.extend(ys)

    merged_xs = _drop_empty_slivers(
        _normalize_coords(merged_xs, bx0, bx1, min_spacing=3.0),
        words,
        axis="v",
        max_sliver=6.0,
    )
    merged_ys = _drop_empty_slivers(
        _normalize_coords(merged_ys, btop, bbottom, min_spacing=3.0),
        words,
        axis="h",
        max_sliver=6.0,
    )
    return merged_xs, merged_ys


def _propose_from_auto_text_grid(
    target: Union["Page", "Region"],
    bounds: Dict[str, float],
) -> Tuple[List[float], List[float]]:
    """Reuse Natural PDF's auto text-grid detector for borderless tables."""
    bx0, btop, bx1, bbottom = bounds["x0"], bounds["top"], bounds["x1"], bounds["bottom"]
    page = target.page if _is_region(target) else target

    def _contains_center(el: Any) -> bool:
        cx = (float(el.x0) + float(el.x1)) / 2.0
        cy = (float(el.top) + float(el.bottom)) / 2.0
        return bx0 <= cx <= bx1 and btop <= cy <= bbottom

    try:
        raw_words = [
            w for w in page.words if _contains_center(w) and getattr(w, "text", "").strip()
        ]
        if hasattr(page, "_filter_elements_by_exclusions"):
            raw_words = page._filter_elements_by_exclusions(raw_words)
    except Exception:
        return [], []

    if len(raw_words) < 4:
        return [], []

    height = median(float(w.height) for w in raw_words if float(w.height) > 0) or 10.0
    lines = _table_lines(raw_words, height)
    if len(lines) < 2:
        return [], []
    cuts = _column_cuts(lines, height)
    if not cuts:
        return [], []

    table_words = [w for line in lines for w in line]
    left_edge = max(bx0, min(float(w.x0) for w in table_words) - 2.0)
    right_edge = min(bx1, max(float(w.x1) for w in table_words) + 2.0)
    verticals = _normalize_coords([left_edge, *cuts, right_edge], bx0, bx1, min_spacing=1.5)

    # For very dense borderless tables (> 60 text lines, e.g. tiny-text-tables.pdf),
    # keep verticals-only guides so Guides.extract_table() delegates to fast text-row
    # extraction rather than constructing thousands of individual cell regions.
    if len(lines) > _MAX_AUTO_BORDERLESS_HORIZONTALS:
        return verticals, []

    horizontals: List[float] = [max(btop, min(float(w.top) for w in lines[0]) - 2.0)]
    line_centers = [median((float(w.top) + float(w.bottom)) / 2.0 for w in line) for line in lines]
    for prev_line, next_line, prev_c, next_c in zip(
        lines, lines[1:], line_centers, line_centers[1:]
    ):
        prev_bottom = max(float(w.bottom) for w in prev_line)
        next_top = min(float(w.top) for w in next_line)
        if next_top >= prev_bottom - 1.0:
            horizontals.append((prev_bottom + next_top) / 2.0)
        else:
            # Skewed/OCR lines with overlapping bounding boxes: use monotonic line centers.
            horizontals.append((prev_c + next_c) / 2.0)
    horizontals.append(min(bbottom, max(float(w.bottom) for w in lines[-1]) + 2.0))
    horizontals = _normalize_coords(horizontals, btop, bbottom, min_spacing=1.5)
    return verticals, horizontals


def _extend_unboxed_table_rows(
    horizontals: List[float],
    verticals: Sequence[float],
    word_list: Sequence[Dict[str, Any]],
    bounds: Dict[str, float],
) -> List[float]:
    """Enclose an unboxed multi-column header above or contiguous final row below rulings."""
    if len(horizontals) < 2 or not word_list:
        return horizontals

    btop, bbottom = bounds["top"], bounds["bottom"]
    v_left = verticals[0] if verticals else min(w["x0"] for w in word_list)
    v_right = verticals[-1] if verticals else max(w["x1"] for w in word_list)
    table_words = [
        w
        for w in word_list
        if v_left - 4.0 <= (w["x0"] + w["x1"]) / 2.0 <= v_right + 4.0
    ]
    table_lines = _group_text_lines(table_words)
    extended = list(horizontals)

    # Only include a header row directly above the top ruling when it has words
    # in >= 2 distinct columns (avoiding single-line page/section titles).
    above_lines = [
        line
        for line in table_lines
        if line["bottom"] <= extended[0] + 2.0 and (extended[0] - line["top"]) <= 45.0
    ]
    if above_lines and len(verticals) >= 3:
        cand = above_lines[-1]
        cols_hit = {
            idx
            for w in cand["words"]
            for idx in range(len(verticals) - 1)
            if verticals[idx] <= (w["x0"] + w["x1"]) / 2.0 <= verticals[idx + 1]
        }
        if len(cols_hit) >= 2:
            extended.append(max(btop, cand["top"] - 2.0))

    # Walk contiguous lines starting immediately below the last ruling when they
    # populate >= 2 columns (enclosing a multi-line final row with no bottom border).
    below_lines = [line for line in table_lines if line["top"] >= extended[-1] - 2.0]
    if below_lines and (below_lines[0]["top"] - extended[-1]) <= 35.0 and len(verticals) >= 3:
        first_below_cols = {
            idx
            for w in below_lines[0]["words"]
            for idx in range(len(verticals) - 1)
            if verticals[idx] <= (w["x0"] + w["x1"]) / 2.0 <= verticals[idx + 1]
        }
        if len(first_below_cols) >= 2:
            last_bottom = below_lines[0]["bottom"]
            for next_line in below_lines[1:]:
                if (next_line["top"] - last_bottom) <= 25.0:
                    last_bottom = max(last_bottom, next_line["bottom"])
                else:
                    break
            extended.append(min(bbottom, last_bottom + 2.0))

    return _normalize_coords(extended, btop, bbottom, min_spacing=3.0)


def propose_table_guides(
    target: Union["Page", "Region"],
    bounds: Optional[Dict[str, float]] = None,
    words: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[float], List[float]]:
    """Propose an automatic initial set of vertical and horizontal guide lines.

    Matches or refines Natural PDF's built-in ``extract_table()`` detection:
    1. Tries pdfplumber lattice detection first, then splits any wide borderless
       column spans inside that table using header-safe body word gutters.
    2. Falls back to Natural PDF's auto text-grid detector (``_table_lines`` +
       ``_column_cuts``) for borderless tables on pages with prose headers/footers.
    3. Falls back to vector-ruling + word-gutter + text-line estimation for small
       cropped regions or unstructured pages.
    """
    b = bounds if bounds is not None else _target_bounds(target)
    word_list = list(words) if words is not None else _extract_target_words(target, b)
    bx0, btop, bx1, bbottom = b["x0"], b["top"], b["x1"], b["bottom"]

    # 1. Lattice table detection (mirrors step 1 of extract_auto_tables)
    lat_v, lat_h = _propose_from_lattice_tables(target, b, word_list)
    if len(lat_v) >= 3 and len(lat_h) >= 2:
        lat_h = _extend_unboxed_table_rows(lat_h, lat_v, word_list, b)
        # Refine wide borderless spans inside the detected lattice table (e.g.
        # guides-expenses-sample.pdf where 3 outer boxes contain 11+ columns).
        y_lo, y_hi = lat_h[0], lat_h[-1]
        x_lo, x_hi = lat_v[0], lat_v[-1]
        scoped_words = [
            w
            for w in word_list
            if x_lo - 2.0 <= (w["x0"] + w["x1"]) / 2.0 <= x_hi + 2.0
            and y_lo - 2.0 <= (w["top"] + w["bottom"]) / 2.0 <= y_hi + 2.0
        ]
        verticals = list(lat_v)
        gutters, header_words = _body_word_gutters(scoped_words)
        for g0, g1 in gutters:
            gx = _pick_header_safe_cut(g0, g1, header_words)
            if (
                x_lo + 4.0 < gx < x_hi - 4.0
                and all(abs(gx - vx) >= 8.0 for vx in verticals)
                and _gutter_splits_words_in_span(gx, verticals, scoped_words)
            ):
                verticals.append(gx)
        verticals = _normalize_coords(verticals, bx0, bx1, min_spacing=4.0)
        return verticals, lat_h

    # 2. Borderless auto text-grid detection (mirrors step 2 of extract_auto_tables)
    grid_v, grid_h = _propose_from_auto_text_grid(target, b)
    if len(grid_v) >= 3:
        return grid_v, grid_h

    # 3. General vector-ruling + word-gutter fallback (for small regions / custom layouts)
    v_rulings, h_rulings = _collect_vector_rulings(target, b, word_list)
    v_rulings = _drop_empty_slivers(v_rulings, word_list, axis="v")
    h_rulings = _drop_empty_slivers(h_rulings, word_list, axis="h")

    if not word_list:
        return (
            _normalize_coords(v_rulings, bx0, bx1, min_spacing=3.0),
            _normalize_coords(h_rulings, btop, bbottom, min_spacing=3.0),
        )

    cx0 = min(w["x0"] for w in word_list)
    cx1 = max(w["x1"] for w in word_list)
    ctop = min(w["top"] for w in word_list)
    cbottom = max(w["bottom"] for w in word_list)
    content_h = max(1.0, cbottom - ctop)

    verticals = list(v_rulings)
    gutters, header_words = _body_word_gutters(word_list)
    for g0, g1 in gutters:
        gx = _pick_header_safe_cut(g0, g1, header_words)
        if all(abs(gx - vx) >= 8.0 for vx in verticals) and _gutter_splits_words_in_span(
            gx, verticals, word_list
        ):
            verticals.append(gx)

    if not verticals or min(verticals) > cx0 + 4.0:
        verticals.append(max(bx0, cx0 - 2.0))
    if not verticals or max(verticals) < cx1 - 4.0:
        verticals.append(min(bx1, cx1 + 2.0))
    verticals = _normalize_coords(verticals, bx0, bx1, min_spacing=4.0)

    text_lines = _group_text_lines(word_list)
    use_h_rulings = False
    if len(h_rulings) >= 2:
        ruling_span = h_rulings[-1] - h_rulings[0]
        if ruling_span >= 0.45 * content_h:
            lines_inside = [
                line
                for line in text_lines
                if h_rulings[0] <= (line["top"] + line["bottom"]) / 2.0 <= h_rulings[-1]
            ]
            if len(h_rulings) >= 4 or len(lines_inside) <= len(h_rulings):
                use_h_rulings = True

    if use_h_rulings:
        horizontals = _extend_unboxed_table_rows(list(h_rulings), verticals, word_list, b)
    elif len(text_lines) > _MAX_AUTO_BORDERLESS_HORIZONTALS:
        horizontals = []
    else:
        horizontals = []
        if text_lines:
            horizontals.append(max(btop, text_lines[0]["top"] - 2.0))
            for prev_line, next_line in zip(text_lines, text_lines[1:]):
                horizontals.append((prev_line["bottom"] + next_line["top"]) / 2.0)
            horizontals.append(min(bbottom, text_lines[-1]["bottom"] + 2.0))
        horizontals = _normalize_coords(horizontals, btop, bbottom, min_spacing=3.0)

    return verticals, horizontals


def _count_word_crossings(
    verticals: Sequence[float],
    horizontals: Sequence[float],
    words: Sequence[Dict[str, Any]],
) -> List[int]:
    """Count words strictly cut by each vertical line inside the horizontal span."""
    if len(horizontals) >= 2:
        y_lo, y_hi = horizontals[0], horizontals[-1]
        active_words = [
            w for w in words if (w["top"] + w["bottom"]) / 2.0 >= y_lo and (w["top"] + w["bottom"]) / 2.0 <= y_hi
        ]
    else:
        active_words = list(words)

    counts: List[int] = []
    for x in verticals:
        crossed = sum(1 for w in active_words if w["x0"] < x - 0.5 and w["x1"] > x + 0.5)
        counts.append(crossed)
    return counts


def _format_coord_list(coords: Sequence[float]) -> str:
    return "[" + ", ".join(f"{float(c):.1f}" for c in coords) + "]"


def _target_binding_preamble(
    target: Union["Page", "Region"],
    target_name: str,
) -> List[str]:
    """Build target setup lines so generated code never silently reads the wrong target.

    For file-backed PDFs with no in-memory exclusions, OCR, or alt-text edits,
    emits standalone ``PDF(...).pages[idx]`` (and ``page.region(...)`` for
    regions). When the target relies on in-memory state or has no disk path,
    emits a comment plus a runtime assertion verifying the document, page
    index, and (for regions) bbox so wrong-target execution fails loudly.
    """
    is_reg = _is_region(target)
    page = target.page if is_reg else target
    page_index = int(getattr(page, "index", 0))
    pdf_obj = getattr(page, "pdf", None)

    can_reconstruct = pdf_obj is not None
    pdf_path_str: Optional[str] = None
    canonical_pdf_path: Optional[str] = None
    if pdf_obj is not None:
        raw_source = getattr(pdf_obj, "source_path", None)
        abs_path = getattr(pdf_obj, "path", None)
        if isinstance(abs_path, (str, Path)) and Path(str(abs_path)).is_file():
            canonical_pdf_path = str(abs_path)
        elif isinstance(raw_source, (str, Path)) and Path(str(raw_source)).is_file():
            canonical_pdf_path = str(raw_source)

        if isinstance(raw_source, (str, Path)) and Path(str(raw_source)).is_file():
            pdf_path_str = str(raw_source)
        elif isinstance(abs_path, (str, Path)) and Path(str(abs_path)).is_file():
            pdf_path_str = str(abs_path)
        else:
            can_reconstruct = False

    has_live_mutations = False
    if pdf_obj is not None:
        has_exclusions = bool(getattr(page, "_exclusions", None)) or bool(
            getattr(pdf_obj, "_exclusions", None)
        )
        has_text_tol = getattr(pdf_obj, "text_tolerance", None) is not None
        has_alt_regions = False
        try:
            has_alt_regions = any(
                getattr(r, "alt_text", None) is not None for r in page.iter_regions()
            )
        except Exception:
            has_alt_regions = False
        has_ocr = bool(getattr(page, "_ocr_applied", False))
        has_live_mutations = has_exclusions or has_text_tol or has_alt_regions or has_ocr
        if has_live_mutations:
            can_reconstruct = False

    if can_reconstruct and pdf_path_str is not None:
        lines = [
            "from natural_pdf import PDF",
            "",
            f"pdf = PDF({pdf_path_str!r})",
            f"page = pdf.pages[{page_index}]",
        ]
        if is_reg:
            x0, top, x1, bottom = (
                _round1(target.x0),
                _round1(target.top),
                _round1(target.x1),
                _round1(target.bottom),
            )
            lines.append(
                f"region = page.region(left={x0}, top={top}, right={x1}, bottom={bottom})"
            )
        return lines

    page_expr = f"{target_name}.page" if is_reg else target_name
    comment_lines: List[str] = []
    checks: List[str] = []
    expected_parts: List[str] = []
    if pdf_obj is not None:
        if canonical_pdf_path is None:
            comment_lines.append(
                f"# Source PDF has no file path on disk; run with the live `{target_name}` object in scope."
            )
        elif has_live_mutations:
            comment_lines.append(
                f"# Target has in-memory edits (exclusions/OCR/options); run with the live `{target_name}` object in scope."
            )

        if canonical_pdf_path is not None:
            checks.append(
                f"str(getattr({page_expr}.pdf, 'path', None) or '') == {canonical_pdf_path!r}"
            )
            expected_parts.append(f"document {canonical_pdf_path!r}")
        if has_live_mutations or canonical_pdf_path is None:
            pdf_id = id(pdf_obj)
            checks.append(f"id({page_expr}.pdf) == {pdf_id}")
            expected_parts.append(f"live PDF object (id={pdf_id})")

    checks.append(f"{page_expr}.index == {page_index}")
    expected_parts.append(f"page index {page_index}")

    if is_reg:
        bbox = (
            _round1(target.x0),
            _round1(target.top),
            _round1(target.x1),
            _round1(target.bottom),
        )
        checks.append(f"tuple(round(v, 1) for v in {target_name}.bbox) == {bbox!r}")
        expected_parts.append(f"bbox {bbox!r}")

    expected_desc = ", ".join(expected_parts)
    return [
        *comment_lines,
        f"assert {' and '.join(checks)}, (",
        f'    f"Expected {target_name} bound to {expected_desc}, "',
        f"    f\"got document {{getattr({page_expr}.pdf, 'path', None)!r}} page index {{{page_expr}.index}}\"",
        ")",
    ]


def _format_builder_code(
    target_name: str,
    verticals: Sequence[float],
    horizontals: Sequence[float],
    header_mode: str,
    preamble: Optional[Sequence[str]] = None,
) -> str:
    """Generate plain Natural PDF Python code matching ``TableBuilder.extract_table()``."""
    v_count = len(verticals)
    h_count = len(horizontals)
    to_df_call = "table.to_df()" if header_mode == "first" else "table.to_df(header=None)"
    prefix = list(preamble) if preamble else []

    # Both axes present with >= 2 lines (standard case)
    if v_count >= 2 and h_count >= 2:
        return "\n".join(
            [
                *prefix,
                f"guides = {target_name}.guides(",
                f"    verticals={_format_coord_list(verticals)},",
                f"    horizontals={_format_coord_list(horizontals)},",
                ")",
                "table = guides.extract_table()",
                f"df = {to_df_call}",
            ]
        )

    # Single-axis explicit guides (with >= 2 lines on the active axis)
    if v_count >= 2 and h_count == 0:
        return "\n".join(
            [
                *prefix,
                f"guides = {target_name}.guides(",
                f"    verticals={_format_coord_list(verticals)},",
                ")",
                "table = guides.extract_table()",
                f"df = {to_df_call}",
            ]
        )
    if h_count >= 2 and v_count == 0:
        return "\n".join(
            [
                *prefix,
                f"guides = {target_name}.guides(",
                f"    horizontals={_format_coord_list(horizontals)},",
                ")",
                "table = guides.extract_table()",
                f"df = {to_df_call}",
            ]
        )

    # One or both axes have 1 line (outer boundaries complete the grid)
    if v_count >= 1 and h_count >= 1:
        return "\n".join(
            [
                *prefix,
                f"guides = {target_name}.guides(",
                f"    verticals={_format_coord_list(verticals)},",
                f"    horizontals={_format_coord_list(horizontals)},",
                ")",
                "table = guides.extract_table(include_outer_boundaries=True)",
                f"df = {to_df_call}",
            ]
        )

    # Degenerate state (< 2 lines on one axis and 0 on the other, or 0 on both)
    return "\n".join(
        [
            "from natural_pdf.tables import TableResult",
            "",
            "# Add at least 2 vertical or 2 horizontal lines to extract a table.",
            "table = TableResult([])",
            f"df = {to_df_call}",
        ]
    )


class TableBuilder(_WIDGET_BASE):
    """Interactive Jupyter widget for placing table column and row lines.

    Created via ``page.table_builder()`` or ``region.table_builder()``.

    Attributes:
        guides: Current ``Guides`` instance bound to the target page or region.
        code: Plain Natural PDF Python code matching the current lines.
        verticals: Sorted list of vertical line X coordinates (PDF points).
        horizontals: Sorted list of horizontal line Y coordinates (PDF points).
    """

    _esm = _load_asset_text(_ESM_PATH)
    _css = _load_asset_text(_CSS_PATH)

    image_uri = traitlets.Unicode("").tag(sync=True)
    bounds = traitlets.Dict({}).tag(sync=True)
    words = traitlets.List([]).tag(sync=True)
    verticals = traitlets.List([]).tag(sync=True)
    horizontals = traitlets.List([]).tag(sync=True)
    initial_verticals = traitlets.List([]).tag(sync=True)
    initial_horizontals = traitlets.List([]).tag(sync=True)
    header_mode = traitlets.Unicode("first").tag(sync=True)
    preview_rows = traitlets.List([]).tag(sync=True)
    preview_row_offset = traitlets.Int(0).tag(sync=True)
    code = traitlets.Unicode("").tag(sync=True)
    crossing_counts = traitlets.List([]).tag(sync=True)
    status_message = traitlets.Unicode("").tag(sync=True)
    error_message = traitlets.Unicode("").tag(sync=True)

    def __init__(
        self,
        target: Union["Page", "Region"],
        *,
        resolution: int = 150,
        verticals: Optional[Iterable[float]] = None,
        horizontals: Optional[Iterable[float]] = None,
        header_mode: str = "first",
    ) -> None:
        self._target = target
        self._resolution = int(resolution)
        self._target_name = "region" if _is_region(target) else "page"
        self._syncing = True
        self._last_table = TableResult([])

        bounds = _target_bounds(target)
        words = _extract_target_words(target, bounds)
        image_uri = _render_target_image_uri(target, resolution=self._resolution)

        auto_v, auto_h = propose_table_guides(target, bounds=bounds, words=words)
        init_v = (
            _normalize_coords(verticals, bounds["x0"], bounds["x1"])
            if verticals is not None
            else auto_v
        )
        init_h = (
            _normalize_coords(horizontals, bounds["top"], bounds["bottom"])
            if horizontals is not None
            else auto_h
        )
        normalized_header = "none" if header_mode in ("none", None, False) else "first"

        super().__init__(
            image_uri=image_uri,
            bounds=bounds,
            words=words,
            verticals=list(init_v),
            horizontals=list(init_h),
            initial_verticals=list(init_v),
            initial_horizontals=list(init_h),
            header_mode=normalized_header,
        )
        self._syncing = False
        if hasattr(self, "on_msg"):
            self.on_msg(self._handle_frontend_msg)
        self._recompute()

    def _handle_frontend_msg(self, _widget: Any, content: Any, _buffers: Any = None) -> None:
        """Apply batched dual-axis updates (undo/redo/reset) in a single recompute."""
        if not isinstance(content, dict) or content.get("type") != "set_lines":
            return
        new_v = _normalize_coords(
            content.get("verticals") or [], self.bounds["x0"], self.bounds["x1"]
        )
        new_h = _normalize_coords(
            content.get("horizontals") or [], self.bounds["top"], self.bounds["bottom"]
        )
        self._syncing = True
        try:
            self.verticals = new_v
            self.horizontals = new_h
        finally:
            self._syncing = False
        self._recompute()

    # ------------------------------------------------------------------
    # Public Python API
    # ------------------------------------------------------------------
    @property
    def guides(self) -> Guides:
        """Return a ``Guides`` instance for the current vertical and horizontal lines.

        Note: when one axis has only 1 line and the other has >= 1 line,
        ``builder.extract_table()`` passes ``include_outer_boundaries=True`` to
        ``guides.extract_table()`` so outer page/region edges complete the grid.
        """
        return self._target.guides(
            verticals=list(self.verticals) if self.verticals else None,
            horizontals=list(self.horizontals) if self.horizontals else None,
        )

    def extract_table(self, **kwargs: Any) -> TableResult:
        """Run the real Natural PDF table extraction for the current guide lines."""
        v_count = len(self.verticals)
        h_count = len(self.horizontals)

        if v_count >= 2 and h_count >= 2:
            return self.guides.extract_table(**kwargs)
        if (v_count >= 2 and h_count == 0) or (h_count >= 2 and v_count == 0):
            return self.guides.extract_table(**kwargs)
        if v_count >= 1 and h_count >= 1:
            kwargs.setdefault("include_outer_boundaries", True)
            return self.guides.extract_table(**kwargs)
        return TableResult([])

    def to_df(self, **kwargs: Any):
        """Convert the current extracted table into a pandas DataFrame."""
        if "header" not in kwargs and self.header_mode == "none":
            kwargs["header"] = None
        return self._last_table.to_df(**kwargs)

    # ------------------------------------------------------------------
    # Programmatic line editing helpers (mirrors interactive JS actions)
    # ------------------------------------------------------------------
    def set_verticals(self, values: Iterable[float]) -> "TableBuilder":
        self.verticals = _normalize_coords(values, self.bounds["x0"], self.bounds["x1"])
        return self

    def set_horizontals(self, values: Iterable[float]) -> "TableBuilder":
        self.horizontals = _normalize_coords(values, self.bounds["top"], self.bounds["bottom"])
        return self

    def add_vertical(self, x: float) -> "TableBuilder":
        return self.set_verticals([*self.verticals, float(x)])

    def move_vertical(self, index: int, x: float) -> "TableBuilder":
        updated = list(self.verticals)
        updated[index] = float(x)
        return self.set_verticals(updated)

    def remove_vertical(self, index: int) -> "TableBuilder":
        updated = list(self.verticals)
        updated.pop(index)
        return self.set_verticals(updated)

    def add_horizontal(self, y: float) -> "TableBuilder":
        return self.set_horizontals([*self.horizontals, float(y)])

    def move_horizontal(self, index: int, y: float) -> "TableBuilder":
        updated = list(self.horizontals)
        updated[index] = float(y)
        return self.set_horizontals(updated)

    def remove_horizontal(self, index: int) -> "TableBuilder":
        updated = list(self.horizontals)
        updated.pop(index)
        return self.set_horizontals(updated)

    def reset(self) -> "TableBuilder":
        """Restore the initial auto-proposed vertical and horizontal lines."""
        self._syncing = True
        try:
            self.verticals = list(self.initial_verticals)
            self.horizontals = list(self.initial_horizontals)
        finally:
            self._syncing = False
        if hasattr(self, "on_msg"):
            self.on_msg(self._handle_frontend_msg)
        self._recompute()

    def _handle_frontend_msg(self, _widget: Any, content: Any, _buffers: Any = None) -> None:
        """Apply batched dual-axis updates (undo/redo/reset) in a single recompute."""
        if not isinstance(content, dict) or content.get("type") != "set_lines":
            return
        new_v = _normalize_coords(
            content.get("verticals") or [], self.bounds["x0"], self.bounds["x1"]
        )
        new_h = _normalize_coords(
            content.get("horizontals") or [], self.bounds["top"], self.bounds["bottom"]
        )
        self._syncing = True
        try:
            self.verticals = new_v
            self.horizontals = new_h
        finally:
            self._syncing = False
        self._recompute()
        return self

    # ------------------------------------------------------------------
    # Reactive trait observers & recomputation
    # ------------------------------------------------------------------
    @traitlets.observe("verticals", "horizontals", "header_mode")
    def _on_state_change(self, change: Dict[str, Any]) -> None:
        if self._syncing:
            return
        name = change.get("name")
        if name == "verticals":
            norm = _normalize_coords(
                change.get("new") or [], self.bounds["x0"], self.bounds["x1"]
            )
            if norm != list(self.verticals):
                self._syncing = True
                try:
                    self.verticals = norm
                finally:
                    self._syncing = False
        elif name == "horizontals":
            norm = _normalize_coords(
                change.get("new") or [], self.bounds["top"], self.bounds["bottom"]
            )
            if norm != list(self.horizontals):
                self._syncing = True
                try:
                    self.horizontals = norm
                finally:
                    self._syncing = False
        elif name == "header_mode":
            val = "none" if change.get("new") == "none" else "first"
            if val != self.header_mode:
                self._syncing = True
                try:
                    self.header_mode = val
                finally:
                    self._syncing = False
            # Header mode only affects generated to_df() code, not cell extraction.
            if not self.error_message:
                self.code = _format_builder_code(
                    self._target_name,
                    self.verticals,
                    self.horizontals,
                    self.header_mode,
                    preamble=_target_binding_preamble(self._target, self._target_name),
                )
            return
        self._recompute()

    def _compute_preview_row_offset(self, n_preview_rows: int) -> int:
        """Estimate leading blank horizontal bands stripped by Guides.extract_table()."""
        if len(self.horizontals) < 2 or len(self.verticals) < 2 or n_preview_rows <= 0:
            return 0
        expected_bands = len(self.horizontals) - 1
        if n_preview_rows >= expected_bands:
            return 0
        v_lo, v_hi = self.verticals[0], self.verticals[-1]
        in_x = [w for w in self.words if v_lo <= (w["x0"] + w["x1"]) / 2.0 <= v_hi]
        max_offset = expected_bands - n_preview_rows
        offset = 0
        for idx in range(max_offset):
            y0, y1 = self.horizontals[idx], self.horizontals[idx + 1]
            has_word = any(y0 <= (w["top"] + w["bottom"]) / 2.0 <= y1 for w in in_x)
            if has_word:
                break
            offset += 1
        return offset

    def _recompute(self) -> None:
        crossings = _count_word_crossings(self.verticals, self.horizontals, self.words)
        self.crossing_counts = crossings

        error_msg = ""
        try:
            table = self.extract_table()
        except Exception as exc:
            logger.debug("TableBuilder extraction failed: %s", exc)
            table = TableResult([])
            error_msg = str(exc)

        self._last_table = table
        rows = [[None if cell is None else str(cell) for cell in row] for row in table]
        self.preview_rows = rows
        self.preview_row_offset = self._compute_preview_row_offset(len(rows))
        self.error_message = error_msg

        if error_msg:
            to_df_call = (
                "table.to_df()" if self.header_mode == "first" else "table.to_df(header=None)"
            )
            safe_err = error_msg.splitlines()[0]
            self.code = "\n".join(
                [
                    "from natural_pdf.tables import TableResult",
                    "",
                    f"# Extraction failed for current lines: {safe_err}",
                    "table = TableResult([])",
                    f"df = {to_df_call}",
                ]
            )
        else:
            self.code = _format_builder_code(
                self._target_name,
                self.verticals,
                self.horizontals,
                self.header_mode,
                preamble=_target_binding_preamble(self._target, self._target_name),
            )

        n_rows = len(rows)
        n_cols = len(rows[0]) if rows else 0
        total_crossings = sum(crossings)

        if error_msg:
            self.status_message = f"Extraction error: {error_msg}"
        elif n_rows == 0:
            self.status_message = (
                f"{len(self.verticals)} vertical, {len(self.horizontals)} horizontal lines "
                "· add at least 2 lines to extract a table"
            )
        else:
            crossing_note = (
                f" · {total_crossings} word crossing{'s' if total_crossings != 1 else ''}"
                if total_crossings
                else " · 0 word crossings"
            )
            self.status_message = (
                f"{n_rows} row{'s' if n_rows != 1 else ''} × "
                f"{n_cols} col{'s' if n_cols != 1 else ''}{crossing_note}"
            )

    def _render_fallback_html(self) -> str:
        """Static HTML representation used when ``anywidget`` is not installed."""
        rows_html = ""
        if self.preview_rows:
            if self.header_mode == "first":
                header_cells = "".join(
                    f"<th style='border:1px solid #ddd;padding:4px 8px;background:#f5f5f5'>{html.escape(str(c or ''))}</th>"
                    for c in self.preview_rows[0]
                )
                thead = f"<thead><tr>{header_cells}</tr></thead>"
                body_source = self.preview_rows[1:]
            else:
                thead = ""
                body_source = self.preview_rows

            max_preview = 20
            body_rows = "".join(
                "<tr>"
                + "".join(
                    f"<td style='border:1px solid #ddd;padding:4px 8px'>{html.escape(str(c or ''))}</td>"
                    for c in row
                )
                + "</tr>"
                for row in body_source[:max_preview]
            )
            if len(body_source) > max_preview:
                col_span = max(1, len(self.preview_rows[0]))
                extra = len(body_source) - max_preview
                body_rows += (
                    f"<tr><td colspan='{col_span}' style='border:1px solid #ddd;padding:4px 8px;"
                    f"color:#666;font-style:italic'>… {extra} more rows</td></tr>"
                )
            rows_html = (
                f"<table style='border-collapse:collapse;font-size:12px;margin:8px 0'>"
                f"{thead}<tbody>{body_rows}</tbody></table>"
            )
        return (
            "<div style='border:1px solid #d0d7de;border-radius:6px;padding:12px;font-family:sans-serif'>"
            "<p style='margin:0 0 8px'><strong>TableBuilder</strong>: install <code>anywidget</code> "
            "(<code>pip install anywidget</code>) for interactive line dragging in Jupyter.</p>"
            f"<div style='font-size:12px;color:#555'>{html.escape(self.status_message)}</div>"
            f"{rows_html}"
            f"<pre style='background:#f6f8fa;padding:8px;border-radius:4px;font-size:12px'>{html.escape(self.code)}</pre>"
            "</div>"
        )

    if not _HAS_ANYWIDGET:

        def _repr_html_(self) -> str:
            """Static HTML fallback when ``anywidget`` is not installed."""
            return self._render_fallback_html()


__all__ = ["TableBuilder", "propose_table_guides"]
