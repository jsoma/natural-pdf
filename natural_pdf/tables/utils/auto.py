"""Default table detection from ruling lines and recurring whitespace gutters."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from statistics import median

from natural_pdf.tables.utils import plumber_index
from natural_pdf.tables.utils.plumber import (
    _extract_tables_via_regions,
    crop_page_to_region,
    filter_page_for_exclusions,
    process_tables_with_rtl,
)


def _tabular(rows):
    populated = [sum(bool(cell and cell.strip()) for cell in row) for row in rows]
    nonempty = [n for n in populated if n]
    return bool(nonempty) and sum(n > 1 for n in nonempty) * 2 >= len(nonempty)


def _table_lines(words, height):
    """Use page-local gaps wide enough to separate columns at this font size."""
    lines = []
    baseline = None
    for word in sorted(words, key=lambda w: (w.top + w.bottom) / 2):
        center = (word.top + word.bottom) / 2
        if baseline is None or center - baseline > height / 2:
            lines.append([])
            baseline = center
        lines[-1].append(word)

    for line in lines:
        line.sort(key=lambda w: w.x0)

    # Require repeated aligned starts. Titles and footers outside the aligned
    # rows should not close gutters in the table body.
    tolerance = max(height / 3, 0.1)
    anchors = []
    for line in lines:
        runs = []
        for word in line:
            if not runs or word.x0 - runs[-1][1] >= height * 0.6:
                runs.append([word.x0, word.x1])
            else:
                runs[-1][1] = max(runs[-1][1], word.x1)
        anchors.append(
            [(round(left / tolerance), round(right / tolerance)) for left, right in runs]
        )
    left_counts = Counter(x for runs in anchors for x in {x for x, _ in runs})
    right_counts = Counter(x for runs in anchors for x in {x for _, x in runs})
    aligned = [
        i
        for i, runs in enumerate(anchors)
        if sum(left_counts[left] >= 3 or right_counts[right] >= 3 for left, right in runs) >= 2
    ]
    if len(aligned) < 3:
        return []
    first, last = aligned[0], aligned[-1]
    # Keep the upper line of a wrapped column heading when it sits just
    # above the aligned header and already contains separate groups.
    if (
        first
        and len(anchors[first - 1]) >= 2
        and lines[first][0].top - lines[first - 1][0].top <= 1.5 * height
    ):
        first -= 1
    return lines[first : last + 1]


def _column_cuts(lines, height):
    # Sweep the gaps between neighbouring words. The same gutter can have
    # different widths on different rows, and a spanning heading can cover it.
    # Count only gaps bounded by text on both sides, never empty page margins.
    events = defaultdict(lambda: [0, 0])
    for line in lines:
        events[line[0].x0][1] += 1
        events[max(w.x1 for w in line)][1] -= 1
        right = line[0].x1
        for word in line[1:]:
            if word.x0 - right >= height * 0.6:
                events[right][0] += 1
                events[word.x0][0] -= 1
            right = max(right, word.x1)

    cuts = []
    gaps = active = 0
    best = None
    edges = sorted(events)
    for left, right in zip(edges, edges[1:]):
        delta_gaps, delta_active = events[left]
        gaps += delta_gaps
        active += delta_active
        if gaps >= 3 and gaps >= 0.8 * active:
            candidate = (gaps, right - left, (left + right) / 2)
            if best is None or candidate > best:
                best = candidate
        elif best is not None:
            cuts.append(best[2])
            best = None
    if best is not None:
        cuts.append(best[2])
    return cuts


def _text_grid(words):
    if not words:
        return []
    height = median(w.height for w in words)
    lines = _table_lines(words, height)
    cuts = _column_cuts(lines, height)
    if not cuts:
        return []
    rows = []
    for line in lines:
        cells = [[] for _ in range(len(cuts) + 1)]
        # A word spanning a proposed gutter merges those columns on this row.
        spans = {i for w in line for i in range(bisect_right(cuts, w.x0), bisect_left(cuts, w.x1))}
        columns = [0]
        for i in range(len(cuts)):
            columns.append(columns[-1] if i in spans else i + 1)
        for word in line:
            cells[columns[bisect_right(cuts, word.x0)]].append(word.text)
        rows.append([None if i - 1 in spans else " ".join(cell) for i, cell in enumerate(cells)])
    return rows if _tabular(rows) else []


def _cuts_word(table, words):
    """Index cell borders; check only borders inside each word's extent."""
    vertical = defaultdict(set)
    horizontal = defaultdict(set)
    for x0, top, x1, bottom in table.cells:
        for x in (x0, x1):
            vertical[x].add((top, bottom))
        for y in (top, bottom):
            horizontal[y].add((x0, x1))
    xs, ys = sorted(vertical), sorted(horizontal)
    for word in words:
        borders_x = xs[bisect_right(xs, word.x0) : bisect_left(xs, word.x1)]
        borders_y = ys[bisect_right(ys, word.top) : bisect_left(ys, word.bottom)]
        if not borders_x and not borders_y:
            continue
        # pdfplumber assigns glyphs to cells by their centers. An ascender
        # or descender can cross a rule while the word stays in one cell.
        # Adjacent form markers can be grouped into a single symbol run
        # across cells. Keep the ruled grid and its individual markers.
        if not any(char.isalnum() for char in word.text):
            continue
        chars = word.chars
        if chars:
            centers_x = [(c.x0 + c.x1) / 2 for c in chars]
            centers_y = [(c.top + c.bottom) / 2 for c in chars]
            left, right = min(centers_x), max(centers_x)
            top, bottom = min(centers_y), max(centers_y)
        else:
            # Replacement text can have a word box without glyph geometry.
            left, right, top, bottom = word.x0, word.x1, word.top, word.bottom
        for x in borders_x:
            if left < x <= right and any(a <= bottom and top < b for a, b in vertical[x]):
                return True
        for y in borders_y:
            if top < y <= bottom and any(a <= right and left < b for a, b in horizontal[y]):
                return True
    return False


def extract_auto_tables(region, *, apply_exclusions):
    page = region.page

    def contains_center(box, element):
        return (
            box.x0 <= (element.x0 + element.x1) / 2 <= box.x1
            and box.top <= (element.top + element.bottom) / 2 <= box.bottom
        )

    replacements = [
        r
        for r in page.iter_regions()
        if r is not region
        and getattr(r, "alt_text", None) is not None
        and contains_center(region, r)
    ]
    words = [
        w
        for w in page.words
        if contains_center(region, w)
        and not any(contains_center(r, w) for r in replacements)
        and w.text.strip()
    ]
    words.extend(r.to_text_element(r.alt_text) for r in replacements if r.alt_text.strip())
    if apply_exclusions:
        words = page._filter_elements_by_exclusions(words)

    ruled = []
    if page._page.edges:
        base = filter_page_for_exclusions(region, page._page, apply_exclusions=apply_exclusions)
        cropped = crop_page_to_region(base, region.bbox)
        if cropped is not None:
            for table in plumber_index.find_tables(cropped):
                if _cuts_word(table, words):
                    continue
                if replacements:
                    rows = _extract_tables_via_regions(
                        [table], page, apply_exclusions=apply_exclusions
                    )[0]
                else:
                    rows = plumber_index.extract_table_text(table)
                if _tabular(rows):
                    ruled.append(rows)
    if ruled:
        return process_tables_with_rtl(region, ruled)
    rows = _text_grid(words)
    return process_tables_with_rtl(region, [rows]) if rows else []
