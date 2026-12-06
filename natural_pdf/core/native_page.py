"""Native glyph filtering shared by word grouping, text extraction, and pdfplumber tables."""

import math
from typing import Any, Dict, Sequence, Set

from pdfplumber.page import Page


def _overprint_indices(chars: Sequence[Dict[str, Any]]) -> Set[int]:
    """Find later impressions of the same native glyph, preserving content-stream order."""
    cells = {}
    duplicates = {}
    words = {}
    spaces = {}
    for i, char in enumerate(chars):
        if char.get("size") is None or char.get("fontname") is None:
            continue
        x, y = char["x0"], char["top"]
        matrix = char.get("matrix")
        glyph = (
            char["text"],
            char["fontname"],
            char["size"],
            matrix[:4] if matrix else None,
        )
        # Most fake bold shifts a fraction of a point. Some whole labels are
        # repainted 2.25 pt away; require the same letter of the same word there.
        radius = min(2.25, abs(char["size"]) / 4)
        positions = cells.setdefault(glyph, {})
        nearby = (
            j
            for col in range(
                math.floor((x - radius) / 4), math.floor((x + radius) / 4) + 1
            )
            for row in range(
                math.floor((y - radius) / 4), math.floor((y + radius) / 4) + 1
            )
            for j in positions.get((col, row), ())
        )
        for j in nearby:
            dx, dy = abs(x - chars[j]["x0"]), abs(y - chars[j]["top"])
            if max(dx, dy) > radius:
                continue
            # Some producers double every glyph individually (PPAARR...), so
            # the two impressions don't have the same position in a word.
            consecutive = i == j + 1 or duplicates.get(i - 1) == j
            if (
                consecutive
                and dx <= abs(char["x1"] - x) / 3
                and dy <= abs(char["bottom"] - y) / 3
            ):
                if char["text"].isalnum() or duplicates.get(i - 2) == j - 2:
                    duplicates[i] = j
                    break
            if char["text"].isspace():
                spaces[i] = j
                break
            word = _word_at(chars, i, words)
            # Adjacent narrow letters on rotated pages can be inside the
            # search radius. Isolated matches must actually overlap.
            if len(word[0]) == 1 and (
                (dx and dx >= abs(char["x1"] - x) * 0.9)
                or (dy and dy >= abs(char["bottom"] - y) * 0.9)
            ):
                continue
            if word == _word_at(chars, j, words):
                duplicates[i] = j
                break
        else:
            cell = math.floor(x / 4), math.floor(y / 4)
            positions.setdefault(cell, []).append(i)
    # Keep ordinary spacing. A second painted space inside a repeated label
    # otherwise lands inside the first label's neighbouring word.
    return set(duplicates) | {
        i
        for i, j in spaces.items()
        if duplicates.get(i - 1) == j - 1 or duplicates.get(i + 1) == j + 1
    }


def _word_at(chars, index, cache):
    if index in cache:
        return cache[index]

    def connected(a, b):
        return (
            not a["text"].isspace()
            and not b["text"].isspace()
            and a["text"].isalnum() == b["text"].isalnum()
            and a["fontname"] == b["fontname"]
            and a["size"] == b["size"]
            and abs(b["top"] - a["top"]) < 0.1
            and abs(b["x0"] - a["x1"]) <= max(0.1, abs(a["size"]) * 0.15)
        )

    start = end = index
    while start > 0 and connected(chars[start - 1], chars[start]):
        start -= 1
    while end + 1 < len(chars) and connected(chars[end], chars[end + 1]):
        end += 1
    word = "".join(char["text"] for char in chars[start : end + 1])
    for i in range(start, end + 1):
        cache[i] = (word, i - start)
    return cache[index]


class NativePage(Page):
    """Remove repeated paint operations once, when pdfplumber first parses the page."""

    overprint_count = 0

    def parse_objects(self):
        objects = super().parse_objects()
        chars = objects.get("char", ())
        duplicates = _overprint_indices(chars)
        self.overprint_count = len(duplicates)
        if duplicates:
            objects["char"] = [
                char for index, char in enumerate(chars) if index not in duplicates
            ]
        return objects
