# Portions adapted from pdfplumber (pdfplumber/table.py), used under the MIT License:
#
# The MIT License (MIT)
#
# Copyright (c) 2015, Jeremy Singer-Vine
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Indexed versions of pdfplumber's table finding and cell text assignment.

pdfplumber's ``TableFinder`` pairs every intersection with every later
intersection, and ``Table.extract`` tests every char on the page against every
row. Both are quadratic, which dominates table extraction on pages with tens of
thousands of chars or text-strategy grids with thousands of intersections.

The functions here produce the same tables and the same cell text as
``pdfplumber.Page.find_tables`` / ``Page.extract_tables`` (pdfplumber 0.11):
they run the same comparisons in the same order, but only over candidates
selected through sorted indexes.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from pdfplumber import utils
from pdfplumber.table import (
    Table,
    TableFinder,
    TableSettings,
    cells_to_tables,
    edges_to_intersections,
)

Point = Tuple[Any, Any]
BBox = Tuple[Any, Any, Any, Any]


def intersections_to_cells(intersections: Dict[Point, Dict[str, list]]) -> List[BBox]:
    """Same result as ``pdfplumber.table.intersections_to_cells``.

    For each point, pdfplumber scans all later points for the ones directly
    below (same x) and directly right (same y). Grouping points by x and by y
    gives those candidate lists directly, in the same sorted order.
    """
    points = sorted(intersections.keys())

    v_sets = {p: set(map(utils.obj_to_bbox, intersections[p]["v"])) for p in points}
    h_sets = {p: set(map(utils.obj_to_bbox, intersections[p]["h"])) for p in points}

    def edge_connects(p1: Point, p2: Point) -> bool:
        if p1[0] == p2[0] and not v_sets[p1].isdisjoint(v_sets[p2]):
            return True
        if p1[1] == p2[1] and not h_sets[p1].isdisjoint(h_sets[p2]):
            return True
        return False

    by_x: Dict[Any, List[Point]] = defaultdict(list)
    by_y: Dict[Any, List[Point]] = defaultdict(list)
    x_pos: Dict[Point, int] = {}
    y_pos: Dict[Point, int] = {}
    for pt in points:
        col = by_x[pt[0]]
        x_pos[pt] = len(col)
        col.append(pt)
        row = by_y[pt[1]]
        y_pos[pt] = len(row)
        row.append(pt)

    cells: List[BBox] = []
    for pt in points:
        # Later points with the same x have a larger y; later points with the
        # same y have a larger x. Both lists keep the global sorted order.
        below = by_x[pt[0]][x_pos[pt] + 1 :]
        right = by_y[pt[1]][y_pos[pt] + 1 :]
        found: Optional[BBox] = None
        for below_pt in below:
            if not edge_connects(pt, below_pt):
                continue
            for right_pt in right:
                if not edge_connects(pt, right_pt):
                    continue
                bottom_right = (right_pt[0], below_pt[1])
                if (
                    bottom_right in intersections
                    and edge_connects(bottom_right, right_pt)
                    and edge_connects(bottom_right, below_pt)
                ):
                    found = (pt[0], pt[1], bottom_right[0], bottom_right[1])
                    break
            if found is not None:
                break
        if found is not None:
            cells.append(found)
    return cells


class IndexedTableFinder(TableFinder):
    """``TableFinder`` with the indexed ``intersections_to_cells``."""

    def __init__(self, page: Any, settings: Any = None):
        self.page = page
        self.settings = TableSettings.resolve(settings)
        self.edges = self.get_edges()
        self.intersections = edges_to_intersections(
            self.edges,
            self.settings.intersection_x_tolerance,
            self.settings.intersection_y_tolerance,
        )
        self.cells = intersections_to_cells(self.intersections)
        self.tables = [Table(self.page, cell_group) for cell_group in cells_to_tables(self.cells)]


def find_tables(page: Any, table_settings: Any = None) -> List[Table]:
    """Same result as ``page.find_tables(table_settings)``."""
    return IndexedTableFinder(page, TableSettings.resolve(table_settings)).tables


def extract_table_text(table: Table, **kwargs: Any) -> List[List[Optional[str]]]:
    """Same result as ``table.extract(**kwargs)``.

    pdfplumber tests every page char against every row bbox. Sorting chars by
    vertical midpoint lets each row take only the chars whose midpoint falls in
    its vertical span; the full test then runs on those, in page order.
    """
    chars = table.page.chars

    def char_in_bbox(char: Dict[str, Any], bbox: BBox) -> bool:
        v_mid = (char["top"] + char["bottom"]) / 2
        h_mid = (char["x0"] + char["x1"]) / 2
        x0, top, x1, bottom = bbox
        return bool((h_mid >= x0) and (h_mid < x1) and (v_mid >= top) and (v_mid < bottom))

    v_mids = [(char["top"] + char["bottom"]) / 2 for char in chars]
    order = sorted(range(len(chars)), key=v_mids.__getitem__)
    sorted_mids = [v_mids[i] for i in order]

    table_arr: List[List[Optional[str]]] = []
    for row in table.rows:
        row_top, row_bottom = row.bbox[1], row.bbox[3]
        lo = bisect_left(sorted_mids, row_top)
        hi = bisect_left(sorted_mids, row_bottom)
        candidates = sorted(order[lo:hi])
        row_chars = [chars[i] for i in candidates if char_in_bbox(chars[i], row.bbox)]

        # Same idea along x: each cell takes the row chars whose horizontal
        # midpoint falls in its span, then runs the full test in row order.
        h_mids = [(char["x0"] + char["x1"]) / 2 for char in row_chars]
        h_order = sorted(range(len(row_chars)), key=h_mids.__getitem__)
        sorted_h = [h_mids[i] for i in h_order]

        arr: List[Optional[str]] = []
        for cell in row.cells:
            if cell is None:
                cell_text = None
            else:
                c_lo = bisect_left(sorted_h, cell[0])
                c_hi = bisect_left(sorted_h, cell[2])
                cell_chars = [
                    row_chars[i]
                    for i in sorted(h_order[c_lo:c_hi])
                    if char_in_bbox(row_chars[i], cell)
                ]
                if len(cell_chars):
                    if "layout" in kwargs:
                        kwargs["layout_width"] = cell[2] - cell[0]
                        kwargs["layout_height"] = cell[3] - cell[1]
                        kwargs["layout_bbox"] = cell
                    cell_text = utils.extract_text(cell_chars, **kwargs)
                else:
                    cell_text = ""
            arr.append(cell_text)
        table_arr.append(arr)
    return table_arr


def extract_tables(page: Any, table_settings: Any = None) -> List[List[List[Optional[str]]]]:
    """Same result as ``page.extract_tables(table_settings)``."""
    tset = TableSettings.resolve(table_settings)
    tables = find_tables(page, tset)
    return [extract_table_text(table, **(tset.text_settings or {})) for table in tables]
