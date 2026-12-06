"""Plain (non-layout) text built from the word engine's lines.

``extract_text(layout=False)`` reads words in the order the word engine
grouped them, instead of re-clustering their characters by position:

1. Words are grouped by the engine's ``_line_id``; words without one (OCR
   words, alt text, hand-built words) are grouped by vertical overlap.
2. Lines that share a visual row are merged, so a superscript, a style change
   that started a new engine line, or a label beside its value stays in its
   row. Two lines share a row when they overlap vertically by more than half
   the smaller height or, if they don't overlap in x, when their tops are
   within 5 pt or their centres within 0.6x the smaller height. A row never
   holds two lines that overlap in x without overlapping each other by more
   than half, and a tall item (a big title or redaction label) joins only the
   row it lines up with best, so it can't bridge two stacked lines.
3. Rows run top to bottom by centre. A single engine line keeps the engine's
   word order, which is already logical for right-to-left text; a merged row
   is ordered by x (right to left when it holds RTL text). A phrase with a
   superscript inside its x range is split at its spaces first, so the mark
   lands after the letters it follows.
4. A space separates two words only where the character splitter used by
   ``layout=True`` would also split them: boundary whitespace, a gap wider than
   ``x_tolerance``, x running backwards, or a jump in ``top`` beyond
   ``y_tolerance``.
5. Only characters that survived the host's spatial filtering are emitted, so a
   word straddling the host box or an exclusion keeps exactly the characters
   the char-map path keeps.

The output is in logical order, so callers skip the visual-to-logical BiDi
pass (``ExtractedText._bidi_resolved``).
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict, deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pdfplumber.utils.text import LIGATURES, TextMap

Token = Tuple[str, Optional[Mapping[str, Any]]]
_SPACE: Token = (" ", None)
_NEWLINE: Token = ("\n", None)


def _is_space(text: Any) -> bool:
    return isinstance(text, str) and text != "" and text.isspace()


def _has_strong_rtl(text: str) -> bool:
    return not text.isascii() and any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in text)


class _Item:
    """One word (or loose character) placed on the page, with its output tokens."""

    __slots__ = (
        "tokens",
        "x0",
        "x1",
        "top",
        "bottom",
        "size",
        "line_id",
        "order",
        "angle",
        "rtl",
        "ws_left",
        "ws_right",
        "last_x0",
        "first_x1",
        "ws_x0s",
    )

    def __init__(
        self,
        tokens: List[Token],
        bbox: Tuple[float, float, float, float],
        *,
        size: float,
        line_id: Any,
        order: int,
        angle: float,
        ws_left: bool,
        ws_right: bool,
        edge_chars: Sequence[Mapping[str, Any]],
        text: str,
        ws_x0s: Tuple[float, ...] = (),
    ) -> None:
        self.tokens = tokens
        self.x0, self.top, self.x1, self.bottom = bbox
        # pdfplumber tests "x runs backwards" against the previous char's x0
        # (or x1 leftward), not the word's box. Chars are stored left to
        # right, so the edge glyphs are the first and last.
        self.last_x0 = float(edge_chars[-1]["x0"])
        self.first_x1 = float(edge_chars[0]["x1"])
        # Where this word's boundary whitespace sits, for rows whose words
        # were re-sorted by x.
        self.ws_x0s = ws_x0s
        self.size = size
        self.line_id = line_id
        self.order = order
        self.angle = angle
        self.rtl = _has_strong_rtl(text)
        # Whitespace stored on either side of the word. Chars are kept in
        # visual (left-to-right) order, so a "trailing" space sits on the right
        # even when the word reads right to left.
        self.ws_left = ws_left
        self.ws_right = ws_right


def _bbox_of(chars: Sequence[Mapping[str, Any]]) -> Tuple[float, float, float, float]:
    return (
        min(float(c["x0"]) for c in chars),
        min(float(c["top"]) for c in chars),
        max(float(c["x1"]) for c in chars),
        max(float(c["bottom"]) for c in chars),
    )


def _letters(char: Mapping[str, Any], expand_ligatures: bool) -> str:
    text = char.get("text") or ""
    return LIGATURES.get(text, text) if expand_ligatures else text


def _map_letters(text: str, ink: Sequence[Mapping[str, Any]]) -> Tuple[List[Token], bool]:
    """Tokens for ``text`` with each letter pointing at a source char dict.

    Letters are matched to chars in order when the word's text spells its
    chars; otherwise (BiDi-reordered or edited text) by first unused char with
    the same text, falling back to the word's first char. The flag says
    whether the in-order match held.
    """

    texts = [char.get("text") or "" for char in ink]
    if "".join(texts) == text.replace(" ", "") and all(len(t) == 1 for t in texts):
        # Common case: one letter per char, in order.
        it = iter(ink)
        return [_SPACE if ch == " " else (ch, next(it)) for ch in text], True

    expanded = [(letter, char) for char in ink for letter in _letters(char, True)]
    letters = [ch for ch in text if ch != " "]
    if len(letters) == len(expanded) and all(a == b for a, (b, _) in zip(letters, expanded)):
        it2 = iter(expanded)
        return [_SPACE if ch == " " else (ch, next(it2)[1]) for ch in text], True

    pools: Dict[str, deque] = defaultdict(deque)
    for letter, char in expanded:
        pools[letter].append(char)
    fallback = ink[0] if ink else None
    tokens: List[Token] = []
    for ch in text:
        if ch == " ":
            tokens.append(_SPACE)
            continue
        pool = pools.get(ch)
        tokens.append((ch, pool.popleft() if pool else fallback))
    return tokens, False


def _collapse_spaces(tokens: List[Token]) -> List[Token]:
    out: List[Token] = []
    for token in tokens:
        if token[1] is None and token[0] == " ":
            if not out or (out[-1][1] is None and out[-1][0] == " "):
                continue
        out.append(token)
    while out and out[-1][1] is None and out[-1][0] == " ":
        out.pop()
    return out


class _Builder:
    def __init__(self, spatial: Any, layout_kwargs: Mapping[str, Any]) -> None:
        self.kept = {id(char) for char in spatial.chars}
        self.x_tolerance = float(layout_kwargs.get("x_tolerance", 5.0))
        self.y_tolerance = float(layout_kwargs.get("y_tolerance", 5.0))
        self.x_ratio = layout_kwargs.get("x_tolerance_ratio")
        self.y_ratio = layout_kwargs.get("y_tolerance_ratio")
        self.expand_ligatures = bool(layout_kwargs.get("expand_ligatures", True))

    # -- word to tokens -------------------------------------------------

    def _split_inside_word(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        """pdfplumber's horizontal new-word test between two kept chars."""

        size = float(a.get("size") or 0.0)
        xt = self.x_ratio * size if self.x_ratio is not None else self.x_tolerance
        yt = self.y_ratio * size if self.y_ratio is not None else self.y_tolerance
        return b["x0"] < a["x0"] or b["x0"] > a["x1"] + xt or abs(b["top"] - a["top"]) > yt

    def _clipped_tokens(
        self,
        word: Any,
        chars: Sequence[Mapping[str, Any]],
        ink: Sequence[Mapping[str, Any]],
        text: str,
    ) -> List[Token]:
        """Tokens for a word that lost some chars to the host box or an exclusion."""

        kept = self.kept
        mapped, in_order = _map_letters(text, ink)
        if in_order and not _has_strong_rtl(text):
            # Text spells the chars in order: drop the clipped letters and keep
            # the word's own spaces between survivors.
            out: List[Token] = []
            pending_space = False
            gap_char: Optional[Mapping[str, Any]] = None
            prev: Optional[Mapping[str, Any]] = None
            emitted_from: Optional[Mapping[str, Any]] = None
            for letter, char in mapped:
                if char is None:
                    pending_space = True
                    continue
                if id(char) not in kept:
                    gap_char = char
                    continue
                if prev is not None and char is not emitted_from:
                    if pending_space or (
                        gap_char is not None and self._split_inside_word(prev, char)
                    ):
                        out.append(_SPACE)
                pending_space = False
                gap_char = None
                if not self.expand_ligatures and char is emitted_from:
                    continue
                out.append(
                    (char.get("text") or "", char) if not self.expand_ligatures else (letter, char)
                )
                prev = char
                emitted_from = char
            return out

        # Reordered (RTL) or unaligned text: rebuild from the surviving chars
        # in stored order, then convert to logical order as the engine does.
        visual: List[Token] = []
        prev = None
        pending_space = False
        gap = False
        for char in chars:
            if _is_space(char.get("text")):
                pending_space = True
                continue
            if id(char) not in kept:
                gap = True
                continue
            if prev is not None and (
                pending_space or (gap and self._split_inside_word(prev, char))
            ):
                visual.append(_SPACE)
            pending_space = gap = False
            for letter in _letters(char, self.expand_ligatures):
                visual.append((letter, char))
            prev = char
        visual_text = "".join(t for t, _ in visual)
        if not _has_strong_rtl(visual_text):
            return visual
        try:
            from bidi.algorithm import get_display  # type: ignore

            from natural_pdf.utils.bidi_mirror import mirror_brackets

            logical = get_display(visual_text, base_dir="R")
            if isinstance(logical, bytes):
                logical = logical.decode("utf-8", errors="ignore")
            logical = mirror_brackets(str(logical))
        except Exception:
            return visual
        kept_ink = [c for c in ink if id(c) in kept]
        return _map_letters(logical, kept_ink)[0]

    def word_item(self, word: Any, order: int) -> Optional[_Item]:
        chars = getattr(word, "_char_dicts", None)
        if not chars:
            return None
        ink = [c for c in chars if not (c.get("text") or "x").isspace()]
        if not ink:
            return None
        kept = self.kept
        kept_ink = [c for c in ink if id(c) in kept]
        if not kept_ink:
            return None
        text = getattr(word, "text", None)
        if not isinstance(text, str):
            text = "".join(_letters(c, True) for c in ink)
        text = " ".join(text.split())

        rendered = text
        if len(kept_ink) == len(ink):
            tokens = _map_letters(text, ink)[0]
            if not self.expand_ligatures and any((c.get("text") or "") in LIGATURES for c in ink):
                tokens = self._raw_ligature_tokens(tokens)
            bbox = (float(word.x0), float(word.top), float(word.x1), float(word.bottom))
        else:
            tokens = _collapse_spaces(self._clipped_tokens(word, chars, ink, text))
            bbox = _bbox_of(kept_ink)
            rendered = "".join(t for t, _ in tokens)
        if not tokens:
            return None

        obj = getattr(word, "_obj", None) or {}
        trailing = getattr(word, "_trailing_ws", None)
        boundary_ws = [c for c in (chars[0], chars[-1]) if _is_space(c.get("text"))]
        if isinstance(trailing, dict):
            boundary_ws.append(trailing)
        boundary_ws = [c for c in boundary_ws if id(c) in kept]
        ws_right = (isinstance(trailing, dict) and id(trailing) in kept) or _is_space(
            chars[-1].get("text")
        )
        return _Item(
            tokens,
            bbox,
            size=float(kept_ink[-1].get("size") or obj.get("size") or 0.0),
            line_id=obj.get("_line_id"),
            order=order,
            angle=float(obj.get("_angle", 0.0) or 0.0),
            ws_left=_is_space(chars[0].get("text")),
            ws_right=ws_right,
            edge_chars=kept_ink,
            text=rendered,
            ws_x0s=tuple(float(c["x0"]) for c in boundary_ws),
        )

    @staticmethod
    def _raw_ligature_tokens(tokens: List[Token]) -> List[Token]:
        out: List[Token] = []
        last: Optional[Mapping[str, Any]] = None
        for letter, char in tokens:
            if char is not None and (char.get("text") or "") in LIGATURES:
                if char is last:
                    continue
                out.append((char["text"], char))
                last = char
                continue
            out.append((letter, char))
            last = char
        return out

    def loose_item(self, char: Mapping[str, Any], order: int) -> Optional[_Item]:
        text = char.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        try:
            bbox = _bbox_of((char,))
        except (KeyError, TypeError, ValueError):
            return None
        tokens = [_SPACE if ch == " " else (ch, char) for ch in " ".join(text.split())]
        return _Item(
            tokens,
            bbox,
            size=float(char.get("size") or 0.0),
            line_id=None,
            order=order,
            angle=0.0,
            ws_left=False,
            ws_right=False,
            edge_chars=(char,),
            text=text,
        )

    # -- spacing between words ------------------------------------------

    def needs_space(
        self,
        prev: _Item,
        item: _Item,
        rtl_row: bool,
        row_ws: Optional[Sequence[float]] = None,
    ) -> bool:
        """Whether today's char splitter would start a new word at ``item``.

        ``row_ws`` lists the x0 of every boundary whitespace char in a merged
        row; there a space counts only when it lies between the two words.
        Within one engine line the engine's own boundary flags are used.
        """

        if prev.angle != 0.0:
            # Rotated line: x gaps say nothing; trust the engine's whitespace.
            return prev.ws_right or item.ws_left
        xt = self.x_ratio * prev.size if self.x_ratio is not None else self.x_tolerance
        leftward = rtl_row and item.x0 < prev.x0
        left, right = (item, prev) if leftward else (prev, item)
        if row_ws is not None:
            ws_between = any(left.last_x0 <= x <= right.x0 for x in row_ws)
        else:
            ws_between = left.ws_right or right.ws_left
        if ws_between:
            return True
        if leftward:
            # Logical order runs leftward through RTL text.
            if item.x1 > prev.first_x1 or prev.x0 - item.x1 > xt:
                return True
        elif item.x0 < prev.last_x0 or item.x0 - prev.x1 > xt:
            return True
        yt = self.y_ratio * prev.size if self.y_ratio is not None else self.y_tolerance
        return abs(item.top - prev.top) > yt


def _overlaps_half(t0: float, b0: float, t1: float, b1: float) -> bool:
    overlap = min(b0, b1) - max(t0, t1)
    return overlap > 0.5 * min(b0 - t0, b1 - t1)


def _group_lines(items: List[_Item]) -> List[List[_Item]]:
    """Engine lines by ``_line_id``; other items clustered by vertical overlap."""

    engine: Dict[Any, List[_Item]] = {}
    loose: List[_Item] = []
    for item in items:
        if item.line_id is None:
            loose.append(item)
        else:
            engine.setdefault(item.line_id, []).append(item)

    lines: List[List[_Item]] = []
    for members in engine.values():
        members.sort(key=lambda it: it.order)
        lines.append(members)

    clusters: List[List[Any]] = []  # [top, bottom, members]
    for item in sorted(loose, key=lambda it: (it.top, it.x0)):
        for cluster in clusters:
            if _overlaps_half(cluster[0], cluster[1], item.top, item.bottom):
                cluster[2].append(item)
                cluster[0] = min(cluster[0], item.top)
                cluster[1] = max(cluster[1], item.bottom)
                break
        else:
            clusters.append([item.top, item.bottom, [item]])
    for _, _, members in clusters:
        lines.append(_sort_by_x(members))
    return lines


def _sort_by_x(members: List[_Item]) -> List[_Item]:
    if any(it.rtl for it in members):
        return sorted(members, key=lambda it: -it.x1)
    return sorted(members, key=lambda it: it.x0)


class _Line:
    """An engine line (or fallback cluster) with its box."""

    __slots__ = ("items", "top", "bottom", "x0", "x1", "centre", "height")

    def __init__(self, items: List[_Item]) -> None:
        self.items = items
        self.top = min(it.top for it in items)
        self.bottom = max(it.bottom for it in items)
        self.x0 = min(it.x0 for it in items)
        self.x1 = max(it.x1 for it in items)
        self.centre = (self.top + self.bottom) / 2
        self.height = max(self.bottom - self.top, 1e-6)


def _overlaps_half_lines(a: _Line, b: _Line) -> bool:
    overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
    return overlap > 0.5 * min(a.height, b.height)


def _row_fit(members: Sequence[_Line], line: _Line) -> Optional[float]:
    """How well ``line`` lines up with a row: a centre distance, or None if it can't join.

    A line that overlaps a member in x must overlap it vertically by more than
    half; two stacked lines never share a row. A line beside a member (no x
    overlap) also fits when their tops are within 5 pt or their centres within
    0.6x the smaller height, so a label and a value on offset baselines join.
    """

    best: Optional[float] = None
    for member in members:
        beside = min(member.x1, line.x1) <= max(member.x0, line.x0)
        if _overlaps_half_lines(member, line):
            fits = True
        elif not beside:
            return None
        else:
            fits = abs(member.top - line.top) <= 5.0 or abs(
                member.centre - line.centre
            ) <= 0.6 * min(member.height, line.height)
        if fits:
            distance = abs(member.centre - line.centre)
            if best is None or distance < best:
                best = distance
    return best


def _split_at_spaces(item: _Item) -> List[_Item]:
    """Split a phrase at its internal spaces so a merged row can sort the parts by x."""

    if item.rtl or not any(char is None and text == " " for text, char in item.tokens):
        return [item]
    groups: List[List[Token]] = []
    current: List[Token] = []
    for token in item.tokens:
        if token[1] is None and token[0] == " ":
            if current:
                groups.append(current)
            current = []
        else:
            current.append(token)
    if current:
        groups.append(current)
    parts: List[_Item] = []
    for index, group in enumerate(groups):
        chars = [char for _, char in group if char is not None]
        if not chars:
            return [item]
        parts.append(
            _Item(
                group,
                _bbox_of(chars),
                size=item.size,
                line_id=item.line_id,
                order=item.order,
                angle=item.angle,
                ws_left=item.ws_left if index == 0 else True,
                ws_right=item.ws_right if index == len(groups) - 1 else True,
                edge_chars=chars,
                text="".join(text for text, _ in group),
                ws_x0s=item.ws_x0s if index == 0 else (),
            )
        )
    # The word's own spaces sit between its parts.
    parts[0].ws_x0s = tuple(parts[0].ws_x0s) + tuple(
        (a.x1 + b.x0) / 2 for a, b in zip(parts, parts[1:])
    )
    return parts


def _split_around_marks(row_lines: Sequence[_Line]) -> List[_Item]:
    """The row's words, with a phrase split at its spaces only around a short mark.

    A mark is a word of at most three glyphs from another line, such as a
    superscript. A phrase whose x range holds a mark's centre is split, so the
    mark sorts in after the part it follows. Other phrases stay whole, so two
    overlapping full lines don't interleave word by word.
    """

    marks = [
        ((item.x0 + item.x1) / 2, ln)
        for ln in row_lines
        for item in ln.items
        if sum(1 for _, char in item.tokens if char is not None) <= 3
    ]
    words: List[_Item] = []
    for ln in row_lines:
        for item in ln.items:
            if any(owner is not ln and item.x0 < cx < item.x1 for cx, owner in marks):
                words.extend(_split_at_spaces(item))
            else:
                words.append(item)
    return words


def _merge_rows(lines: List[List[_Item]]) -> List[Tuple[List[_Item], bool]]:
    """Merge horizontal lines that share a visual row; keep rotated lines apart.

    Lines are placed shortest first, each into the existing row it fits best
    (see ``_row_fit``), so a tall item joins a row instead of founding one that
    spans several. Rows sort by the centre of the line that founded them.
    Returns ``(words, merged)`` per row, top to bottom.
    """

    rows: List[List[Any]] = []  # [sort key, lines, top, bottom]
    rotated: List[Tuple[float, List[_Item]]] = []
    horizontal: List[_Line] = []
    for items in lines:
        line = _Line(items)
        if items[0].angle == 0.0:
            horizontal.append(line)
        else:
            rotated.append((line.centre, items))

    for line in sorted(horizontal, key=lambda ln: (ln.height, ln.top)):
        best_row: Optional[List[Any]] = None
        best_fit: Optional[float] = None
        for row in rows:
            if row[2] - line.bottom > 5.0 or line.top - row[3] > 5.0:
                continue
            fit = _row_fit(row[1], line)
            if fit is not None and (best_fit is None or fit < best_fit):
                best_row, best_fit = row, fit
        if best_row is None:
            rows.append([line.centre, [line], line.top, line.bottom])
        else:
            best_row[1].append(line)
            best_row[2] = min(best_row[2], line.top)
            best_row[3] = max(best_row[3], line.bottom)

    out: List[Tuple[float, List[_Item], bool]] = [(key, items, False) for key, items in rotated]
    for key, row_lines, _, _ in rows:
        if len(row_lines) == 1:
            out.append((key, row_lines[0].items, False))
            continue
        out.append((key, _sort_by_x(_split_around_marks(row_lines)), True))
    out.sort(key=lambda entry: entry[0])
    return [(items, merged) for _, items, merged in out]


def word_line_textmap(spatial: Any, layout_kwargs: Mapping[str, Any]) -> TextMap:
    """Render ``spatial``'s surviving words as engine lines; see module docstring."""

    builder = _Builder(spatial, layout_kwargs)
    items: List[_Item] = []
    owned: set[int] = set()
    for order, word in enumerate(spatial.words):
        chars = getattr(word, "_char_dicts", None) or ()
        for char in chars:
            owned.add(id(char))
        trailing = getattr(word, "_trailing_ws", None)
        if isinstance(trailing, dict):
            owned.add(id(trailing))
        item = builder.word_item(word, order)
        if item is not None:
            items.append(item)

    # Characters that belong to no word (alt text, hand-built inputs) still count.
    order = len(spatial.words)
    for char in spatial.chars:
        if id(char) in owned:
            continue
        item = builder.loose_item(char, order)
        order += 1
        if item is not None:
            items.append(item)

    tuples: List[Token] = []
    for row, merged in _merge_rows(_group_lines(items)):
        if tuples:
            tuples.append(_NEWLINE)
        prev: Optional[_Item] = None
        rtl_row = any(item.rtl for item in row)
        row_ws = [x for item in row for x in item.ws_x0s] if merged else None
        for item in row:
            if prev is not None and builder.needs_space(prev, item, rtl_row, row_ws):
                tuples.append(_SPACE)
            tuples.extend(item.tokens)
            prev = item
    return TextMap(tuples, line_dir_render="ttb", char_dir_render="ltr")


__all__ = ["word_line_textmap"]
