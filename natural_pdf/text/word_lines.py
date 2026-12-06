"""Plain (non-layout) text built from the word engine's lines.

``extract_text(layout=False)`` reads words in the order the word engine
grouped them, instead of re-clustering their characters by position:

1. Words are grouped by the engine's ``_line_id``; a word without one (an OCR
   phrase, alt text, a hand-built word) is a line of its own.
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
   is ordered by x, with the engine's word-level BiDi reordering when it
   holds RTL text. A phrase with a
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


def _letters(char: Mapping[str, Any]) -> str:
    text = char.get("text") or ""
    return LIGATURES.get(text, text)


_BRACKET_KEY = str.maketrans(")]}»›", "([{«‹")


def _bidi_order(text: str, base_dir: str) -> Optional[List[int]]:
    """Indexes into ``text`` in the order ``get_display(text, base_dir)`` emits them.

    Runs python-bidi's own resolution steps with each character tagged by its
    position, so a reordered string keeps track of which source glyph each
    letter came from. Returns None when that can't be done exactly.
    """

    try:
        from bidi import algorithm as bidi_alg  # type: ignore

        storage = bidi_alg.get_empty_storage()
        storage["base_level"] = bidi_alg.PARAGRAPH_LEVELS[base_dir]
        storage["base_dir"] = base_dir
        bidi_alg.get_embedding_levels(text, storage)
        chars = storage["chars"]
        if len(chars) != len(text):
            return None
        for index, entry in enumerate(chars):
            entry["source_index"] = index
        bidi_alg.explicit_embed_and_overrides(storage, False)
        bidi_alg.resolve_weak_types(storage, False)
        bidi_alg.resolve_neutral_types(storage, False)
        bidi_alg.resolve_implicit_levels(storage, False)
        bidi_alg.reorder_resolved_levels(storage, False)
        order = [entry["source_index"] for entry in storage["chars"]]
    except Exception:
        return None
    return order if len(order) == len(text) else None


def _reordered_letters(text: str, chars: Sequence[Mapping[str, Any]]) -> Optional[List[Token]]:
    """Tokens for a word whose ``text`` the engine put in logical (BiDi) order.

    The word's chars are stored in visual order. Their letters are run through
    the same BiDi reordering the engine used, keeping each letter's source
    char, and the result is checked against ``text``. With and without the
    word's inner spaces, and with either base direction (the engine's line
    direction isn't stored on the word), the first ordering that spells
    ``text`` wins.
    """

    with_spaces: List[Token] = []
    for char in chars:
        letters = char.get("text") or ""
        if letters.isspace():
            if with_spaces and with_spaces[-1][1] is not None:
                with_spaces.append(_SPACE)
            continue
        with_spaces.extend((letter, char) for letter in _letters(char))
    while with_spaces and with_spaces[-1][1] is None:
        with_spaces.pop()
    without_spaces = [token for token in with_spaces if token[1] is not None]

    want = text.replace(" ", "").translate(_BRACKET_KEY)
    for visual in (with_spaces, without_spaces):
        visual_text = "".join(letter for letter, _ in visual)
        for base_dir in ("R", "L"):
            order = _bidi_order(visual_text, base_dir)
            if order is None:
                return None
            letters = [visual[i] for i in order if visual[i][1] is not None]
            if "".join(letter for letter, _ in letters).translate(_BRACKET_KEY) != want:
                continue
            it = iter(letters)
            return [_SPACE if ch == " " else (ch, next(it)[1]) for ch in text]
    return None


def _map_letters(
    text: str,
    ink: Sequence[Mapping[str, Any]],
    chars: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[List[Token], bool]:
    """Tokens for ``text`` with each letter pointing at its own source char dict.

    Letters are matched to chars in order when the word's text spells its
    chars left to right and holds no right-to-left letters. Text the engine
    reordered is mapped back through the BiDi permutation
    (``_reordered_letters``). Anything else (edited text) falls back to the
    first unused char with the same text, taken from the right for RTL text,
    or the word's first char. The flag says whether the in-order match held.
    """

    rtl = _has_strong_rtl(text)
    texts = [char.get("text") or "" for char in ink]
    if not rtl:
        if "".join(texts) == text.replace(" ", "") and all(len(t) == 1 for t in texts):
            # Common case: one letter per char, in order.
            it = iter(ink)
            return [_SPACE if ch == " " else (ch, next(it)) for ch in text], True

    expanded = [(letter, char) for char in ink for letter in _letters(char)]
    letters = [ch for ch in text if ch != " "]
    if (
        not rtl
        and len(letters) == len(expanded)
        and all(a == b for a, (b, _) in zip(letters, expanded))
    ):
        it2 = iter(expanded)
        return [_SPACE if ch == " " else (ch, next(it2)[1]) for ch in text], True

    reordered = _reordered_letters(text, chars if chars is not None else ink)
    if reordered is not None:
        return reordered, False

    pools: Dict[str, deque] = defaultdict(deque)
    for letter, char in reversed(expanded) if rtl else expanded:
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

    # -- word to tokens -------------------------------------------------

    def _split_inside_word(self, a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        """pdfplumber's horizontal new-word test between two kept chars."""

        size = float(a.get("size") or 0.0)
        xt = self.x_ratio * size if self.x_ratio is not None else self.x_tolerance
        yt = self.y_ratio * size if self.y_ratio is not None else self.y_tolerance
        a_x0, a_x1, a_top = float(a["x0"]), float(a["x1"]), float(a["top"])
        b_x0, b_top = float(b["x0"]), float(b["top"])
        return b_x0 < a_x0 or b_x0 > a_x1 + xt or abs(b_top - a_top) > yt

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
                out.append((letter, char))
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
            for letter in _letters(char):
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
        order = _bidi_order(visual_text, "R")
        if order is None or len(logical) != len(order):
            return visual
        # Each logical letter keeps the char it was read from.
        return [(letter, visual[i][1]) for letter, i in zip(logical, order)]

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
            text = "".join(_letters(c) for c in ink)
        text = " ".join(text.split())

        rendered = text
        if len(kept_ink) == len(ink):
            tokens = _map_letters(text, ink, chars)[0]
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

    def loose_item(self, char: Mapping[str, Any], order: int) -> Optional[_Item]:
        text = char.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        try:
            bbox = _bbox_of((char,))
        except (KeyError, TypeError, ValueError):
            return None
        # Kept verbatim (alt text may hold its own spaces and newlines).
        tokens: List[Token] = [(ch, char) for ch in text]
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


def _group_lines(items: List[_Item]) -> List[List[_Item]]:
    """Engine lines by ``_line_id``; any other item (an OCR phrase, a loose
    char) is a line of its own, so ``_merge_rows`` applies the row rules to it."""

    engine: Dict[Any, List[_Item]] = {}
    lines: List[List[_Item]] = []
    for item in items:
        if item.line_id is None:
            lines.append([item])
        else:
            engine.setdefault(item.line_id, []).append(item)
    for members in engine.values():
        members.sort(key=lambda it: it.order)
        lines.append(members)
    return lines


def _sort_by_x(members: List[_Item]) -> List[_Item]:
    """A merged row's words in reading order.

    Words run left to right; when the row holds right-to-left text, the word
    engine's line reordering is applied to them, so a run of RTL words reads
    right to left inside LTR text and a run of LTR words keeps its order
    inside RTL text.
    """

    ordered = sorted(members, key=lambda it: it.x0)
    if not any(it.rtl for it in ordered):
        return ordered
    from natural_pdf.core.word_engine import _reorder_line_segments_bidi

    segments = [{"text": "".join(text for text, _ in it.tokens), "item": it} for it in ordered]
    reordered, _ = _reorder_line_segments_bidi(segments)
    return [segment["item"] for segment in reordered]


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
    """How well ``line`` lines up with a row: a distance (smaller is better), or None.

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
            # Beside a member, the nearest top wins, as in the char map, which
            # pairs a label with the line it starts level with. Lines that
            # overlap compare centres.
            distance = abs(member.top - line.top) if beside else abs(member.centre - line.centre)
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
    # One char dict can hold a whole phrase (an OCR result). Parts that share
    # a char would share its box, so such a phrase stays whole.
    owner: Dict[int, int] = {}
    for index, group in enumerate(groups):
        for _, char in group:
            if char is not None and owner.setdefault(id(char), index) != index:
                return [item]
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
    # The word's own spaces sit between its parts: at the midpoint of the gap,
    # or at the next part's left edge when the first overhangs it (italics).
    parts[0].ws_x0s = tuple(parts[0].ws_x0s) + tuple(
        min((a.x1 + b.x0) / 2, b.x0) for a, b in zip(parts, parts[1:])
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
