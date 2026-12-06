"""Regression tests for Wave A text-load optimizations (A2, A3, A4, A5)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

from natural_pdf import PDF
from natural_pdf.core.context import PDFContext
from natural_pdf.core.decoration_detector import DecorationDetector
from natural_pdf.core.element_loader import ElementLoader
from natural_pdf.core.word_engine import DEFAULT_FONT_ATTRS, WordEngine, WordEngineOptions
from natural_pdf.elements.base import Element
from natural_pdf.elements.text import TextElement, disable_text_sync


def _native_char(
    text: str,
    x0: float,
    top: float = 20.0,
    *,
    width: float = 6.0,
    size: float = 10.0,
    fontname: str = "RegularFont",
    **extra: Any,
) -> Dict[str, Any]:
    bottom = top + size
    x1 = x0 + width
    data: Dict[str, Any] = {
        "text": text,
        "x0": float(x0),
        "top": float(top),
        "x1": float(x1),
        "bottom": float(bottom),
        "doctop": float(top),
        "width": float(width),
        "height": float(size),
        "adv": float(width),
        "matrix": (1.0, 0.0, 0.0, 1.0, float(x0), 792.0 - float(bottom)),
        "fontname": fontname,
        "size": float(size),
        "upright": True,
        "object_type": "char",
        "source": "native",
    }
    data.update(extra)
    return data


# ---------------------------------------------------------------------------
# A3: Lazy native origin keys
# ---------------------------------------------------------------------------


def test_lazy_origin_keys_skipped_on_initial_load():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        mgr = page._element_mgr
        words = page.words
        assert words
        assert mgr._native_origin_keys_assigned is False
        assert all(not hasattr(w, "_native_origin_keys") for w in words)
        assert mgr._raw_char_dicts is not None
        assert all("_natural_pdf_origin_key" not in ch for ch in mgr._raw_char_dicts)
    finally:
        pdf.close()


def test_lazy_origin_keys_preserve_word_edit_and_reload():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        mgr = page._element_mgr
        assert mgr._native_origin_keys_assigned is False

        target = next(w for w in page.words if len(w.text) >= 4)
        original_count = len(page.words)
        target.text = "EDITED_TOKEN"

        assert mgr._native_origin_keys_assigned is True
        assert hasattr(target, "_native_origin_keys")
        assert len(target._native_origin_keys) >= 4

        mgr.invalidate_cache()
        reloaded_words = page.words
        assert target in reloaded_words
        assert sum(1 for w in reloaded_words if w.text == "EDITED_TOKEN") == 1
        assert len(reloaded_words) == original_count
    finally:
        pdf.close()


def test_lazy_origin_keys_preserve_char_edit_and_reload():
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        mgr = page._element_mgr
        word = next(w for w in page.words if len(w.text) >= 4)
        original_text = word.text
        first_char = word.chars[0]
        replacement = "Z" if original_text[0] != "Z" else "Q"

        first_char.text = replacement
        assert mgr._native_origin_keys_assigned is True
        assert word.text == replacement + original_text[1:]

        mgr.invalidate_cache()
        assert word in page.words
        assert word.text == replacement + original_text[1:]
    finally:
        pdf.close()


def test_lazy_origin_keys_coincident_native_glyphs_across_two_reloads(monkeypatch):
    """Two coincident native glyphs keep distinct ordinals across sequential edits and reloads."""
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        mgr = page._element_mgr

        # Use two coincident native chars at the exact same bbox/font/size
        template_a = _native_char("A", 10.0, 20.0, fontname="StackedFont")
        template_b = _native_char("A", 10.0, 20.0, fontname="StackedFont")
        template_c = _native_char("C", 80.0, 20.0, fontname="StackedFont")
        synthetic = [template_a, template_b, template_c]

        monkeypatch.setattr(
            mgr._element_loader,
            "prepare_native_chars",
            lambda _native: [c.copy() for c in synthetic],
        )
        mgr.invalidate_cache(preserve_overlays=False)

        # Initial load is lazy
        initial_words = page.words
        assert mgr._native_origin_keys_assigned is False
        a_words = [w for w in initial_words if w.text == "A"]
        assert len(a_words) == 2

        # Edit the first coincident "A" -> reload -> second coincident "A" must remain
        a_words[0].text = "FIRST"
        mgr.invalidate_cache()
        after_first = page.words
        assert sorted(w.text for w in after_first) == ["A", "C", "FIRST"]

        # Edit the remaining coincident "A" (ordinal 1) -> reload -> neither original "A" duplicates
        remaining_a = next(w for w in after_first if w.text == "A")
        remaining_a.text = "SECOND"
        mgr.invalidate_cache()
        after_second = page.words
        assert sorted(w.text for w in after_second) == ["C", "FIRST", "SECOND"]
    finally:
        pdf.close()


def test_lazy_origin_keys_coincident_native_char_removal_preserves_remaining_ordinal(monkeypatch):
    pdf = PDF("pdfs/01-practice.pdf")
    try:
        page = pdf.pages[0]
        mgr = page._element_mgr
        c0 = _native_char("X", 10.0, 20.0, fontname="DupFont")
        c1 = _native_char("X", 10.0, 20.0, fontname="DupFont")
        c2 = _native_char("Y", 17.0, 20.0, fontname="DupFont")
        synthetic = [c0, c1, c2]
        monkeypatch.setattr(
            mgr._element_loader,
            "prepare_native_chars",
            lambda _native: [c.copy() for c in synthetic],
        )
        mgr.invalidate_cache(preserve_overlays=False)

        assert mgr._native_origin_keys_assigned is False
        first_char = page.chars[0]
        assert page.remove_element(first_char, "chars") is True
        assert mgr._native_origin_keys_assigned is True

        # Surviving coincident char must still hold ordinal 1, not 0
        remaining_x = [c for c in page.chars if c.text == "X"]
        assert len(remaining_x) == 1
        assert remaining_x[0]._obj["_natural_pdf_origin_key"][-1] == 1
    finally:
        pdf.close()


# ---------------------------------------------------------------------------
# A4: ElementLoader font style caching & descriptor overrides
# ---------------------------------------------------------------------------


def test_element_loader_font_style_cache_respects_descriptor_overrides():
    loader = ElementLoader(page_number=1)
    chars = [
        _native_char("a", 0.0, fontname="ABCDEE+PlainFont"),
        _native_char("b", 6.0, fontname="ABCDEE+PlainFont", flags=4),
        _native_char("c", 12.0, fontname="ABCDEE+PlainFont", flags=64),
        _native_char("d", 18.0, fontname="ABCDEE+PlainFont", weight=700),
        _native_char("e", 24.0, fontname="ABCDEE+PlainFont", FontWeight=800),
        _native_char("f", 30.0, fontname="ABCDEE+PlainFont", stemv=140),
        _native_char("g", 36.0, fontname="ABCDEE+PlainFont", render_mode=2),
        _native_char("h", 42.0, fontname="ABCDEE+PlainFont", stroke_width=0.5),
        _native_char("i", 48.0, fontname="ABCDEE+PlainFont", italic_angle=-12.0),
        _native_char("j", 54.0, fontname="ABCDEE+PlainFont", real_fontname="Helvetica-BoldItalic"),
        _native_char("k", 60.0, fontname="", font="Times-Bold"),
        # Back to plain fontname after descriptor overrides: must remain False/False
        _native_char("l", 66.0, fontname="ABCDEE+PlainFont"),
        _native_char("m", 72.0, fontname="ABCDEE+Helvetica-BoldOblique"),
    ]
    prepared = loader.prepare_native_chars(chars)
    results = [(c["text"], c["bold"], c["italic"]) for c in prepared]
    assert results == [
        ("a", False, False),
        ("b", True, False),
        ("c", False, True),
        ("d", True, False),
        ("e", True, False),
        ("f", True, False),
        ("g", True, False),
        ("h", True, False),
        ("i", False, True),
        ("j", True, True),
        ("k", True, False),
        ("l", False, False),
        ("m", True, True),
    ]


# ---------------------------------------------------------------------------
# A5: Lazy PDFContext.with_defaults() in Element.__init__
# ---------------------------------------------------------------------------


def test_element_init_does_not_evaluate_with_defaults_when_page_has_context(monkeypatch):
    existing_ctx = PDFContext.with_defaults()
    calls = 0
    original = PDFContext.with_defaults

    def _counting_with_defaults():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(PDFContext, "with_defaults", staticmethod(_counting_with_defaults))

    page_with_ctx = SimpleNamespace(_context=existing_ctx, number=1)
    elem = Element({"x0": 0, "top": 0, "x1": 10, "bottom": 10}, page_with_ctx)  # type: ignore[arg-type]
    assert calls == 0
    assert elem._context is existing_ctx

    # Missing or None _context still lazily builds defaults
    page_no_ctx = SimpleNamespace(number=1)
    elem_no_ctx = Element({"x0": 0, "top": 0, "x1": 10, "bottom": 10}, page_no_ctx)  # type: ignore[arg-type]
    assert calls == 1
    assert isinstance(elem_no_ctx._context, PDFContext)

    page_none_ctx = SimpleNamespace(_context=None, number=1)
    elem_none_ctx = Element({"x0": 0, "top": 0, "x1": 10, "bottom": 10}, page_none_ctx)  # type: ignore[arg-type]
    assert calls == 2
    assert isinstance(elem_none_ctx._context, PDFContext)


# ---------------------------------------------------------------------------
# A2: WordEngine decoration propagation & fontname prefix cache
# ---------------------------------------------------------------------------


def test_word_engine_decoration_propagation_respects_custom_callback_and_flags():
    dummy_page = SimpleNamespace(number=1, _context=PDFContext.with_defaults())
    engine = WordEngine(list(DEFAULT_FONT_ATTRS), load_text=True)
    options = WordEngineOptions(
        page_number=1,
        x_tolerance=3.0,
        y_tolerance=3.0,
        keep_blank_chars=True,
        x_tolerance_ratio=None,
        y_tolerance_ratio=None,
        page_height=792.0,
    )

    def _create_word(wd: Dict[str, Any]) -> TextElement:
        data = wd.copy()
        data.setdefault("object_type", "word")
        data.setdefault("source", "native")
        return TextElement(data, dummy_page)  # type: ignore[arg-type]

    # 1. Custom propagate_decorations callback is still called even with 0 decorated chars
    plain_chars = [
        _native_char("H", 10.0, fontname="AAAAAA+Arial", strike=False, underline=False, highlight=False),
        _native_char("i", 16.0, fontname="BBBBBB+Arial", strike=False, underline=False, highlight=False),
    ]
    callback_calls: List[int] = []
    words = engine.generate_words(
        plain_chars,
        options=options,
        create_word_element=_create_word,
        propagate_decorations=lambda ws, _cs: callback_calls.append(len(ws)),
        disable_text_sync=disable_text_sync,
    )
    assert [w.text for w in words] == ["Hi"]
    assert callback_calls == [1]

    # 2. Real DecorationDetector.propagate_to_words fast-path still yields False booleans
    detector = DecorationDetector(dummy_page)
    words_fast = engine.generate_words(
        plain_chars,
        options=options,
        create_word_element=_create_word,
        propagate_decorations=detector.propagate_to_words,
        disable_text_sync=disable_text_sync,
    )
    assert len(words_fast) == 1
    assert words_fast[0]._obj["strike"] is False
    assert words_fast[0]._obj["underline"] is False
    assert words_fast[0]._obj["highlight"] is False

    # 3. Decorated chars still run full propagation
    ul_chars = [
        _native_char("O", 10.0, fontname="AAAAAA+Arial", strike=False, underline=True, highlight=False),
        _native_char("K", 16.0, fontname="AAAAAA+Arial", strike=False, underline=True, highlight=False),
    ]
    words_ul = engine.generate_words(
        ul_chars,
        options=options,
        create_word_element=_create_word,
        propagate_decorations=detector.propagate_to_words,
        disable_text_sync=disable_text_sync,
    )
    assert len(words_ul) == 1
    assert words_ul[0]._obj["underline"] is True
    assert words_ul[0]._obj["strike"] is False
