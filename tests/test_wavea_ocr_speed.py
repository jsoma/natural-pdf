"""Regression tests for Wave A8-A9 OCR speed optimizations."""

from __future__ import annotations

import importlib.util
import os
from unittest.mock import patch

import pytest

from natural_pdf.core.ocr_converter import OCRConverter, validate_classic_ocr_results
from natural_pdf.ocr.engine_rapidocr import RapidOCREngine
from natural_pdf.ocr.ocr_cache import OCRCache, set_default_cache
from natural_pdf.ocr.ocr_options import RapidOCROptions
from natural_pdf.ocr.unified_dispatch import OCRRunResult
from natural_pdf.services import ocr_service as ocr_service_mod


def _rapidocr_installed() -> bool:
    return importlib.util.find_spec("rapidocr") is not None


@pytest.mark.skipif(not _rapidocr_installed(), reason="rapidocr not installed")
class TestRapidOCROnnxRuntimeParams:
    """A8: ONNX Runtime CPU memory arena and thread defaults with override support."""

    def test_default_onnxruntime_params_applied_for_rec_and_detect_only(self):
        engine = RapidOCREngine()
        expected_intra = min(4, max(1, (os.cpu_count() or 2) // 2))

        for detect_only in (False, True):
            params = engine._build_params(["en"], None, detect_only=detect_only)
            assert params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is True
            assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == expected_intra
            assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1

    def test_explicit_user_overrides_are_honored(self):
        engine = RapidOCREngine()

        # Dot-notation overrides in extra_args (including falsy arena=False)
        opts_dot = RapidOCROptions(
            extra_args={
                "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 2,
                "unrelated_key": "ignored",
            }
        )
        params_dot = engine._build_params(["en"], opts_dot)
        assert params_dot["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is False
        assert params_dot["EngineConfig.onnxruntime.intra_op_num_threads"] == 2
        assert params_dot["EngineConfig.onnxruntime.inter_op_num_threads"] == 2
        assert "unrelated_key" not in params_dot

        # Short-key overrides in extra_args
        opts_short = RapidOCROptions(
            extra_args={
                "enable_cpu_mem_arena": False,
                "intra_op_num_threads": 1,
                "inter_op_num_threads": 2,
            }
        )
        params_short = engine._build_params(["en"], opts_short)
        assert params_short["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is False
        assert params_short["EngineConfig.onnxruntime.intra_op_num_threads"] == 1
        assert params_short["EngineConfig.onnxruntime.inter_op_num_threads"] == 2

        # Nested params dict override in extra_args
        opts_nested = RapidOCROptions(
            extra_args={
                "params": {
                    "EngineConfig.onnxruntime.intra_op_num_threads": 3,
                    "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
                }
            }
        )
        params_nested = engine._build_params(["en"], opts_nested)
        assert params_nested["EngineConfig.onnxruntime.intra_op_num_threads"] == 3
        assert params_nested["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is False
        assert params_nested["EngineConfig.onnxruntime.inter_op_num_threads"] == 1


class TestOCRServiceSinglePassValidationAndConversion:
    """A9 (O4): OCRService validates once and converts once without a discarded dry-run."""

    def test_fresh_and_cached_classic_apply_ocr_validate_and_convert_once(
        self, monkeypatch, tmp_path, practice_pdf_fresh
    ):
        page = practice_pdf_fresh.pages[0]
        cache = OCRCache(cache_dir=tmp_path / "ocr-cache")
        previous_cache = set_default_cache(cache)

        validate_calls = 0
        convert_calls = 0

        def counting_validate(*args, **kwargs):
            nonlocal validate_calls
            validate_calls += 1
            return validate_classic_ocr_results(*args, **kwargs)

        orig_convert = OCRConverter.convert

        def counting_convert(self, *args, **kwargs):
            nonlocal convert_calls
            convert_calls += 1
            return orig_convert(self, *args, **kwargs)

        monkeypatch.setattr(ocr_service_mod, "validate_classic_ocr_results", counting_validate)
        monkeypatch.setattr(
            "natural_pdf.core.ocr_converter.validate_classic_ocr_results", counting_validate
        )
        monkeypatch.setattr(OCRConverter, "convert", counting_convert)
        monkeypatch.setattr(
            "natural_pdf.services.ocr_service.run_ocr",
            lambda **kwargs: OCRRunResult(
                results=[
                    {"bbox": [10, 10, 60, 25], "text": "ALPHA", "confidence": 0.99},
                    {"bbox": [70, 10, 120, 25], "text": "BETA", "confidence": 0.95},
                ],
                image_size=(200, 200),
                engine_type="classic",
            ),
        )

        try:
            # 1. Fresh OCR with explicit replace="ocr" and disk cache enabled
            page.apply_ocr(engine="rapidocr", replace="ocr", use_cache=True)
            assert validate_calls == 1
            assert convert_calls == 1
            assert [w.text for w in page.words if w.source == "ocr"] == ["ALPHA", "BETA"]

            # 2. Cache-hit OCR with replace="ocr"
            validate_calls = 0
            convert_calls = 0
            page.apply_ocr(engine="rapidocr", replace="ocr", use_cache=True)
            assert validate_calls == 1
            assert convert_calls == 1
            assert [w.text for w in page.words if w.source == "ocr"] == ["ALPHA", "BETA"]

            # 3. detect_only=True
            validate_calls = 0
            convert_calls = 0
            page.apply_ocr(engine="rapidocr", detect_only=True, use_cache=False)
            assert validate_calls == 1
            assert convert_calls == 1
        finally:
            set_default_cache(previous_cache)

    def test_empty_classic_results_do_not_convert_or_remove_existing_ocr(
        self, monkeypatch, practice_pdf_fresh
    ):
        monkeypatch.setattr("natural_pdf.ocr.ocr_cache.get_default_cache", lambda: None)
        page = practice_pdf_fresh.pages[0]
        page.create_text_elements_from_ocr(
            [{"bbox": [10, 10, 50, 25], "text": "KEEP", "confidence": 1.0}],
            engine_name="test",
        )

        convert_calls = 0
        orig_convert = OCRConverter.convert

        def counting_convert(self, *args, **kwargs):
            nonlocal convert_calls
            convert_calls += 1
            return orig_convert(self, *args, **kwargs)

        monkeypatch.setattr(OCRConverter, "convert", counting_convert)
        monkeypatch.setattr(
            "natural_pdf.services.ocr_service.run_ocr",
            lambda **kwargs: OCRRunResult(results=[], image_size=(100, 100), engine_type="classic"),
        )

        page.apply_ocr(engine="rapidocr", replace="ocr", use_cache=False)
        assert convert_calls == 0
        assert [w.text for w in page.words if w.source == "ocr"] == ["KEEP"]

    def test_direct_process_ocr_payload_supports_unstaged_detect_monkeypatch_and_vlm_rollback(
        self, monkeypatch, practice_pdf_fresh
    ):
        page = practice_pdf_fresh.pages[0]
        service = page.services.ocr

        # 1. Direct unstaged call (classic + detect_only) stages and attaches once.
        classic_payload = OCRRunResult(
            results=[{"bbox": [10, 10, 60, 25], "text": "DIRECT", "confidence": 0.99}],
            image_size=(200, 200),
            engine_type="classic",
        )
        created = service._process_ocr_payload(
            page, classic_payload, "rapidocr", None, 0.0, 0.0, None
        )
        assert [w.text for w in created] == ["DIRECT"]

        detect_payload = OCRRunResult(
            results=[{"bbox": [10, 30, 60, 45], "text": None, "confidence": 0.9}],
            image_size=(200, 200),
            engine_type="classic",
        )
        detected = service._process_ocr_payload(
            page, detect_payload, "rapidocr", None, 0.0, 0.0, None, detect_only=True
        )
        assert len(detected) == 1
        assert detected[0].is_ocr_detection is True

        # 2. Monkeypatched service.create_text_elements_from_ocr is honored by unified path.
        calls = []
        orig_create = service.create_text_elements_from_ocr

        def recording_create(*args, **kwargs):
            calls.append((args, kwargs))
            return orig_create(*args, **kwargs)

        monkeypatch.setattr(service, "create_text_elements_from_ocr", recording_create)
        service._process_ocr_payload(
            page,
            OCRRunResult(
                results=[{"bbox": [70, 10, 120, 25], "text": "PATCHED", "confidence": 0.95}],
                image_size=(200, 200),
                engine_type="classic",
            ),
            "rapidocr",
            None,
            0.0,
            0.0,
            None,
        )
        assert len(calls) == 1

        # 3. Direct unstaged VLM payload rolls back table regions if text attachment fails.
        def failing_create(*args, **kwargs):
            raise RuntimeError("boom during text attach")

        monkeypatch.setattr(service, "create_text_elements_from_ocr", failing_create)
        vlm_payload = OCRRunResult(
            results=[
                {
                    "bbox": [10, 50, 180, 120],
                    "text": "col1\tcol2\n1\t2",
                    "source_category": "table",
                    "confidence": 0.99,
                },
                {
                    "bbox": [10, 130, 80, 150],
                    "text": "AFTER_TABLE",
                    "confidence": 0.98,
                },
            ],
            image_size=(200, 200),
            engine_type="vlm",
        )
        before_tables = [
            r for r in page.iter_regions() if getattr(r, "_natural_pdf_ocr_generated", False)
        ]
        with pytest.raises(RuntimeError, match="boom during text attach"):
            service._process_ocr_payload(page, vlm_payload, "vlm", None, 0.0, 0.0, None)
        after_tables = [
            r for r in page.iter_regions() if getattr(r, "_natural_pdf_ocr_generated", False)
        ]
        assert after_tables == before_tables


class TestOCRConverterPrePopulatedTextCache:
    """A9 (O5): OCR TextElements skip lazy chars_to_textmap on first .text access."""

    def test_ocr_elements_avoid_chars_to_textmap_and_support_editing(self, practice_pdf_fresh):
        page = practice_pdf_fresh.pages[0]
        converter = OCRConverter(page)
        words, chars = converter.convert(
            [
                {"bbox": [10, 10, 80, 25], "text": "CLASSIFIED", "confidence": 0.98},
                {"bbox": [90, 10, 150, 25], "text": "REPORT", "confidence": 0.94},
            ],
            engine_name="rapidocr",
        )

        for elem, expected in zip(words, ("CLASSIFIED", "REPORT")):
            assert elem._text_manually_set is True
            assert elem._layout_text_cache == expected
        for elem, expected in zip(chars, ("CLASSIFIED", "REPORT")):
            assert elem._text_manually_set is True
            assert elem._layout_text_cache == expected

        page.create_text_elements_from_ocr(
            [{"bbox": [10, 10, 80, 25], "text": "NEEDLE_TOKEN", "confidence": 0.99}],
            engine_name="rapidocr",
        )

        with patch("natural_pdf.elements.text.chars_to_textmap") as mock_textmap:
            found = page.find_all('text[source=ocr]:contains("NEEDLE_TOKEN")')
            assert len(found) == 1
            assert found[0].text == "NEEDLE_TOKEN"
            mock_textmap.assert_not_called()

        # Editing OCR word text afterwards and extracting text still works identically.
        ocr_word = found[0]
        ocr_word.text = "UPDATED_TOKEN"
        assert ocr_word.text == "UPDATED_TOKEN"
        assert "UPDATED_TOKEN" in page.extract_text()
        assert "NEEDLE_TOKEN" not in page.extract_text()


class TestLazyNativeCharsDuringOCR:
    """A9 (O3): OCR replacement and creation do not materialize native page.chars."""

    def test_remove_and_create_ocr_keep_native_chars_unmaterialized(
        self, monkeypatch, practice_pdf_fresh
    ):
        monkeypatch.setattr("natural_pdf.ocr.ocr_cache.get_default_cache", lambda: None)
        page = practice_pdf_fresh.pages[0]
        mgr = page._element_mgr
        mgr.load_elements()

        assert not mgr._store.snapshot("chars")
        native_raw_count = len(mgr._raw_char_dicts or [])
        assert native_raw_count > 0

        materialize_calls = 0
        orig_materialize = mgr._materialize_chars

        def counting_materialize():
            nonlocal materialize_calls
            materialize_calls += 1
            return orig_materialize()

        monkeypatch.setattr(mgr, "_materialize_chars", counting_materialize)

        # 1. No-op OCR removal on native-only page does not materialize chars.
        removed_w, removed_c = mgr.remove_text_elements_in_bbox(None, sources={"ocr"})
        assert (removed_w, removed_c) == (0, 0)
        assert materialize_calls == 0
        assert not mgr._store.snapshot("chars")

        # 2. First apply_ocr(replace="ocr") does not materialize native chars.
        payloads = iter(
            [
                [
                    {"bbox": [10, 10, 50, 25], "text": "FIRST_LEFT", "confidence": 0.99},
                    {"bbox": [150, 10, 190, 25], "text": "FIRST_RIGHT", "confidence": 0.97},
                ],
                [
                    {"bbox": [10, 10, 60, 25], "text": "SECOND_LEFT", "confidence": 0.96},
                ],
            ]
        )
        monkeypatch.setattr(
            "natural_pdf.services.ocr_service.run_ocr",
            lambda **kwargs: OCRRunResult(
                results=next(payloads),
                image_size=(200, 200),
                engine_type="classic",
            ),
        )

        page.apply_ocr(engine="rapidocr", replace="ocr", use_cache=False)
        assert materialize_calls == 0
        assert not mgr._store.snapshot("chars")
        assert len(mgr._raw_char_dicts or []) == native_raw_count + 2
        assert [w.text for w in page.words if w.source == "ocr"] == ["FIRST_LEFT", "FIRST_RIGHT"]

        # 3. Region-scoped OCR removal removes only the left word and reindexes cleanly,
        # still without materializing native chars.
        left_region = page.create_region(0, 0, page.width / 2, page.height)
        removed_total = left_region.remove_ocr_elements()
        assert removed_total == 2  # 1 word + 1 char
        assert materialize_calls == 0
        assert not mgr._store.snapshot("chars")
        assert len(mgr._raw_char_dicts or []) == native_raw_count + 1
        remaining_ocr = [w for w in page.words if w.source == "ocr"]
        assert [w.text for w in remaining_ocr] == ["FIRST_RIGHT"]
        assert remaining_ocr[0]._char_indices == [native_raw_count]

        # 4. Second full-page apply_ocr(replace="ocr") replaces prior OCR without materializing.
        page.apply_ocr(engine="rapidocr", replace="ocr", use_cache=False)
        assert materialize_calls == 0
        assert not mgr._store.snapshot("chars")
        assert len(mgr._raw_char_dicts or []) == native_raw_count + 1
        ocr_words = [w for w in page.words if w.source == "ocr"]
        assert [w.text for w in ocr_words] == ["SECOND_LEFT"]
        assert "SECOND_LEFT" in page.extract_text()
        assert "FIRST_RIGHT" not in page.extract_text()

        # 5. Materializing page.chars afterwards yields consistent native + OCR chars.
        monkeypatch.setattr(mgr, "_materialize_chars", orig_materialize)
        chars = page.chars
        assert len(chars) == native_raw_count + 1
        idx = ocr_words[0]._char_indices[0]
        assert idx == native_raw_count
        assert chars[idx]._obj is ocr_words[0]._char_dicts[0]
        assert chars[idx].text == "SECOND_LEFT"
        assert chars[idx].source == "ocr"
        assert ocr_words[0].chars == [chars[idx]]
