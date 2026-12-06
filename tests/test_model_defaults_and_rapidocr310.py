"""Regression tests for Lane N3: no hardcoded hosted model defaults, VLM model
forwarding in layout/checkbox detection, and RapidOCR 3.10 compatibility.
"""

from __future__ import annotations

import importlib.util
import logging
import pathlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image
from pydantic import BaseModel

import natural_pdf.core.vlm_client as vlm_client
from natural_pdf.checkbox.checkbox_analyzer import CheckboxAnalyzer
from natural_pdf.checkbox.checkbox_options import OnnxCheckboxOptions, VLMCheckboxOptions
from natural_pdf.core.context import PDFContext
from natural_pdf.extraction import structured_ops
from natural_pdf.extraction.structured_ops import extract_structured_data
from natural_pdf.layout.layout_options import VLMLayoutOptions
from natural_pdf.layout.vlm import DetectedRegion, VLMLayoutDetector
from natural_pdf.ocr.engine_rapidocr import RapidOCREngine
from natural_pdf.ocr.ocr_options import RapidOCROptions
from natural_pdf.services.extraction_service import ExtractionService


class _SampleSchema(BaseModel):
    title: str


@pytest.fixture(autouse=True)
def _reset_vlm_defaults():
    orig_client, orig_model = vlm_client._default_client, vlm_client._default_model
    vlm_client._default_client = None
    vlm_client._default_model = None
    yield
    vlm_client._default_client = orig_client
    vlm_client._default_model = orig_model


def _make_structured_client(parsed_obj):
    client = MagicMock()
    completion = MagicMock()
    completion.choices = [MagicMock()]
    completion.choices[0].message.parsed = parsed_obj
    client.beta.chat.completions.parse.return_value = completion
    return client


def _make_json_only_client(content: str):
    client = MagicMock()
    client.beta = None
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    client.chat.completions.create.return_value = response
    return client


# ---------------------------------------------------------------------------
# Part 1: No hardcoded hosted model defaults
# ---------------------------------------------------------------------------


class TestNoHardcodedModelDefaults:
    def test_options_have_no_hardcoded_hosted_model(self):
        assert VLMLayoutOptions().model_name is None
        assert VLMCheckboxOptions().model_name is None

    def test_structured_ops_removes_hardcoded_model_constants(self):
        assert not hasattr(structured_ops, "DEFAULT_TEXT_MODEL")
        assert not hasattr(structured_ops, "DEFAULT_VISION_MODEL")

    def test_extract_structured_data_missing_model_raises(self):
        client = _make_structured_client(_SampleSchema(title="ok"))
        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            extract_structured_data(content="hello", schema=_SampleSchema, client=client)

    def test_extract_structured_data_honors_default_model(self):
        client = _make_structured_client(_SampleSchema(title="from-default"))
        vlm_client.set_default_client(client, model="default-text-model")

        result = extract_structured_data(content="hello", schema=_SampleSchema, client=client)

        assert result.success is True
        assert result.model_used == "default-text-model"
        call_kwargs = client.beta.chat.completions.parse.call_args.kwargs
        assert call_kwargs["model"] == "default-text-model"

    def test_extract_structured_data_explicit_model_overrides_default(self):
        client = _make_structured_client(_SampleSchema(title="override"))
        vlm_client.set_default_client(client, model="default-text-model")

        result = extract_structured_data(
            content="hello",
            schema=_SampleSchema,
            client=client,
            model="explicit-text-model",
        )

        assert result.success is True
        assert result.model_used == "explicit-text-model"
        call_kwargs = client.beta.chat.completions.parse.call_args.kwargs
        assert call_kwargs["model"] == "explicit-text-model"

    def test_extraction_service_llm_model_resolution(self):
        service = ExtractionService(PDFContext.with_defaults())

        class _TextHost:
            def __init__(self):
                self.analyses = {}

            def extract_text(self):
                return "Invoice Title: Test"

        client = _make_structured_client(_SampleSchema(title="Test"))

        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            service.extract(_TextHost(), schema=_SampleSchema, client=client)

        vlm_client.set_default_client(client, model="default-svc-model")
        res_default = service.extract(_TextHost(), schema=_SampleSchema, client=client)
        assert res_default.model_used == "default-svc-model"

        res_explicit = service.extract(
            _TextHost(), schema=_SampleSchema, client=client, model="override-svc-model"
        )
        assert res_explicit.model_used == "override-svc-model"

    def test_extraction_service_vlm_remote_missing_model_raises(self):
        service = ExtractionService(PDFContext.with_defaults())

        class _ImgHost:
            def __init__(self):
                self.analyses = {}

            def render(self, resolution=150):
                return Image.new("RGB", (64, 64), color="white")

        client = _make_json_only_client('{"title": "ok"}')
        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            service.extract(_ImgHost(), schema=_SampleSchema, engine="vlm", client=client)


# ---------------------------------------------------------------------------
# Part 2: Honor model= in VLM layout and checkbox detection
# ---------------------------------------------------------------------------


class TestVLMLayoutModelResolution:
    def test_missing_model_with_no_default_raises(self):
        detector = VLMLayoutDetector()
        client = _make_json_only_client('{"regions": []}')
        img = Image.new("RGB", (100, 100), color="white")
        opts = VLMLayoutOptions(classes=["table"], client=client)

        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            detector.detect(img, opts)

    def test_honors_default_client_and_model(self):
        detector = VLMLayoutDetector()
        parsed_obj = SimpleNamespace(
            regions=[DetectedRegion(label="table", bbox=[0, 0, 50, 50], confidence=0.95)]
        )
        client = _make_structured_client(parsed_obj)
        vlm_client.set_default_client(client, model="default-layout-model")

        img = Image.new("RGB", (100, 100), color="white")
        opts = VLMLayoutOptions(classes=["table"])
        results = detector.detect(img, opts)

        assert len(results) == 1
        assert client.beta.chat.completions.parse.call_args.kwargs["model"] == (
            "default-layout-model"
        )

    def test_explicit_model_overrides_default_and_updates_when_default_changes(self):
        detector = VLMLayoutDetector()
        client = _make_json_only_client(
            '{"regions": [{"label": "table", "bbox": [1, 2, 30, 40], "confidence": 0.9}]}'
        )
        vlm_client.set_default_client(client, model="default-layout-v1")

        img = Image.new("RGB", (100, 100), color="white")
        detector.detect(img, VLMLayoutOptions(classes=["table"], model_name="explicit-layout"))
        assert client.chat.completions.create.call_args.kwargs["model"] == "explicit-layout"

        # Changing the default model must not return a stale cached model name.
        vlm_client.set_default_client(client, model="default-layout-v2")
        detector.detect(img, VLMLayoutOptions(classes=["table"]))
        assert client.chat.completions.create.call_args.kwargs["model"] == "default-layout-v2"

    def test_page_analyze_layout_accepts_model_and_model_name(self):
        from natural_pdf import PDF

        pdf_path = pathlib.Path(__file__).resolve().parents[1] / "pdfs" / "needs-ocr.pdf"
        if not pdf_path.exists():
            pytest.skip("pdfs/needs-ocr.pdf not present")

        client = _make_json_only_client(
            '{"regions": [{"label": "table", "bbox": [5, 5, 50, 50], "confidence": 0.9}]}'
        )
        with PDF(str(pdf_path)) as pdf:
            page = pdf.pages[0]

            regions_model = page.analyze_layout(
                engine="vlm",
                model="page-model-kwarg",
                classes=["table"],
                client=client,
            )
            assert len(regions_model) == 1
            assert client.chat.completions.create.call_args.kwargs["model"] == "page-model-kwarg"

            regions_model_name = page.analyze_layout(
                engine="vlm",
                model_name="page-model-name-kwarg",
                classes=["table"],
                client=client,
            )
            assert len(regions_model_name) == 1
            assert (
                client.chat.completions.create.call_args.kwargs["model"] == "page-model-name-kwarg"
            )

            with pytest.raises(ValueError, match="not conflicting values"):
                page.analyze_layout(
                    engine="vlm",
                    model="model-a",
                    model_name="model-b",
                    classes=["table"],
                    client=client,
                )


class TestVLMCheckboxModelResolution:
    def test_build_options_maps_model_to_model_name_for_vlm(self):
        analyzer = CheckboxAnalyzer(MagicMock())

        opts = analyzer._build_options(
            engine="vlm",
            options=None,
            confidence=None,
            resolution=None,
            device=None,
            classify=None,
            classify_with=None,
            model="custom-cb-model",
        )
        assert isinstance(opts, VLMCheckboxOptions)
        assert opts.model_name == "custom-cb-model"
        assert "model_repo" not in opts.extra_args

    def test_build_options_maps_model_to_model_repo_for_onnx(self):
        analyzer = CheckboxAnalyzer(MagicMock())

        opts = analyzer._build_options(
            engine="onnx",
            options=None,
            confidence=None,
            resolution=None,
            device=None,
            classify=None,
            classify_with=None,
            model="org/custom-onnx-repo",
        )
        assert isinstance(opts, OnnxCheckboxOptions)
        assert opts.model_repo == "org/custom-onnx-repo"

    def test_checkbox_analyzer_vlm_model_resolution_live_mock_client(self):
        mock_page = MagicMock()
        mock_page.width = 200
        mock_page.height = 200
        mock_page.words = []
        mock_page.analyses = {}
        mock_page.render.return_value = Image.new("RGB", (200, 200), color="white")
        created_region = MagicMock()
        created_region.extract_text.return_value = ""
        created_region.analyses = {}
        created_region.is_checked = True
        created_region.checkbox_state = "checked"
        created_region.confidence = 0.95
        mock_page.create_region.return_value = created_region

        client = _make_json_only_client(
            '{"checkboxes": [{"bbox": [10, 10, 30, 30], "state": "checked", "confidence": 0.95}]}'
        )
        analyzer = CheckboxAnalyzer(mock_page)

        # 1. Missing model with no default must raise ValueError (not be swallowed).
        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            analyzer.detect_checkboxes(engine="vlm", client=client, classify=False)

        # 2. Default client model is honored when model= is omitted.
        vlm_client.set_default_client(client, model="default-cb-vlm")
        regions = analyzer.detect_checkboxes(engine="vlm", classify=False)
        assert len(regions) == 1
        assert client.chat.completions.create.call_args.kwargs["model"] == "default-cb-vlm"

        # 3. Explicit model= overrides default and is forwarded to the client.
        regions = analyzer.detect_checkboxes(
            engine="vlm", model="explicit-cb-vlm", classify=False
        )
        assert len(regions) == 1
        assert client.chat.completions.create.call_args.kwargs["model"] == "explicit-cb-vlm"

        # 4. Explicit model_name= also overrides default.
        regions = analyzer.detect_checkboxes(
            engine="vlm", model_name="explicit-name-cb-vlm", classify=False
        )
        assert len(regions) == 1
        assert client.chat.completions.create.call_args.kwargs["model"] == "explicit-name-cb-vlm"

    def test_direct_vlm_checkbox_detector_resolves_model(self):
        from natural_pdf.checkbox.vlm_detector import VLMCheckboxDetector

        detector = VLMCheckboxDetector()
        client = _make_json_only_client('{"checkboxes": []}')
        img = Image.new("RGB", (100, 100), color="white")

        with pytest.raises(ValueError, match=r"model_name=.*set_default_client"):
            detector.detect(img, VLMCheckboxOptions(client=client))

        vlm_client.set_default_client(client, model="direct-default-cb")
        detector.detect(img, VLMCheckboxOptions())
        assert client.chat.completions.create.call_args.kwargs["model"] == "direct-default-cb"

    def test_missing_vlm_model_preserves_existing_checkbox_regions(self):
        existing_region = MagicMock(name="existing_checkbox")
        stored_regions = [existing_region]

        mock_page = MagicMock()
        mock_page.width = 200
        mock_page.height = 200
        mock_page.words = []
        mock_page.analyses = {"checkbox": {"regions": list(stored_regions)}}

        def _remove_regions(**_kwargs):
            stored_regions.clear()
            mock_page.analyses["checkbox"]["regions"] = []

        mock_page.remove_regions.side_effect = _remove_regions

        client = _make_json_only_client('{"checkboxes": []}')
        analyzer = CheckboxAnalyzer(mock_page)

        # Explicit engine="vlm" without model must raise BEFORE remove_regions.
        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            analyzer.detect_checkboxes(engine="vlm", client=client, classify=False)

        mock_page.remove_regions.assert_not_called()
        assert stored_regions == [existing_region]
        assert mock_page.analyses["checkbox"]["regions"] == [existing_region]

        # Direct VLMCheckboxOptions without engine/model must also preserve existing regions.
        with pytest.raises(ValueError, match=r"model=.*set_default_client"):
            analyzer.detect_checkboxes(
                options=VLMCheckboxOptions(client=client), classify=False
            )

        mock_page.remove_regions.assert_not_called()
        assert stored_regions == [existing_region]

    def test_auto_detection_falls_back_to_default_when_vector_raises_value_error(self):
        from contextlib import contextmanager

        mock_page = MagicMock()
        mock_page.width = 200
        mock_page.height = 200
        mock_page.words = []
        mock_page.analyses = {}
        mock_page.find.return_value = True  # probe returns "vector"
        mock_page.render.return_value = Image.new("RGB", (200, 200), color="white")
        created_region = MagicMock()
        created_region.extract_text.return_value = ""
        created_region.analyses = {}
        created_region.is_checked = True
        created_region.checkbox_state = "checked"
        created_region.confidence = 0.91
        mock_page.create_region.return_value = created_region

        vector_detector = MagicMock()
        vector_detector.detect.side_effect = ValueError("vector geometry parsing failed")

        default_detector = MagicMock()
        default_detector.is_available.return_value = True
        default_detector.detect.return_value = [
            {
                "bbox": (10, 10, 30, 30),
                "coord_space": "image",
                "is_checked": True,
                "checkbox_state": "checked",
                "confidence": 0.91,
                "engine": "default",
            }
        ]

        detectors = {"vector": vector_detector, "default": default_detector}

        class _FakeProvider:
            @contextmanager
            def checkout(self, capability, context=None, name=None):
                assert capability == "checkbox"
                yield detectors[name]

        analyzer = CheckboxAnalyzer(mock_page)
        analyzer._provider = _FakeProvider()

        regions = analyzer.detect_checkboxes(engine="auto", classify=False)

        assert len(regions) == 1
        vector_detector.detect.assert_called_once()
        default_detector.detect.assert_called_once()


# ---------------------------------------------------------------------------
# Part 3: RapidOCR >= 3.10,<4 pin and enum/language/version mapping
# ---------------------------------------------------------------------------


def _rapidocr_installed() -> bool:
    return (
        importlib.util.find_spec("rapidocr") is not None
        and importlib.util.find_spec("onnxruntime") is not None
    )


def _resolve_via_rapidocr_310(params: dict) -> dict[str, str]:
    """Validate params through RapidOCR 3.10's real ParseParams & InferSession without downloading."""
    import rapidocr
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.parse_parameters import ParseParams
    from rapidocr.utils.typings import TaskType

    cfg_path = pathlib.Path(rapidocr.__file__).parent / "config.yaml"
    cfg = ParseParams.load(cfg_path)
    cfg = ParseParams.update_batch(cfg, params)
    resolved = {}
    for sec, task in [("Det", TaskType.DET), ("Rec", TaskType.REC)]:
        scfg = getattr(cfg, sec)
        fi = FileInfo(scfg.engine_type, scfg.ocr_version, task, scfg.lang_type, scfg.model_type)
        info = InferSession.get_model_url(fi)
        resolved[sec] = pathlib.Path(info["model_dir"]).name
    return resolved


class TestRapidOCR310PinAndOptions:
    def test_pyproject_pins_rapidocr_310(self):
        pyproject = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text()
        assert '"rapidocr>=3.10,<4"' in text

    def test_rapidocr_options_exposes_ocr_version_and_init_key(self):
        opts_default = RapidOCROptions()
        assert opts_default.ocr_version is None
        assert opts_default.det_model_type is None
        assert opts_default.rec_model_type is None

        opts_v5 = RapidOCROptions(ocr_version="PP-OCRv5")
        assert opts_v5.ocr_version == "PP-OCRv5"
        assert opts_default._init_key() != opts_v5._init_key()


@pytest.mark.skipif(not _rapidocr_installed(), reason="RapidOCR 3.10 not installed")
class TestRapidOCR310Mapping:
    def test_mobile_and_server_map_to_v6_small_and_medium(self):
        from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

        engine = RapidOCREngine()

        # en + mobile -> PP-OCRv6 small
        params_en_mobile = engine._build_params(
            ["en"], RapidOCROptions(det_model_type="mobile", rec_model_type="mobile")
        )
        assert params_en_mobile["Det.model_type"] is ModelType.SMALL
        assert params_en_mobile["Rec.model_type"] is ModelType.SMALL
        resolved_en_mobile = _resolve_via_rapidocr_310(params_en_mobile)
        assert resolved_en_mobile["Det"] == "PP-OCRv6_det_small.onnx"
        assert resolved_en_mobile["Rec"] == "PP-OCRv6_rec_small.onnx"

        # ja + mobile -> PP-OCRv6 small (no special case needed)
        params_ja_mobile = engine._build_params(
            ["ja"], RapidOCROptions(det_model_type="mobile", rec_model_type="mobile")
        )
        assert params_ja_mobile["Det.model_type"] is ModelType.SMALL
        assert params_ja_mobile["Rec.model_type"] is ModelType.SMALL
        resolved_ja_mobile = _resolve_via_rapidocr_310(params_ja_mobile)
        assert resolved_ja_mobile["Det"] == "PP-OCRv6_det_small.onnx"
        assert resolved_ja_mobile["Rec"] == "PP-OCRv6_rec_small.onnx"

        # ko + mobile -> PP-OCRv5 mobile (matches automatic Korean)
        params_ko_auto = engine._build_params(["ko"], None)
        params_ko_mobile = engine._build_params(
            ["ko"], RapidOCROptions(det_model_type="mobile", rec_model_type="mobile")
        )
        assert params_ko_mobile == params_ko_auto
        assert params_ko_mobile["Rec.ocr_version"] is OCRVersion.PPOCRV5
        assert params_ko_mobile["Rec.model_type"] is ModelType.MOBILE
        assert params_ko_mobile["Rec.lang_type"] is LangRec.KOREAN
        resolved_ko_mobile = _resolve_via_rapidocr_310(params_ko_mobile)
        assert resolved_ko_mobile["Rec"] == "korean_PP-OCRv5_rec_mobile.onnx"

        # en + server -> PP-OCRv6 medium
        params_en_server = engine._build_params(
            ["en"], RapidOCROptions(det_model_type="server", rec_model_type="server")
        )
        assert params_en_server["Det.model_type"] is ModelType.MEDIUM
        assert params_en_server["Rec.model_type"] is ModelType.MEDIUM
        resolved_en_server = _resolve_via_rapidocr_310(params_en_server)
        assert resolved_en_server["Det"] == "PP-OCRv6_det_medium.onnx"
        assert resolved_en_server["Rec"] == "PP-OCRv6_rec_medium.onnx"

        # ko + server -> ValueError (neither v6 medium nor v5 server supports Korean)
        with pytest.raises(ValueError, match="PP-OCRv5"):
            engine._build_params(["ko"], RapidOCROptions(rec_model_type="server"))

    def test_v5_rejects_v6_only_sizes(self):
        engine = RapidOCREngine()
        with pytest.raises(ValueError, match="only supported with PP-OCRv6"):
            engine._build_params(
                ["en"], RapidOCROptions(ocr_version="PP-OCRv5", det_model_type="small")
            )

    def test_det_model_type_server_on_v5_uses_server_enum(self):
        from rapidocr.utils.typings import ModelType, OCRVersion

        engine = RapidOCREngine()
        params = engine._build_params(
            ["en"], RapidOCROptions(ocr_version="PP-OCRv5", det_model_type="server")
        )

        assert params["Det.ocr_version"] is OCRVersion.PPOCRV5
        assert params["Det.model_type"] is ModelType.SERVER
        assert params["Rec.ocr_version"] is OCRVersion.PPOCRV5
        assert params["Rec.model_type"] is ModelType.MOBILE
        resolved = _resolve_via_rapidocr_310(params)
        assert resolved["Det"] == "ch_PP-OCRv5_det_server.onnx"
        assert resolved["Rec"] == "en_PP-OCRv5_rec_mobile.onnx"

    @pytest.mark.parametrize("size", ["tiny", "small", "medium"])
    def test_v6_model_sizes_convert_to_model_type_enums(self, size):
        from rapidocr.utils.typings import ModelType

        engine = RapidOCREngine()
        params = engine._build_params(
            ["en"], RapidOCROptions(det_model_type=size, rec_model_type=size)
        )
        assert params["Det.model_type"] is ModelType(size)
        assert params["Rec.model_type"] is ModelType(size)
        resolved = _resolve_via_rapidocr_310(params)
        assert resolved["Det"] == f"PP-OCRv6_det_{size}.onnx"
        assert resolved["Rec"] == f"PP-OCRv6_rec_{size}.onnx"

    @pytest.mark.parametrize("lang", ["en", "fr", "de", "ja", "ch", "latin", "la"])
    def test_v6_supported_languages_resolve_without_chinese_fallback_warning(self, lang, caplog):
        engine = RapidOCREngine()
        with caplog.at_level(logging.WARNING, logger="natural_pdf.ocr.engine_rapidocr"):
            params = engine._build_params([lang], None)

        assert "using default (Chinese)" not in caplog.text
        resolved = _resolve_via_rapidocr_310(params)
        assert resolved["Rec"] == "PP-OCRv6_rec_small.onnx"

    @pytest.mark.parametrize(
        ("lang", "expected_version", "expected_enum_name", "expected_model"),
        [
            ("ko", "PP-OCRv5", "KOREAN", "korean_PP-OCRv5_rec_mobile.onnx"),
            ("korean", "PP-OCRv5", "KOREAN", "korean_PP-OCRv5_rec_mobile.onnx"),
            ("ru", "PP-OCRv5", "CYRILLIC", "cyrillic_PP-OCRv5_rec_mobile.onnx"),
            ("ar", "PP-OCRv5", "ARABIC", "arabic_PP-OCRv5_rec_mobile.onnx"),
            ("hi", "PP-OCRv5", "DEVANAGARI", "devanagari_PP-OCRv5_rec_mobile.onnx"),
            ("ka", "PP-OCRv4", "KA", "ka_PP-OCRv4_rec_mobile.onnx"),
        ],
    )
    def test_auto_switches_to_supported_version_when_no_ocr_version_given(
        self, lang, expected_version, expected_enum_name, expected_model, caplog
    ):
        from rapidocr.utils.typings import LangRec, ModelType, OCRVersion

        engine = RapidOCREngine()
        with caplog.at_level(logging.INFO, logger=engine.logger.name):
            params = engine._build_params([lang], None)

        assert params["Rec.ocr_version"] is OCRVersion(expected_version)
        assert params["Det.ocr_version"] is OCRVersion(expected_version)
        assert params["Rec.model_type"] is ModelType.MOBILE
        assert params["Rec.lang_type"] is getattr(LangRec, expected_enum_name)
        assert f"switching to {expected_version}" in caplog.text
        resolved = _resolve_via_rapidocr_310(params)
        assert resolved["Rec"] == expected_model

    @pytest.mark.parametrize(
        ("lang", "expected_hint"),
        [
            ("ko", "PP-OCRv5"),
            ("korean", "PP-OCRv5"),
            ("ru", "PP-OCRv5"),
            ("ar", "PP-OCRv5"),
        ],
    )
    def test_explicit_v6_with_unsupported_languages_raises_clear_value_error(
        self, lang, expected_hint
    ):
        engine = RapidOCREngine()
        with pytest.raises(ValueError) as exc_info:
            engine._build_params([lang], RapidOCROptions(ocr_version="PP-OCRv6"))
        msg = str(exc_info.value)
        assert lang in msg
        assert "PP-OCRv6" in msg
        assert expected_hint in msg

        # Explicit v6-only model size also stays on v6 and raises clearly.
        with pytest.raises(ValueError, match=expected_hint):
            engine._build_params([lang], RapidOCROptions(rec_model_type="medium"))

    @pytest.mark.parametrize("lang", ["ru", "ko", "ar", "hi", "uk"])
    def test_detect_only_and_use_rec_false_skip_rec_language_validation(self, lang):
        from natural_pdf.ocr.unified_dispatch import get_engine_cache, run_detection

        engine = RapidOCREngine()
        params = engine._build_params([lang], None, detect_only=True)
        assert "Rec.lang_type" not in params
        assert params["Global.use_rec"] is False
        assert params["Global.use_cls"] is False

        params_no_rec = engine._build_params([lang], RapidOCROptions(use_rec=False))
        assert "Rec.lang_type" not in params_no_rec
        assert params_no_rec["Global.use_rec"] is False

        # Live detect-only via run_detection must not fail on non-v6 rec languages.
        img = Image.new("RGB", (200, 80), color="white")
        get_engine_cache().clear()
        regions = run_detection(image=img, engine_name="rapidocr", languages=[lang])
        assert isinstance(regions, list)

        # Full recognition with explicit PP-OCRv6 must still raise ValueError
        # (and not reuse the detect-only cached engine).
        with pytest.raises(ValueError, match="PP-OCRv5"):
            engine.process_image(
                img,
                languages=[lang],
                detect_only=False,
                options=RapidOCROptions(ocr_version="PP-OCRv6"),
            )

    def test_direct_engine_detect_only_then_recognition_still_validates_language(self):
        img = Image.new("RGB", (160, 60), color="white")
        engine = RapidOCREngine()

        det_regions = engine.process_image(
            img,
            languages=["ko"],
            detect_only=True,
            options=RapidOCROptions(ocr_version="PP-OCRv6"),
        )
        assert isinstance(det_regions, list)

        with pytest.raises(ValueError, match="PP-OCRv5"):
            engine.process_image(
                img,
                languages=["ko"],
                detect_only=False,
                options=RapidOCROptions(ocr_version="PP-OCRv6"),
            )

    def test_vlm_ocr_with_rapidocr_layout_and_cyrillic_language_succeeds(self):
        from natural_pdf import PDF
        from natural_pdf.ocr.unified_dispatch import get_engine_cache

        pdf_path = pathlib.Path(__file__).resolve().parents[1] / "pdfs" / "needs-ocr.pdf"
        if not pdf_path.exists():
            pytest.skip("pdfs/needs-ocr.pdf not present")

        client = _make_json_only_client("sample text")
        get_engine_cache().clear()
        with PDF(str(pdf_path)) as pdf:
            page = pdf.pages[0]
            page.apply_ocr(
                engine="vlm",
                model="test-vlm-model",
                client=client,
                layout="rapidocr",
                languages=["ru"],
                resolution=72,
            )
            assert client.chat.completions.create.called

            # After detect-only rapidocr ran for 'ru', full rapidocr recognition
            # with explicit PP-OCRv6 must still raise ValueError (not hit detect-only cache).
            with pytest.raises(ValueError, match="PP-OCRv5"):
                page.apply_ocr(
                    engine="rapidocr",
                    languages=["ru"],
                    resolution=72,
                    options=RapidOCROptions(ocr_version="PP-OCRv6"),
                )

    @pytest.mark.parametrize(
        ("ocr_version", "lang", "expected_enum_name", "expected_model"),
        [
            ("PP-OCRv5", "ko", "KOREAN", "korean_PP-OCRv5_rec_mobile.onnx"),
            ("PP-OCRv4", "ko", "KOREAN", "korean_PP-OCRv4_rec_mobile.onnx"),
            ("PP-OCRv5", "latin", "LATIN", "latin_PP-OCRv5_rec_mobile.onnx"),
            ("PP-OCRv4", "latin", "LATIN", "latin_PP-OCRv3_rec_mobile.onnx"),
            ("PP-OCRv5", "ru", "CYRILLIC", "cyrillic_PP-OCRv5_rec_mobile.onnx"),
        ],
    )
    def test_v5_and_v4_languages_resolve_to_valid_rapidocr_models(
        self, ocr_version, lang, expected_enum_name, expected_model
    ):
        from rapidocr.utils.typings import LangRec

        engine = RapidOCREngine()
        params = engine._build_params([lang], RapidOCROptions(ocr_version=ocr_version))

        assert params["Rec.lang_type"] is getattr(LangRec, expected_enum_name)
        resolved = _resolve_via_rapidocr_310(params)
        assert resolved["Rec"] == expected_model

    def test_live_ocr_on_needs_ocr_pdf_en_and_latin(self, caplog):
        from natural_pdf import PDF

        pdf_path = pathlib.Path(__file__).resolve().parents[1] / "pdfs" / "needs-ocr.pdf"
        if not pdf_path.exists():
            pytest.skip("pdfs/needs-ocr.pdf not present")

        with PDF(str(pdf_path)) as pdf:
            page = pdf.pages[0]
            with caplog.at_level(logging.WARNING, logger="natural_pdf.ocr.engine_rapidocr"):
                page.apply_ocr(engine="rapidocr", languages=["en"], resolution=150)
            text_en = page.extract_text()
            assert len(text_en.strip()) > 20
            assert "using default (Chinese)" not in caplog.text

            with caplog.at_level(logging.WARNING, logger="natural_pdf.ocr.engine_rapidocr"):
                page.apply_ocr(engine="rapidocr", languages=["latin"], resolution=150)
            text_latin = page.extract_text()
            assert len(text_latin.strip()) > 20
            assert "using default (Chinese)" not in caplog.text
