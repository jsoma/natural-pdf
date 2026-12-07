"""onnxruntime is optional: a plain install must not depend on it."""

import importlib.util
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from natural_pdf.ocr.engine_rapidocr import RapidOCREngine

PYPROJECT = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())


def _names(requirements):
    return {r.split(";")[0].split("<")[0].split(">")[0].split("=")[0].strip() for r in requirements}


def test_onnxruntime_is_not_a_core_dependency():
    assert "onnxruntime" not in _names(PYPROJECT["project"]["dependencies"])


def test_onnxruntime_ships_with_the_ai_extra():
    assert "onnxruntime" in _names(PYPROJECT["project"]["optional-dependencies"]["ai"])


def _hide(monkeypatch, *missing):
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name in missing:
            return None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


rapidocr_installed = pytest.mark.skipif(
    importlib.util.find_spec("rapidocr") is None, reason="rapidocr not installed"
)


@rapidocr_installed
def test_rapidocr_unavailable_without_any_backend(monkeypatch):
    _hide(monkeypatch, "onnxruntime", "openvino")
    assert RapidOCREngine._backend() is None
    assert not RapidOCREngine().is_available()


@rapidocr_installed
def test_rapidocr_runs_on_openvino_when_onnxruntime_is_missing(monkeypatch):
    from rapidocr.utils.typings import EngineType

    real = importlib.util.find_spec
    _hide(monkeypatch, "onnxruntime")
    if real("openvino") is None:
        # Pretend openvino is installed; only parameter building is checked here.
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **k: (
                object()
                if name == "openvino"
                else None if name == "onnxruntime" else real(name, *a, **k)
            ),
        )

    assert RapidOCREngine._backend() == "openvino"
    params = RapidOCREngine()._build_params(["en"], None)
    for stage in ("Det", "Cls", "Rec"):
        assert params[f"{stage}.engine_type"] == EngineType.OPENVINO
    assert not any(key.startswith("EngineConfig.onnxruntime.") for key in params)


@rapidocr_installed
@pytest.mark.skipif(
    importlib.util.find_spec("onnxruntime") is None, reason="onnxruntime not installed"
)
def test_rapidocr_prefers_onnxruntime():
    assert RapidOCREngine._backend() == "onnxruntime"
    params = RapidOCREngine()._build_params(["en"], None)
    assert "Det.engine_type" not in params
    assert any(key.startswith("EngineConfig.onnxruntime.") for key in params)


# --- Checkbox model without onnxruntime -------------------------------------


@pytest.fixture(scope="module")
def checkbox_model_path():
    from natural_pdf.checkbox.checkbox_options import DefaultCheckboxOptions
    from natural_pdf.checkbox.onnx_engine import OnnxCheckboxDetector

    path = OnnxCheckboxDetector()._resolve_model_path(DefaultCheckboxOptions())
    if path is None:
        pytest.skip("checkbox model could not be downloaded")
    return path


def _page_tensor():
    import numpy as np

    from natural_pdf import PDF

    pdf = PDF("pdfs/01-practice.pdf")
    try:
        img = pdf.pages[0].render(resolution=72).convert("RGB").resize((1024, 1024))
    finally:
        pdf.close()
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def test_numpy_runner_rejects_unsupported_ops():
    from natural_pdf.checkbox.numpy_onnx import Model

    with pytest.raises(NotImplementedError, match="LSTM"):
        Model([("LSTM", ["x"], ["y"], {})], {}, ["x"], ["y"])


@pytest.mark.skipif(importlib.util.find_spec("onnxruntime") is None, reason="needs onnxruntime")
def test_numpy_runner_matches_onnxruntime(checkbox_model_path):
    import numpy as np
    import onnxruntime as ort

    from natural_pdf.checkbox.numpy_onnx import NumpySession

    x = _page_tensor()
    ref_session = ort.InferenceSession(checkbox_model_path, providers=["CPUExecutionProvider"])
    session = NumpySession(checkbox_model_path)

    assert session.get_inputs()[0].name == ref_session.get_inputs()[0].name
    assert session.get_inputs()[0].shape == ref_session.get_inputs()[0].shape
    assert (
        session.get_modelmeta().custom_metadata_map
        == ref_session.get_modelmeta().custom_metadata_map
    )

    name = ref_session.get_inputs()[0].name
    (ref,) = ref_session.run(None, {name: x})
    (out,) = session.run(None, {name: x})
    assert out.shape == ref.shape
    scores, ref_scores = out[0, 4:], ref[0, 4:]
    assert np.abs(scores - ref_scores).max() < 1e-4
    assert set(np.where(scores.max(0) > 0.25)[0]) == set(np.where(ref_scores.max(0) > 0.25)[0])


def test_checkbox_model_runs_without_onnxruntime(monkeypatch, checkbox_model_path):
    from natural_pdf import PDF
    from natural_pdf.checkbox.checkbox_options import DefaultCheckboxOptions
    from natural_pdf.checkbox.default_detector import DefaultCheckboxDetector
    from natural_pdf.checkbox.numpy_onnx import NumpySession

    pdf = PDF("pdfs/01-practice.pdf")
    try:
        image = pdf.pages[0].render(resolution=72)
    finally:
        pdf.close()

    _hide(monkeypatch, "onnxruntime")
    detector = DefaultCheckboxDetector()
    assert detector.is_available()
    detections = detector.detect(image, DefaultCheckboxOptions())

    assert isinstance(detector._session_cache[checkbox_model_path], NumpySession)
    assert len(detections) == 7
    assert sum(1 for d in detections if d.get("is_checked")) == 3


def test_numpy_runner_refuses_unverified_models(monkeypatch, tmp_path, checkbox_model_path):
    import shutil

    from natural_pdf.checkbox.onnx_engine import OnnxCheckboxDetector

    _hide(monkeypatch, "onnxruntime")
    # A valid ONNX file that is not the verified checkbox model: one changed byte.
    other = tmp_path / "other.onnx"
    shutil.copyfile(checkbox_model_path, other)
    data = bytearray(other.read_bytes())
    data[-1] ^= 1
    other.write_bytes(bytes(data))

    with pytest.raises(RuntimeError, match="pip install onnxruntime"):
        OnnxCheckboxDetector()._get_session(str(other))


def test_verified_digest_is_the_default_model(checkbox_model_path):
    from natural_pdf.checkbox.numpy_onnx import NUMPY_VERIFIED_SHA256, file_sha256

    assert file_sha256(checkbox_model_path) in NUMPY_VERIFIED_SHA256
