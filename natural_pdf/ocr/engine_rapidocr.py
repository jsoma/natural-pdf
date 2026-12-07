# ocr_engine_rapidocr.py
"""RapidOCR engine implementation (RapidOCR >= 3.10).

RapidOCR runs PaddleOCR models via ONNX Runtime without requiring
PaddlePaddle.
"""

import importlib.util
import logging
import os
from typing import Any, Dict, List, Optional, Union

from PIL import Image

logger = logging.getLogger(__name__)

from .engine import OCREngine, TextRegion
from .ocr_options import BaseOCROptions, RapidOCROptions


class RapidOCREngine(OCREngine):
    """RapidOCR engine implementation.

    RapidOCR provides PaddleOCR models via ONNX Runtime, offering:
    - Cross-platform inference without requiring PaddlePaddle
    - PP-OCRv6 (default in RapidOCR 3.10) with tiny/small/medium model sizes
    - PP-OCRv5 and PP-OCRv4 mobile/server models for additional scripts
    """

    def __init__(self):
        super().__init__()
        self._engine: Optional[Any] = None
        self._rec_initialized: bool = False
        self._pending_detect_only: bool = False

    # Inference backends RapidOCR can run on, in order of preference.
    _BACKENDS = ("onnxruntime", "openvino")

    @classmethod
    def _backend(cls) -> Optional[str]:
        """Return the first installed RapidOCR inference backend, or None."""
        for name in cls._BACKENDS:
            if importlib.util.find_spec(name) is not None:
                return name
        return None

    def is_available(self) -> bool:
        """Check that rapidocr and a backend it can run on are installed."""
        return importlib.util.find_spec("rapidocr") is not None and self._backend() is not None

    # Map non-canonical language codes/names to RapidOCR canonical language keys.
    # Canonical keys (e.g. "en", "ch", "fr", "la", "latin") pass through as-is.
    _LANG_MAP: Dict[str, str] = {
        "eng": "en",
        "english": "en",
        "zh": "ch",
        "zh-cn": "ch",
        "zh_cn": "ch",
        "zh-hans": "ch",
        "chinese": "ch",
        "zh-tw": "chinese_cht",
        "zh_tw": "chinese_cht",
        "zh-hant": "chinese_cht",
        "ja": "japan",
        "jp": "japan",
        "jpn": "japan",
        "japanese": "japan",
        "ko": "korean",
        "kor": "korean",
        "ar": "arabic",
        "ara": "arabic",
        "tha": "th",
        "thai": "th",
        "tam": "ta",
        "tamil": "ta",
        "tel": "te",
        "telugu": "te",
        "georgian": "ka",
        "ell": "el",
        "greek": "el",
        "ru": "cyrillic",
        "rus": "cyrillic",
        "russian": "cyrillic",
        "uk": "cyrillic",
        "ukrainian": "cyrillic",
        "bg": "cyrillic",
        "bulgarian": "cyrillic",
        "be": "cyrillic",
        "belarusian": "cyrillic",
        "hi": "devanagari",
        "hin": "devanagari",
        "hindi": "devanagari",
        "mr": "devanagari",
        "marathi": "devanagari",
        "ne": "devanagari",
        "nepali": "devanagari",
        "fra": "fr",
        "fre": "fr",
        "french": "fr",
        "deu": "de",
        "ger": "de",
        "german": "de",
        "spa": "es",
        "spanish": "es",
        "ita": "it",
        "italian": "it",
        "por": "pt",
        "portuguese": "pt",
        "nld": "nl",
        "dut": "nl",
        "dutch": "nl",
        "pol": "pl",
        "polish": "pl",
        "vie": "vi",
        "vietnamese": "vi",
        "tur": "tr",
        "turkish": "tr",
        "swe": "sv",
        "swedish": "sv",
        "dan": "da",
        "danish": "da",
        "nor": "no",
        "norwegian": "no",
        "fin": "fi",
        "finnish": "fi",
        "ces": "cs",
        "cze": "cs",
        "czech": "cs",
        "hun": "hu",
        "hungarian": "hu",
        "ron": "ro",
        "rum": "ro",
        "romanian": "ro",
        "ind": "id",
        "indonesian": "id",
        "msa": "ms",
        "may": "ms",
        "malay": "ms",
    }

    @staticmethod
    def _resolve_ocr_version(raw: Any, ocr_version_enum: Any) -> Any:
        if raw is None:
            return ocr_version_enum.PPOCRV6
        if isinstance(raw, ocr_version_enum):
            return raw
        if isinstance(raw, str):
            key = raw.strip().lower().replace("_", "-").replace("pp-ocr", "").replace("ppocr", "")
            by_key = {
                "v6": ocr_version_enum.PPOCRV6,
                "v5": ocr_version_enum.PPOCRV5,
                "v4": ocr_version_enum.PPOCRV4,
            }
            if key in by_key:
                return by_key[key]
        raise ValueError(
            f"Unsupported RapidOCR ocr_version={raw!r}. "
            "Supported values: 'PP-OCRv6', 'PP-OCRv5', 'PP-OCRv4'."
        )

    def _parse_model_type(
        self,
        raw: Any,
        field_name: str,
        model_type_enum: Any,
    ) -> Any:
        if raw is None:
            return None
        if isinstance(raw, model_type_enum):
            return raw
        if isinstance(raw, str):
            try:
                return model_type_enum(raw.strip().lower())
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported RapidOCR {field_name}={raw!r}. "
                    "Expected one of 'tiny', 'small', 'medium', 'mobile', 'server'."
                ) from exc
        raise ValueError(
            f"Unsupported RapidOCR {field_name}={raw!r}. "
            "Expected a string or rapidocr.ModelType enum."
        )

    def _resolve_model_type_for_version(
        self,
        mt: Any,
        ocr_version: Any,
        field_name: str,
        model_type_enum: Any,
        ocr_version_enum: Any,
    ) -> Any:
        is_v6 = ocr_version == ocr_version_enum.PPOCRV6
        if mt is None:
            return model_type_enum.SMALL if is_v6 else model_type_enum.MOBILE

        if is_v6:
            v6_aliases = {
                model_type_enum.MOBILE: model_type_enum.SMALL,
                model_type_enum.SERVER: model_type_enum.MEDIUM,
            }
            if mt in v6_aliases:
                return v6_aliases[mt]
            return mt

        legacy_sizes = (model_type_enum.MOBILE, model_type_enum.SERVER)
        if mt not in legacy_sizes:
            raise ValueError(
                f"RapidOCR {field_name}={mt.value!r} is only supported with PP-OCRv6; "
                f"{ocr_version.value} supports 'mobile' and 'server'."
            )
        return mt

    def _canonical_lang_for_version(
        self,
        raw_lang: str,
        ocr_version: Any,
        rec_model_type: Any,
        ocr_version_enum: Any,
        task_type_enum: Any,
        list_supported_langs: Any,
    ) -> tuple[str, set[str]]:
        lang_key = raw_lang.lower().strip()
        canonical = self._LANG_MAP.get(lang_key, lang_key)
        supported = set(list_supported_langs(task_type_enum.REC, ocr_version, rec_model_type))

        if ocr_version == ocr_version_enum.PPOCRV6:
            if canonical == "latin":
                canonical = "la"
        elif canonical == "la":
            canonical = "latin"
        elif canonical not in supported:
            v6_latin = set(list_supported_langs(task_type_enum.REC, ocr_version_enum.PPOCRV6)) - {
                "ch",
                "chinese_cht",
                "en",
                "japan",
            }
            if canonical in v6_latin:
                canonical = "latin"
        return canonical, supported

    def _resolve_rec_language(
        self,
        raw_lang: str,
        ocr_version: Any,
        rec_model_type: Any,
        lang_rec_enum: Any,
        ocr_version_enum: Any,
        task_type_enum: Any,
        list_supported_langs: Any,
    ) -> Union[Any, str]:
        lang_key = raw_lang.lower().strip()
        canonical, supported = self._canonical_lang_for_version(
            raw_lang,
            ocr_version,
            rec_model_type,
            ocr_version_enum,
            task_type_enum,
            list_supported_langs,
        )

        if canonical in supported:
            try:
                return lang_rec_enum(canonical)
            except ValueError:
                return canonical

        alt_versions = [
            ver.value
            for ver in (
                ocr_version_enum.PPOCRV6,
                ocr_version_enum.PPOCRV5,
                ocr_version_enum.PPOCRV4,
            )
            if ver != ocr_version
            and self._canonical_lang_for_version(
                raw_lang,
                ver,
                None,
                ocr_version_enum,
                task_type_enum,
                list_supported_langs,
            )[0]
            in set(list_supported_langs(task_type_enum.REC, ver))
        ]
        lang_desc = f"{raw_lang!r}" if canonical == lang_key else f"{raw_lang!r} ({canonical!r})"
        if rec_model_type.value == "server":
            hint = (
                " Only 'ch' has a 'server' recognition model on PP-OCRv5/PP-OCRv4; "
                "use rec_model_type='mobile' (PP-OCRv5) or rec_model_type='medium' (PP-OCRv6)."
            )
        elif alt_versions:
            vers_str = ", ".join(repr(v) for v in alt_versions)
            hint = (
                f" To use this language, pass options=RapidOCROptions("
                f"ocr_version={alt_versions[0]!r}) (supported by {vers_str})."
            )
        else:
            hint = (
                " Pass a language code supported by PP-OCRv6 (e.g. 'en', 'ch', 'fr', 'de', 'ja') "
                "or select ocr_version='PP-OCRv5' / 'PP-OCRv4' for additional scripts."
            )

        raise ValueError(
            f"RapidOCR {ocr_version.value} ({rec_model_type.value}) does not include a "
            f"recognition model for language {lang_desc}.{hint}"
        )

    @staticmethod
    def _default_onnxruntime_params(options: Optional[BaseOCROptions]) -> Dict[str, Any]:
        """Build default ONNX Runtime CPU session parameters, honoring explicit overrides."""
        default_intra = min(4, max(1, (os.cpu_count() or 2) // 2))
        ort_params: Dict[str, Any] = {
            "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,
            "EngineConfig.onnxruntime.intra_op_num_threads": default_intra,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
        if options is None:
            return ort_params

        short_to_full = {
            "enable_cpu_mem_arena": "EngineConfig.onnxruntime.enable_cpu_mem_arena",
            "intra_op_num_threads": "EngineConfig.onnxruntime.intra_op_num_threads",
            "inter_op_num_threads": "EngineConfig.onnxruntime.inter_op_num_threads",
        }

        for short_key, full_key in short_to_full.items():
            value = getattr(options, short_key, None)
            if value is not None:
                ort_params[full_key] = value

        extra_args = getattr(options, "extra_args", None)
        if isinstance(extra_args, dict):
            nested_params = extra_args.get("params")
            if isinstance(nested_params, dict):
                for key, value in nested_params.items():
                    if (
                        isinstance(key, str)
                        and key.startswith("EngineConfig.onnxruntime.")
                        and value is not None
                    ):
                        ort_params[key] = value
            for short_key, full_key in short_to_full.items():
                if short_key in extra_args and extra_args[short_key] is not None:
                    ort_params[full_key] = extra_args[short_key]
            for key, value in extra_args.items():
                if (
                    isinstance(key, str)
                    and key.startswith("EngineConfig.onnxruntime.")
                    and value is not None
                ):
                    ort_params[key] = value

        return ort_params

    def _build_params(
        self,
        languages: List[str],
        options: Optional[BaseOCROptions],
        *,
        detect_only: bool = False,
    ) -> Dict[str, Any]:
        """Build validated RapidOCR >= 3.10 dot-notation constructor parameters."""
        from rapidocr.utils.model_resolver import list_supported_langs
        from rapidocr.utils.typings import LangRec, ModelType, OCRVersion, TaskType

        rapid_opts = options if isinstance(options, RapidOCROptions) else None
        raw_version = rapid_opts.ocr_version if rapid_opts else None
        raw_det = rapid_opts.det_model_type if rapid_opts else None
        raw_rec = rapid_opts.rec_model_type if rapid_opts else None
        will_recognize = (not detect_only) and (rapid_opts is None or rapid_opts.use_rec)

        req_det = self._parse_model_type(raw_det, "det_model_type", ModelType)
        req_rec = (
            self._parse_model_type(raw_rec, "rec_model_type", ModelType) if will_recognize else None
        )

        v6_only_sizes = (ModelType.TINY, ModelType.SMALL, ModelType.MEDIUM)
        has_v6_only_size = any(mt in v6_only_sizes for mt in (req_det, req_rec) if mt is not None)

        if raw_version is not None:
            ocr_version = self._resolve_ocr_version(raw_version, OCRVersion)
        else:
            ocr_version = OCRVersion.PPOCRV6
            if will_recognize and languages and not has_v6_only_size:
                v6_rec_mt = self._resolve_model_type_for_version(
                    req_rec, OCRVersion.PPOCRV6, "rec_model_type", ModelType, OCRVersion
                )
                v6_canon, v6_supported = self._canonical_lang_for_version(
                    languages[0],
                    OCRVersion.PPOCRV6,
                    v6_rec_mt,
                    OCRVersion,
                    TaskType,
                    list_supported_langs,
                )
                if v6_canon not in v6_supported:
                    for fallback_ver in (OCRVersion.PPOCRV5, OCRVersion.PPOCRV4):
                        cand_rec_mt = req_rec or ModelType.MOBILE
                        fb_canon, fb_supported = self._canonical_lang_for_version(
                            languages[0],
                            fallback_ver,
                            cand_rec_mt,
                            OCRVersion,
                            TaskType,
                            list_supported_langs,
                        )
                        if fb_canon in fb_supported:
                            ocr_version = fallback_ver
                            self.logger.info(
                                "RapidOCR PP-OCRv6 does not include recognition for %r; "
                                "switching to %s (%s).",
                                languages[0],
                                fallback_ver.value,
                                cand_rec_mt.value,
                            )
                            break

        det_mt = self._resolve_model_type_for_version(
            req_det, ocr_version, "det_model_type", ModelType, OCRVersion
        )

        backend = self._backend()
        if backend is None or backend == "onnxruntime":
            params: Dict[str, Any] = self._default_onnxruntime_params(options)
        else:
            from rapidocr.utils.typings import EngineType

            engine_type = EngineType(backend)
            params = {f"{stage}.engine_type": engine_type for stage in ("Det", "Cls", "Rec")}
        if raw_version is not None or ocr_version != OCRVersion.PPOCRV6:
            params["Det.ocr_version"] = ocr_version
        if raw_det is not None or ocr_version != OCRVersion.PPOCRV6:
            params["Det.model_type"] = det_mt

        if not will_recognize:
            params["Global.use_cls"] = False
            params["Global.use_rec"] = False
            return params

        rec_mt = self._resolve_model_type_for_version(
            req_rec, ocr_version, "rec_model_type", ModelType, OCRVersion
        )
        if raw_version is not None or ocr_version != OCRVersion.PPOCRV6:
            params["Rec.ocr_version"] = ocr_version
        if raw_rec is not None or ocr_version != OCRVersion.PPOCRV6:
            params["Rec.model_type"] = rec_mt

        if languages:
            lang_val = self._resolve_rec_language(
                languages[0],
                ocr_version,
                rec_mt,
                LangRec,
                OCRVersion,
                TaskType,
                list_supported_langs,
            )
            params["Rec.lang_type"] = lang_val
            self.logger.info(
                "RapidOCR using rec language: %s (%s/%s)",
                lang_val.value if hasattr(lang_val, "value") else lang_val,
                ocr_version.value,
                rec_mt.value,
            )

        return params

    def process_image(
        self,
        images: Union[Image.Image, List[Image.Image]],
        languages: Optional[List[str]] = None,
        min_confidence: Optional[float] = None,
        device: Optional[str] = None,
        detect_only: bool = False,
        options: Optional[BaseOCROptions] = None,
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        will_recognize = (not detect_only) and (
            not isinstance(options, RapidOCROptions) or options.use_rec
        )
        if self._initialized and will_recognize and not self._rec_initialized:
            self._initialized = False
        self._pending_detect_only = detect_only
        try:
            return super().process_image(
                images,
                languages=languages,
                min_confidence=min_confidence,
                device=device,
                detect_only=detect_only,
                options=options,
            )
        finally:
            self._pending_detect_only = False

    def _initialize_model(
        self,
        languages: List[str],
        device: str,
        options: Optional[BaseOCROptions],
        *,
        detect_only: bool = False,
    ):
        """Initialize RapidOCR engine."""
        if device not in ("cpu",):
            self.logger.info(f"RapidOCR is ONNX-based and runs on CPU; ignoring device={device!r}")

        if not self.is_available():
            raise ImportError("RapidOCR library is not installed or available.")

        from rapidocr import RapidOCR

        self.logger.info("Initializing RapidOCR engine...")

        if options and isinstance(options, RapidOCROptions) and options.config_path:
            self._engine = RapidOCR(config_path=options.config_path)
            self._rec_initialized = True
            self.logger.info("RapidOCR initialized with custom config: %s", options.config_path)
            return

        effective_detect_only = detect_only or self._pending_detect_only
        will_recognize = (not effective_detect_only) and (
            not isinstance(options, RapidOCROptions) or options.use_rec
        )
        params = self._build_params(languages, options, detect_only=effective_detect_only)
        self._engine = RapidOCR(params=params) if params else RapidOCR()
        self._rec_initialized = will_recognize

        self.logger.info("RapidOCR engine initialized successfully.")

    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """RapidOCR accepts PIL images directly."""
        return image

    def _process_single_image(
        self, image: Any, detect_only: bool, options: Optional[BaseOCROptions]
    ) -> Any:
        """Process a single image with RapidOCR."""
        if self._engine is None:
            raise RuntimeError("RapidOCR engine is not initialized.")

        if not isinstance(image, Image.Image):
            raise TypeError("RapidOCREngine expects PIL images after preprocessing")

        # Determine engine settings
        use_det = True
        use_cls = not detect_only
        use_rec = not detect_only
        call_kwargs = {}

        if options and isinstance(options, RapidOCROptions):
            use_det = options.use_det
            if not detect_only:
                use_cls = options.use_cls
                use_rec = options.use_rec
            if options.return_word_box:
                call_kwargs["return_word_box"] = True
            if options.return_single_char_box:
                call_kwargs["return_single_char_box"] = True
            if options.text_score is not None:
                call_kwargs["text_score"] = options.text_score
            if options.box_thresh is not None:
                call_kwargs["box_thresh"] = options.box_thresh
            if options.unclip_ratio is not None:
                call_kwargs["unclip_ratio"] = options.unclip_ratio

        # RapidOCR accepts PIL images directly
        result = self._engine(
            image,
            use_det=use_det,
            use_cls=use_cls,
            use_rec=use_rec,
            **call_kwargs,
        )

        return result

    def _standardize_results(
        self, raw_results: Any, min_confidence: float, detect_only: bool, **kwargs
    ) -> List[TextRegion]:
        """Convert RapidOCR results to standardized TextRegion objects.

        RapidOCR returns a RapidOCROutput dataclass with:
        - .boxes: shape (N, 4, 2) polygon coordinates (numpy array)
        - .txts: tuple of recognized text strings
        - .scores: tuple of confidence scores
        """
        regions: List[TextRegion] = []

        if raw_results is None:
            return regions

        # RapidOCR returns a dataclass-like object with boxes, txts, scores
        boxes = getattr(raw_results, "boxes", None)
        txts = getattr(raw_results, "txts", None)
        scores = getattr(raw_results, "scores", None)

        if boxes is None:
            return regions

        for i, box in enumerate(boxes):
            # Get text and score for this detection
            text = txts[i] if txts and i < len(txts) else ""
            score = float(scores[i]) if scores and i < len(scores) else 0.0

            # Skip low confidence results (unless detect_only)
            if not detect_only and score < min_confidence:
                continue

            # Convert polygon to bbox using TextRegion.from_polygon
            # box is typically shape (4, 2) - four corner points
            try:
                polygon = box.tolist() if hasattr(box, "tolist") else list(box)
                region = TextRegion.from_polygon(polygon, text, score)
                regions.append(region)
            except (ValueError, TypeError, AttributeError) as e:
                self.logger.warning(f"Failed to process box {i}: {e}")
                continue

        return regions
