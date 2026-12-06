"""Character loading/enrichment helpers used by ElementManager."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence, Tuple

from natural_pdf.text.font_style import (
    STYLE_EXTRA_KEYS,
    detect_bold_style,
    detect_italic_style,
    detect_style_from_fontname,
)

logger = logging.getLogger(__name__)


class ElementLoader:
    """Prepare native pdfplumber character dictionaries for downstream services."""

    _REQUIRED_KEYS = ("x0", "top", "x1", "bottom", "text")

    def __init__(self, *, page_number: int) -> None:
        self._page_number = page_number

    def prepare_native_chars(self, native_chars: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return augmented copies of the provided native character dictionaries."""
        if not native_chars:
            logger.debug("Page %s: Prepared 0 native char dicts.", self._page_number)
            return []

        prepared: List[Dict[str, Any]] = []
        append = prepared.append
        extra_keys = STYLE_EXTRA_KEYS
        style_cache: Dict[str, Tuple[bool, bool]] = {}

        for char_dict in native_chars:
            if (
                "x0" not in char_dict
                or "top" not in char_dict
                or "x1" not in char_dict
                or "bottom" not in char_dict
                or "text" not in char_dict
            ):
                missing_keys = [key for key in self._REQUIRED_KEYS if key not in char_dict]
                raise KeyError(
                    f"Page {self._page_number}: native char dict missing keys {missing_keys}: {char_dict}"
                )

            augmented = char_dict.copy()

            if augmented.keys().isdisjoint(extra_keys):
                raw_fontname = augmented.get("fontname")
                if isinstance(raw_fontname, str):
                    style = style_cache.get(raw_fontname)
                    if style is None:
                        style = detect_style_from_fontname(raw_fontname)
                        style_cache[raw_fontname] = style
                    is_bold, is_italic = style
                elif raw_fontname is None:
                    is_bold = False
                    is_italic = False
                else:
                    is_bold = detect_bold_style(augmented)
                    is_italic = detect_italic_style(augmented)
            else:
                is_bold = detect_bold_style(augmented)
                is_italic = detect_italic_style(augmented)

            augmented["bold"] = is_bold
            augmented["italic"] = is_italic
            if not augmented.get("source"):
                augmented["source"] = "native"

            # Ensure required defaults exist for downstream grouping
            if "upright" not in augmented:
                augmented["upright"] = True
            if "fontname" not in augmented:
                augmented["fontname"] = "Unknown"
            if "size" not in augmented:
                augmented["size"] = 0
            if "highlight_color" not in augmented:
                augmented["highlight_color"] = None
            if "strike" not in augmented:
                augmented["strike"] = False
            if "underline" not in augmented:
                augmented["underline"] = False
            if "highlight" not in augmented:
                augmented["highlight"] = False

            append(augmented)

        logger.debug(
            "Page %s: Prepared %d native char dicts.",
            self._page_number,
            len(prepared),
        )
        return prepared


__all__ = ["ElementLoader"]
