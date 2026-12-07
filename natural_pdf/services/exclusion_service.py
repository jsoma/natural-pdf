from __future__ import annotations

import logging
import warnings
import weakref
from collections.abc import Iterable as IterableABC
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Sequence, Tuple, cast

if TYPE_CHECKING:  # pragma: no cover
    from natural_pdf.elements.region import Region

from natural_pdf.core.exclusion_mixin import ExclusionEntry, ExclusionSpec
from natural_pdf.elements.base import extract_bbox
from natural_pdf.exceptions import ExclusionError

logger = logging.getLogger(__name__)

# Exclusion callables that have already warned about failing, so a callable that
# fails on many pages warns once instead of once per page.
_WARNED_CALLABLES: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _warn_callable_failed(exclusion_item: Any, label: str, host: Any, exc: Exception) -> None:
    try:
        if exclusion_item in _WARNED_CALLABLES:
            return
        _WARNED_CALLABLES.add(exclusion_item)
    except TypeError:  # not weak-referenceable; warn every time
        pass
    page_number = getattr(host, "number", None)
    where = f"page {page_number}" if page_number is not None else type(host).__name__
    warnings.warn(
        f"Exclusion {label!r} failed on {where} ({type(exc).__name__}: {exc}), so nothing "
        "was excluded there. It is skipped the same way on any other page where it fails; "
        "this warning is shown once. To exclude nothing on a page without raising, "
        "return None from the function.",
        UserWarning,
        stacklevel=2,
    )


def bind_exclusion_entries_to_host(
    host: Any,
    entries: Sequence[ExclusionSpec],
    *,
    eager: bool = False,
) -> List[ExclusionSpec]:
    """Transfer exclusions without changing callable binding semantics.

    A callable exclusion is a read-time rule bound to the host on which it was
    registered.  Derived regions (guide windows today, potentially other views
    later) must therefore either resolve it against that host immediately or
    install a lazy wrapper that still resolves against that host.  Copying the
    callable itself would incorrectly rebind it to the derived region.
    """

    bound: List[ExclusionSpec] = []
    for entry in entries:
        if len(entry) == 2:
            item, label = entry  # type: ignore[misc]
            method = "region"
        else:
            item, label, method = entry  # type: ignore[misc]
        if not callable(item):
            bound.append(entry)
            continue
        if eager:
            resolved = host._evaluate_exclusion_entries([entry], True, False)
            bound.extend((region, label, method) for region in resolved)
            continue

        def resolve_against_host(
            _derived_host: Any,
            *,
            registering_host: Any = host,
            registered_entry: ExclusionSpec = entry,
        ) -> list:
            return registering_host._evaluate_exclusion_entries([registered_entry], True, False)

        bound.append((resolve_against_host, label, method))
    return bound


class ExclusionService:
    """Service that owns exclusion bookkeeping and evaluation."""

    def __init__(self, context):
        self._context = context

    def add_exclusion(
        self,
        host: Any,
        exclusion: Any,
        label: Optional[str] = None,
        method: str = "region",
    ) -> Any:
        from natural_pdf.elements.element_collection import ElementCollection
        from natural_pdf.elements.region import Region

        if method not in {"region", "element"}:
            raise ValueError("Exclusion method must be 'region' or 'element'.")

        if isinstance(exclusion, str):
            finder = getattr(host, "find_all", None)
            if not callable(finder):
                raise TypeError("Host does not support selector-based exclusions.")
            matches = finder(exclusion, apply_exclusions=False)
            self._store_matches(host, matches, label, method)
            return host

        if isinstance(exclusion, ElementCollection):
            self._store_matches(host, exclusion, label, method)
            return host

        if isinstance(exclusion, Region):
            exclusion.label = label
            self._append_exclusion(host, (exclusion, label, method))
            return host

        if callable(exclusion):
            self._append_exclusion(host, (exclusion, label, method))
            return host

        if isinstance(exclusion, (list, tuple)):
            for item in exclusion:
                self.add_exclusion(host, item, label=label, method=method)
            return host

        if method == "element":
            if extract_bbox(exclusion) is None:
                raise TypeError(
                    "Exclusion items must expose a bbox when method='element'. "
                    f"Received: {type(exclusion)!r}"
                )
            self._append_exclusion(host, (exclusion, label, method))
            return host

        region = self._element_to_region(host, exclusion, label)
        if region is None:
            raise TypeError(
                f"Invalid exclusion type: {type(exclusion)}. Must be callable, Region, collection, selector, or expose bbox."
            )
        self._append_exclusion(host, (region, label, method))
        return host

    def evaluate_entries(
        self,
        host: Any,
        entries: Sequence[ExclusionSpec],
        include_callable: bool = True,
        debug: bool = False,
    ) -> List[Any]:
        from natural_pdf.elements.element_collection import ElementCollection
        from natural_pdf.elements.region import Region

        regions: List[Region] = []
        for idx, exclusion_data in enumerate(entries):
            if len(exclusion_data) == 2:
                exclusion_item, label = exclusion_data  # type: ignore[misc]
                method = "region"
            else:
                exclusion_item, label, method = exclusion_data  # type: ignore[misc]

            exclusion_label = label or f"exclusion {idx}"

            if callable(exclusion_item) and include_callable:
                ctx_factory = getattr(host, "without_exclusions", None)
                context_candidate = ctx_factory() if callable(ctx_factory) else None
                if isinstance(context_candidate, AbstractContextManager):
                    context_mgr: AbstractContextManager[Any] = context_candidate
                else:
                    context_mgr = nullcontext()
                try:
                    with context_mgr:
                        result = exclusion_item(host)
                except ExclusionError:
                    raise
                except Exception as exc:
                    logger.debug("Exclusion %r failed: %s", exclusion_label, exc, exc_info=True)
                    _warn_callable_failed(exclusion_item, exclusion_label, host, exc)
                    continue
                normalized = self._normalize_callable_result(host, result, label, debug=debug)
                regions.extend(normalized)
                continue

            if isinstance(exclusion_item, Region):
                regions.append(exclusion_item)
                continue

            if isinstance(exclusion_item, ElementCollection):
                regions.extend(
                    self._elements_to_regions(host, exclusion_item.elements, label, debug)
                )
                continue

            if isinstance(exclusion_item, (list, tuple)):
                regions.extend(self._elements_to_regions(host, exclusion_item, label, debug))
                continue

            if isinstance(exclusion_item, str):
                if method == "element":
                    continue  # handled later when filtering elements
                finder = getattr(host, "find_all", None)
                if not callable(finder):
                    continue
                matches = finder(exclusion_item, apply_exclusions=False)
                regions.extend(self._elements_to_regions(host, matches, label, debug))
                continue

            if (
                not callable(exclusion_item)
                and hasattr(exclusion_item, "bbox")
                and hasattr(exclusion_item, "expand")
            ):
                if method == "element":
                    continue
                try:
                    expanded = exclusion_item.expand()
                except Exception as exc:
                    raise ExclusionError(
                        f"Failed to expand exclusion {exclusion_label!r} from "
                        f"{type(exclusion_item).__name__}: {exc}"
                    ) from exc
                if not isinstance(expanded, Region):
                    raise ExclusionError(
                        f"Exclusion {exclusion_label!r} expanded to unsupported "
                        f"{type(expanded).__name__}; expected Region."
                    )
                expanded.label = label
                regions.append(expanded)
                continue

            region = self._element_to_region(host, exclusion_item, label)
            if region is not None:
                regions.append(region)
                continue

            if not callable(exclusion_item):
                bbox = extract_bbox(exclusion_item)
                if bbox is not None and method != "element":
                    fallback_region = self._region_from_bbox(
                        host,
                        bbox,
                        label,
                        exclusion_item,
                    )
                    if fallback_region is not None:
                        regions.append(fallback_region)

        return regions

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _store_matches(self, host: Any, matches: Any, label: Optional[str], method: str):
        from natural_pdf.elements.element_collection import ElementCollection

        iterable: Iterable[Any]
        if isinstance(matches, ElementCollection):
            iterable = matches.elements
        elif isinstance(matches, IterableABC):
            iterable = matches
        else:
            raise TypeError(f"Exclusion matches must be iterable; received {type(matches)!r}")

        for match in iterable:
            if method == "element":
                if extract_bbox(match) is None:
                    raise TypeError(
                        "Exclusion items must expose a bbox when method='element'. "
                        f"Received: {type(match)!r}"
                    )
                self._append_exclusion(host, (match, label, method))
            else:
                region = self._element_to_region(host, match, label)
                if region is None:
                    raise TypeError(
                        f"Invalid exclusion type: {type(match)}. Must be callable, Region, collection, or expose bbox."
                    )
                self._append_exclusion(host, (region, label, method))

    def _append_exclusion(self, host: Any, data: ExclusionEntry) -> None:
        exclusions = cast(List[ExclusionSpec], getattr(host, "_exclusions", None))
        if exclusions is None:
            exclusions = []
        exclusions.append(data)
        host._exclusions = exclusions
        invalidator = getattr(host, "_invalidate_exclusion_cache", None)
        if callable(invalidator):
            invalidator()

    def _element_to_region(
        self, host: Any, element: Any, label: Optional[str]
    ) -> Optional["Region"]:
        from natural_pdf.elements.region import Region

        converter = getattr(host, "_element_to_region", None)
        if callable(converter):
            candidate = converter(element, label=label)
            if isinstance(candidate, Region):
                return candidate
        bbox = extract_bbox(element)
        if bbox is None:
            return None
        return self._region_from_bbox(host, bbox, label, element)

    def _region_from_bbox(
        self,
        host: Any,
        bbox: Tuple[float, float, float, float],
        label: Optional[str],
        origin: Any = None,
    ) -> Optional["Region"]:
        from natural_pdf.elements.region import Region

        page = getattr(origin, "page", None) or getattr(host, "page", None)
        if page is None and hasattr(host, "width"):
            page = host
        if page is None:
            return None
        region = Region(page, bbox)
        region.label = label
        return region

    def _elements_to_regions(
        self,
        host: Any,
        elements: Any,
        label: Optional[str],
        debug: bool,
    ) -> List["Region"]:
        from natural_pdf.elements.element_collection import ElementCollection

        if isinstance(elements, ElementCollection):
            iterable: Iterable[Any] = elements.elements
        elif isinstance(elements, IterableABC):
            iterable = elements
        else:
            raise TypeError(f"Element source must be iterable, got {type(elements)!r}")

        results: List["Region"] = []
        for index, elem in enumerate(iterable):
            region = self._element_to_region(host, elem, label)
            if region is None:
                raise ExclusionError(
                    "Unable to convert exclusion result item "
                    f"{index} ({type(elem).__name__}) into a Region."
                )
            results.append(region)
        return results

    def _normalize_callable_result(
        self,
        host: Any,
        result: Any,
        label: Optional[str],
        *,
        debug: bool,
    ) -> List["Region"]:
        from natural_pdf.elements.element_collection import ElementCollection
        from natural_pdf.elements.region import Region

        if isinstance(result, Region):
            result.label = label
            return [result]
        if isinstance(result, ElementCollection):
            return self._elements_to_regions(host, result.elements, label, debug)
        if result is None:
            return []

        # A four-coordinate sequence is itself a valid bbox. Try scalar
        # conversion before treating generic iterables as collections.
        region = self._element_to_region(host, result, label)
        if region is not None:
            return [region]
        if isinstance(result, Iterable) and not isinstance(result, (str, bytes)):
            return self._elements_to_regions(host, result, label, debug)
        raise ExclusionError(
            "Exclusion callable returned unsupported non-None value "
            f"of type {type(result).__name__}."
        )
