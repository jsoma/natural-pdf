import contextlib
import copy
import logging
import math
import os
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from pathlib import Path
from types import MethodType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
    cast,
)

from PIL import Image

from natural_pdf.classification.accessors import ClassificationResultAccessorMixin
from natural_pdf.elements.base import extract_bbox, reading_order_key
from natural_pdf.elements.element_collection import ElementCollection
from natural_pdf.elements.region import Region
from natural_pdf.selectors.host_mixin import SelectorHostMixin
from natural_pdf.tables.result import TableResult

if TYPE_CHECKING:
    from pdfplumber.page import Page as PdfPlumberPage

    from natural_pdf.core.highlighting_service import HighlightContext, HighlightingService
    from natural_pdf.core.pdf import PDF
    from natural_pdf.elements.base import Element
    from natural_pdf.extraction.anchored_rows import AnchoredRow
    from natural_pdf.extraction.result import StructuredDataResult
else:  # pragma: no cover - runtime typing helper
    PdfPlumberPage = Any  # type: ignore[assignment]

# # New Imports

# # Deskew Imports (Conditional)

from natural_pdf.analyzers.layout.layout_analyzer import LayoutAnalyzer
from natural_pdf.analyzers.text_options import TextStyleOptions
from natural_pdf.analyzers.text_structure import TextStyleAnalyzer
from natural_pdf.core.context import PDFContext

# Add new import
from natural_pdf.core.crop_utils import resolve_crop_bbox
from natural_pdf.core.element_manager import ClosedPDFError, ElementManager
from natural_pdf.core.exclusion_mixin import (
    ExclusionList,
    as_exclusion_list,
    exclusion_list_version,
)
from natural_pdf.core.interfaces import Bounds, SupportsSections
from natural_pdf.core.mixins import SinglePageContextMixin
from natural_pdf.core.ocr_contracts import OCRRequest
from natural_pdf.core.ocr_mixin import OCRDirectTargetMixin
from natural_pdf.core.page_frame import PageFrame, visible_plumber_page
from natural_pdf.core.render_spec import RenderSpec, Visualizable, add_explicit_highlights_to_spec
from natural_pdf.core.selector_utils import execute_parsed_selector
from natural_pdf.deskew import run_deskew_apply, run_deskew_detect
from natural_pdf.elements.base import Element  # Import base element
from natural_pdf.ocr.replacement import OCRReplaceMode, normalize_ocr_replace_mode
from natural_pdf.services.base import ServiceHostMixin, resolve_service
from natural_pdf.text.contracts import ExtractedText, TextLayoutOptions
from natural_pdf.text.facades import SpatialTextMixin

# # Import new utils
from natural_pdf.text.operations import apply_bidi_processing
from natural_pdf.text.operations import normalize_whitespace as _normalize_whitespace
from natural_pdf.text.pipeline import extract_spatial_text

# Viewer widget support is lazy-loaded to avoid importing ipywidgets/IPython at startup

# End Deskew Imports

logger = logging.getLogger(__name__)


class _RegionRegistryView(Mapping[str, Any]):
    """Read-only compatibility view over the ElementManager Region repository.

    ``Page._regions`` historically owned separate ``detected`` and ``named``
    containers. Keeping those mutable containers synchronized with selector
    storage caused duplicate and resurrected Regions. Private callers that
    still inspect ``_regions`` receive fresh snapshots here; all mutations must
    go through ``Page.add_region`` / ``Page.remove_regions``.
    """

    _KEYS = ("detected", "named")

    def __init__(self, page: "Page") -> None:
        self._page = page

    def __getitem__(self, key: str) -> Any:
        manager = getattr(self._page, "_element_mgr", None)
        if manager is None:
            if key == "named":
                return {}
            if key == "detected":
                return []
            raise KeyError(key)
        if key == "named":
            return manager.named_regions()
        if key == "detected":
            # The old list actually contained every unnamed registered Region,
            # including checkbox, form-cell, manual, and OCR table regions.
            return manager.unnamed_regions()
        raise KeyError(key)

    def __iter__(self):
        return iter(self._KEYS)

    def __len__(self) -> int:
        return len(self._KEYS)


def _active_exclusion_memo(page: Any) -> Optional[Dict[Tuple[Any, ...], Tuple[Any, ...]]]:
    """Return the memo of the enclosing ``_exclusion_evaluation_scope``, if any."""

    scope = vars(page).get("_exclusion_scope_var") if hasattr(page, "__dict__") else None
    if not isinstance(scope, ContextVar):
        return None
    memo = scope.get()
    return memo if isinstance(memo, dict) else None


class _ExclusionRegionIndex:
    """Row buckets of rectangular exclusion regions for center-in-region checks.

    ``Region._is_element_in_region`` is true only when the element's center
    lies inside the region. For a plain rectangular ``Region`` that requires
    ``x0 <= cx <= x1`` and ``top <= cy <= bottom``, so regions failing that
    test are skipped. Polygon regions, subclasses, and regions with
    non-finite or very tall bounds are always checked. Candidates keep their
    original order.
    """

    _ROW_HEIGHT = 8.0
    _MAX_ROWS = 2048

    def __init__(self, regions: Sequence[Any]) -> None:
        self._regions = list(regions)
        self._always: List[int] = []
        self._rects: Dict[int, Tuple[float, float, float, float]] = {}
        self._rows: Dict[int, List[int]] = {}
        height = self._ROW_HEIGHT
        for order, region in enumerate(self._regions):
            rect = None
            first = last = 0
            if type(region) is Region and not region.has_polygon:
                try:
                    # float() rounds Decimal/int bounds to the nearest float.
                    # Rounding is monotone, so for a float center c,
                    # bound <= c implies float(bound) <= c: no true candidate
                    # is dropped, and the exact predicate still decides.
                    bounds = (region.x0, region.top, region.x1, region.bottom)
                    converted = tuple(float(v) for v in bounds)
                    if all(math.isfinite(v) for v in converted):
                        first = math.floor(converted[1] / height)
                        last = math.floor(converted[3] / height)
                        rect = converted
                except (TypeError, ValueError, AttributeError, ArithmeticError):
                    rect = None
            if rect is None:
                self._always.append(order)
                continue
            if last - first > self._MAX_ROWS:
                self._always.append(order)
                continue
            self._rects[order] = rect
            for row in range(first, last + 1):
                self._rows.setdefault(row, []).append(order)

    def candidates(self, element: Any) -> List[Any]:
        regions = self._regions
        if not self._rects:
            return regions
        try:
            cx = (element.x0 + element.x1) / 2.0
            cy = (element.top + element.bottom) / 2.0
            usable = type(cx) is float and type(cy) is float
            usable = usable and math.isfinite(cx) and math.isfinite(cy)
        except Exception:
            return regions
        if not usable:
            # The rounding argument above needs float centers.
            return regions
        rects = self._rects
        bucket = [
            order
            for order in self._rows.get(math.floor(cy / self._ROW_HEIGHT), ())
            if rects[order][0] <= cx <= rects[order][2] and rects[order][1] <= cy <= rects[order][3]
        ]
        if self._always:
            orders = sorted(bucket + self._always) if bucket else self._always
        else:
            orders = bucket
        return [regions[order] for order in orders]


class Page(
    ClassificationResultAccessorMixin,
    OCRDirectTargetMixin,
    SpatialTextMixin,
    ServiceHostMixin,
    SelectorHostMixin,
    SinglePageContextMixin,
    SupportsSections,
    Visualizable,
):
    """Enhanced Page wrapper built on top of pdfplumber.Page.

    This class provides a fluent interface for working with PDF pages,
    with improved selection, navigation, extraction, and question-answering capabilities.
    It integrates multiple analysis capabilities through mixins and provides spatial
    navigation with CSS-like selectors.

    The Page class serves as the primary interface for document analysis, offering:
    - Element selection and spatial navigation
    - OCR and layout analysis integration
    - Table detection and extraction
    - AI-powered classification and data extraction
    - Visual debugging with highlighting and cropping
    - Text style analysis and structure detection

    Attributes:
        index: Zero-based index of this page in the PDF.
        number: One-based page number (index + 1).
        width: Page width in points.
        height: Page height in points.
        bbox: Bounding box tuple (x0, top, x1, bottom) of the page.
        chars: Collection of character elements on the page.
        words: Collection of word elements on the page.
        lines: Collection of line elements on the page.
        rects: Collection of rectangle elements on the page.
        images: Collection of image elements on the page.
        metadata: Dictionary for storing analysis results and custom data.

    Example:
        Basic usage:
        ```python
        pdf = npdf.PDF("document.pdf")
        page = pdf.pages[0]

        # Find elements with CSS-like selectors
        headers = page.find_all('text[size>12]:bold')
        summaries = page.find('text:contains("Summary")')

        # Spatial navigation
        content_below = summaries.below(until='text[size>12]:bold')

        # Table extraction
        tables = page.extract_table()
        ```

        Advanced usage:
        ```python
        # Apply OCR if needed
        page.apply_ocr(engine='rapidocr', resolution=300)

        # Layout analysis
        page.analyze_layout(engine='yolo')

        # AI-powered extraction
        data = page.extract_structured_data(MySchema)

        # Visual debugging
        page.find('text:contains("Important")').show()
        ```
    """

    def __init__(
        self,
        page: "PdfPlumberPage",
        parent: "PDF",
        index: int,
        font_attrs=None,
        load_text: bool = True,
        context: Optional[PDFContext] = None,
    ):
        """Initialize a page wrapper.

        Creates an enhanced Page object that wraps a pdfplumber page with additional
        functionality for spatial navigation, analysis, and AI-powered extraction.

        Args:
            page: The underlying pdfplumber page object that provides raw PDF data.
            parent: Parent PDF object that contains this page and provides access
                to managers and global settings.
            index: Zero-based index of this page in the PDF document.
            font_attrs: Attributes that start a new word element when they change
                between adjacent characters. When None (default), uses
                ``['fontname', 'size', 'bold', 'italic', 'strike', 'underline', 'highlight']``.
                Omit decoration names to ignore decoration boundaries, or pass ``[]`` to
                split only at spaces and spatial gaps. Character-level decoration flags
                are still set either way.
            load_text: If True, load and process text elements from the PDF's text layer.
                If False, skip text layer processing (useful for OCR-only workflows).

        Note:
            This constructor is typically called automatically when accessing pages
            through the PDF.pages collection. Direct instantiation is rarely needed.

        Example:
            ```python
            # Pages are usually accessed through the PDF object
            pdf = npdf.PDF("document.pdf")
            page = pdf.pages[0]  # Page object created automatically

            # Direct construction (advanced usage)
            import pdfplumber
            with pdfplumber.open("document.pdf") as plumber_pdf:
                plumber_page = plumber_pdf.pages[0]
                page = Page(plumber_page, pdf, 0, load_text=True)
            ```
        """
        resolved_context = context or getattr(parent, "_context", PDFContext.with_defaults())
        self._init_service_host(resolved_context)

        # Element coordinates start at the visible area's top-left, so they
        # line up with render() output and page.width/height.
        self._page = visible_plumber_page(page)
        self._parent = parent
        self._index = index
        self._load_text = load_text
        self._text_styles_summary: Dict[str, Any] = {}
        self._text_styles = None  # Lazy-loaded text style analyzer results
        self._text_state_version = 0
        self._exclusions = []  # List to store exclusion functions/regions
        self._skew_angle: Optional[float] = None  # Stores detected skew angle
        # True once detection has run, so a legitimate None result (blank
        # page) is cached instead of re-running the sweep on every access.
        self._skew_angle_computed: bool = False

        self.metadata: Dict[str, Any] = {}

        # Backward-compatible read-only view. ElementStore (through
        # ElementManager) is the sole authoritative Region repository.
        self._regions: Mapping[str, Any] = _RegionRegistryView(self)

        if not hasattr(self._parent, "_config"):
            raise AttributeError(
                "Parent PDF is missing _config; cannot initialise Page configuration"
            )

        # Page-scoped configuration begins as a shallow copy of the parent PDF-level
        # configuration so that auto-computed tolerances or other page-specific
        # values do not overwrite siblings.
        self._config = dict(self._parent._config)

        # Initialize ElementManager, passing font_attrs
        self._element_mgr: ElementManager = ElementManager(
            self, font_attrs=font_attrs, load_text=self._load_text
        )
        # self._highlighter = HighlightingService(self) # REMOVED - Use property accessor
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        self.metadata.setdefault("analysis", {})

        # Initialize the internal variable with a single underscore
        self._layout_analyzer = None

        # Text-layer parsing (chars, words, rects, ...) is deferred to the
        # first element access. ElementManager loads on demand, so geometry,
        # rendering and page counting never pay for parsing.
        self._to_image_cache: Dict[tuple, Optional["Image.Image"]] = {}

        # Exclusion evaluation can recursively invoke find(). Keep the guard
        # task/thread-local so one concurrent operation never suppresses
        # exclusion filtering for another operation on the same Page.
        self._exclusion_computation_depth: ContextVar[int] = ContextVar(
            "natural_pdf_page_exclusion_computation_depth", default=0
        )

    def _get_exclusion_computation_depth(self) -> ContextVar[int]:
        """Return this Page's task-local exclusion-evaluation depth.

        The lazy branch preserves compatibility with tests and integrations
        that construct a ``Page`` via ``Page.__new__`` before assigning the
        legacy ``_computing_exclusions`` attribute.
        """

        depth = getattr(self, "_exclusion_computation_depth", None)
        if depth is None:
            depth = ContextVar("natural_pdf_page_exclusion_computation_depth", default=0)
            self._exclusion_computation_depth = depth
        return depth

    @property
    def _computing_exclusions(self) -> bool:
        """Whether this task is currently evaluating exclusions for this Page."""

        return self._get_exclusion_computation_depth().get() > 0

    @_computing_exclusions.setter
    def _computing_exclusions(self, value: bool) -> None:
        """Retain legacy boolean assignment while storing it task-locally."""

        self._get_exclusion_computation_depth().set(1 if value else 0)

    def _bump_text_state_version(self) -> None:
        self._text_state_version += 1
        # Style analysis summarizes the current text layer. Treat it as a
        # derived cache so edits, OCR, and removals cannot expose stale labels.
        self._text_styles_summary = {}
        self._text_styles = None
        metadata = getattr(self, "metadata", None)
        if isinstance(metadata, dict):
            metadata.pop("text_styles_summary", None)

    def _get_render_specs(
        self,
        mode: Literal["show", "render"] = "show",
        color: Optional[Union[str, Tuple[int, int, int]]] = None,
        highlights: Optional[Union[List[Dict[str, Any]], bool]] = None,
        crop: Union[bool, Literal["content"]] = False,
        crop_bbox: Optional[Tuple[float, float, float, float]] = None,
        **kwargs,
    ) -> List[RenderSpec]:
        """Get render specifications for this page.

        Args:
            mode: Rendering mode - 'show' includes page highlights, 'render' is clean
            color: Default color for highlights in show mode
            highlights: Additional highlight groups to show
            crop: Whether to crop the page
            crop_bbox: Explicit crop bounds
            **kwargs: Additional parameters

        Returns:
            List containing a single RenderSpec for this page
        """
        spec = RenderSpec(page=self)

        elements: Optional[List[Element]] = None
        content_bbox: Optional[Tuple[float, float, float, float]] = None

        def ensure_content_bbox() -> Optional[Tuple[float, float, float, float]]:
            nonlocal elements, content_bbox
            if content_bbox is not None:
                return content_bbox
            if elements is None:
                elements = self.get_elements(apply_exclusions=False)
            if not elements:
                return None
            x_coords: List[float] = []
            y_coords: List[float] = []
            for elem in elements:
                if hasattr(elem, "bbox") and elem.bbox:
                    x0, y0, x1, y1 = elem.bbox
                    x_coords.extend([x0, x1])
                    y_coords.extend([y0, y1])
            if x_coords and y_coords:
                content_bbox = (min(x_coords), min(y_coords), max(x_coords), max(y_coords))
                return content_bbox
            return None

        spec.crop_bbox = resolve_crop_bbox(
            width=self.width,
            height=self.height,
            crop=crop,
            crop_bbox=crop_bbox,
            origin=getattr(self, "_bounds", (0.0, 0.0))[:2],
            content_bbox_fn=ensure_content_bbox,
        )

        # Add highlights in show mode unless explicitly disabled.
        if mode == "show" and highlights is not False:
            # Add page's persistent highlights if any
            page_highlights = self._highlighter.get_highlights_for_page(self.index)
            for highlight in page_highlights:
                spec.add_highlight(
                    bbox=highlight.bbox,
                    polygon=highlight.polygon,
                    color=highlight.color,
                    label=highlight.label,
                    element=None,  # Persistent highlights don't have element refs
                    attributes_to_draw=highlight.attributes if highlight.attributes else None,
                    quantitative_metadata=highlight.quantitative_metadata,
                )

            add_explicit_highlights_to_spec(spec, highlights, default_color=color, page=self)

            # Handle exclusions visualization
            exclusions_param = kwargs.get("exclusions")
            if exclusions_param:
                # Get exclusion regions
                exclusion_regions = self._get_exclusion_regions(include_callable=True)

                if exclusion_regions:
                    # Determine color for exclusions
                    exclusion_color = (
                        exclusions_param if isinstance(exclusions_param, str) else "red"
                    )

                    # Add exclusion regions as highlights
                    for region in exclusion_regions:
                        spec.add_highlight(
                            element=region,
                            color=exclusion_color,
                            label=f"Exclusion: {region.label or 'unnamed'}",
                        )
        elif mode == "render":
            add_explicit_highlights_to_spec(spec, highlights, default_color=color, page=self)

        return [spec]

    def to_region(self) -> Region:
        """Return a Region covering the full page."""
        return self.region(*self._bounds)

    qa_target = "page"

    def _qa_context_page_number(self) -> int:
        return self.number

    def _qa_source_elements(self) -> ElementCollection:
        return ElementCollection([], context=self._context)

    def _qa_target_region(self) -> Region:
        return self.to_region()

    def _element_to_region(self, element: Any, label: Optional[str] = None) -> Optional[Region]:
        bbox = extract_bbox(element)
        if bbox is None:
            return None
        return Region(self, bbox, label=label)

    def _exclusion_element_manager(self) -> ElementManager:
        return self._element_mgr

    def _get_element_loader(self):
        """Internal accessor for the ElementLoader shared across regions/collections."""
        return self._element_mgr.element_loader

    def _get_decoration_detector(self):
        """Internal accessor for the DecorationDetector used during element loading."""
        return self._element_mgr._decorations

    def _invalidate_exclusion_cache(self) -> None:
        # Exclusions are read-time filters over canonical page content.
        # Do not invalidate the element manager cache here, or synthetic/OCR
        # elements can be discarded unintentionally.
        return None

    def _parent_pdf_closed(self) -> bool:
        parent_attrs = getattr(getattr(self, "_parent", None), "__dict__", {})
        return bool(parent_attrs.get("_closed", False)) or (
            "_pdf" in parent_attrs and parent_attrs["_pdf"] is None
        )

    @contextlib.contextmanager
    def _live_element_load(self):
        """Guard a deferred element load against a closed parent PDF.

        Takes the parent's close reservation (``begin_creation``), which only
        increments a counter under a briefly held condition: no lock is held
        while the page is parsed. ``close()`` waits for the reservation to be
        released, and a load after ``close()`` raises ``ClosedPDFError``.
        """

        message = (
            f"Cannot read page {self.number}: its text and elements were never "
            "loaded before the parent PDF was closed. Access the page's text or "
            "elements before calling close(), or keep the PDF open."
        )
        parent = getattr(self, "_parent", None)
        state = getattr(parent, "__dict__", {}).get("_page_materialization_state")
        reserve = getattr(state, "begin_creation", None)
        release = getattr(state, "abort_creation", None)
        reserved = False
        if callable(reserve) and callable(release):
            try:
                reserve(parent)
            except RuntimeError:
                raise ClosedPDFError(message) from None
            reserved = True
        elif self._parent_pdf_closed():
            raise ClosedPDFError(message)
        try:
            yield
        except ClosedPDFError:
            raise
        except Exception as exc:
            # Fallback for a parse that fails because the PDF was closed
            # underneath it (for example pdfminer's closed-stream error).
            if self._parent_pdf_closed():
                raise ClosedPDFError(message) from exc
            raise
        finally:
            if reserved:
                release()

    def _require_live_pdf(self, operation: str) -> None:
        parent = getattr(self, "_parent", None)
        if getattr(parent, "_closed", False) or getattr(parent, "_pdf", None) is None:
            raise RuntimeError(f"Cannot {operation}: parent PDF has been closed.")

    @property
    def pdf(self) -> "PDF":
        """Provides public access to the parent PDF object."""
        return self._parent

    @property
    def number(self) -> int:
        """Get page number (1-based)."""
        return self._page.page_number

    @property
    def page_number(self) -> int:
        """Get page number (1-based)."""
        return self._page.page_number

    @property
    def index(self) -> int:
        """Get page index (0-based)."""
        return self._index

    @property
    def width(self) -> float:
        """Get page width."""
        return self._page.width

    @property
    def height(self) -> float:
        """Get page height."""
        return self._page.height

    @property
    def _bounds(self) -> Tuple[float, float, float, float]:
        """Page bounds in element coordinates.

        ``(0, 0, width, height)``: the visible page. Derived pages (rotated
        Region views) report their own pdfplumber bbox.
        """
        bbox = getattr(self._page, "bbox", None)
        if bbox is None:
            return (0.0, 0.0, float(self.width), float(self.height))
        x0, top, x1, bottom = (float(v) for v in bbox)
        return (x0, top, x1, bottom)

    @property
    def _highlighter(self) -> "HighlightingService":
        """Provides access to the parent PDF's HighlightingService."""
        if not hasattr(self._parent, "highlighter"):
            # This should ideally not happen if PDF.__init__ works correctly
            raise AttributeError("Parent PDF object does not have a 'highlighter' attribute.")
        return self._parent.highlighter

    def get_highlighter(self) -> "HighlightingService":
        """Expose the page-level HighlightingService for Visualizable consumers."""
        return self._highlighter

    def _context_page(self) -> "Page":
        return self

    @property
    def _exclusions(self) -> ExclusionList:
        """Page-level exclusion entries; every change records a new version."""

        try:
            return self.__dict__["_exclusion_entries"]
        except KeyError:
            raise AttributeError("_exclusions") from None

    @_exclusions.setter
    def _exclusions(self, entries: Any) -> None:
        # A replaced list gets a fresh, never-reused version, so a new list at
        # a recycled address is still a visible change.
        self.__dict__["_exclusion_entries"] = as_exclusion_list(entries)

    def clear_exclusions(self) -> "Page":
        """
        Clear all exclusions from the page.
        """
        self._exclusions = []
        return self

    def add_exclusion(
        self,
        exclusion: Any,
        label: Optional[str] = None,
        method: str = "region",
    ):
        """Register an exclusion on the host via the exclusion service."""

        self.services.exclusion.add_exclusion(self, exclusion, label=label, method=method)
        return self

    @contextlib.contextmanager
    def without_exclusions(self):
        """
        Context manager that temporarily disables exclusion processing.

        This prevents infinite recursion when exclusion callables themselves
        use find() operations. While in this context, all find operations
        will skip exclusion filtering.

        Example:
            ```python
            # This exclusion would normally cause infinite recursion:
            page.add_exclusion(lambda p: p.find("text:contains('Header')").expand())

            # But internally, it's safe because we use:
            with page.without_exclusions():
                region = exclusion_callable(page)
            ```

        Yields:
            The page object with exclusions temporarily disabled.
        """
        depth = self._get_exclusion_computation_depth()
        token = depth.set(depth.get() + 1)
        try:
            yield self
        finally:
            depth.reset(token)

    def add_region(
        self, region: "Region", name: Optional[str] = None, *, source: Optional[str] = None
    ) -> "Page":
        """
        Add a region to the page.

        Args:
            region: Region object to add
            name: Optional name for the region
            source: Optional provenance label; if provided it will be recorded on the region.

        Returns:
            Self for method chaining
        """
        # Check if it's actually a Region object
        if not isinstance(region, Region):
            raise TypeError("region must be a Region object")

        registration_name = name or None
        # The manager assigns public name/source metadata together with the
        # canonical registration key. A repeated name replaces the prior
        # Region in place, and re-registering as unnamed clears both names.
        self._element_mgr.add_region(region, name=registration_name, source=source)

        return self

    def add_regions(
        self,
        regions: List["Region"],
        prefix: Optional[str] = None,
        *,
        source: Optional[str] = None,
    ) -> "Page":
        """
        Add multiple regions to the page.

        Args:
            regions: List of Region objects to add
            prefix: Optional prefix for automatic naming (regions will be named prefix_1, prefix_2, etc.)
            source: Optional provenance label applied to each region.

        Returns:
            Self for method chaining
        """
        if prefix:
            # Add with automatic sequential naming
            for i, region in enumerate(regions):
                self.add_region(region, name=f"{prefix}_{i+1}", source=source)
        else:
            # Add without names
            for region in regions:
                self.add_region(region, source=source)

        return self

    # Element manager facade helpers
    def ensure_elements_loaded(self) -> None:
        """Force the underlying element manager to load elements."""
        self._element_mgr.load_elements()

    def invalidate_element_cache(self) -> None:
        """Invalidate the cached elements so they are reloaded on next access."""
        self._element_mgr.invalidate_cache()

    def has_element_cache(self) -> bool:
        """Return True if the element manager currently holds any elements."""
        return self._element_mgr.has_elements()

    def get_all_elements_raw(self) -> List["Element"]:
        """Return all elements without applying exclusions."""
        return self._get_all_elements_raw(include_chars=True)

    def _reading_order_elements(
        self, *, apply_exclusions: bool = True
    ) -> Tuple[List["Element"], Optional[Dict[int, int]]]:
        """Return all elements in reading order plus an identity->index map.

        The unfiltered order is cached and rebuilt whenever the element store
        or text state changes. Exclusions are applied per call to the cached
        order; the map is returned only when no element was excluded. The
        caller must not mutate the returned list.
        """

        manager = getattr(self, "_element_mgr", None)
        store = getattr(manager, "_store", None)
        if store is None:
            ordered = sorted(
                self.get_elements(apply_exclusions=apply_exclusions), key=reading_order_key
            )
            return ordered, None

        def _state() -> Tuple[int, int]:
            return (store.version(), getattr(self, "_text_state_version", 0))

        cache = self.__dict__.get("_reading_order_cache")
        if cache is None or cache[0] != _state():
            raw = self._get_all_elements_raw(include_chars=True)
            ordered = sorted(raw, key=reading_order_key)
            positions: Dict[int, int] = {}
            for index, element in enumerate(ordered):
                positions.setdefault(id(element), index)
            # Read the state after loading/materializing chars, which bumps it.
            cache = (_state(), ordered, positions)
            self._reading_order_cache = cache

        ordered, positions = cache[1], cache[2]
        if not apply_exclusions:
            return ordered, positions
        filtered = self._filter_elements_by_exclusions(ordered)
        if filtered is ordered or len(filtered) == len(ordered):
            return ordered, positions
        return filtered, None

    def _get_all_elements_raw(self, *, include_chars: bool = True) -> List["Element"]:
        """Return raw elements, optionally omitting character wrappers."""
        if not hasattr(self, "_element_mgr"):
            instance_getter = self.__dict__.get("get_all_elements_raw")
            if callable(instance_getter):
                return list(instance_getter())
        return list(self._element_mgr.get_all_elements(include_chars=include_chars))

    def get_elements_by_type(self, element_type: str) -> List[Any]:
        """Return the elements for a specific backing collection (e.g. 'words')."""
        return list(self._element_mgr.get_elements(element_type))

    def add_element(self, element: Any, element_type: str = "words") -> bool:
        """Add an element to the backing collection."""
        return bool(self._element_mgr.add_element(element, element_type))

    def _infer_element_type(self, element: Any, default: str = "words") -> str:
        """Best-effort inference of element collection name for an object."""
        element_type = getattr(element, "object_type", None) or getattr(element, "type", None)
        if element_type is None and isinstance(element, dict):
            element_type = element.get("object_type")

        if isinstance(element_type, str):
            normalized = element_type.lower()
            if normalized == "word":
                return "words"
            if normalized == "char":
                return "chars"
            if normalized == "rect":
                return "rects"
            if normalized == "line":
                return "lines"
            if normalized == "region":
                return "regions"
            if normalized.endswith("s"):
                return normalized
        return default

    def remove_element(self, element: Any, element_type: Optional[str] = None) -> bool:
        """Remove an element from the backing collection."""
        target_type = element_type or self._infer_element_type(element)
        return bool(self._element_mgr.remove_element(element, target_type))

    def remove_elements_by_source(self, element_type: str, source: str) -> int:
        """Remove all elements of a given type whose source matches."""
        return int(self._element_mgr.remove_elements_by_source(element_type, source))

    def _ocr_element_manager(self) -> ElementManager:
        return self._element_mgr

    def _ocr_scope(self) -> str:
        return "page"

    def _ocr_render_kwargs(self, *, apply_exclusions: bool = True) -> Dict[str, Any]:
        return {"apply_exclusions": apply_exclusions}

    def _before_apply_ocr(self, request: OCRRequest) -> None:
        self._require_live_pdf("apply OCR")

    def _ocr_function_target(self) -> "Region":
        return self._full_page_region()

    def compare_ocr(
        self,
        engines: List,
        *,
        normalize: str = "collapse",
        strategy: str = "auto",
        resolution: int = 150,
        languages: Optional[List[str]] = None,
        min_confidence: Optional[float] = None,
        device: Optional[str] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        apply_exclusions: bool = True,
        **kwargs,
    ):
        """Compare multiple OCR engines on this page.

        Runs each engine and produces a comparison without modifying
        the page's element store. Use ``.apply(engine=...)`` on the
        result to persist the chosen engine's output.

        Args:
            engines: Engine specs to compare. Each can be a string
                (e.g. ``"rapidocr"``) or a dict with ``"engine"`` key plus
                overrides (e.g. ``{"engine": "rapidocr", "resolution": 72}``).
            normalize: Text normalization — ``"collapse"`` (default),
                ``"strict"``, or ``"ignore"`` (strip spaces).
            strategy: Alignment — ``"auto"`` (default), ``"rows"``, ``"tiles"``.
            resolution: Render DPI (default 150).
            languages: Language codes for OCR.
            min_confidence: Minimum confidence filter.
            device: ``"cpu"``, ``"cuda"``, or ``"mps"``.
            engine_options: Per-engine overrides (deprecated — use dict specs).
            apply_exclusions: Mask configured exclusion zones for every run.

        Returns:
            :class:`~natural_pdf.ocr.comparison.OcrComparison` with
            ``.summary()``, ``.show()``, ``.heatmap()``, ``.diff()``,
            and ``.apply(engine=...)``.
        """
        return self.services.ocr_comparison.compare_ocr(
            self,
            engines=engines,
            normalize=normalize,
            strategy=strategy,
            resolution=resolution,
            languages=languages,
            min_confidence=min_confidence,
            device=device,
            engine_options=engine_options,
            apply_exclusions=apply_exclusions,
            **kwargs,
        )

    def extract_ocr_elements(
        self,
        *,
        engine: Optional[str] = None,
        options: Optional[Any] = None,
        languages: Optional[List[str]] = None,
        min_confidence: Optional[float] = None,
        device: Optional[str] = None,
        resolution: Optional[int] = None,
        apply_exclusions: bool = True,
        model: Optional[str] = None,
        client: Optional[Any] = None,
        prompt: Optional[str] = None,
        instructions: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        layout: Optional[bool | str] = None,
        preserve_markup: bool = False,
    ) -> List[Any]:
        """Extract classic or VLM OCR elements without mutating the page."""

        return self.services.ocr.extract_ocr_elements(
            self,
            engine=engine,
            options=options,
            languages=languages,
            min_confidence=min_confidence,
            device=device,
            resolution=resolution,
            apply_exclusions=apply_exclusions,
            model=model,
            client=client,
            prompt=prompt,
            instructions=instructions,
            max_new_tokens=max_new_tokens,
            layout=layout,
            preserve_markup=preserve_markup,
        )

    def remove_ocr_elements(self, *args, **kwargs) -> int:
        """Remove OCR-derived elements from the backing element manager."""

        return self.services.ocr.remove_ocr_elements(self, *args, **kwargs)

    def clear_text_layer(self, *args, **kwargs) -> Tuple[int, int]:
        """Clear the underlying word/char layers for this page."""

        return self.services.ocr.clear_text_layer(self, *args, **kwargs)

    def create_text_elements_from_ocr(self, *args, **kwargs):
        """Proxy for ElementManager.create_text_elements_from_ocr."""

        return self.services.ocr.create_text_elements_from_ocr(self, *args, **kwargs)

    def apply_custom_ocr(
        self,
        *,
        ocr_function,
        source_label: str = "custom-ocr",
        replace: OCRReplaceMode = "all",
        confidence: Optional[float] = None,
        add_to_page: bool = True,
    ) -> "Page":
        """Apply a custom OCR function via the shared OCR service.

        ``replace="all"`` (default) replaces native and OCR text in scope.
        ``replace="ocr"`` keeps native text and replaces previous OCR.
        ``replace="none"`` appends results.
        """

        replace_mode = normalize_ocr_replace_mode(replace)
        self._require_live_pdf("apply custom OCR")
        self._full_page_region().apply_custom_ocr(
            ocr_function=ocr_function,
            source_label=source_label,
            replace=replace_mode,
            confidence=confidence,
            add_to_page=add_to_page,
        )
        return self

    def iter_regions(self) -> List["Region"]:
        """Return a list of regions currently registered with the page."""
        return list(self._element_mgr.regions)

    def remove_regions_by_source(self, source: str) -> int:
        """Remove all registered regions that match the requested source."""
        return self.remove_regions(source=source)

    def remove_regions(
        self,
        *,
        name: Optional[str] = None,
        source: Optional[str] = None,
        region_type: Optional[str] = None,
        predicate: Optional[Callable[["Region"], bool]] = None,
    ) -> int:
        """
        Remove regions from the page based on optional filters.

        Args:
            name: Match the stable name used when the Region was registered.
            source: Match regions whose ``region.source`` equals this string.
            region_type: Match regions whose ``region.region_type`` equals this string.
            predicate: Additional callable that returns True when a region should be removed.

        Returns:
            The number of regions removed.
        """

        def _matches(region: "Region") -> bool:
            if name is not None and self._element_mgr.region_registry_name(region) != name:
                return False
            if source is not None and getattr(region, "source", None) != source:
                return False
            if region_type is not None and getattr(region, "region_type", None) != region_type:
                return False
            if predicate is not None and not predicate(region):
                return False
            return True

        return len(self._element_mgr.remove_regions(_matches))

    def _get_exclusion_regions(self, include_callable=True, debug=False) -> List["Region"]:
        """
        Get all exclusion regions for this page.
        Now handles both region-based and element-based exclusions.
        Assumes self._exclusions contains tuples of (callable/Region/Element, label, method).

        Args:
            include_callable: Whether to evaluate callable exclusion functions
            debug: Enable verbose debug logging for exclusion evaluation

        Returns:
            List of Region objects to exclude, with labels assigned.
        """
        all_exclusions: List[Tuple[Any, Optional[str], str]] = [
            (spec[0], spec[1], spec[2]) if len(spec) == 3 else (spec[0], spec[1], "region")
            for spec in self._exclusions
        ]

        if hasattr(self, "_parent") and self._parent and hasattr(self._parent, "_exclusions"):
            existing_labels = {label for _, label, _ in all_exclusions if label}
            for pdf_exclusion in self._parent._exclusions:
                label = pdf_exclusion[1] if len(pdf_exclusion) >= 2 else None
                if label and label in existing_labels:
                    logger.warning(
                        "Page %s: PDF-level exclusion with label '%s' is shadowed by a "
                        "page-level exclusion with the same label and will not be applied. "
                        "Use a different label to apply both.",
                        self.index,
                        label,
                    )
                    continue
                if len(pdf_exclusion) == 2:
                    all_exclusions.append((pdf_exclusion[0], pdf_exclusion[1], "region"))
                else:
                    all_exclusions.append(cast(Tuple[Any, Optional[str], str], pdf_exclusion))

        if debug:
            print(
                f"\nPage {self.index}: Evaluating {len(all_exclusions)} exclusions ({len(self._exclusions)} page-specific, {len(all_exclusions) - len(self._exclusions)} from PDF)"
            )

        memo = None if debug else _active_exclusion_memo(self)
        memo_key: Optional[Tuple[Any, ...]] = None
        if memo is not None:
            memo_key = self._exclusion_memo_key(include_callable)
            cached = memo.get(memo_key) if memo_key is not None else None
            if cached is not None:
                return list(cached)

        service = resolve_service(self, "exclusion")
        regions = service.evaluate_entries(
            self, all_exclusions, include_callable=include_callable, debug=debug
        )
        if debug:
            print(f"Page {self.index}: Found {len(regions)} valid exclusion regions to apply")

        if memo is not None and memo_key is not None:
            memo[memo_key] = tuple(regions)
        return regions

    def _get_exclusion_scope(self) -> ContextVar[Optional[Dict[Tuple[Any, ...], Tuple[Any, ...]]]]:
        """Return this Page's task-local exclusion memo for one top-level operation."""

        scope = getattr(self, "_exclusion_scope_var", None)
        if scope is None:
            scope = ContextVar("natural_pdf_page_exclusion_scope", default=None)
            self._exclusion_scope_var = scope
        return scope

    def _exclusion_memo_key(self, include_callable: bool) -> Optional[Tuple[Any, ...]]:
        """Key exclusion results on everything a single operation can change."""

        page_version = exclusion_list_version(self._exclusions)
        parent = getattr(self, "_parent", None)
        parent_exclusions = getattr(parent, "_exclusions", None) if parent else None
        parent_version = exclusion_list_version(parent_exclusions)
        if page_version is None or (parent_exclusions is not None and parent_version is None):
            # Untracked exclusion containers cannot be versioned safely.
            return None
        manager = getattr(self, "_element_mgr", None)
        store = getattr(manager, "_store", None)
        return (
            bool(include_callable),
            page_version,
            parent_version,
            getattr(self, "_text_state_version", 0),
            store.version() if store is not None else None,
        )

    @contextlib.contextmanager
    def _exclusion_evaluation_scope(self):
        """Evaluate exclusions (including callables) at most once inside this block.

        Scopes are per call: a callable exclusion is still re-run on every
        top-level ``extract_text``/``extract_table`` call. Nested scopes reuse
        the outermost memo. Element mutations inside the block (OCR, edits)
        change the memo key and force re-evaluation.
        """

        scope = self._get_exclusion_scope()
        if scope.get() is not None:
            yield
            return
        token = scope.set({})
        try:
            yield
        finally:
            scope.reset(token)

    def _filter_elements_by_exclusions(
        self, elements: List["Element"], debug_exclusions: bool = False
    ) -> List["Element"]:
        """
        Filters a list of elements, removing those based on exclusion rules.
        Handles both region-based exclusions (exclude all in area) and
        element-based exclusions (exclude only specific elements).

        Args:
            elements: The list of elements to filter.
            debug_exclusions: Whether to output detailed exclusion debugging info (default: False).

        Returns:
            A new list containing only the elements not excluded.
        """
        # Skip exclusion filtering if we're currently computing exclusions
        # This prevents infinite recursion when exclusion callables use find operations
        if self._computing_exclusions:
            return elements

        # Check both page-level and PDF-level exclusions
        has_page_exclusions = bool(self._exclusions)
        has_pdf_exclusions = (
            hasattr(self, "_parent")
            and self._parent
            and hasattr(self._parent, "_exclusions")
            and bool(self._parent._exclusions)
        )

        if not has_page_exclusions and not has_pdf_exclusions:
            if debug_exclusions:
                print(
                    f"Page {self.index}: No exclusions defined, returning all {len(elements)} elements."
                )
            return elements

        # Get all exclusion regions, including evaluating callable functions
        exclusion_regions = self._get_exclusion_regions(
            include_callable=True, debug=debug_exclusions
        )

        # Collect element-based exclusions
        # Use rounded bboxes for comparison (avoids float equality issues)
        # and element ids for direct element exclusions (exact identity)
        def _round_bbox(bbox):
            return tuple(round(v, 2) for v in bbox)

        excluded_element_bboxes = set()  # Rounded bboxes for O(1) lookup
        excluded_element_ids = set()  # Element ids for identity matching

        # Process both page-level and PDF-level exclusions
        all_exclusions = list(self._exclusions) if has_page_exclusions else []
        if has_pdf_exclusions:
            all_exclusions.extend(self._parent._exclusions)

        for exclusion_data in all_exclusions:
            # Handle both old format (2-tuple) and new format (3-tuple)
            if len(exclusion_data) == 2:
                exclusion_item, label = exclusion_data
                method = "region"
            else:
                exclusion_item, label, method = exclusion_data

            # Skip callables (already handled in _get_exclusion_regions)
            if callable(exclusion_item):
                continue

            # Skip regions (already in exclusion_regions)
            if isinstance(exclusion_item, Region):
                continue

            # Handle string selectors for element-based exclusions
            if isinstance(exclusion_item, str) and method == "element":
                selector_str = exclusion_item
                matching_elements = self.find_all(selector_str, apply_exclusions=False)
                elements_iter = getattr(matching_elements, "elements", [])
                for el in cast(Iterable[Any], elements_iter):
                    bbox_vals = extract_bbox(cast(Any, el))
                    if bbox_vals is None:
                        continue
                    excluded_element_bboxes.add(_round_bbox(bbox_vals))
                    excluded_element_ids.add(id(el))
                    if debug_exclusions:
                        print(
                            f"  - Added element exclusion from selector '{selector_str}': {bbox_vals}"
                        )

            # Handle element-based exclusions
            elif method == "element":
                bbox = extract_bbox(cast(Any, exclusion_item))
                if bbox is not None:
                    excluded_element_bboxes.add(_round_bbox(bbox))
                    excluded_element_ids.add(id(exclusion_item))
                    if debug_exclusions:
                        print(f"  - Added element exclusion with bbox {bbox}: {exclusion_item}")
                else:
                    logger.warning(
                        f"Page {self.index}: Skipping element exclusion without bounding box: {exclusion_item}"
                    )

        if debug_exclusions:
            print(
                f"Page {self.index}: Applying {len(exclusion_regions)} region exclusions "
                f"and {len(excluded_element_bboxes)} element exclusions to {len(elements)} elements."
            )

        region_index = _ExclusionRegionIndex(exclusion_regions)
        filtered_elements = []
        region_excluded_count = 0
        element_excluded_count = 0

        for element in elements:
            exclude = False

            # Check element-based exclusions first (faster)
            # Try identity match first, then rounded bbox comparison
            if id(element) in excluded_element_ids:
                exclude = True
            else:
                element_bbox = extract_bbox(element)
                if (
                    element_bbox is not None
                    and _round_bbox(element_bbox) in excluded_element_bboxes
                ):
                    exclude = True
            if exclude:
                exclude = True
                element_excluded_count += 1
                if debug_exclusions:
                    print(f"    Element {element} excluded by element-based rule")
            else:
                # Check region-based exclusions. The index only drops regions
                # whose bbox cannot contain the element's center; the exact
                # predicate still decides every remaining candidate.
                for region in region_index.candidates(element):
                    # Use the region's method to check if the element is inside
                    if region._is_element_in_region(element):
                        exclude = True
                        region_excluded_count += 1
                        if debug_exclusions:
                            print(f"    Element {element} excluded by region {region}")
                        break  # No need to check other regions for this element

            if not exclude:
                filtered_elements.append(element)

        if debug_exclusions:
            print(
                f"Page {self.index}: Excluded {region_excluded_count} by regions, "
                f"{element_excluded_count} by elements, keeping {len(filtered_elements)}."
            )

        return filtered_elements

    @contextlib.contextmanager
    def _temporary_text_settings(
        self,
        text_tolerance: Optional[Dict[str, Any]] = None,
        auto_text_tolerance: Optional[Union[bool, Dict[str, Any]]] = None,
    ):
        """
        Temporarily override page-level text tolerance settings and refresh caches.
        """
        overrides: Dict[str, Any] = {}
        if text_tolerance:
            overrides.update(
                {
                    key: value
                    for key, value in dict(text_tolerance).items()
                    if key
                    in {
                        "x_tolerance",
                        "y_tolerance",
                        "x_tolerance_ratio",
                        "y_tolerance_ratio",
                        "keep_blank_chars",
                    }
                }
            )

        auto_override: Optional[bool] = None
        if isinstance(auto_text_tolerance, dict):
            overrides.update(dict(auto_text_tolerance))
            auto_override = True
        else:
            auto_override = auto_text_tolerance

        if auto_override is not None:
            overrides["auto_text_tolerance"] = bool(auto_override)

        if not overrides:
            yield False
            return

        sentinel = object()
        page_config = self._config
        previous_values: Dict[str, Any] = {key: page_config.get(key, sentinel) for key in overrides}
        cache_invalidated = False
        try:
            for key, value in overrides.items():
                if value is None:
                    if key in page_config:
                        del page_config[key]
                        cache_invalidated = True
                elif page_config.get(key) != value:
                    page_config[key] = value
                    cache_invalidated = True

            if cache_invalidated:
                self._element_mgr.invalidate_cache()
            yield cache_invalidated
        finally:
            if cache_invalidated:
                restore_invalidated = False
                for key, prior in previous_values.items():
                    if prior is sentinel:
                        if key in page_config:
                            del page_config[key]
                            restore_invalidated = True
                    elif page_config.get(key) != prior:
                        page_config[key] = prior
                        restore_invalidated = True

                if restore_invalidated:
                    self._element_mgr.invalidate_cache()

    def _get_element_pool(self, element_type: str) -> List[Any]:
        """Return the element pool for a given selector type."""
        et = element_type.lower()
        if et in ("text", "word"):
            return self._element_mgr.words
        elif et == "char":
            return self._element_mgr.chars
        elif et in ("rect", "rectangle"):
            return self._element_mgr.rects
        elif et == "line":
            return self._element_mgr.lines
        elif et == "image":
            return self._element_mgr.images
        elif et == "region":
            return self._element_mgr.regions
        else:
            return self._element_mgr.get_all_elements()

    def _apply_selector(self, selector_obj: Dict[str, Any], **kwargs: Any) -> "ElementCollection":
        """
        Apply selector to page elements.
        Exclusions are now handled by the calling methods (find, find_all) if requested.

        Args:
            selector_obj: Parsed selector dictionary (single or compound OR selector)
            **kwargs: Additional filter parameters including 'regex' and 'case'

        Returns:
            ElementCollection of matching elements (unfiltered by exclusions)
        """
        return execute_parsed_selector(
            self,
            selector_obj,
            selector_kwargs=kwargs,
            logger=logger,
            context=self._context,
        )

    def create_region(self, x0: float, top: float, x1: float, bottom: float) -> Any:
        """
        Create a region on this page with the specified coordinates.

        Args:
            x0: Left x-coordinate
            top: Top y-coordinate
            x1: Right x-coordinate
            bottom: Bottom y-coordinate

        Returns:
            Region object for the specified coordinates
        """
        from natural_pdf.elements.region import Region

        return Region(self, (x0, top, x1, bottom))

    def _full_page_region(self) -> "Region":
        """Convenience helper that returns a Region covering the entire page."""

        return self.create_region(*self._bounds)

    def region(
        self,
        left: Optional[float] = None,
        top: Optional[float] = None,
        right: Optional[float] = None,
        bottom: Optional[float] = None,
        width: Union[str, float, None] = None,
        height: Optional[float] = None,
    ) -> Any:
        """
        Create a region on this page with more intuitive named parameters,
        allowing definition by coordinates or by coordinate + dimension.

        Args:
            left: Left x-coordinate (default: 0 if width not used).
            top: Top y-coordinate (default: 0 if height not used).
            right: Right x-coordinate (default: page width if width not used).
            bottom: Bottom y-coordinate (default: page height if height not used).
            width: Width definition. Can be:
                    - Numeric: The width of the region in points. Cannot be used with both left and right.
                    - String 'full': Sets region width to full page width (overrides left/right).
                    - String 'element' or None (default): Uses provided/calculated left/right,
                        defaulting to page width if neither are specified.
            height: Numeric height of the region. Cannot be used with both top and bottom.

        Returns:
            Region object for the specified coordinates

        Raises:
            ValueError: If conflicting arguments are provided (e.g., top, bottom, and height)
                        or if width is an invalid string.

        Examples:
            >>> page.region(top=100, height=50)  # Region from y=100 to y=150, default width
            >>> page.region(left=50, width=100)   # Region from x=50 to x=150, default height
            >>> page.region(bottom=500, height=50) # Region from y=450 to y=500
            >>> page.region(right=200, width=50)  # Region from x=150 to x=200
            >>> page.region(top=100, bottom=200, width="full") # Explicit full width
        """
        # Percentage support – convert strings like "30%" to absolute values
        # based on page dimensions.  X-axis params (left, right, width) use
        # page.width; Y-axis params (top, bottom, height) use page.height.

        page_x0, page_top, page_x1, page_bottom = self._bounds

        def _pct_to_abs(val, axis: str, origin: float = 0.0):
            if isinstance(val, str) and val.strip().endswith("%"):
                try:
                    pct = float(val.strip()[:-1]) / 100.0
                except ValueError:
                    return val  # leave unchanged if not a number
                return origin + pct * (self.width if axis == "x" else self.height)
            return val

        left = _pct_to_abs(left, "x", page_x0)
        right = _pct_to_abs(right, "x", page_x0)
        width = _pct_to_abs(width, "x")
        top = _pct_to_abs(top, "y", page_top)
        bottom = _pct_to_abs(bottom, "y", page_top)
        height = _pct_to_abs(height, "y")

        is_width_numeric = isinstance(width, (int, float))
        is_width_string = isinstance(width, str)
        width_mode = "element"  # Default mode

        if height is not None and top is not None and bottom is not None:
            raise ValueError("Cannot specify top, bottom, and height simultaneously.")
        if is_width_numeric and left is not None and right is not None:
            raise ValueError("Cannot specify left, right, and a numeric width simultaneously.")
        if is_width_string:
            width_lower = width.lower()
            if width_lower not in ["full", "element"]:
                raise ValueError("String width argument must be 'full' or 'element'.")
            width_mode = width_lower

        final_top = top
        final_bottom = bottom
        final_left = left
        final_right = right

        # Height calculations
        if height is not None:
            if top is not None:
                final_bottom = top + height
            elif bottom is not None:
                final_top = bottom - height
            else:  # Neither top nor bottom provided, start at the page top
                final_top = page_top
                final_bottom = page_top + height

        # Width calculations (numeric only)
        if is_width_numeric:
            if left is not None:
                final_right = left + width
            elif right is not None:
                final_left = right - width
            else:  # Neither left nor right provided, start at the page's left edge
                final_left = page_x0
                final_right = page_x0 + width

        # Only default coordinates if they weren't set by dimension calculation
        if final_top is None:
            final_top = page_top
        if final_bottom is None:
            # Check if bottom should have been set by height calc
            if height is None or top is None:
                final_bottom = page_bottom

        if final_left is None:
            final_left = page_x0
        if final_right is None:
            # Check if right should have been set by width calc
            if not is_width_numeric or left is None:
                final_right = page_x1

        if final_top is None or final_bottom is None or final_left is None or final_right is None:
            raise ValueError("Unable to resolve region coordinates.")

        final_left = float(final_left)
        final_top = float(final_top)
        final_right = float(final_right)
        final_bottom = float(final_bottom)

        if width_mode == "full":
            # Override left/right if mode is full
            final_left = page_x0
            final_right = page_x1

        # Ensure coordinates are within page bounds (clamp)
        final_left = max(page_x0, final_left)
        final_top = max(page_top, final_top)
        final_right = min(page_x1, final_right)
        final_bottom = min(page_bottom, final_bottom)

        # Ensure valid box (x0<=x1, top<=bottom)
        if final_left > final_right:
            logger.warning(f"Calculated left ({final_left}) > right ({final_right}). Swapping.")
            final_left, final_right = final_right, final_left
        if final_top > final_bottom:
            logger.warning(f"Calculated top ({final_top}) > bottom ({final_bottom}). Swapping.")
            final_top, final_bottom = final_bottom, final_top

        from natural_pdf.elements.region import Region

        region = Region(self, (final_left, final_top, final_right, final_bottom))
        return region

    def get_elements(
        self, apply_exclusions=True, debug_exclusions: bool = False
    ) -> List["Element"]:
        """
        Get all elements on this page.

        Args:
            apply_exclusions: Whether to apply exclusion regions (default: True).
            debug_exclusions: Whether to output detailed exclusion debugging info (default: False).

        Returns:
            List of all elements on the page, potentially filtered by exclusions.
        """
        return self._get_elements(
            apply_exclusions=apply_exclusions,
            debug_exclusions=debug_exclusions,
            include_chars=True,
        )

    def _get_elements(
        self,
        *,
        apply_exclusions=True,
        debug_exclusions: bool = False,
        include_chars: bool = True,
    ) -> List["Element"]:
        """Internal element collection path with optional char omission."""
        all_elements = self._get_all_elements_raw(include_chars=include_chars)

        # Apply exclusions if requested
        if apply_exclusions:
            return self._filter_elements_by_exclusions(
                all_elements, debug_exclusions=debug_exclusions
            )
        else:
            if debug_exclusions:
                print(
                    f"Page {self.index}: get_elements returning all {len(all_elements)} elements (exclusions not applied)."
                )
            return all_elements

    def until(
        self,
        selector: str,
        include_endpoint: bool = True,
        *,
        text: Optional[Union[str, Sequence[str]]] = None,
        apply_exclusions: bool = True,
        regex: bool = False,
        case: bool = True,
        text_tolerance: Optional[Dict[str, Any]] = None,
        auto_text_tolerance: Optional[Union[bool, Dict[str, Any]]] = None,
        reading_order: bool = True,
    ) -> Any:
        """
        Select content from the top of the page until matching selector.

        Args:
            selector: CSS-like selector string
            include_endpoint: Whether to include the endpoint element in the region
            **kwargs: Additional selection parameters

        Returns:
            Region object representing the selected content

        Examples:
            >>> page.until('text:contains("Conclusion")')  # Select from top to conclusion
            >>> page.until('line[width>=2]', include_endpoint=False)  # Select up to thick line
        """
        # Find the target element
        target = self.find(
            selector,
            text=text,
            apply_exclusions=apply_exclusions,
            regex=regex,
            case=case,
            text_tolerance=text_tolerance,
            auto_text_tolerance=auto_text_tolerance,
            reading_order=reading_order,
        )
        if not target:
            # If target not found, return a default region (full page)
            from natural_pdf.elements.region import Region

            return Region(self, self._bounds)

        # Create a region from the top of the page to the target
        from natural_pdf.elements.region import Region

        # Ensure target has positional attributes before using them
        target_top = getattr(target, "top", 0)
        target_bottom = getattr(target, "bottom", self.height)

        x0, page_top, x1, _ = self._bounds
        if include_endpoint:
            # Include the target element
            region = Region(self, (x0, page_top, x1, target_bottom))
        else:
            # Up to the target element
            region = Region(self, (x0, page_top, x1, target_top))

        region.end_element = cast(Element, target)
        return region

    def crop(self, bbox: Optional[Bounds] = None, **kwargs: Any) -> Any:
        """
        Crop the page to the specified bounding box.

        This is a direct wrapper around pdfplumber's crop method.

        Args:
            bbox: Bounding box (x0, top, x1, bottom) or None
            **kwargs: Additional parameters (top, bottom, left, right)

        Returns:
            Cropped page object (pdfplumber.Page)
        """
        self._require_live_pdf("crop page")
        # Returns the pdfplumber page object, not a natural-pdf Page
        resolved_bbox: Optional[Tuple[float, float, float, float]]
        if bbox is None:
            resolved_bbox = None
        else:
            bbox_values = extract_bbox(bbox)
            if bbox_values is None:
                raise TypeError("crop expects a 4-tuple bbox or SupportsBBox-compatible object")
            resolved_bbox = bbox_values

        crop_arg: Any = resolved_bbox if resolved_bbox is not None else None
        return self._page.crop(crop_arg, **kwargs)

    def rotate(
        self,
        angle: int = 90,
        direction: Literal["clockwise", "counterclockwise"] = "clockwise",
    ) -> "Page":
        """
        Return a rotated view of this page without mutating the original.

        Rotations are limited to right angles and are applied before pdfplumber
        processes layout, so all downstream extraction (text, tables, etc.)
        sees the content in the new orientation.

        Args:
            angle: Magnitude of rotation in degrees (0/90/180/270).
            direction: Direction of rotation; defaults to clockwise.

        Returns:
            A new Page instance backed by a rotated pdfplumber.Page.
        """
        allowed_angles = {0, 90, 180, 270}
        if angle not in allowed_angles:
            raise ValueError(f"angle must be one of {sorted(allowed_angles)}; got {angle}")

        resolved_angle = angle % 360
        if direction == "counterclockwise" and resolved_angle:
            resolved_angle = (360 - resolved_angle) % 360
        elif direction not in {"clockwise", "counterclockwise"}:
            raise ValueError("direction must be 'clockwise' or 'counterclockwise'")

        if resolved_angle == 0:
            return self

        self._require_live_pdf("rotate page")

        if not hasattr(self, "_parent") or not hasattr(self._parent, "_pdf"):
            raise RuntimeError("Cannot rotate page: parent PDF is not initialized.")

        # Clone the underlying pdfminer page so we don't mutate shared state.
        # The view's /Rotate composes with the page's existing rotation.
        composed_angle = (int(getattr(self._page, "rotation", 0) or 0) + resolved_angle) % 360
        cloned_pdfminer_page = copy.copy(self._page.page_obj)
        cloned_attrs = dict(getattr(cloned_pdfminer_page, "attrs", {}))
        cloned_attrs["Rotate"] = composed_angle
        cloned_pdfminer_page.attrs = cloned_attrs
        cloned_pdfminer_page.rotate = composed_angle

        # Rebuild a pdfplumber Page with the new rotation baked in.
        doctop = getattr(self._page, "initial_doctop", 0)
        from natural_pdf.core.native_page import NativePage

        rotated_plumber_page = NativePage(
            self._parent._pdf,
            cloned_pdfminer_page,
            page_number=self._page.page_number,
            initial_doctop=doctop,
        )

        # Override to_image so rendering matches the rotated layout. pdfium
        # applies the file's /Rotate; render the composed rotation instead.
        def rotated_to_image(
            self_page,
            resolution: Optional[Union[int, float]] = None,
            width: Optional[Union[int, float]] = None,
            height: Optional[Union[int, float]] = None,
            antialias: bool = False,
            force_mediabox: bool = False,
        ):
            from pdfplumber.display import PageImage

            from natural_pdf.utils.visualization import render_pdfium_page

            visible_width = self_page.cropbox[2] - self_page.cropbox[0]
            visible_height = self_page.cropbox[3] - self_page.cropbox[1]
            if resolution is None:
                if width is not None:
                    resolution = 72 * width / visible_width
                elif height is not None:
                    resolution = 72 * height / visible_height
                else:
                    resolution = getattr(self_page.pdf, "resolution", None) or 72
            image = render_pdfium_page(self_page, resolution, antialias=antialias)
            return PageImage(
                self_page,
                original=image,
                resolution=resolution,
                antialias=antialias,
                force_mediabox=force_mediabox,
            )

        rotated_plumber_page.to_image = MethodType(rotated_to_image, rotated_plumber_page)

        # Wrap in a fresh natural-pdf Page (not added to the parent cache).
        return self.__class__(
            rotated_plumber_page,
            self._parent,
            self._index,
            font_attrs=self._parent._font_attrs,
            load_text=self._load_text,
            context=getattr(self, "_context", None),
        )

    def to_markdown(
        self,
        *,
        model: Optional[str] = None,
        client: Optional[Any] = None,
        resolution: int = 144,
        render_kwargs: Optional[Dict[str, Any]] = None,
        max_new_tokens: Optional[int] = None,
        prompt: Optional[str] = None,
    ) -> str:
        """Convert this page to Markdown using a VLM.

        Falls back to ``extract_text()`` when no model is configured.

        Recommended models (olmOCR-bench scores):

        - **Local (HuggingFace):**
          ``"rednote-hilab/dots.mocr"`` (83.9) — 3B, needs GPU.
          ``"lightonai/LightOnOCR-2-1B"`` (83.2) — 1B, runs on CPU/MPS/GPU.
            Install: ``pip install transformers>=5.0.0``
          ``"Qwen/Qwen2.5-VL-7B-Instruct"`` (65.5) — 7B, needs GPU.

        - **Remote (via ``client=``):**
          ``"gpt-4o"`` (69.9), ``"gemini-2.0-flash"`` (63.8).

        Args:
            model: HuggingFace model ID or remote model name.
            client: OpenAI-compatible client for remote inference.
            resolution: DPI for rendering the page image.
            render_kwargs: Extra kwargs for ``render()``.
            max_new_tokens: Maximum tokens for the VLM to generate.
            prompt: Custom prompt override.

        Returns:
            Markdown string.
        """
        return self.services.conversion.to_markdown(
            self,
            model=model,
            client=client,
            resolution=resolution,
            render_kwargs=render_kwargs,
            max_new_tokens=max_new_tokens,
            prompt=prompt,
        )

    def _extract_spatial_text_result(
        self,
        *,
        layout: bool | TextLayoutOptions,
        apply_exclusions: bool,
    ) -> ExtractedText:
        """Acquire and render this page's untransformed spatial text."""

        # The MediaBox, not just the visible page: text drawn outside the
        # CropBox is kept.
        full_page = Region(self, PageFrame.content_bounds(self))
        with self._exclusion_evaluation_scope():
            spatial_input = full_page._spatial_text_input(
                apply_exclusions=apply_exclusions,
                source=self,
            )
        return extract_spatial_text(
            spatial_input,
            layout=layout,
        )

    def _text_layout_defaults(self) -> Dict[str, Any]:
        """Return typed page-owned defaults for the spatial text pipeline."""

        configured: Dict[str, Any] = {}
        # Auto tolerances are computed while elements load.
        self._element_mgr.load_elements()
        auto_tols = getattr(self._element_mgr, "_auto_tolerances", {})
        auto_enabled = bool(
            self._config.get(
                "auto_text_tolerance",
                getattr(self._parent, "_config", {}).get("auto_text_tolerance", True),
            )
        )
        for key in (
            "x_tolerance",
            "x_tolerance_ratio",
            "y_tolerance",
            "y_tolerance_ratio",
            "keep_blank_chars",
        ):
            value = self._config.get(key)
            if value is None and auto_enabled and key in auto_tols:
                value = auto_tols[key]
            if value is not None:
                configured[key] = value
        return configured

    def extract_anchored_rows(
        self,
        anchors: Union[str, Iterable[Any], Callable[[Any], Iterable[Any]]],
        *,
        content_selector: str = "text",
        elements: Optional[Union[str, Iterable[Any], Callable[[Any], Iterable[Any]]]] = None,
        side: Literal["right", "left", "both"] = "right",
        y_tolerance: Optional[float] = None,
        x_gap: float = 0,
        include_anchor: bool = False,
        sort: bool = True,
        apply_exclusions: bool = True,
    ) -> List["AnchoredRow"]:
        """Collect same-row text-like elements relative to anchor elements.

        Use this when the visual structure is row-oriented but not a normal
        table: margin line numbers, stable first-column IDs, or other anchors
        that identify which same-row content belongs together.

        Args:
            anchors: Selector, iterable, or callable returning the row anchors.
                Callable inputs receive this page.
            content_selector: Selector used for candidate row content when
                ``elements`` is not supplied.
            elements: Optional selector, iterable, or callable for candidate row
                content. Use this to limit matching to a table/section band.
            side: Collect content to the ``"right"``, ``"left"``, or on
                ``"both"`` sides of each anchor.
            y_tolerance: Maximum vertical midpoint distance for same-row
                matching. Defaults to a value derived from anchor height.
            x_gap: Required gap between anchor and content for left/right
                matching.
            include_anchor: Include the anchor itself in the returned row text.
            sort: Sort row elements by x-position before joining text.
            apply_exclusions: Respect exclusions when resolving selector inputs.

        Returns:
            A list of ``AnchoredRow`` objects with the anchor, collected elements,
            joined text, union bbox, and page number.
        """

        from natural_pdf.extraction.anchored_rows import extract_anchored_rows

        return extract_anchored_rows(
            self,
            anchors,
            content_selector=content_selector,
            elements=elements,
            side=side,
            y_tolerance=y_tolerance,
            x_gap=x_gap,
            include_anchor=include_anchor,
            sort=sort,
            apply_exclusions=apply_exclusions,
        )

    def extract_table_guided(
        self,
        headers: Union[str, ElementCollection[Any], Sequence[Any], None],
        row_anchors: Union[str, Iterable[Any], Callable[[Any], Iterable[Any]]],
        *,
        header_anchor: Optional[Any] = None,
        header_method: Literal["min_crossings", "seam_carving"] = "min_crossings",
        min_width: Optional[float] = None,
        max_width: Optional[float] = None,
        margin: float = 0.5,
        row_stabilization: bool = True,
        num_samples: int = 400,
        snap_vertical: bool = True,
        snap_vertical_kwargs: Optional[Dict[str, Any]] = None,
        row_align: Union[
            Literal["left", "right", "center", "between"],
            Literal["top", "bottom"],
        ] = "between",
        row_outer: Union[bool, Literal["first", "last"]] = True,
        source: str = "guides_temp",
        cell_padding: float = 0.5,
        include_outer_boundaries: bool = True,
        method: Optional[str] = None,
        table_settings: Optional[dict] = None,
        use_ocr: bool = False,
        ocr_config: Optional[dict] = None,
        text_options: Optional[Dict[str, Any]] = None,
        cell_extraction_func: Optional[Callable[[Any], Optional[str]]] = None,
        cell_extract: Literal["text", "words"] = "words",
        cell_overlap: Literal["center", "full", "partial"] = "center",
        cell_newlines: Union[bool, str] = True,
        show_progress: bool = False,
        content_filter: Optional[Union[str, Sequence[str], Callable[[str], bool]]] = None,
        apply_exclusions: bool = True,
        header: Union[str, List[str], None] = "first",
        skip_repeating_headers: Optional[bool] = None,
        structure_engine: Optional[str] = None,
    ) -> TableResult:
        """Extract a table using header-derived columns and row anchors.

        This is a convenience wrapper for the common difficult-table pattern:
        visible headers define approximate vertical column boundaries, stable
        row IDs/case numbers define horizontal row boundaries, and vertical
        guides are optionally snapped into nearby whitespace before extraction.

        Args:
            headers: Header elements or names used for vertical guides. Header text
                strings are accepted for simple unique headers, but selected
                header elements are more reliable for crowded tables, duplicate
                labels, and repeated page text. If element headers are provided
                and ``header_anchor`` is omitted, the first header element is
                used to include the header row as the first horizontal guide.
                If header names are provided and ``header_anchor`` is omitted,
                the first matching header text is used as the header row anchor
                when it can be found.
            row_anchors: Selector, iterable, or callable returning stable row
                markers such as IDs, case numbers, or first-column values.
            header_anchor: Optional element or selector for the header row
                marker. Use this when string headers are repeated or ambiguous.
            header_method: Strategy passed to ``vertical.from_headers(...)``.
            min_width: Optional minimum column width for header-derived guides.
            max_width: Optional maximum column width for header-derived guides.
            margin: Header-search margin used by ``from_headers``.
            row_stabilization: Stabilize header separators with nearby row text.
            num_samples: Sample count used by seam/min-crossing detection.
            snap_vertical: Whether to snap vertical guides into whitespace gaps.
            snap_vertical_kwargs: Options for ``vertical.snap_to_whitespace``.
            row_align: Alignment mode for row-anchor horizontal guides.
            row_outer: Whether to add outer horizontal boundary guides.
            source: Source label for temporary guide grid regions.
            cell_padding: Padding for guide-built cell regions.
            include_outer_boundaries: Add table bounds from the page when outer
                guides are missing.
            method: Optional table extraction method.
            table_settings: Optional table-engine settings.
            use_ocr: Whether to use OCR text for cell extraction.
            ocr_config: OCR configuration.
            text_options: Text extraction options.
            cell_extraction_func: Optional custom cell extraction callback.
            cell_extract: ``"words"`` is the default for crowded native text;
                use ``"text"`` for character-map extraction.
            cell_overlap: Word overlap mode for ``cell_extract="words"``.
            cell_newlines: Newline handling for extracted cell text.
            show_progress: Controls progress reporting in supported engines.
            content_filter: Optional content filtering function or patterns.
            apply_exclusions: Respect page exclusions while resolving anchors
                and extracting cell text.
            header: Header handling passed to ``Guides.extract_table``.
            skip_repeating_headers: Remove duplicate header rows when relevant.
            structure_engine: Optional provider-backed structure engine.

        Returns:
            A ``TableResult`` extracted from the generated guides.
        """

        resolved_headers = headers
        resolved_header_anchor = header_anchor
        if resolved_header_anchor is None and headers is not None:
            header_items = [headers] if isinstance(headers, str) else list(headers)
            resolved_headers = header_items
            if header_items and all(isinstance(item, str) for item in header_items):
                resolved_header_anchor = self._find_guided_table_header_anchor(
                    header_items[0],
                    apply_exclusions=apply_exclusions,
                )
            elif header_items:
                resolved_header_anchor = header_items[0]

        guides = self.guides().from_headers_and_row_anchors(
            resolved_headers,
            row_anchors,
            header_anchor=resolved_header_anchor,
            header_method=header_method,
            min_width=min_width,
            max_width=max_width,
            margin=margin,
            row_stabilization=row_stabilization,
            num_samples=num_samples,
            snap_vertical=snap_vertical,
            snap_vertical_kwargs=snap_vertical_kwargs,
            row_align=row_align,
            row_outer=row_outer,
            apply_exclusions=apply_exclusions,
        )
        return guides.extract_table(
            source=source,
            cell_padding=cell_padding,
            include_outer_boundaries=include_outer_boundaries,
            method=method,
            table_settings=table_settings,
            use_ocr=use_ocr,
            ocr_config=ocr_config,
            text_options=text_options,
            cell_extraction_func=cell_extraction_func,
            cell_extract=cell_extract,
            cell_overlap=cell_overlap,
            cell_newlines=cell_newlines,
            show_progress=show_progress,
            content_filter=content_filter,
            apply_exclusions=apply_exclusions,
            header=header,
            skip_repeating_headers=skip_repeating_headers,
            structure_engine=structure_engine,
        )

    def _find_guided_table_header_anchor(
        self,
        header_text: str,
        *,
        apply_exclusions: bool,
    ) -> Optional[Any]:
        """Find the first text element matching a string header name."""

        normalized_header = str(header_text).strip()
        if not normalized_header:
            return None

        text_elements = list(self.find_all("text", apply_exclusions=apply_exclusions))
        for element in text_elements:
            if self._guided_table_element_text(element) == normalized_header:
                return element
        for element in text_elements:
            if normalized_header in self._guided_table_element_text(element):
                return element
        return None

    @staticmethod
    def _guided_table_element_text(element: Any) -> str:
        extractor = getattr(element, "extract_text", None)
        if callable(extractor):
            return str(extractor()).strip()
        text = getattr(element, "text", "")
        if callable(text):
            text = text()
        return str(text).strip()

    def extract_table(
        self,
        method: Optional[str] = None,
        table_settings: Optional[dict] = None,
        use_ocr: bool = False,
        ocr_config: Optional[dict] = None,
        text_options: Optional[Dict[str, Any]] = None,
        cell_extraction_func: Optional[Callable[[Any], Optional[str]]] = None,
        cell_extract: Literal["text", "words"] = "text",
        cell_overlap: Literal["center", "full", "partial"] = "center",
        cell_newlines: Union[bool, str] = True,
        show_progress: bool = False,
        content_filter: Optional[Union[str, Sequence[str], Callable[[str], bool]]] = None,
        apply_exclusions: bool = True,
        verticals: Optional[Sequence[float]] = None,
        horizontals: Optional[Sequence[float]] = None,
        outer: bool = False,
        structure_engine: Optional[str] = None,
    ) -> TableResult:
        """Call the table service with the canonical extract_table signature.

        For tiny table text where character-level spacing is unreliable, use
        ``cell_extract="words"`` with ``cell_overlap`` and ``cell_newlines``.
        Arbitrary ``cell_extraction_func`` callbacks are supported but run once
        per cell and are slower on large tables.
        """

        region = self._full_page_region()
        with self._exclusion_evaluation_scope():
            return self.services.table.extract_table(
                region,
                method=method,
                table_settings=table_settings,
                use_ocr=use_ocr,
                ocr_config=ocr_config,
                text_options=text_options,
                cell_extraction_func=cell_extraction_func,
                cell_extract=cell_extract,
                cell_overlap=cell_overlap,
                cell_newlines=cell_newlines,
                show_progress=show_progress,
                content_filter=content_filter,
                apply_exclusions=apply_exclusions,
                verticals=verticals,
                horizontals=horizontals,
                outer=outer,
                structure_engine=structure_engine,
            )

    def extract_tables(
        self,
        method: Optional[str] = None,
        table_settings: Optional[dict] = None,
    ) -> "List[TableResult]":
        """Call the table service to extract every table for the host."""

        region = self._full_page_region()
        with self._exclusion_evaluation_scope():
            return self.services.table.extract_tables(
                region,
                method=method,
                table_settings=table_settings,
            )

    def _load_elements(self):
        """Load all elements from the page via ElementManager."""
        self._element_mgr.load_elements()

    @property
    def chars(self) -> List[Any]:
        """Get all character elements on this page."""
        return self._element_mgr.chars

    @property
    def words(self) -> List[Any]:
        """Get all word elements on this page."""
        return self._element_mgr.words

    @property
    def rects(self) -> List[Any]:
        """Get all rectangle elements on this page."""
        return self._element_mgr.rects

    @property
    def lines(self) -> List[Any]:
        """Get all line elements on this page."""
        return self._element_mgr.lines

    def add_highlight(
        self,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        color: Optional[Union[Tuple, str]] = None,
        label: Optional[str] = None,
        use_color_cycling: bool = False,
        element: Optional[Any] = None,
        annotate: Optional[List[str]] = None,
        existing: str = "append",
    ) -> "Page":
        """
        Add a highlight to a bounding box or the entire page.
        Delegates to the central HighlightingService.

        Args:
            bbox: Bounding box (x0, top, x1, bottom). If None, highlight entire page.
            color: RGBA color tuple/string for the highlight.
            label: Optional label for the highlight.
            use_color_cycling: If True and no label/color, use next cycle color.
            element: Optional original element being highlighted (for attribute extraction).
            annotate: List of attribute names from 'element' to display.
            existing: How to handle existing highlights ('append' or 'replace').

        Returns:
            Self for method chaining.
        """
        target_bbox = bbox if bbox is not None else self._bounds
        self._highlighter.add(
            page_index=self.index,
            bbox=target_bbox,
            color=color,
            label=label,
            use_color_cycling=use_color_cycling,
            element=element,
            annotate=annotate,
            existing=existing,
        )
        return self

    def add_highlight_polygon(
        self,
        polygon: List[Tuple[float, float]],
        color: Optional[Union[Tuple, str]] = None,
        label: Optional[str] = None,
        use_color_cycling: bool = False,
        element: Optional[Any] = None,
        annotate: Optional[List[str]] = None,
        existing: str = "append",
    ) -> "Page":
        """
        Highlight a polygon shape on the page.
        Delegates to the central HighlightingService.

        Args:
            polygon: List of (x, y) points defining the polygon.
            color: RGBA color tuple/string for the highlight.
            label: Optional label for the highlight.
            use_color_cycling: If True and no label/color, use next cycle color.
            element: Optional original element being highlighted (for attribute extraction).
            annotate: List of attribute names from 'element' to display.
            existing: How to handle existing highlights ('append' or 'replace').

        Returns:
            Self for method chaining.
        """
        self._highlighter.add_polygon(
            page_index=self.index,
            polygon=polygon,
            color=color,
            label=label,
            use_color_cycling=use_color_cycling,
            element=element,
            annotate=annotate,
            existing=existing,
        )
        return self

    def save_image(
        self,
        filename: str,
        width: Optional[int] = None,
        labels: bool = True,
        legend_position: str = "right",
        render_ocr: bool = False,
        include_highlights: bool = True,  # Allow saving without highlights
        resolution: float = 144,
        **kwargs,
    ) -> "Page":
        """
        Save the page image to a file, rendering highlights via HighlightingService.

        Args:
            filename: Path to save the image to.
            width: Optional width for the output image.
            labels: Whether to include a legend.
            legend_position: Position of the legend.
            render_ocr: Whether to render OCR text.
            include_highlights: Whether to render highlights.
            resolution: Resolution in DPI for base image rendering (default: 144 DPI, equivalent to previous scale=2.0).
            **kwargs: Additional args for rendering.

        Returns:
            Self for method chaining.
        """
        # Use export() to save the image
        if include_highlights:
            self.export(
                path=filename,
                resolution=resolution,
                width=width,
                labels=labels,
                legend_position=legend_position,
                render_ocr=render_ocr,
                **kwargs,
            )
        else:
            # For saving without highlights, use render() and save manually
            img = self.render(resolution=resolution, **kwargs)
            if img:
                # Resize if width is specified
                if width is not None and width > 0 and img.width > 0:
                    aspect_ratio = img.height / img.width
                    height = int(width * aspect_ratio)
                    img = img.resize((width, height), Image.Resampling.LANCZOS)

                # Save the image
                if os.path.dirname(filename):
                    os.makedirs(os.path.dirname(filename), exist_ok=True)
                img.save(filename)

        return self

    def clear_highlights(self) -> "Page":
        """
        Clear all highlights *from this specific page* via HighlightingService.

        Returns:
            Self for method chaining
        """
        self._highlighter.clear_page(self.index)
        return self

    def analyze_text_styles(
        self, options: Optional[TextStyleOptions] = None
    ) -> "ElementCollection":
        """
        Analyze text elements by style, adding attributes directly to elements.

        This method uses TextStyleAnalyzer to process text elements (typically words)
        on the page. It adds the following attributes to each processed element:
        - style_label: A descriptive or numeric label for the style group.
        - style_key: A hashable tuple representing the style properties used for grouping.
        - style_properties: A dictionary containing the extracted style properties.

        Args:
            options: Optional TextStyleOptions to configure the analysis.
                        If None, the analyzer's default options are used.

        Returns:
            ElementCollection containing all processed text elements with added style attributes.
        """
        analyzer = TextStyleAnalyzer()
        processed_elements_collection = analyzer.analyze(self, options=options)

        metadata = getattr(self, "metadata", None)
        summary = None
        if isinstance(metadata, dict):
            summary = metadata.get("text_styles_summary")
        self._text_styles_summary = summary or {}

        return processed_elements_collection

    @property
    def size(self) -> Tuple[float, float]:
        """Get the size of the page in points."""
        return (self._page.width, self._page.height)

    @property
    def layout_analyzer(self) -> "LayoutAnalyzer":
        """Get or create the layout analyzer for this page."""
        service = resolve_service(self, "layout")
        analyzer = service.layout_analyzer(self)
        self._layout_analyzer = analyzer
        return analyzer

    def analyze_layout(
        self,
        engine: Optional[str] = None,
        *,
        options: Optional[Any] = None,  # Typed as Any to avoid circular import of LayoutOptions
        confidence: Optional[float] = None,
        classes: Optional[List[str]] = None,
        exclude_classes: Optional[List[str]] = None,
        device: Optional[str] = None,
        existing: str = "replace",
        model: Optional[str] = None,
        model_name: Optional[str] = None,
        client: Optional[Any] = None,
        show_progress: Optional[bool] = None,
    ) -> Any:
        """Delegate layout analysis to the configured layout service."""
        if model is not None and model_name is not None and model != model_name:
            raise ValueError(
                "Pass either 'model' or 'model_name' to analyze_layout(), not conflicting values "
                f"(model={model!r}, model_name={model_name!r})."
            )
        effective_model_name = model_name if model_name is not None else model

        kwargs = dict(
            options=options,
            confidence=confidence,
            classes=classes,
            exclude_classes=exclude_classes,
            device=device,
            existing=existing,
            model_name=effective_model_name,
            client=client,
            show_progress=show_progress,
        )
        if engine is not None:
            kwargs["engine"] = engine

        return self.services.layout.analyze_layout(self, **kwargs)

    detect_layout = analyze_layout

    def clear_detected_layout_regions(self) -> "Page":
        """
        Removes all regions from this page that were added by layout analysis
        (i.e., regions where `source` attribute is 'detected').

        The ElementManager repository is authoritative; the compatibility
        ``page._regions`` view reflects the removal automatically.

        Returns:
            Self for method chaining.
        """
        removed_count = self.remove_regions(source="detected")
        if removed_count:
            logger.info(f"Page {self.index}: Cleared {removed_count} detected layout regions.")
        else:
            logger.debug(f"Page {self.index}: No detected layout regions to clear.")
        return self

    def get_section_between(
        self,
        start_element=None,
        end_element=None,
        include_boundaries="both",
        orientation="vertical",
    ) -> "Region":
        """
        Get a section between two elements on this page.

        Args:
            start_element: Element marking the start of the section
            end_element: Element marking the end of the section
            include_boundaries: How to include boundary elements: 'start', 'end', 'both', or 'none'
            orientation: 'vertical' (default) or 'horizontal' - determines section direction

        Returns:
            Region representing the section

        Raises:
            ValueError: Propagated from Region.get_section_between for invalid inputs.
        """
        # Create a full-page region to operate within
        page_region = self.create_region(*self._bounds)

        # Delegate to the region's method
        return page_region.get_section_between(
            start_element=start_element,
            end_element=end_element,
            include_boundaries=include_boundaries,
            orientation=orientation,
        )

    def split(self, divider, **kwargs: Any) -> "ElementCollection[Region]":
        """Divide the page into sections based on the provided divider elements."""
        base_region = self.create_region(*self._bounds)
        return base_region.split(divider, **kwargs)

    def get_sections(
        self,
        start_elements: Union[str, Sequence[Element], ElementCollection, None] = None,
        end_elements: Union[str, Sequence[Element], ElementCollection, None] = None,
        include_boundaries: str = "start",
        y_threshold: float = 5.0,
        bounding_box: Optional[Bounds] = None,
        orientation: str = "vertical",
        **kwargs: Any,
    ) -> "ElementCollection[Region]":
        """Delegate section extraction to the Region implementation."""

        if bounding_box is not None:
            x0, top, x1, bottom = bounding_box
            base_region = self.create_region(x0, top, x1, bottom)
        else:
            base_region = self.create_region(*self._bounds)

        return base_region.get_sections(
            start_elements=start_elements,
            end_elements=end_elements,
            include_boundaries=include_boundaries,
            orientation=orientation,
            y_threshold=y_threshold,
            **kwargs,
        )

    def __repr__(self) -> str:
        """String representation of the page."""
        return f"<Page number={self.number} index={self.index}>"

    @property
    def text_style_labels(self) -> List[str]:
        """
        Get a sorted list of unique text style labels found on the page.

        Runs text style analysis with default options if it hasn't been run yet.
        To use custom options, call `analyze_text_styles(options=...)` explicitly first.

        Returns:
            A sorted list of unique style label strings.
        """
        summary: dict[str, Any] = getattr(self, "_text_styles_summary", {})
        if not summary:
            metadata = getattr(self, "metadata", None)
            if isinstance(metadata, dict):
                meta_summary = metadata.get("text_styles_summary")
                if isinstance(meta_summary, dict):
                    summary = meta_summary
                    self._text_styles_summary = summary

        if not summary:
            logger.debug(f"Page {self.number}: Running default text style analysis to get labels.")
            self.analyze_text_styles()
            summary = getattr(self, "_text_styles_summary", {})

        if summary:
            labels = {
                style_info["label"] for style_info in summary.values() if "label" in style_info
            }
            return sorted(labels)

        logger.warning(f"Page {self.number}: Text style summary not available after analysis.")
        return []

    def viewer(
        self,
        *,
        resolution: int = 150,
        elements_to_render: Optional[List["Element"]] = None,
        include_attributes: Optional[List[str]] = None,
    ) -> Any:
        """
        Creates and returns an interactive viewer for exploring elements on this page.

        The viewer shows every element on the page (exclusions are NOT applied —
        this is a debugging view), unless an explicit element list is given.

        Args:
            resolution: Rendering resolution in DPI (default 150).
            elements_to_render: Explicit list of elements to overlay instead of
                all page elements.
            include_attributes: Extra element attributes to show in the info panel.

        Returns:
            An InteractiveViewerWidget instance ready for display in Jupyter.
        """
        # Lazy import to avoid pulling in IPython at startup
        from natural_pdf.widgets.viewer import InteractiveViewerWidget

        return InteractiveViewerWidget.from_page(
            self,
            resolution=resolution,
            elements_to_render=elements_to_render,
            include_attributes=include_attributes,
        )

    def table_builder(
        self,
        *,
        resolution: int = 150,
        verticals: Optional[Iterable[float]] = None,
        horizontals: Optional[Iterable[float]] = None,
        target_name: Optional[str] = None,
        header_mode: str = "first",
    ) -> Any:
        """Open an interactive Jupyter widget for placing table column and row lines.

        Args:
            resolution: Rendering resolution in DPI for the page image (default 150).
            verticals: Optional initial vertical line coordinates (PDF points).
                When omitted, an automatic first attempt is proposed.
            horizontals: Optional initial horizontal line coordinates (PDF points).
                When omitted, an automatic first attempt is proposed.
            target_name: Optional variable name to bind in generated code instead of
                rebuilding ``PDF(...).pages[i]`` standalone.
            header_mode: Preview/DataFrame header handling (``"first"`` or ``"none"``).

        Returns:
            A ``TableBuilder`` widget with ``.guides``, ``.extract_table()``,
            ``.to_df()``, and ``.code``.
        """
        from natural_pdf.widgets.table_builder import TableBuilder

        return TableBuilder(
            self,
            resolution=resolution,
            verticals=verticals,
            horizontals=horizontals,
            target_name=target_name,
            header_mode=header_mode,
        )

    def save_searchable(self, output_path: Union[str, "Path"], dpi: int = 300):
        """
        Saves the PDF page with an OCR text layer, making content searchable.

        Requires optional dependencies. Install with: pip install "natural-pdf[export]"

        Note: OCR must have been applied to the pages beforehand
                (e.g., pdf.apply_ocr()).

        Args:
            output_path: Path to save the searchable PDF.
            dpi: Resolution for rendering and OCR overlay (default 300).
        """
        # Import moved here, assuming it's always available now
        from natural_pdf.exporters.searchable_pdf import create_searchable_pdf

        # Convert pathlib.Path to string if necessary
        output_path_str = str(output_path)

        create_searchable_pdf(self, output_path_str, dpi=dpi)
        logger.info(f"Searchable PDF saved to: {output_path_str}")

    def update_text(
        self,
        transform: Callable[[Any], Optional[str]],
        *,
        selector: str = "text",
        apply_exclusions: bool = False,
        max_workers: Optional[int] = None,
        progress_callback: Optional[Callable[[], None]] = None,
        show_progress: bool = True,
    ) -> "Page":  # Return self for chaining
        self.services.text.update_text(
            self,
            transform=transform,
            selector=selector,
            apply_exclusions=apply_exclusions,
            max_workers=max_workers,
            progress_callback=progress_callback,
            show_progress=show_progress,
        )
        return self

    def update_ocr(
        self,
        transform: Callable[[Any], Optional[str]],
        *,
        apply_exclusions: bool = False,
        max_workers: Optional[int] = None,
        progress_callback: Optional[Callable[[], None]] = None,
        show_progress: bool = True,
    ) -> "Page":
        self.services.text.update_ocr(
            self,
            transform=transform,
            apply_exclusions=apply_exclusions,
            max_workers=max_workers,
            progress_callback=progress_callback,
            show_progress=show_progress,
        )
        return self

    def _get_classification_content(self, model_type: str, **kwargs) -> Union[str, Image.Image]:
        if model_type == "text":
            text_content = self.extract_text(
                layout=False, apply_exclusions=False
            )  # Simple join, ignore exclusions for classification
            if not text_content or text_content.isspace():
                raise ValueError("Cannot classify page with 'text' model: No text content found.")
            return _normalize_whitespace(text_content)
        elif model_type == "vision":
            resolution = kwargs.get("resolution", 150)
            # Use render() for clean image without highlights
            img = self.render(resolution=resolution)
            if img is None:
                raise ValueError(
                    "Cannot classify page with 'vision' model: Failed to render image."
                )
            return img
        else:
            raise ValueError(f"Unsupported model_type for classification: {model_type}")

    def _get_metadata_storage(self) -> Dict[str, Any]:
        # Ensure metadata exists
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        return self.metadata

    @property
    def skew_angle(self) -> Optional[float]:
        """Get the detected skew angle for this page (if calculated)."""
        return self._skew_angle

    def detect_skew_angle(
        self,
        *,
        resolution: int = 72,
        grayscale: bool = True,
        force_recalculate: bool = False,
        engine: Optional[str] = None,
        **deskew_kwargs,
    ) -> Optional[float]:
        """Detect the skew angle of this page using the deskew provider.

        Args:
            resolution: DPI resolution for rendering before detection.
            grayscale: Whether to convert to grayscale before detection.
            force_recalculate: Re-detect even if a cached angle exists.
            engine: Engine name — ``"projection"`` (default), ``"hough"``, or ``"standard"``.
            **deskew_kwargs: Extra arguments forwarded to the detection engine.
                Unknown keys are rejected with a ValueError.

        Returns:
            The correction angle in degrees, ``0.0`` when content is present
            but not significantly skewed, or ``None`` when detection was not
            possible (e.g. a blank page). ``None`` results are cached too.
        """
        if self._skew_angle_computed and not force_recalculate:
            logger.debug(f"Page {self.number}: Returning cached skew angle: {self._skew_angle}")
            return self._skew_angle

        try:
            angle = run_deskew_detect(
                target=self,
                context=self,
                engine_name=engine,
                resolution=resolution,
                grayscale=grayscale,
                deskew_kwargs=deskew_kwargs,
            )
        except ImportError:
            raise
        except Exception as exc:
            logger.warning(f"Page {self.number}: Skew detection failed: {exc}", exc_info=True)
            self._skew_angle = None
            self._skew_angle_computed = False
            raise

        self._skew_angle = angle
        self._skew_angle_computed = True
        return angle

    def deskew(
        self,
        *,
        resolution: int = 300,
        angle: Optional[float] = None,
        detection_resolution: int = 72,
        engine: Optional[str] = None,
        **deskew_kwargs,
    ) -> Optional[Image.Image]:
        """
        Creates and returns a deskewed PIL image of the page.

        If `angle` is not provided, it will first try to detect the skew angle
        using `detect_skew_angle` (or use the cached angle if available).

        Args:
            resolution: DPI resolution for the output deskewed image.
            angle: The specific angle (in degrees) to rotate by. If None, detects automatically.
            detection_resolution: DPI resolution used for detection if `angle` is None.
            engine: Engine name — ``"projection"`` (default), ``"hough"``, or ``"standard"``.
            **deskew_kwargs: Additional keyword arguments passed to the detection engine
                                if automatic detection is performed.

        Returns:
            A deskewed PIL.Image.Image object.

        Raises:
            Exception: Any errors raised by the configured deskew provider.
        """
        result = run_deskew_apply(
            target=self,
            context=self,
            engine_name=engine,
            resolution=resolution,
            angle=angle,
            detection_resolution=detection_resolution,
            grayscale=True,
            deskew_kwargs=deskew_kwargs,
        )

        return result.image

    # Unified analysis storage (maps to metadata["analysis"])

    @property
    def analyses(self) -> Dict[str, Any]:
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        return self.metadata.setdefault("analysis", {})

    @analyses.setter
    def analyses(self, value: Dict[str, Any]) -> None:
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        self.metadata["analysis"] = value

    def to_llm(self, **kwargs) -> str:
        """Return an LLM-optimized text representation of this page."""
        return self.services.to_llm.to_llm(self, **kwargs)

    def describe(self, **kwargs):
        """
        Describe the page content using the describe service.
        """
        return self.services.describe.describe(self, **kwargs)

    def inspect(self, limit: int = 30, **kwargs):
        """
        Inspect the page content using the describe service.
        """
        return self.services.describe.inspect(self, limit=limit, **kwargs)

    def ask(
        self,
        question: Any,  # Typed as Any to avoid circular import of QuestionInput
        min_confidence: float = 0.1,
        model: Optional[str] = None,
        debug: bool = False,
        *,
        client: Any = None,
        using: str = "text",
        engine: Optional[str] = None,
        **kwargs: Any,
    ) -> "StructuredDataResult":
        """Ask a question about the page content.

        Args:
            question: Question string or list of question strings.
            min_confidence: Minimum confidence for extractive QA.
            model: Model name for the QA / VLM engine.
            debug: Enable debug output.
            client: OpenAI-compatible client for LLM-backed QA. When provided,
                ``.ask()`` uses the LLM extraction path unless ``engine='vlm'``.
            using: Content mode — ``'text'`` or ``'vision'`` for the client-backed
                extraction path. Ignored for default doc-QA.
            engine: Extraction engine — ``None`` (auto), ``'doc_qa'``,
                or ``'vlm'``.

        Returns:
            :class:`StructuredDataResult` with an ``answer`` field.
        """

        return self.services.qa.ask(
            self,
            question=question,
            min_confidence=min_confidence,
            model=model,
            debug=debug,
            client=client,
            using=using,
            engine=engine,
            **kwargs,
        )

    def extract(
        self,
        schema: Union[Type[Any], Sequence[str]],  # Type[BaseModel] -> Type[Any]
        client: Any = None,
        analysis_key: str = "structured",
        prompt: Optional[str] = None,
        using: str = "text",
        model: Optional[str] = None,
        engine: Optional[str] = None,
        overwrite: bool = True,
        **kwargs: Any,
    ):
        """Run structured extraction and return the result.

        Args:
            schema: A Pydantic BaseModel class or list of field name strings.
            client: An OpenAI-compatible client instance. When provided and
                ``engine`` is not set, extraction defaults to the LLM text path.
            analysis_key: Key to store results under in ``self.analyses``.
            prompt: Custom system prompt for the LLM.
            using: Content mode — ``'text'`` (layout text) or ``'vision'`` (rendered image).
                Vision extraction requires either ``client=...`` or ``engine='vlm'``.
            model: Model identifier passed to the LLM client.
            engine: ``'llm'``, ``'doc_qa'``, ``'vlm'``, or None (auto-detect from client).
            overwrite: Re-run if results already exist for *analysis_key*.
            **kwargs: Extra arguments forwarded to the extraction engine.
                ``citations`` (bool): When True, each field's result includes
                source citations mapping the value back to PDF elements.
                ``confidence``: Per-field confidence scoring. Accepts ``True``
                or ``'range'`` for 0.0–1.0 scale, a ``list`` of categorical
                levels, or a ``dict`` mapping values to descriptions.
                ``instructions`` (str): Domain-specific guidance appended to
                the LLM prompt, affecting all reasoning.

        Returns:
            :class:`StructuredDataResult` with attribute, item, and iteration access:

        .. code-block:: python

            result = page.extract(MySchema, client=client, citations=True)

            result.site                    # "Chicago" (attribute access)
            result["site"].value           # "Chicago" (item access)
            result["site"].citations       # ElementCollection of source elements
            result["site"].citations.show()
            result["site"].confidence      # 0.95 (when confidence= is set)
            result.confidences             # {"site": 0.95, ...}
            result.to_dict()               # {"site": "Chicago", ...}
            result.show()                  # highlight all citations on page
        """
        return self.services.extraction.extract(
            self,
            schema=schema,
            client=client,
            analysis_key=analysis_key,
            prompt=prompt,
            using=using,
            model=model,
            engine=engine,
            overwrite=overwrite,
            **kwargs,
        )

    def extract_structured_data(self, *args, **kwargs):
        """Alias for :meth:`extract`."""
        return self.extract(*args, **kwargs)

    def detect_lines(self, *args, **kwargs):
        return self.services.shapes.detect_lines(self, *args, **kwargs)

    def detect_checkboxes(self, *args, **kwargs):
        return self.services.checkbox.detect_checkboxes(self, *args, **kwargs)

    def detect_form_cells(self, *args, **kwargs):
        return self.services.form_cell.detect_form_cells(self, *args, **kwargs)

    def guides(self, *args, **kwargs):
        return self.services.guides.guides(self, *args, **kwargs)

    def extracted(
        self,
        analysis_key: Optional[str] = None,
    ) -> Any:
        """Retrieve the stored result from a previous ``.extract()`` call.

        Returns the same :class:`StructuredDataResult` that ``.extract()``
        returned, or ``None`` if the extraction failed.
        """
        return self.services.extraction.extracted(
            self,
            analysis_key=analysis_key,
        )

    def _get_extraction_content(self, using: str = "text", **kwargs) -> Any:
        """Internal helper for ExtractionService to gather page content."""
        return_text_result = bool(kwargs.pop("_return_text_result", False))

        if using == "text":
            layout = kwargs.pop("layout", True)
            if return_text_result:
                return self.extract_text_result(layout=layout, **kwargs)
            return self.extract_text(layout=layout, **kwargs)

        if using == "vision":
            self._require_live_pdf("extract vision content")
            resolution = kwargs.pop("resolution", 96)
            kwargs.pop("include_highlights", None)
            kwargs.pop("labels", None)
            return self.render(
                resolution=resolution,
                include_highlights=False,
                labels=False,
                **kwargs,
            )

        raise ValueError(f"Unsupported extraction content mode '{using}'")

    def classify(
        self,
        labels: List[str],
        *,
        model: Optional[str] = None,
        using: Optional[str] = None,
        min_confidence: float = 0.0,
        analysis_key: str = "classification",
        multi_label: bool = False,
        **kwargs: Any,
    ):
        """Delegate classification to the classification service and return the result."""

        return self.services.classification.classify(
            self,
            labels=labels,
            model=model,
            using=using,
            min_confidence=min_confidence,
            analysis_key=analysis_key,
            multi_label=multi_label,
            **kwargs,
        )

    def remove_text_layer(self) -> "Page":
        """
        Remove all text elements from this page.

        This removes all text elements (words and characters) from the page,
        effectively clearing the text layer.

        Returns:
            Self for method chaining
        """
        logger.info(f"Page {self.number}: Removing all text elements...")

        removed_words, removed_chars = self._element_mgr.clear_text_layer()

        logger.info(
            f"Page {self.number}: Removed {removed_words} words and {removed_chars} characters"
        )
        return self

    def _apply_rtl_processing_to_text(self, text: str) -> str:
        """Delegate to shared BiDi helper."""
        return apply_bidi_processing(text)

    @property
    def images(self) -> List[Any]:
        """Get all embedded raster images on this page."""
        return self._element_mgr.images

    def highlights(self, show: bool = False) -> "HighlightContext":
        """
        Create a highlight context for accumulating highlights.

        This allows for clean syntax to show multiple highlight groups:

        Example:
            with page.highlights() as h:
                h.add(page.find_all('table'), label='tables', color='blue')
                h.add(page.find_all('text:bold'), label='bold text', color='red')
                h.show()

        Or with automatic display:
            with page.highlights(show=True) as h:
                h.add(page.find_all('table'), label='tables')
                h.add(page.find_all('text:bold'), label='bold')
                # Automatically shows when exiting the context

        Args:
            show: If True, automatically show highlights when exiting context

        Returns:
            HighlightContext for accumulating highlights
        """
        from natural_pdf.core.highlighting_service import HighlightContext

        return HighlightContext(self, show_on_exit=show)
