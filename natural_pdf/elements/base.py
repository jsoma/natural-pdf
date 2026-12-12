"""Base Element class for natural-pdf."""

from __future__ import annotations

from collections.abc import Mapping as MappingABC
from collections.abc import Sequence as SequenceABC
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    cast,
    overload,
)

# Import global options
import natural_pdf
from natural_pdf.classification.accessors import ClassificationResultAccessorMixin
from natural_pdf.core.context import PDFContext
from natural_pdf.core.interfaces import Bounds, SupportsBBox, SupportsGeometry
from natural_pdf.core.navigation_context import get_directional_within
from natural_pdf.core.render_spec import RenderSpec, Visualizable, add_explicit_highlights_to_spec

# Import selector parsing functions
from natural_pdf.selectors.host_mixin import SelectorHostMixin
from natural_pdf.selectors.parser import parse_selector, selector_to_filter_func
from natural_pdf.services.base import ServiceHostMixin

if TYPE_CHECKING:
    from natural_pdf.core.page import Page
    from natural_pdf.elements.element_collection import ElementCollection
    from natural_pdf.elements.region import Region
    from natural_pdf.flows.region import FlowRegion


class _DirectionalHost(SupportsGeometry, Protocol):
    """Structural type for objects that support DirectionalMixin operations."""

    @property
    def page(self) -> "Page": ...

    @property
    def width(self) -> float: ...

    @property
    def height(self) -> float: ...

    def _direction(self, *args: Any, **kwargs: Any) -> Optional[Union["Region", "FlowRegion"]]: ...

    def _direction_multipage(self, *args: Any, **kwargs: Any) -> Union["Region", "FlowRegion"]: ...


class _LayoutConfig(Protocol):
    directional_offset: float
    auto_multipage: bool
    directional_within: Optional["Region"]


class _ImageConfig(Protocol):
    resolution: Optional[float]


def _get_layout_config() -> _LayoutConfig:
    return cast(_LayoutConfig, natural_pdf.options.layout)


def _get_directional_context(host: Any) -> Optional[PDFContext]:
    """Return the host's PDF context, falling back to its owning Page.

    Directional defaults belong to a PDFContext when one is available, so two
    PDFs can use different navigation policies in the same process.  Objects
    created outside a PDF retain the long-standing process-global option
    fallback.
    """

    context = getattr(host, "_context", None)
    if isinstance(context, PDFContext):
        return context

    page = getattr(host, "page", None)
    context = getattr(page, "_context", None)
    return context if isinstance(context, PDFContext) else None


def _get_directional_option(host: Any, key: str) -> Any:
    """Resolve a layout option as PDFContext, host, then global fallback."""

    global_default = getattr(_get_layout_config(), key)
    context = _get_directional_context(host)
    if context is None:
        return global_default
    return context.get_option("layout", key, host=host, default=global_default)


def _get_directional_within(host: Any) -> Optional["Region"]:
    """Resolve explicit temporary, contextual, then global navigation bounds."""

    temporary_constraint = get_directional_within()
    if temporary_constraint is not None:
        return temporary_constraint
    return cast(Optional["Region"], _get_directional_option(host, "directional_within"))


def reading_order_key(element: Any) -> Tuple[Any, Any, int]:
    """Sort key for ``Element.next()``/``prev()``: top, then x0, then identity."""

    return (getattr(element, "top", 0), getattr(element, "x0", 0), id(element))


def extract_bbox(obj: SupportsBBox | Mapping[str, Any] | Sequence[float]) -> Optional[Bounds]:
    """Extract bounding box coordinates from any object that has bbox properties.

    This utility function provides a standardized way to extract bounding box
    coordinates from various object types that may store bbox information in
    different formats (properties, attributes, or dictionary keys).

    Args:
        obj: Object that might have bbox coordinates. Can be an Element, Region,
            dictionary, or any object with bbox-related attributes.

    Returns:
        Tuple of (x0, top, x1, bottom) coordinates as floats, or None if the
        object doesn't have valid bbox properties. Coordinates are in PDF
        coordinate system (points, with origin at bottom-left).

    Example:
        ```python
        # Works with various object types
        element_bbox = extract_bbox(text_element)  # From Element
        region_bbox = extract_bbox(region)         # From Region
        dict_bbox = extract_bbox({                 # From dictionary
            'x0': 100, 'top': 200, 'x1': 300, 'bottom': 250
        })

        if element_bbox:
            x0, top, x1, bottom = element_bbox
            width = x1 - x0
            height = bottom - top
        ```
    """
    # Try bbox property first (most common)
    if isinstance(obj, SupportsBBox):
        bbox = obj.bbox
        if isinstance(bbox, SequenceABC) and len(bbox) >= 4:
            try:
                bbox_tuple = tuple(float(bbox[i]) for i in range(4))
                return cast(Bounds, bbox_tuple)
            except (ValueError, TypeError):
                pass
        # Fall back to the geometry path if available

    # Try individual coordinate properties
    if isinstance(obj, SupportsGeometry):
        try:
            return cast(Bounds, (float(obj.x0), float(obj.top), float(obj.x1), float(obj.bottom)))
        except (ValueError, TypeError):
            pass

    # If object is a dict with bbox keys
    if isinstance(obj, MappingABC):
        if all(key in obj for key in ["x0", "top", "x1", "bottom"]):
            try:
                return cast(
                    Bounds,
                    (
                        float(obj["x0"]),
                        float(obj["top"]),
                        float(obj["x1"]),
                        float(obj["bottom"]),
                    ),
                )
            except (ValueError, TypeError):
                pass

    if isinstance(obj, SequenceABC) and not isinstance(obj, (str, bytes)) and len(obj) == 4:
        try:
            return cast(Bounds, tuple(float(coord) for coord in obj))
        except (ValueError, TypeError):
            pass

    return None


class DirectionalMixin:
    """Mixin class providing directional methods for both Element and Region classes.

    This mixin provides spatial navigation capabilities that allow elements and regions
    to create new regions in specific directions (left, right, above, below) relative
    to themselves. This forms the foundation of natural-pdf's spatial navigation system.

    Coordinates use a top-left origin, like pdfplumber's ``top``/``bottom``:
    - x increases from left to right (``x0``, ``x1``)
    - y increases from top to bottom (``top``, ``bottom``)

    Methods provided:
    - left(): Create region to the left
    - right(): Create region to the right
    - above(): Create region above
    - below(): Create region below

    Smart defaults:
    - left() and right() default to element height
    - above() and below() default to full page width
    - All methods use a small offset (default 0.01 points) to avoid character overlap

    Global offset configuration:
    The default offset can be changed globally:
        import natural_pdf as npdf
        npdf.options.layout.directional_offset = 0.05  # Change to 0.05 points

    Note:
        This mixin requires the implementing class to have 'page', 'x0', 'top',
        'x1', and 'bottom' attributes for coordinate calculations.
    """

    def __getattr__(self, name: str) -> Any:
        if name in ("y0", "y1"):
            edge = "top" if name == "y0" else "bottom"
            raise AttributeError(
                f"{type(self).__name__} has no attribute {name!r}; use .{edge}. Edges are "
                ".x0, .top, .x1, .bottom (top-left origin); .left()/.right()/.above()/.below() are "
                "methods that return regions. To take the text under or beside a label, "
                ".below()/.right() with until= is usually simpler."
            )
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            use = (
                f"use .{key} instead of [{key!r}]" if hasattr(type(self), key) else "use attributes"
            )
            raise TypeError(
                f"{type(self).__name__} is not a dict; {use} "
                "(for example .text, .x0, .top, .x1, .bottom)."
            )
        raise TypeError(f"{type(self).__name__!r} object is not subscriptable")

    # Defining __getitem__ would otherwise make elements iterable by index.
    __iter__ = None

    # Inform static type checkers about required attributes.
    def _direction(
        self,
        direction: str,
        size: Optional[float] = None,
        cross_size: str = "full",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: float = 0.0,
        apply_exclusions: bool = True,
        multipage: Optional[bool] = None,
        within: Optional["Region"] = None,
        anchor: str = "start",
        **kwargs,
    ) -> Optional[Union["Region", "FlowRegion"]]:
        """
        Protected helper method to create a region in a specified direction relative to this element/region.

        Returns None if a 'within' constraint produces a zero/negative-area intersection.

        Args:
            direction: 'left', 'right', 'above', or 'below'
            size: Size in the primary direction (width for horizontal, height for vertical)
            cross_size: Size in the cross direction ('full' or 'element')
            include_source: Whether to include this element/region's area in the result
            until: Optional selector string, element or region to stop at
            include_endpoint: Whether to include the boundary element found by 'until'
            offset: Pixel offset when excluding source/endpoint (default: None, uses natural_pdf.options.layout.directional_offset)
            apply_exclusions: Whether to respect exclusions when using 'until' selector (default: True)
            multipage: If True, allows the region to span multiple pages
            within: Optional region to constrain the result to (default: None)
            anchor: Reference point - 'start', 'center', 'end', or explicit edges like 'top', 'bottom', 'left', 'right'
            **kwargs: Additional parameters for the 'until' selector search

        Returns:
            Region object
        """
        from natural_pdf.elements._directional import compute_direction

        return compute_direction(
            self,
            direction=direction,
            size=size,
            cross_size=cross_size,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            multipage=multipage,
            within=within,
            anchor=anchor,
            **kwargs,
        )

    def _direction_multipage(
        self,
        direction: str,
        size: Optional[float] = None,
        cross_size: str = "full",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: float = 0.0,
        apply_exclusions: bool = True,
        **kwargs,
    ) -> Union["Region", "FlowRegion"]:
        """
        Handle multipage directional navigation by creating a Flow.

        Returns FlowRegion if result spans multiple pages, Region if on single page.
        """
        from natural_pdf.elements._directional import compute_direction_multipage

        return compute_direction_multipage(
            self,
            direction=direction,
            size=size,
            cross_size=cross_size,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            **kwargs,
        )

    def above(
        self,
        height: Optional[float] = None,
        width: str = "full",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: Optional[float] = None,
        apply_exclusions: bool = True,
        multipage: Optional[bool] = None,
        within: Optional["Region"] = None,
        anchor: str = "start",
        **kwargs,
    ) -> Optional[Union["Region", "FlowRegion"]]:
        """
        Select region above this element/region.

        Args:
            height: Height of the region above, in points
            width: Width mode - "full" (default) for full page width or "element" for element width
            include_source: Whether to include this element/region in the result (default: False)
            until: Optional selector string, element or region to stop at
            include_endpoint: Whether to include the boundary element in the region (default: True)
            offset: Pixel offset when excluding source/endpoint (default: None, uses natural_pdf.options.layout.directional_offset)
            apply_exclusions: Whether to respect exclusions when using 'until' selector (default: True)
            multipage: If True, allows the region to span multiple pages. Returns FlowRegion
                     if the result spans multiple pages, Region otherwise (default: None uses global option)
            within: Optional region to constrain the result to (default: None)
            anchor: Reference point - 'start' (default), 'center', 'end', or explicit edges like 'top', 'bottom'
            **kwargs: Additional parameters

        Returns:
            Region object representing the area above, or None if within constraint has no overlap

        Examples:
            ```python
            # Default: full page width
            signature.above()  # Gets everything above across full page width

            # Match element width
            signature.above(width='element')  # Gets region above matching signature width

            # Stop at specific element
            signature.above(until='text:contains("Date")')  # Region from date to signature
            ```
        """
        # Use PDFContext defaults, then legacy global options.
        if offset is None:
            offset = _get_directional_option(self, "directional_offset")

        return self._direction(
            direction="above",
            size=height,
            cross_size=width,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            multipage=multipage,
            within=within,
            anchor=anchor,
            **kwargs,
        )

    def below(
        self,
        height: Optional[float] = None,
        width: str = "full",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: Optional[float] = None,
        apply_exclusions: bool = True,
        multipage: Optional[bool] = None,
        within: Optional["Region"] = None,
        anchor: str = "start",
        **kwargs,
    ) -> Optional[Union["Region", "FlowRegion"]]:
        """
        Select region below this element/region.

        Args:
            height: Height of the region below, in points
            width: Width mode - "full" (default) for full page width or "element" for element width
            include_source: Whether to include this element/region in the result (default: False)
            until: Optional selector string, element or region to stop at
            include_endpoint: Whether to include the boundary element in the region (default: True)
            multipage: If True, allows the region to span multiple pages. Returns FlowRegion
                     if the result spans multiple pages, Region otherwise (default: None uses global option)
            offset: Pixel offset when excluding source/endpoint (default: None, uses natural_pdf.options.layout.directional_offset)
            apply_exclusions: Whether to respect exclusions when using 'until' selector (default: True)
            within: Optional region to constrain the result to (default: None)
            anchor: Reference point - 'start' (default), 'center', 'end', or explicit edges like 'top', 'bottom'
            **kwargs: Additional parameters

        Returns:
            Region object representing the area below, or None if within constraint has no overlap

        Examples:
            ```python
            # Default: full page width
            header.below()  # Gets everything below across full page width

            # Match element width
            header.below(width='element')  # Gets region below matching header width

            # Limited height
            header.below(height=200)  # Gets 200pt tall region below header
            ```
        """
        # Use PDFContext defaults, then legacy global options.
        if offset is None:
            offset = _get_directional_option(self, "directional_offset")

        return self._direction(
            direction="below",
            size=height,
            cross_size=width,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            multipage=multipage,
            within=within,
            anchor=anchor,
            **kwargs,
        )

    def left(
        self,
        width: Optional[float] = None,
        height: str = "element",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: Optional[float] = None,
        apply_exclusions: bool = True,
        multipage: Optional[bool] = None,
        within: Optional["Region"] = None,
        anchor: str = "start",
        **kwargs,
    ) -> Optional[Union["Region", "FlowRegion"]]:
        """
        Select region to the left of this element/region.

        Args:
            width: Width of the region to the left, in points
            height: Height mode - "element" (default) for element height or "full" for full page height
            include_source: Whether to include this element/region in the result (default: False)
            until: Optional selector string, element or region to stop at
            include_endpoint: Whether to include the boundary element in the region (default: True)
            offset: Pixel offset when excluding source/endpoint (default: None, uses natural_pdf.options.layout.directional_offset)
            apply_exclusions: Whether to respect exclusions when using 'until' selector (default: True)
            multipage: If True, allows the region to span multiple pages. Returns FlowRegion
                     if the result spans multiple pages, Region otherwise (default: None uses global option)
            within: Optional region to constrain the result to (default: None)
            anchor: Reference point - 'start' (default), 'center', 'end', or explicit edges like 'left', 'right'
            **kwargs: Additional parameters

        Returns:
            Region object representing the area to the left, or None if within constraint has no overlap

        Examples:
            ```python
            # Default: matches element height
            table.left()  # Gets region to the left at same height as table

            # Full page height
            table.left(height='full')  # Gets entire left side of page

            # Custom height
            table.left(height=100)  # Gets 100pt tall region to the left
            ```
        """
        # Use PDFContext defaults, then legacy global options.
        if offset is None:
            offset = _get_directional_option(self, "directional_offset")

        return self._direction(
            direction="left",
            size=width,
            cross_size=height,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            multipage=multipage,
            within=within,
            anchor=anchor,
            **kwargs,
        )

    def right(
        self,
        width: Optional[float] = None,
        height: str = "element",
        include_source: bool = False,
        until: Optional[Union[str, "Element", "Region"]] = None,
        include_endpoint: bool = True,
        offset: Optional[float] = None,
        apply_exclusions: bool = True,
        multipage: Optional[bool] = None,
        within: Optional["Region"] = None,
        anchor: str = "start",
        **kwargs,
    ) -> Optional[Union["Region", "FlowRegion"]]:
        """
        Select region to the right of this element/region.

        Args:
            width: Width of the region to the right, in points
            height: Height mode - "element" (default) for element height or "full" for full page height
            include_source: Whether to include this element/region in the result (default: False)
            until: Optional selector string, element or region to stop at
            include_endpoint: Whether to include the boundary element in the region (default: True)
            offset: Pixel offset when excluding source/endpoint (default: None, uses natural_pdf.options.layout.directional_offset)
            apply_exclusions: Whether to respect exclusions when using 'until' selector (default: True)
            multipage: If True, allows the region to span multiple pages. Returns FlowRegion
                     if the result spans multiple pages, Region otherwise (default: None uses global option)
            within: Optional region to constrain the result to (default: None)
            anchor: Reference point - 'start' (default), 'center', 'end', or explicit edges like 'left', 'right'
            **kwargs: Additional parameters

        Returns:
            Region object representing the area to the right, or None if within constraint has no overlap

        Examples:
            ```python
            # Default: matches element height
            label.right()  # Gets region to the right at same height as label

            # Full page height
            label.right(height='full')  # Gets entire right side of page

            # Custom height
            label.right(height=50)  # Gets 50pt tall region to the right
            ```
        """
        # Use PDFContext defaults, then legacy global options.
        if offset is None:
            offset = _get_directional_option(self, "directional_offset")

        return self._direction(
            direction="right",
            size=width,
            cross_size=height,
            include_source=include_source,
            until=until,
            include_endpoint=include_endpoint,
            offset=offset,
            apply_exclusions=apply_exclusions,
            multipage=multipage,
            within=within,
            anchor=anchor,
            **kwargs,
        )

    def to_region(self):
        return self.expand()

    @overload
    def expand(
        self, amount: float, *, apply_exclusions: bool = True
    ) -> Union["Region", "FlowRegion"]:
        """Expand in all directions by the same amount."""
        ...

    @overload
    def expand(
        self,
        *,
        left: Union[float, bool, str] = 0,
        right: Union[float, bool, str] = 0,
        top: Union[float, bool, str] = 0,
        bottom: Union[float, bool, str] = 0,
        width_factor: float = 1.0,
        height_factor: float = 1.0,
        apply_exclusions: bool = True,
    ) -> Union["Region", "FlowRegion"]:
        """Expand by different amounts in each direction."""
        ...

    def expand(
        self,
        amount: Optional[float] = None,
        left: Union[float, bool, str] = 0,
        right: Union[float, bool, str] = 0,
        top: Union[float, bool, str] = 0,
        bottom: Union[float, bool, str] = 0,
        width_factor: float = 1.0,
        height_factor: float = 1.0,
        apply_exclusions: bool = True,
    ) -> Union["Region", "FlowRegion"]:
        """
        Create a new region expanded from this element/region.

        Args:
            amount: If provided as the first positional argument, expand all edges by this amount
            left: Amount to expand left edge:
                - float: Fixed pixel expansion
                - True: Expand to page edge
                - str: Selector to expand until (excludes target by default, prefix with '+' to include)
            right: Amount to expand right edge (same options as left)
            top: Amount to expand top edge (same options as left)
            bottom: Amount to expand bottom edge (same options as left)
            width_factor: Factor to multiply width by (applied after absolute expansion)
            height_factor: Factor to multiply height by (applied after absolute expansion)
            apply_exclusions: Whether to respect exclusions when using selectors (default: True)

        Returns:
            New expanded Region object

        Examples:
            # Expand 5 pixels in all directions
            expanded = element.expand(5)

            # Expand by different amounts in each direction
            expanded = element.expand(left=10, right=5, top=3, bottom=7)

            # Expand to page edges
            expanded = element.expand(left=True, right=True)  # Full width

            # Expand until specific elements
            statute = page.find('text:contains("Statute")')
            expanded = statute.expand(right='text:contains("Repeat?")')  # Excludes "Repeat?"
            expanded = statute.expand(right='+text:contains("Repeat?")')  # Includes "Repeat?"

            # Use width/height factors
            expanded = element.expand(width_factor=1.5, height_factor=2.0)
        """
        # If amount is provided as first positional argument, use it for all directions
        if amount is not None:
            left = right = top = bottom = amount

        host = cast(_DirectionalHost, self)

        # Helper function to process expansion values
        def process_expansion(value: Union[float, bool, str], direction: str) -> float:
            """Process expansion value and return the new coordinate."""
            is_horizontal = direction in ("left", "right")
            is_positive = direction in ("right", "bottom")

            # Get current bounds
            if is_horizontal:
                current_edge = host.x1 if is_positive else host.x0
                page_limit = float(host.page.width) if is_positive else 0.0
            else:
                current_edge = host.bottom if is_positive else host.top
                page_limit = float(host.page.height) if is_positive else 0.0

            # Handle boolean True - expand to page edge
            if value is True:
                return float(page_limit)

            # Handle numeric values - fixed pixel expansion
            elif isinstance(value, (int, float)):
                if is_positive:
                    return float(current_edge + float(value))
                else:
                    return float(current_edge - float(value))

            # Handle string selectors - use directional methods
            elif isinstance(value, str):
                # Check if we should include the endpoint
                include_endpoint = value.startswith("+")
                selector = value[1:] if include_endpoint else value

                # Use directional methods to get the region
                if direction == "left":
                    region = self.left(
                        until=selector,
                        include_endpoint=include_endpoint,
                        include_source=True,
                        apply_exclusions=apply_exclusions,
                    )
                    return float(cast(Any, region).x0)
                elif direction == "right":
                    region = self.right(
                        until=selector,
                        include_endpoint=include_endpoint,
                        include_source=True,
                        apply_exclusions=apply_exclusions,
                    )
                    return float(cast(Any, region).x1)
                elif direction == "top":
                    region = self.above(
                        until=selector,
                        include_endpoint=include_endpoint,
                        include_source=True,
                        width="element",
                        apply_exclusions=apply_exclusions,
                    )
                    return float(cast(Any, region).top)
                elif direction == "bottom":
                    region = self.below(
                        until=selector,
                        include_endpoint=include_endpoint,
                        include_source=True,
                        width="element",
                        apply_exclusions=apply_exclusions,
                    )
                    return float(cast(Any, region).bottom)

                # Should not reach here
                return float(current_edge)

            else:
                # Invalid value type, return current edge
                return float(current_edge)

        # Process each direction
        new_x0 = process_expansion(left, "left")
        new_x1 = process_expansion(right, "right")
        new_top = process_expansion(top, "top")
        new_bottom = process_expansion(bottom, "bottom")

        # Apply percentage factors if provided
        if width_factor != 1.0 or height_factor != 1.0:
            # Calculate center point *after* expansion
            center_x = (new_x0 + new_x1) / 2
            center_y = (new_top + new_bottom) / 2

            # Calculate current width and height *after* expansion
            current_width = new_x1 - new_x0
            current_height = new_bottom - new_top

            # Calculate new width and height
            new_width = current_width * width_factor
            new_height = current_height * height_factor

            # Adjust coordinates based on the new dimensions, keeping the center
            new_x0 = center_x - new_width / 2
            new_x1 = center_x + new_width / 2
            new_top = center_y - new_height / 2
            new_bottom = center_y + new_height / 2

        # Clamp coordinates to page boundaries
        new_x0 = float(new_x0)
        new_x1 = float(new_x1)
        new_top = float(new_top)
        new_bottom = float(new_bottom)
        page_x0, page_top, page_x1, page_bottom = getattr(
            host.page, "_bounds", (0.0, 0.0, host.page.width, host.page.height)
        )
        new_x0 = max(page_x0, new_x0)
        new_top = max(page_top, new_top)
        new_x1 = min(page_x1, new_x1)
        new_bottom = min(page_bottom, new_bottom)

        # Ensure coordinates are valid (x0 <= x1, top <= bottom)
        if new_x0 > new_x1:
            new_x0 = new_x1 = (new_x0 + new_x1) / 2
        if new_top > new_bottom:
            new_top = new_bottom = (new_top + new_bottom) / 2

        # Create new region with expanded bbox
        from natural_pdf.elements.region import Region

        new_region = Region(host.page, (new_x0, new_top, new_x1, new_bottom))

        return new_region

    # ------------------------------------------------------------------
    # Spatial parent lookup
    # ------------------------------------------------------------------

    def parent(
        self,
        selector: Optional[str] = None,
        *,
        mode: str = "contains",  # "contains" | "center" | "overlap"
    ) -> Optional["Element"]:
        """Return the *smallest* element/region that encloses this one.

        The search is purely geometric – no pre-existing hierarchy is assumed.

        Parameters
        ----------
        selector : str, optional
            CSS-style selector used to filter candidate containers first.
        mode : str, default "contains"
            How to decide if a candidate encloses this element.

            • ``"contains"`` – candidate bbox fully contains *self* bbox.
            • ``"center"``   – candidate contains the centroid of *self*.
            • ``"overlap"``  – any bbox intersection > 0 pt².

        Returns
        -------
        Element | Region | None
            The smallest-area container that matches, or *None* if none found.
        """

        from natural_pdf.selectors.parser import parse_selector, selector_to_filter_func

        # --- Gather candidates ------------------------------------------------
        page = getattr(self, "page", None)
        if page is None:
            return None

        # All basic elements
        try:
            candidates: List["Element"] = list(page.get_elements(apply_exclusions=False))
        except Exception:
            candidates = []

        # Add detected regions if present
        try:
            candidates.extend(page.iter_regions())
        except Exception:
            pass

        # Remove self from pool
        candidates = [c for c in candidates if c is not self]

        # Apply selector filtering early if provided
        if selector:
            sel_obj = parse_selector(selector)
            filt = selector_to_filter_func(sel_obj)
            candidates = [c for c in candidates if filt(c)]

        if not candidates:
            return None

        # Helper to extract bbox (x0, top, x1, bottom)
        def _bbox(obj):
            return extract_bbox(obj)

        # Self metrics
        self_bbox = _bbox(self)
        if self_bbox is None:
            return None
        s_x0, s_y0, s_x1, s_y1 = self_bbox
        s_cx = (s_x0 + s_x1) / 2
        s_cy = (s_y0 + s_y1) / 2

        matches: List["Element"] = []

        for cand in candidates:
            c_bbox = _bbox(cand)
            if c_bbox is None:
                continue
            c_x0, c_y0, c_x1, c_y1 = c_bbox

            if mode == "contains":
                if c_x0 <= s_x0 and c_y0 <= s_y0 and c_x1 >= s_x1 and c_y1 >= s_y1:
                    matches.append(cand)
            elif mode == "center":
                if c_x0 <= s_cx <= c_x1 and c_y0 <= s_cy <= c_y1:
                    matches.append(cand)
            elif mode == "overlap":
                # Compute overlap rectangle
                ox0 = max(c_x0, s_x0)
                oy0 = max(c_y0, s_y0)
                ox1 = min(c_x1, s_x1)
                oy1 = min(c_y1, s_y1)
                if ox1 > ox0 and oy1 > oy0:
                    matches.append(cand)

        if not matches:
            return None

        # Pick the smallest-area match
        def _area(obj):
            bb = _bbox(obj)
            if bb is None:
                return float("inf")
            return (bb[2] - bb[0]) * (bb[3] - bb[1])

        matches.sort(key=_area)
        return matches[0]


class HighlightableMixin:
    """
    Mixin that provides the highlighting protocol for elements.

    This protocol enables ElementCollection.show() to work with mixed content
    including FlowRegions and elements from multiple pages by providing a
    standard way to get highlight specifications.
    """

    def get_highlight_specs(self) -> List[Dict[str, Any]]:
        """
        Get highlight specifications for this element.

        Returns a list of dictionaries, each containing:
        - page: The Page object to highlight on
        - page_index: The 0-based index of the page
        - bbox: The bounding box (x0, y0, x1, y1) to highlight
        - polygon: Optional polygon coordinates for non-rectangular highlights
        - element: Reference to the element being highlighted

        For regular elements, this returns a single spec.
        For FlowRegions, this returns specs for all constituent regions.

        Returns:
            List of highlight specification dictionaries
        """
        # Default implementation for regular elements
        page_obj = getattr(self, "page", None)
        if page_obj is None:
            return []

        bbox_value = getattr(self, "bbox", None)
        if bbox_value is None:
            return []

        spec = {
            "page": page_obj,
            "page_index": page_obj.index if hasattr(page_obj, "index") else 0,
            "bbox": bbox_value,
            "element": self,
        }

        # Add polygon if available
        if hasattr(self, "polygon") and getattr(self, "has_polygon", False):
            spec["polygon"] = getattr(self, "polygon")

        return [spec]


class Element(
    ClassificationResultAccessorMixin,
    ServiceHostMixin,
    SelectorHostMixin,
    DirectionalMixin,
    HighlightableMixin,
    Visualizable,
):
    """Base class for all PDF elements.

    This class provides common properties and methods for all PDF elements,
    including text elements, rectangles, lines, images, and other geometric shapes.
    It serves as the foundation for natural-pdf's element system and provides
    spatial navigation, classification, and description capabilities through mixins.

    The Element class wraps underlying pdfplumber objects and extends them with:
    - Spatial navigation methods (left, right, above, below)
    - Bounding box and coordinate properties
    - Classification and description capabilities
    - Polygon support for complex shapes
    - Metadata storage for analysis results

    Coordinates use a top-left origin, like pdfplumber's ``top``/``bottom``:
    - x increases from left to right (``x0``, ``x1``)
    - y increases from top to bottom (``top``, ``bottom``)

    Attributes:
        type: Element type (e.g., 'char', 'line', 'rect', 'image').
        bbox: Bounding box tuple (x0, top, x1, bottom).
        x0: Left x-coordinate.
        top: Top y-coordinate (minimum y).
        x1: Right x-coordinate.
        bottom: Bottom y-coordinate (maximum y).
        width: Element width (x1 - x0).
        height: Element height (bottom - top).
        page: Reference to the parent Page object.
        metadata: Dictionary for storing analysis results and custom data.

    Example:
        ```python
        pdf = npdf.PDF("document.pdf")
        page = pdf.pages[0]

        # Get text elements
        text_elements = page.chars
        for element in text_elements:
            print(f"Text '{element.get_text()}' at {element.bbox}")

        # Spatial navigation
        first_char = page.chars[0]
        region_to_right = first_char.right(size=100)

        # Classification
        element.classify("document_type", model="clip")
        ```

    Note:
        Element objects are typically created automatically when accessing page
        collections (page.chars, page.words, page.rects, etc.). Direct instantiation
        is rarely needed in normal usage.
    """

    def __init__(self, obj: Dict[str, Any], page: "Page"):
        """Initialize base element.

        Creates an Element object that wraps a pdfplumber data object with enhanced
        functionality for spatial navigation, analysis, and classification.

        Args:
            obj: The underlying pdfplumber object dictionary containing element
                properties like coordinates, text, fonts, etc. This typically comes
                from pdfplumber's chars, words, rects, lines, or images collections.
            page: The parent Page object that contains this element and provides
                access to document-level functionality and other elements.

        Note:
            This constructor is typically called automatically when accessing element
            collections through page properties. Direct instantiation is rarely needed.

        Example:
            ```python
            # Elements are usually accessed through page collections
            page = pdf.pages[0]
            chars = page.chars  # Elements created automatically

            # Direct construction (advanced usage)
            pdfplumber_char = page._page.chars[0]  # Raw pdfplumber data
            element = Element(pdfplumber_char, page)
            ```
        """
        self._obj = obj
        self._page = page
        context = getattr(page, "_context", None)
        if context is None:
            context = PDFContext.with_defaults()
        self._init_service_host(context)

        # Containers for per-element metadata and analysis results (e.g., classification)
        self.metadata: Dict[str, Any] = {}
        self._polygon: Optional[List[Tuple[float, float]]] = None
        # Access analysis results via self.analyses property (see below)

    @property
    def type(self) -> str:
        """Element type."""
        return self._obj.get("object_type", "unknown")

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """Bounding box (x0, top, x1, bottom)."""
        return (self.x0, self.top, self.x1, self.bottom)

    @property
    def x0(self) -> float:
        """Left x-coordinate."""
        if self.has_polygon:
            return min(pt[0] for pt in self.polygon)
        return self._obj.get("x0", 0)

    @property
    def top(self) -> float:
        """Top y-coordinate."""
        if self.has_polygon:
            return min(pt[1] for pt in self.polygon)
        return self._obj.get("top", 0)

    @property
    def x1(self) -> float:
        """Right x-coordinate."""
        if self.has_polygon:
            return max(pt[0] for pt in self.polygon)
        return self._obj.get("x1", 0)

    @property
    def bottom(self) -> float:
        """Bottom y-coordinate."""
        if self.has_polygon:
            return max(pt[1] for pt in self.polygon)
        return self._obj.get("bottom", 0)

    @property
    def width(self) -> float:
        """Element width."""
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        """Element height."""
        return self.bottom - self.top

    @property
    def has_polygon(self) -> bool:
        """Check if this element has polygon coordinates."""
        return (
            "polygon" in self._obj and self._obj["polygon"] and len(self._obj["polygon"]) >= 3
        ) or (self._polygon is not None and len(self._polygon) >= 3)

    @property
    def polygon(self) -> List[Tuple[float, float]]:
        """Get polygon coordinates if available, otherwise return rectangle corners."""
        if hasattr(self, "_polygon") and self._polygon:
            return self._polygon
        elif "polygon" in self._obj and self._obj["polygon"]:
            return self._obj["polygon"]
        else:
            # Create rectangle corners as fallback
            return [
                (self._obj.get("x0", 0), self._obj.get("top", 0)),  # top-left
                (self._obj.get("x1", 0), self._obj.get("top", 0)),  # top-right
                (self._obj.get("x1", 0), self._obj.get("bottom", 0)),  # bottom-right
                (self._obj.get("x0", 0), self._obj.get("bottom", 0)),  # bottom-left
            ]

    def is_point_inside(self, x: float, y: float) -> bool:
        """
        Check if a point is inside this element using ray casting algorithm for polygons.

        Args:
            x: X-coordinate to check
            y: Y-coordinate to check

        Returns:
            True if the point is inside the element
        """
        if not self.has_polygon:
            # Use simple rectangle check
            return (self.x0 <= x <= self.x1) and (self.top <= y <= self.bottom)

        # Ray casting algorithm for complex polygons
        poly = self.polygon
        n = len(poly)
        inside = False

        p1x, p1y = poly[0]
        for i in range(1, n + 1):
            p2x, p2y = poly[i % n]
            if y > min(p1y, p2y) and y <= max(p1y, p2y) and x <= max(p1x, p2x):
                if p1y != p2y:
                    xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    @property
    def page(self) -> "Page":
        """Get the parent page."""
        return self._page

    # ------------------------------------------------------------------
    # Region creation helpers
    # ------------------------------------------------------------------

    def create_region(self, x0: float, top: float, x1: float, bottom: float) -> "Region":
        """Create a region on this element's page using absolute coordinates."""

        return self.page.create_region(x0, top, x1, bottom)

    def _reading_order_position(
        self, apply_exclusions: bool
    ) -> Tuple[Sequence["Element"], Optional[int]]:
        """Return the page's elements in reading order and this element's index."""

        page = self.page
        # Look the provider up on the class so stand-in pages (mocks, virtual
        # pages) keep the uncached path.
        provider = getattr(type(page), "_reading_order_elements", None)
        positions = None
        if callable(provider):
            all_elements, positions = provider(page, apply_exclusions=apply_exclusions)
        else:
            all_elements = sorted(
                page.get_elements(apply_exclusions=apply_exclusions), key=reading_order_key
            )
        if positions is not None:
            idx = positions.get(id(self))
            if idx is not None and all_elements[idx] is self:
                return all_elements, idx
            return all_elements, None
        # Compare by object identity since bbox could match multiple elements
        for i, elem in enumerate(all_elements):
            if elem is self:
                return all_elements, i
        return all_elements, None

    def next(
        self,
        selector: Optional[str] = None,
        limit: int = 10,
        apply_exclusions: bool = True,
        **kwargs,
    ) -> Optional["Element"]:
        """
        Find next element in reading order.

        Args:
            selector: Optional selector to filter by
            limit: Maximum number of elements to search through (default: 10)
            apply_exclusions: Whether to apply exclusion regions (default: True)
            **kwargs: Additional parameters for selector filtering (e.g., regex, case)

        Returns:
            Next element or None if not found
        """
        all_elements, idx = self._reading_order_position(apply_exclusions)
        if idx is None:
            # Not on the page, or filtered out by exclusions
            return None

        # Search for next matching element
        if selector:
            # Filter elements after this one
            candidates = all_elements[idx + 1 :]
            # Limit search range for performance
            candidates = candidates[:limit] if limit else candidates

            # Parse the selector and create a filter function
            parsed_selector = parse_selector(selector)
            # Pass relevant kwargs (like regex, case) to the filter function builder
            filter_func = selector_to_filter_func(parsed_selector, **kwargs)

            # Iterate and return the first match
            for candidate in candidates:
                if filter_func(candidate):
                    return candidate
            return None  # No match found

        # No selector, just return the next element if it exists
        elif idx + 1 < len(all_elements):
            return all_elements[idx + 1]

        return None

    def prev(
        self,
        selector: Optional[str] = None,
        limit: int = 10,
        apply_exclusions: bool = True,
        **kwargs,
    ) -> Optional["Element"]:
        """
        Find previous element in reading order.

        Args:
            selector: Optional selector to filter by
            limit: Maximum number of elements to search through (default: 10)
            apply_exclusions: Whether to apply exclusion regions (default: True)
            **kwargs: Additional parameters for selector filtering (e.g., regex, case)

        Returns:
            Previous element or None if not found
        """
        all_elements, idx = self._reading_order_position(apply_exclusions)
        if idx is None:
            # Not on the page, or filtered out by exclusions
            return None

        # Search for previous matching element
        if selector:
            # Select elements before this one
            candidates = all_elements[:idx]
            # Reverse to search backwards from the current element
            candidates = candidates[::-1]
            # Limit search range for performance
            candidates = candidates[:limit] if limit else candidates

            # Parse the selector and create a filter function
            parsed_selector = parse_selector(selector)
            # Pass relevant kwargs (like regex, case) to the filter function builder
            filter_func = selector_to_filter_func(parsed_selector, **kwargs)

            # Iterate and return the first match (from reversed list)
            for candidate in candidates:
                if filter_func(candidate):
                    return candidate
            return None  # No match found

        # No selector, just return the previous element if it exists
        elif idx > 0:
            return all_elements[idx - 1]

        return None

    def nearest(
        self,
        selector: str,
        max_distance: Optional[float] = None,
        apply_exclusions: bool = True,
        **kwargs,
    ) -> Optional["Element"]:
        """
        Find nearest element matching selector.

        Args:
            selector: CSS-like selector string
            max_distance: Maximum distance to search (default: None = unlimited)
            apply_exclusions: Whether to apply exclusion regions (default: True)
            **kwargs: Additional parameters

        Returns:
            Nearest element or None if not found
        """
        # Find matching elements
        matches = self.page.find_all(selector, apply_exclusions=apply_exclusions, **kwargs)
        if not matches:
            return None

        # Calculate distance to center point of this element
        self_center_x = (self.x0 + self.x1) / 2
        self_center_y = (self.top + self.bottom) / 2

        # Calculate distances to each match
        distances = []
        for match in matches:
            if match is self:  # Skip self
                continue

            match_center_x = (match.x0 + match.x1) / 2
            match_center_y = (match.top + match.bottom) / 2

            # Euclidean distance
            distance = (
                (match_center_x - self_center_x) ** 2 + (match_center_y - self_center_y) ** 2
            ) ** 0.5

            # Filter by max_distance if specified
            if max_distance is None or distance <= max_distance:
                distances.append((match, distance))

        # Sort by distance and return the closest
        if distances:
            distances.sort(key=lambda x: x[1])
            return distances[0][0]

        return None

    def until(
        self,
        selector: str,
        include_endpoint: bool = True,
        width: str = "element",
        *,
        text: Optional[Union[str, Sequence[str]]] = None,
        apply_exclusions: bool = True,
        regex: bool = False,
        case: bool = True,
        text_tolerance: Optional[Dict[str, Any]] = None,
        auto_text_tolerance: Optional[Dict[str, Any]] = None,
        reading_order: bool = True,
    ) -> "Region":
        """
        Select content from this element until matching selector.

        Args:
            selector: CSS-like selector string
            include_endpoint: Whether to include the endpoint element in the region (default: True)
            width: Width mode - "element" to use element widths or "full" for full page width
            text: Optional text shortcut passed to ``page.find``.
            apply_exclusions: Whether to honour exclusion zones during the lookup.
            regex: Whether text matching should use regular expressions.
            case: Whether text matching should be case-sensitive.
            text_tolerance: Optional tolerance overrides for text matching.
            auto_text_tolerance: Optional overrides for automatic tolerance.
            reading_order: Whether matches should be sorted in reading order when relevant.

        Returns:
            Region object representing the selected content
        """
        from natural_pdf.elements.region import Region

        # Find the target element
        target = self.page.find(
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
            # If target not found, return a region with just this element
            return Region(self.page, self.bbox)

        # Use full page width if requested
        if width == "full":
            x0 = 0
            x1 = self.page.width
            # Determine vertical bounds based on element positions
            if target.top >= self.bottom:  # Target is below this element
                top = self.top
                bottom = (
                    target.bottom if include_endpoint else target.top - 1
                )  # Subtract 1 pixel when excluding
            else:  # Target is above this element
                top = (
                    target.top if include_endpoint else target.bottom + 1
                )  # Add 1 pixel when excluding
                bottom = self.bottom
            return Region(self.page, (x0, top, x1, bottom))

        # Otherwise use element-based width
        # Determine the correct order for creating the region
        # If the target is below this element (normal reading order)
        if target.top >= self.bottom:
            x0 = min(self.x0, target.x0 if include_endpoint else target.x1)
            x1 = max(self.x1, target.x1 if include_endpoint else target.x0)
            top = self.top
            bottom = (
                target.bottom if include_endpoint else target.top - 1
            )  # Subtract 1 pixel when excluding
        # If the target is above this element (reverse reading order)
        elif target.bottom <= self.top:
            x0 = min(self.x0, target.x0 if include_endpoint else target.x1)
            x1 = max(self.x1, target.x1 if include_endpoint else target.x0)
            top = (
                target.top if include_endpoint else target.bottom + 1
            )  # Add 1 pixel when excluding
            bottom = self.bottom
        # If they're side by side, use the horizontal version
        elif target.x0 >= self.x1:  # Target is to the right
            x0 = self.x0
            x1 = target.x1 if include_endpoint else target.x0
            top = min(self.top, target.top if include_endpoint else target.bottom)
            bottom = max(self.bottom, target.bottom if include_endpoint else target.top)
        else:  # Target is to the left
            x0 = target.x0 if include_endpoint else target.x1
            x1 = self.x1
            top = min(self.top, target.top if include_endpoint else target.bottom)
            bottom = max(self.bottom, target.bottom if include_endpoint else target.top)

        region = Region(self.page, (x0, top, x1, bottom))
        region.source_element = self
        setattr(region, "end_element", target)
        return region

    # Note: select_until method removed in favor of until()

    def attr(self, name: str) -> Any:
        """
        Get an attribute value from this element.

        This method provides a consistent interface for attribute access that works
        on both individual elements and collections. When called on a single element,
        it simply returns the attribute value. When called on collections, it extracts
        the attribute from all elements.

        Args:
            name: The attribute name to retrieve (e.g., 'text', 'size', 'width')

        Returns:
            The attribute value, or None if the attribute doesn't exist

        Examples:
            # On a single element
            element = page.find('text:contains("Title")')
            size = element.attr('size')  # Same as element.size

            # On a collection (defined in ApplyMixin)
            elements = page.find_all('text')
            sizes = elements.attr('size')  # [12, 10, 14, ...]

            # Consistent API for both
            result = obj.attr('text')  # Works whether obj is element or collection
        """
        return getattr(self, name, None)

    def extract_text(self) -> Literal[""]:
        """Return an empty string because this element has no textual content."""

        return ""

    # Note: extract_text_compat method removed

    def highlight(
        self,
        label: str = "",
        color: Optional[Tuple[float, float, float]] = None,
        use_color_cycling: bool = True,
        annotate: Optional[List[str]] = None,
        existing: str = "append",
    ) -> None:
        """Highlight the element with the specified colour.

        Highlight the element on the page.
        """

        # Access the correct highlighter service
        highlighter = self.page._highlighter

        # Prepare common arguments
        highlight_args = {
            "page_index": self.page.index,
            "color": color,
            "label": label,
            "use_color_cycling": use_color_cycling,
            "element": self,  # Pass the element itself so attributes can be accessed
            "annotate": annotate,
            "existing": existing,
        }

        # Call the appropriate service method based on geometry
        if self.has_polygon:
            highlight_args["polygon"] = self.polygon
            highlighter.add_polygon(**highlight_args)
        else:
            highlight_args["bbox"] = self.bbox
            highlighter.add(**highlight_args)

        return None

    def exclude(self):
        """
        Exclude this element from text extraction and other operations.

        For Region elements, this excludes everything within the region's bounds.
        For other elements (like TextElement), this excludes only the specific element,
        not the entire area it occupies.
        """
        from natural_pdf.elements.region import Region

        # Use 'region' method for Region objects, 'element' method for everything else
        if isinstance(self, Region):
            method = "region"
        else:
            method = "element"

        self.page.add_exclusion(self, method=method)

    def _get_render_specs(
        self,
        mode: Literal["show", "render"] = "show",
        color: Optional[Union[str, Tuple[int, int, int]]] = None,
        highlights: Optional[Union[List[Dict[str, Any]], bool]] = None,
        crop: Union[bool, int, str, "Region", Literal["wide"]] = False,
        crop_bbox: Optional[Tuple[float, float, float, float]] = None,
        label: Optional[str] = None,
        **kwargs,
    ) -> List[RenderSpec]:
        """Get render specifications for this element.

        Args:
            mode: Rendering mode - 'show' includes highlights, 'render' is clean
            color: Color for highlighting this element in show mode
            highlights: Additional highlight groups to show, or False to disable all highlights
            crop: Cropping mode:
                - False: No cropping (default)
                - True: Tight crop to element bounds
                - int: Padding in pixels around element
                - 'wide': Full page width, cropped vertically to element
                - Region: Crop to the bounds of another region
            crop_bbox: Explicit crop bounds
            label: Optional label for this element
            **kwargs: Additional parameters

        Returns:
            List with single RenderSpec for this element's page
        """
        if not hasattr(self, "page") or self.page is None:
            return []

        spec = RenderSpec(page=self.page)

        # Handle cropping
        if crop_bbox:
            spec.crop_bbox = crop_bbox
        elif crop:
            from natural_pdf.elements.region import Region

            # Get element bounds as starting point
            bbox_obj = getattr(self, "bbox", None)
            if isinstance(bbox_obj, SequenceABC) and len(bbox_obj) >= 4:
                x0, y0, x1, y1 = (
                    float(bbox_obj[0]),
                    float(bbox_obj[1]),
                    float(bbox_obj[2]),
                    float(bbox_obj[3]),
                )

                if crop is True:
                    # Tight crop to element bounds
                    spec.crop_bbox = (x0, y0, x1, y1)
                elif isinstance(crop, (int, float)):
                    # Add padding around element
                    padding = float(crop)
                    page_x0, page_top, page_x1, page_bottom = getattr(
                        self.page, "_bounds", (0.0, 0.0, self.page.width, self.page.height)
                    )
                    spec.crop_bbox = (
                        max(page_x0, x0 - padding),
                        max(page_top, y0 - padding),
                        min(page_x1, x1 + padding),
                        min(page_bottom, y1 + padding),
                    )
                elif crop == "wide":
                    # Full page width, cropped vertically to element
                    page_x0, _, page_x1, _ = getattr(
                        self.page, "_bounds", (0.0, 0.0, self.page.width, self.page.height)
                    )
                    spec.crop_bbox = (page_x0, y0, page_x1, y1)
                elif isinstance(crop, Region):
                    # Crop to another region's bounds
                    spec.crop_bbox = crop.bbox

        # Add highlight in show mode (unless explicitly disabled with highlights=False)
        if mode == "show" and highlights is not False:
            # Only highlight this element if:
            # 1. We're not cropping, OR
            # 2. We're cropping but color was explicitly specified, OR
            # 3. We're cropping to another region (not tight crop)
            if not crop or color is not None or (crop and not isinstance(crop, bool)):
                # Use provided label or generate one
                element_label = label if label is not None else self.__class__.__name__

                spec.add_highlight(
                    element=self,
                    color=color or "red",  # Default red for single element
                    label=element_label,
                )

            add_explicit_highlights_to_spec(spec, highlights, default_color=color, page=self.page)
        elif mode == "render":
            add_explicit_highlights_to_spec(spec, highlights, default_color=color, page=self.page)

        return [spec]

    def save(
        self,
        filename: str,
        resolution: Optional[float] = None,
        labels: bool = True,
        legend_position: str = "right",
    ) -> "Element":
        """
        Save the page with this element highlighted to an image file.

        Args:
            filename: Path to save the image to
            resolution: Resolution in DPI for rendering (default: uses global options, fallback to 144 DPI)
            labels: Whether to include a legend for labels
            legend_position: Position of the legend

        Returns:
            Self for method chaining
        """
        # Apply global options as defaults
        image_config = cast(_ImageConfig, natural_pdf.options.image)
        if resolution is None:
            default_resolution = image_config.resolution
            resolution = float(default_resolution) if default_resolution is not None else 144.0
        # Save the highlighted image
        self.page.save_image(
            filename, resolution=resolution, labels=labels, legend_position=legend_position
        )
        return self

    def __add__(self, other: Union["Element", "ElementCollection"]) -> "ElementCollection":
        """Add elements together to create an ElementCollection.

        This allows intuitive combination of elements using the + operator:
        ```python
        complainant = section.find("text:contains(Complainant)").right(until='text')
        dob = section.find("text:contains(DOB)").right(until='text')
        combined = complainant + dob  # Creates ElementCollection with both regions
        ```

        Args:
            other: Another Element or ElementCollection to combine with this element

        Returns:
            ElementCollection containing all elements
        """
        from natural_pdf.elements.element_collection import ElementCollection
        from natural_pdf.elements.region import Region

        # Create a list starting with self
        elements: List[Union["Element", Region]] = [self]

        # Add the other element(s)
        if isinstance(other, (Element, Region)):
            elements.append(other)
        elif isinstance(other, ElementCollection):
            elements.extend(other)
        elif hasattr(other, "__iter__") and not isinstance(other, (str, bytes)):
            # Handle other iterables but exclude strings
            elements.extend(other)
        else:
            raise TypeError(f"Cannot add Element with {type(other)}")

        return ElementCollection(elements)

    def __radd__(self, other: Union["Element", "ElementCollection"]) -> "ElementCollection":
        """Right-hand addition to support ElementCollection + Element."""
        if other == 0:
            # This handles sum() which starts with 0
            from natural_pdf.elements.element_collection import ElementCollection

            return ElementCollection([self])
        return self.__add__(other)

    def __repr__(self) -> str:
        """String representation of the element."""
        return f"<{self.__class__.__name__} bbox={self.bbox}>"

    # ------------------------------------------------------------------
    # ClassificationMixin requirements
    # ------------------------------------------------------------------

    def _get_classification_content(self, model_type: str, **kwargs):  # type: ignore[override]
        """Return either text or an image, depending on model_type (text|vision)."""
        if model_type == "text":
            text_content = self.extract_text()
            if not text_content or text_content.isspace():
                raise ValueError(
                    "Cannot classify element with 'text' model: No text content found."
                )
            return text_content

        elif model_type == "vision":
            # Delegate to Region implementation via a temporary expand()
            resolution = kwargs.get("resolution", 150)

            # Use render() for clean image without highlights
            return self.expand().render(
                resolution=resolution,
                crop=True,
            )
        else:
            raise ValueError(f"Unsupported model_type for classification: {model_type}")

    def update_text(self, *args, **kwargs):
        return self.services.text.update_text(self, *args, **kwargs)

    def update_ocr(self, *args, **kwargs):
        return self.services.text.update_ocr(self, *args, **kwargs)

    def correct_ocr(self, *args, **kwargs):
        return self.services.text.correct_ocr(self, *args, **kwargs)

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
            labels,
            model=model,
            using=using,
            min_confidence=min_confidence,
            analysis_key=analysis_key,
            multi_label=multi_label,
            **kwargs,
        )

    def to_llm(self, **kwargs) -> str:
        """Return an LLM-optimized text representation of this element."""
        return self.services.to_llm.to_llm(self, **kwargs)

    def describe(self, *args, **kwargs):
        return self.services.describe.describe(self, *args, **kwargs)

    def inspect(self, *args, **kwargs):
        return self.services.describe.inspect(self, *args, **kwargs)

    # ------------------------------------------------------------------
    # Unified analysis storage (maps to metadata["analysis"])
    # ------------------------------------------------------------------

    @property
    def analyses(self) -> Dict[str, Any]:
        """Dictionary holding model-generated analysis objects (classification, extraction, …)."""
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        return self.metadata.setdefault("analysis", {})

    @analyses.setter
    def analyses(self, value: Dict[str, Any]):
        if not hasattr(self, "metadata") or self.metadata is None:
            self.metadata = {}
        self.metadata["analysis"] = value
