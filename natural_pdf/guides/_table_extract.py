"""Table extraction orchestration for Guides."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Union
from uuid import uuid4

from natural_pdf.core.exclusion_mixin import exclusion_evaluation_scope
from natural_pdf.elements.element_collection import ElementCollection

from ._targets import iter_page_regions, resolve_cleanup_pages

if TYPE_CHECKING:
    from natural_pdf.core.page import Page
    from natural_pdf.core.page_collection import PageCollection
    from natural_pdf.elements.region import Region
    from natural_pdf.tables.result import TableResult


def strip_leading_blank_rows(rows):
    for index, row in enumerate(rows):
        if any(cell is not None and (not isinstance(cell, str) or cell.strip()) for cell in row):
            del rows[:index]
            return
    rows.clear()


def extend_table_rows(combined, result, header, skip_repeating_headers):
    rows = list(result)
    if (header is not None and header is not False) or skip_repeating_headers:
        strip_leading_blank_rows(rows)
    if (
        combined
        and rows
        and (
            skip_repeating_headers is True
            or (skip_repeating_headers is None and header in ("first", "all"))
        )
        and rows[0] == (header if isinstance(header, list) else combined[0])
    ):
        rows = rows[1:]
    combined.extend(rows)


def extract_table_from_guides(
    guides: Any,
    *,
    target: Optional[
        Union[
            "Page",
            "Region",
            "PageCollection",
            "ElementCollection",
            List[Union["Page", "Region"]],
        ]
    ] = None,
    source: str = "guides_temp",
    cell_padding: float = 0.5,
    include_outer_boundaries: bool = False,
    method: Optional[str] = None,
    table_settings: Optional[dict] = None,
    use_ocr: bool = False,
    ocr_config: Optional[dict] = None,
    text_options: Optional[Dict] = None,
    cell_extraction_func: Optional[Callable[["Region"], Optional[str]]] = None,
    cell_extract: Literal["text", "words"] = "text",
    cell_overlap: Literal["center", "full", "partial"] = "center",
    cell_newlines: Union[bool, str] = True,
    show_progress: bool = False,
    content_filter: Optional[Union[str, Callable[[str], bool], List[str]]] = None,
    apply_exclusions: bool = True,
    multi_page: Literal["auto", True, False] = "auto",
    header: Union[str, List[str], None] = "first",
    skip_repeating_headers: Optional[bool] = None,
    structure_engine: Optional[str] = None,
) -> "TableResult":
    from natural_pdf.core.page_collection import PageCollection

    target_obj = target if target is not None else guides.context
    if target_obj is None:
        raise ValueError("No target object available. Provide target parameter or context.")

    # Every cell re-reads exclusions; evaluate each page's exclusions once.
    with exclusion_evaluation_scope(target_obj):
        options = dict(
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
            structure_engine=structure_engine,
        )
        if isinstance(target_obj, (PageCollection, ElementCollection, list)):
            return guides._extract_table_from_collection(
                elements=target_obj,
                source=source,
                cell_padding=cell_padding,
                include_outer_boundaries=include_outer_boundaries,
                multi_page=multi_page,
                header=header,
                skip_repeating_headers=skip_repeating_headers,
                **options,
            )

        cleanup_pages = resolve_cleanup_pages(target_obj)

        has_verticals = len(guides.vertical) > 0
        has_horizontals = len(guides.horizontal) > 0

        if (has_verticals and not has_horizontals) or (has_horizontals and not has_verticals):
            table_result = guides._extract_with_table_service(
                target_obj,
                verticals=list(guides.vertical) if has_verticals else None,
                horizontals=list(guides.horizontal) if has_horizontals else None,
                **options,
            )

            guides._assign_headers_from_rows(table_result, header)
            return table_result

        source = f"{source}_{uuid4().hex}"
        try:
            grid_result = guides.build_grid(
                target=target_obj,
                source=source,
                cell_padding=cell_padding,
                include_outer_boundaries=include_outer_boundaries,
                multi_page=multi_page,
            )

            table_region = grid_result["regions"]["table"]
            if table_region is None:
                raise ValueError(
                    "No table region was created from the guides. Check that you have both vertical and horizontal guides."
                )

            from natural_pdf.flows.region import FlowRegion

            if isinstance(table_region, FlowRegion):
                table_region = list(table_region.constituent_regions)
            tables = table_region if isinstance(table_region, list) else [table_region]
            if not tables:
                raise ValueError("No table regions were created from the guides.")

            from natural_pdf.tables.result import TableResult

            combined = []
            for table in tables:
                result = guides._extract_with_table_service(table, **options)
                extend_table_rows(combined, result, header, skip_repeating_headers)
            table_result = TableResult(combined)
            guides._assign_headers_from_rows(table_result, header)
            return table_result
        finally:
            for page in cleanup_pages:
                for region in iter_page_regions(page):
                    if region.source == source:
                        page.remove_element(region, element_type="regions")
