import math
from typing import Optional

import pytest
from pydantic import Field, create_model

from natural_pdf import PDF
from natural_pdf.extraction.result import StructuredDataResult
from natural_pdf.flows import Flow
from natural_pdf.flows.collections import FlowRegionCollection


@pytest.mark.parametrize("pdf_path", ["pdfs/multicolumn.pdf"])
def test_flow_region_directional_methods(pdf_path):
    """Validate .above(), .below() and .expand() on FlowRegion with multi-column flow."""

    pdf = PDF(pdf_path)
    page = pdf.pages[0]

    # Split page into three equal-width column regions
    col_width = page.width / 3
    columns = [page.region(left=i * col_width, width=col_width) for i in range(3)]

    # Construct a vertical flow over the columns (reading order: col0 → col1 → col2)
    flow = Flow(columns, arrangement="vertical")

    # Pick the section between the first two bold headings
    region = flow.find("text:bold").below(until="text:bold")

    # Helper to round bboxes for comparison
    def round_bbox(bbox):
        return tuple(round(v, 1) if isinstance(v, float) else v for v in bbox)

    def get_bboxes(fr):
        return [round_bbox(r.bbox) for r in fr.constituent_regions]

    # Expected reference bboxes between the first two bold headings
    # ("Table one" at bottom 286.3 and "Table two" at bottom 359.1).
    expected_region = [
        (0.0, 286.4, 204.0, 792.0),
        (204.0, 0.0, 408.0, 359.1),
    ]
    expected_above = [(0.0, 0.0, 204.0, 286.3)]
    expected_below = [(204.0, 359.1, 408.0, 792.0)]
    expected_expanded = [
        (0.0, 186.4, 204.0, 792.0),
        (204.0, 0.0, 408.0, 359.1),
    ]

    # Compare helpers ---------------------------------------------------
    def assert_bboxes_close(result, expected, tol=1.5):
        assert len(result) == len(expected), f"Expected {len(expected)} boxes, got {len(result)}"
        for got, exp in zip(result, expected):
            assert all(
                math.isclose(g, e, abs_tol=tol) for g, e in zip(got, exp)
            ), f"BBox {got} differs from expected {exp} (tol={tol})"

    # Assertions --------------------------------------------------------
    assert_bboxes_close(get_bboxes(region), expected_region)
    assert_bboxes_close(get_bboxes(region.above()), expected_above)
    assert_bboxes_close(get_bboxes(region.below()), expected_below)
    assert_bboxes_close(get_bboxes(region.expand(top=100)), expected_expanded)


def test_flow_region_collection_directional_methods():
    pdf = PDF("pdfs/multicolumn.pdf")
    page = pdf.pages[0]

    col_width = page.width / 3
    columns = [page.region(left=i * col_width, width=col_width) for i in range(3)]
    flow = Flow(columns, arrangement="vertical")

    region = flow.find("text:bold").below(until="text:bold")
    collection = FlowRegionCollection([region])

    def collect_bboxes(flow_region):
        return [tuple(round(v, 2) for v in reg.bbox) for reg in flow_region.constituent_regions]

    expected_below = region.below(height=120.0, include_source=False)
    result_below = collection.below(height=120.0, include_source=False)
    assert len(result_below.flow_regions) == 1
    assert collect_bboxes(result_below.first) == collect_bboxes(expected_below)

    expected_above = region.above(height=150.0, include_source=False)
    result_above = collection.above(height=150.0, include_source=False)
    assert len(result_above.flow_regions) == 1
    assert collect_bboxes(result_above.first) == collect_bboxes(expected_above)


def test_flow_region_collection_within_requires_region():
    pdf = PDF("pdfs/multicolumn.pdf")
    flow = Flow([pdf.pages[0]], arrangement="vertical")
    region = flow.find("text:bold").below(until="text:bold")
    collection = FlowRegionCollection([region])

    with pytest.raises(TypeError, match="expects a Region"):
        collection.below(within=region)


def _make_answer_result(answer: str, confidence: float = 0.5) -> StructuredDataResult:
    schema = create_model(
        "_QA",
        answer=(Optional[str], Field(None)),
        answer_confidence=(Optional[float], Field(None)),
    )
    instance = schema(answer=answer, answer_confidence=confidence)
    return StructuredDataResult(
        data=instance,
        success=True,
        error_message=None,
        raw_output=None,
        model_used="test",
    )


def test_flow_region_collection_qa(monkeypatch):
    pdf = PDF("pdfs/multicolumn.pdf")
    try:
        page = pdf.pages[0]
        col_width = page.width / 3
        columns = [page.region(left=i * col_width, width=col_width) for i in range(3)]
        flow = Flow(columns, arrangement="vertical")

        anchor = flow.find("text:bold")
        assert anchor is not None
        primary_region = anchor.below(until="text:bold")
        secondary_region = primary_region.below(height=120.0, include_source=False)
        collection = FlowRegionCollection([primary_region, secondary_region])

        call_count = 0

        def fake_extract(**kwargs):
            nonlocal call_count
            call_count += 1
            # Return different confidence for different regions
            if call_count <= len(primary_region.constituent_regions):
                return _make_answer_result("first-answer", confidence=0.25)
            return _make_answer_result("second-answer", confidence=0.9)

        # Patch extract on all constituent regions
        for region in primary_region.constituent_regions:
            monkeypatch.setattr(region, "extract", fake_extract)
        for region in secondary_region.constituent_regions:
            monkeypatch.setattr(region, "extract", fake_extract)

        result = collection.ask("Which region?", min_confidence=0.0)
        assert isinstance(result, StructuredDataResult)
        assert result.answer in ("first-answer", "second-answer")
    finally:
        pdf.close()


def test_mutating_parts_updates_bounds_and_occurrence_labels(practice_pdf_fresh):
    from natural_pdf.flows.region import FlowRegion

    page = practice_pdf_fresh.pages[0]
    first = page.region(0, 0, 10, 10)
    second = page.region(15, 15, 20, 20)
    flow = FlowRegion(None, [first])
    assert flow.bbox == first.bbox
    flow.parts.extend([second, first])
    assert flow.bbox == (0, 0, 20, 20)
    spec, = flow._get_render_specs(mode="show")
    assert [h["label"] for h in spec.highlights] == ["FlowPart_1", "FlowPart_2", "FlowPart_3"]
