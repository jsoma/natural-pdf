"""
Final test to verify include_boundaries is working correctly.
"""

import natural_pdf as npdf

BOUNDARY = "text:contains(Section)"


def test_include_boundaries():
    """include_boundaries decides whether the boundary headers belong to the section."""
    pdf = npdf.PDF("pdfs/sections.pdf")
    try:
        # The selector must match real headers, or every assertion below is vacuous.
        assert len(pdf.find_all(BOUNDARY)) >= 2

        sections = {
            mode: pdf.get_sections(BOUNDARY, include_boundaries=mode)
            for mode in ("both", "start", "end", "none")
        }
        for mode, found in sections.items():
            assert found, f"No sections found with include_boundaries={mode!r}"

        first = {mode: found[0] for mode, found in sections.items()}
        text = {mode: section.extract_text() for mode, section in first.items()}

        # The first section runs from the "Section 1" header to the "Section 2" header.
        assert "Section 1" in text["both"] and "Section 2" in text["both"]
        assert "Section 1" in text["start"] and "Section 2" not in text["start"]
        assert "Section 1" not in text["end"] and "Section 2" in text["end"]
        assert "Section 1" not in text["none"] and "Section 2" not in text["none"]
        for mode in text:
            assert "ABC" in text[mode], f"Body text missing with include_boundaries={mode!r}"

        # Excluding a boundary shrinks the section's box on that side.
        both, none = first["both"].bbox, first["none"].bbox
        assert none[1] > both[1], "'none' should start below 'both'"
        assert none[3] < both[3], "'none' should end above 'both'"
    finally:
        pdf.close()
