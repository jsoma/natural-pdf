"""Tests for citation/grounding support in structured extraction."""

import re
from typing import List, Optional
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel, Field

from natural_pdf.extraction.citations import (
    add_line_numbers,
    build_char_to_element_map,
    build_citation_prompt,
    build_shadow_schema,
    resolve_citations,
    split_shadow_result,
)
from natural_pdf.extraction.result import FieldResult, StructuredDataResult
from natural_pdf.text.contracts import ExtractedText, SourceTextSegment


# ------------------------------------------------------------------ #
# Test schemas
# ------------------------------------------------------------------ #
class InvoiceSchema(BaseModel):
    invoice_number: str = Field(description="The invoice number")
    date: Optional[str] = None
    total: str = Field(description="Total amount")


class SimpleSchema(BaseModel):
    name: str
    age: str


class ListSchema(BaseModel):
    items: List[str] = Field(default_factory=list, description="Line items")
    summary: str = Field(description="Summary text")


# ------------------------------------------------------------------ #
# add_line_numbers
# ------------------------------------------------------------------ #
class TestAddLineNumbers:
    def test_basic(self):
        text = "Hello\nWorld\nFoo"
        numbered, line_map = add_line_numbers(text)
        assert "L0: Hello" in numbered
        assert "L1: World" in numbered
        assert "L2: Foo" in numbered
        assert line_map[0] == "Hello"
        assert line_map[1] == "World"
        assert line_map[2] == "Foo"

    def test_single_line(self):
        numbered, line_map = add_line_numbers("Only one line")
        assert numbered == "L0: Only one line"
        assert line_map == {0: "Only one line"}

    def test_dynamic_padding(self):
        lines = [f"Line {i}" for i in range(105)]
        text = "\n".join(lines)
        numbered, line_map = add_line_numbers(text)
        assert "L000: Line 0" in numbered
        assert "L009: Line 9" in numbered
        assert "L099: Line 99" in numbered
        assert "L104: Line 104" in numbered
        assert len(line_map) == 105

    def test_empty_lines_preserved(self):
        text = "Line A\n\nLine C"
        numbered, line_map = add_line_numbers(text)
        lines = numbered.split("\n")
        assert len(lines) == 3
        assert line_map[1] == ""

    def test_empty_string(self):
        numbered, line_map = add_line_numbers("")
        assert numbered == "L0: "
        assert line_map == {0: ""}


# ------------------------------------------------------------------ #
# build_shadow_schema
# ------------------------------------------------------------------ #
class TestBuildShadowSchema:
    def test_flat_schema(self):
        Shadow = build_shadow_schema(SimpleSchema)
        fields = set(Shadow.model_fields.keys())
        assert "name" in fields
        assert "name_source_lines" in fields
        assert "age" in fields
        assert "age_source_lines" in fields

    def test_optional_fields(self):
        Shadow = build_shadow_schema(InvoiceSchema)
        fields = set(Shadow.model_fields.keys())
        assert "invoice_number" in fields
        assert "invoice_number_source_lines" in fields
        assert "date" in fields
        assert "date_source_lines" in fields

    def test_list_fields(self):
        Shadow = build_shadow_schema(ListSchema)
        fields = set(Shadow.model_fields.keys())
        assert "items" in fields
        assert "items_source_lines" in fields

    def test_source_fields_are_optional_list_int(self):
        Shadow = build_shadow_schema(SimpleSchema)
        instance = Shadow(name="test", age="25")
        assert instance.name_source_lines is None

    def test_shadow_schema_instantiation(self):
        Shadow = build_shadow_schema(SimpleSchema)
        instance = Shadow(
            name="Alice",
            name_source_lines=[1],
            age="30",
            age_source_lines=[2],
        )
        assert instance.name == "Alice"
        assert instance.name_source_lines == [1]


# ------------------------------------------------------------------ #
# build_citation_prompt
# ------------------------------------------------------------------ #
class TestBuildCitationPrompt:
    def test_default_prompt(self):
        prompt = build_citation_prompt(None, SimpleSchema)
        assert "SimpleSchema" in prompt
        assert "line numbers" in prompt.lower() or "_source_lines" in prompt

    def test_custom_prompt_preserved(self):
        custom = "Extract invoice details carefully."
        prompt = build_citation_prompt(custom, InvoiceSchema)
        assert prompt.startswith(custom)
        assert "_source_lines" in prompt

    def test_contains_example(self):
        prompt = build_citation_prompt(None, SimpleSchema)
        assert "L03:" in prompt or "Lnn:" in prompt or "line" in prompt.lower()


# ------------------------------------------------------------------ #
# build_char_to_element_map
# ------------------------------------------------------------------ #
class TestBuildCharToElementMap:
    def test_basic_mapping(self):
        cd1 = {"text": "H", "x0": 0}
        cd2 = {"text": "i", "x0": 5}
        cd3 = {"text": "!", "x0": 10}

        word1 = MagicMock()
        word1._char_dicts = [cd1, cd2]
        word2 = MagicMock()
        word2._char_dicts = [cd3]

        mapping = build_char_to_element_map([word1, word2])
        assert mapping[id(cd1)] is word1
        assert mapping[id(cd2)] is word1
        assert mapping[id(cd3)] is word2

    def test_empty_words(self):
        assert build_char_to_element_map([]) == {}

    def test_words_without_char_dicts(self):
        word = MagicMock(spec=[])
        assert build_char_to_element_map([word]) == {}


# ------------------------------------------------------------------ #
# split_shadow_result
# ------------------------------------------------------------------ #
class TestSplitShadowResult:
    def test_only_user_fields(self):
        Shadow = build_shadow_schema(SimpleSchema)
        shadow_instance = Shadow(
            name="Alice",
            name_source_lines=[1],
            age="30",
            age_source_lines=[2],
        )
        user_data = split_shadow_result(shadow_instance, SimpleSchema)
        assert isinstance(user_data, SimpleSchema)
        assert user_data.name == "Alice"
        assert user_data.age == "30"
        assert not hasattr(user_data, "name_source_lines")

    def test_preserves_optional_none(self):
        Shadow = build_shadow_schema(InvoiceSchema)
        shadow_instance = Shadow(
            invoice_number="INV-001",
            invoice_number_source_lines=[1],
            date=None,
            date_source_lines=None,
            total="$100",
            total_source_lines=[5],
        )
        user_data = split_shadow_result(shadow_instance, InvoiceSchema)
        assert user_data.invoice_number == "INV-001"
        assert user_data.date is None
        assert user_data.total == "$100"


# ------------------------------------------------------------------ #
# resolve_citations (with real TextMap)
# ------------------------------------------------------------------ #
class TestResolveCitations:
    def _make_textmap_and_elements(self):
        from pdfplumber.utils.text import chars_to_textmap

        line1 = "Invoice #12345"
        line2 = "Date: 2024-01-01"
        char_dicts = []
        words = []

        x = 10
        word_chars = []
        for ch in line1:
            cd = {
                "text": ch,
                "x0": x,
                "x1": x + 7,
                "top": 10,
                "bottom": 20,
                "doctop": 10,
                "upright": True,
                "fontname": "Arial",
                "size": 12,
                "object_type": "char",
            }
            char_dicts.append(cd)
            word_chars.append(cd)
            x += 7

        word1 = MagicMock()
        word1._char_dicts = list(word_chars)
        word1.bbox = (10, 10, x, 20)
        words.append(word1)

        x = 10
        word_chars2 = []
        for ch in line2:
            cd = {
                "text": ch,
                "x0": x,
                "x1": x + 7,
                "top": 30,
                "bottom": 40,
                "doctop": 30,
                "upright": True,
                "fontname": "Arial",
                "size": 12,
                "object_type": "char",
            }
            char_dicts.append(cd)
            word_chars2.append(cd)
            x += 7

        word2 = MagicMock()
        word2._char_dicts = list(word_chars2)
        word2.bbox = (10, 30, x, 40)
        words.append(word2)

        textmap = chars_to_textmap(
            char_dicts,
            layout=False,
            x_tolerance=5,
            y_tolerance=5,
        )
        return textmap, words, char_dicts

    def test_exact_match(self):
        textmap, words, _ = self._make_textmap_and_elements()
        char_to_elem = build_char_to_element_map(words)
        text = "Invoice #12345\nDate: 2024-01-01"
        _, line_map = add_line_numbers(text)

        # Use dict with _source_lines (line numbers)
        shadow_data = {
            "name_source_lines": [0],
            "age_source_lines": [1],
        }

        citations = resolve_citations(
            shadow_data=shadow_data,
            user_schema=SimpleSchema,
            line_map=line_map,
            textmap_info=textmap,
            char_to_element_map=char_to_elem,
        )
        assert len(citations["name"]) > 0
        assert len(citations["age"]) > 0

    def test_no_source_quotes(self):
        textmap, words, _ = self._make_textmap_and_elements()
        char_to_elem = build_char_to_element_map(words)
        text = "Invoice #12345\nDate: 2024-01-01"
        _, line_map = add_line_numbers(text)

        shadow_data = {
            "name_source_lines": None,
            "age_source_lines": None,
        }

        citations = resolve_citations(
            shadow_data=shadow_data,
            user_schema=SimpleSchema,
            line_map=line_map,
            textmap_info=textmap,
            char_to_element_map=char_to_elem,
        )
        assert len(citations["name"]) == 0
        assert len(citations["age"]) == 0

    def test_result_offsets_disambiguate_repeated_identical_lines(self):
        from pdfplumber.utils.text import chars_to_textmap

        chars = []
        words = []
        for top in (10, 30):
            line_chars = []
            for index, character in enumerate("same"):
                char = {
                    "text": character,
                    "x0": 10 + index * 7,
                    "x1": 17 + index * 7,
                    "top": top,
                    "bottom": top + 10,
                    "doctop": top,
                    "upright": True,
                    "fontname": "Arial",
                    "size": 12,
                    "object_type": "char",
                }
                chars.append(char)
                line_chars.append(char)
            word = MagicMock()
            word._char_dicts = line_chars
            word.bbox = (10, top, 38, top + 10)
            words.append(word)

        textmap = chars_to_textmap(chars, layout=False, x_tolerance=5, y_tolerance=5)
        result = ExtractedText(
            text=textmap.as_string,
            segments=(
                SourceTextSegment(
                    output_start=0,
                    output_end=len(textmap.as_string),
                    source=object(),
                    textmap=textmap,
                    words=tuple(words),
                ),
            ),
        )
        _, line_map = add_line_numbers(result.text)

        citations = resolve_citations(
            shadow_data={"name_source_lines": [1, 1], "age_source_lines": None},
            user_schema=SimpleSchema,
            line_map=line_map,
            textmap_info=result,
            char_to_element_map=build_char_to_element_map(words),
        )

        assert list(citations["name"]) == [words[1]]


# ------------------------------------------------------------------ #
# FieldResult
# ------------------------------------------------------------------ #
class TestFieldResult:
    def test_str(self):
        fr = FieldResult(value="hello", citations=None)
        assert str(fr) == "hello"

    def test_repr(self):
        fr = FieldResult(value="hello", citations=[])
        assert "hello" in repr(fr)


# ------------------------------------------------------------------ #
# StructuredDataResult
# ------------------------------------------------------------------ #
class TestStructuredDataResult:
    def _make_result(self, with_citations=False):
        data = SimpleSchema(name="Alice", age="30")
        citations = None
        if with_citations:
            from natural_pdf.elements.element_collection import ElementCollection

            citations = {
                "name": ElementCollection([]),
                "age": ElementCollection([]),
            }
        return StructuredDataResult(
            data=data,
            success=True,
            citations=citations,
        )

    def test_attribute_access(self):
        result = self._make_result()
        assert result.name == "Alice"
        assert result.age == "30"

    def test_attribute_error_for_unknown(self):
        result = self._make_result()
        with pytest.raises(AttributeError, match="no field"):
            result.nonexistent

    def test_item_access_returns_field_result(self):
        result = self._make_result()
        fr = result["name"]
        assert isinstance(fr, FieldResult)
        assert fr.value == "Alice"

    def test_item_key_error(self):
        result = self._make_result()
        with pytest.raises(KeyError):
            result["nonexistent"]

    def test_contains(self):
        result = self._make_result()
        assert "name" in result
        assert "nonexistent" not in result

    def test_len(self):
        result = self._make_result()
        assert len(result) == 2

    def test_iter(self):
        result = self._make_result()
        keys = list(result)
        assert "name" in keys
        assert "age" in keys

    def test_items(self):
        result = self._make_result()
        pairs = list(result.items())
        assert len(pairs) == 2
        names = [n for n, _ in pairs]
        assert "name" in names
        assert "age" in names
        for _, fr in pairs:
            assert isinstance(fr, FieldResult)

    def test_to_dict(self):
        result = self._make_result()
        d = result.to_dict()
        assert d == {"name": "Alice", "age": "30"}

    def test_data_gives_pydantic_model(self):
        result = self._make_result()
        assert isinstance(result.data, SimpleSchema)
        assert result.data.name == "Alice"

    def test_citations_property_empty_when_no_citations(self):
        result = self._make_result(with_citations=False)
        cits = result.citations
        assert "name" in cits
        assert len(cits["name"]) == 0

    def test_citations_property_with_citations(self):
        result = self._make_result(with_citations=True)
        cits = result.citations
        assert "name" in cits
        assert "age" in cits

    def test_failed_result(self):
        result = StructuredDataResult(
            data=None,
            success=False,
            error_message="test error",
        )
        assert not result.success
        assert result.error_message == "test error"
        assert len(result) == 0

    def test_repr(self):
        result = self._make_result()
        r = repr(result)
        assert "Alice" in r
        assert "StructuredDataResult" in r


# ------------------------------------------------------------------ #
# Integration: extract_text_result
# ------------------------------------------------------------------ #
class TestExtractTextResult:
    def test_page_result_contains_textmap_provenance(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        result = pdf.pages[0].extract_text_result(layout=True)
        assert isinstance(result, ExtractedText) and len(result.text) > 0
        assert len(result.segments) == 1
        assert result.segments[0].textmap is not None
        assert hasattr(result.segments[0].textmap, "search")
        pdf.close()

    def test_page_extract_text_unchanged(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        text = pdf.pages[0].extract_text(layout=True)
        assert isinstance(text, str) and len(text) > 0
        pdf.close()

    def test_region_result_contains_provenance(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        region = pdf.pages[0].find("text:contains('Jungle')").below()
        result = region.extract_text_result(layout=True)
        assert isinstance(result, ExtractedText) and len(result.text) > 0
        assert result.segments[0].source is region
        assert result.segments[0].textmap is not None
        pdf.close()

    def test_pdf_result_contains_one_source_segment_per_page(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        result = pdf.extract_text_result(layout=True)
        assert isinstance(result.text, str)
        assert len(result.segments) == len(pdf.pages)
        assert [segment.source for segment in result.segments] == list(pdf.pages)
        pdf.close()


# ------------------------------------------------------------------ #
# Integration: _get_extraction_content
# ------------------------------------------------------------------ #
class TestGetExtractionContent:
    def test_page_with_text_result(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        result = pdf.pages[0]._get_extraction_content(using="text", _return_text_result=True)
        assert isinstance(result, ExtractedText)
        assert len(result.text) > 0
        assert result.segments[0].textmap is not None
        assert len(result.segments[0].words) > 0
        pdf.close()

    def test_page_without_textmap(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        result = pdf.pages[0]._get_extraction_content(using="text")
        assert isinstance(result, str) and len(result) > 0
        pdf.close()

    def test_region_with_text_result(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        region = pdf.pages[0].find("text:contains('Jungle')").below()
        result = region._get_extraction_content(using="text", _return_text_result=True)
        assert isinstance(result, ExtractedText)
        assert len(result.text) > 0 and len(result.segments[0].words) > 0
        pdf.close()


# ------------------------------------------------------------------ #
# End-to-end mock test (single-pass default)
# ------------------------------------------------------------------ #
class TestExtractWithCitationsMock:
    @staticmethod
    def _mock_completion(data):
        """Create a mock completion whose .choices[0].message.parsed.model_dump() returns *data*."""
        parsed = MagicMock()
        parsed.model_dump.return_value = data
        completion = MagicMock()
        completion.choices = [MagicMock()]
        completion.choices[0].message.parsed = parsed
        return completion

    def test_page_extract_returns_result(self):
        """Single-pass default: citations=True makes one LLM call with extended schema."""
        from natural_pdf import PDF
        from natural_pdf.extraction.citations import add_line_numbers

        pdf = PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        # Find a line number that has actual content for reliable textmap resolution
        text = page.extract_text_result(layout=True).text
        _, line_map = add_line_numbers(text)
        # Pick a non-empty line
        content_line = next((i for i, t in line_map.items() if "Jungle" in t), 0)

        # Single-pass: mock returns extended schema data with source_lines
        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name_source_lines": [content_line],
                "name": "Jungle Health and Safety Inspection Service",
                "age_source_lines": [content_line + 2],
                "age": "1905",
            }
        )

        result = page.extract(SimpleSchema, client=mock_client, model="test-model", citations=True)

        assert isinstance(result, StructuredDataResult)
        assert result.success
        assert result.name == "Jungle Health and Safety Inspection Service"
        assert result["name"].citations is not None
        assert len(result["name"].citations) > 0
        # Single pass: only 1 LLM call
        assert mock_client.beta.chat.completions.parse.call_count == 1
        pdf.close()

    def test_page_alt_text_citation_resolves_to_owning_region(self):
        """Synthetic text remains grounded when a page has no native layer."""
        from natural_pdf import PDF
        from natural_pdf.extraction.citations import add_line_numbers

        pdf = PDF("pdfs/01-practice.pdf", text_layer=False)
        page = pdf.pages[0]
        region = page.create_region(10, 10, 100, 40)
        region.alt_text = "ONLY ALT SOURCE"
        page.add_region(region, source="test")

        raw_result = page.extract_text_result(layout=True)
        _, line_map = add_line_numbers(raw_result.text)
        source_line = next(index for index, text in line_map.items() if "ONLY ALT SOURCE" in text)

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name_source_lines": [source_line],
                "name": "ONLY ALT SOURCE",
                "age_source_lines": None,
                "age": "",
            }
        )

        result = page.extract(SimpleSchema, client=mock_client, model="test-model", citations=True)

        assert list(result["name"].citations) == [region]
        pdf.close()

    def test_extract_without_citations(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name": "Test",
                "age": "25",
            }
        )

        result = page.extract(SimpleSchema, client=mock_client, model="test-model")
        assert isinstance(result, StructuredDataResult)
        assert result.name == "Test"
        assert result.age == "25"
        # Citations are empty, not None
        assert len(result["name"].citations) == 0
        pdf.close()

    def test_extracted_returns_stored_result(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name": "Test",
                "age": "25",
            }
        )

        result1 = page.extract(SimpleSchema, client=mock_client, model="test-model")
        result2 = page.extracted()

        assert result2 is result1
        assert result2.name == "Test"
        pdf.close()

    def test_to_dict(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name": "Alice",
                "age": "30",
            }
        )

        result = page.extract(SimpleSchema, client=mock_client, model="test-model")
        assert result.to_dict() == {"name": "Alice", "age": "30"}
        pdf.close()

    def test_iteration(self):
        from natural_pdf import PDF

        pdf = PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        mock_client = MagicMock()
        mock_client.beta.chat.completions.parse.return_value = self._mock_completion(
            {
                "name": "Alice",
                "age": "30",
            }
        )

        result = page.extract(SimpleSchema, client=mock_client, model="test-model")
        fields = dict(result.items())
        assert "name" in fields and "age" in fields
        assert fields["name"].value == "Alice"
        assert fields["age"].value == "30"
        pdf.close()
