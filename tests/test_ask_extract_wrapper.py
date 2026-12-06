"""Tests for .ask() → .extract() wrapper (QAService rewrite)."""

from __future__ import annotations

from typing import Optional

import pytest
from pydantic import Field, create_model

import natural_pdf as npdf
from natural_pdf.extraction.result import StructuredDataResult
from natural_pdf.services.qa_service import QAService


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


class TestAskExtractWrapper:
    """Verify that .ask() returns StructuredDataResult and uses .extract()."""

    def test_page_ask_returns_structured_data_result(self, monkeypatch):
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        fake_result = _make_answer_result("42")
        monkeypatch.setattr(page, "extract", lambda **kw: fake_result)

        try:
            result = page.ask("What is the answer?")
        finally:
            pdf.close()

        assert isinstance(result, StructuredDataResult)
        assert result.answer == "42"
        assert result.success is True

    def test_page_ask_with_client_kwarg(self, monkeypatch):
        """Passing client= should forward it to .extract()."""
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        captured_kwargs = {}

        def capture_extract(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_answer_result("client-answer")

        monkeypatch.setattr(page, "extract", capture_extract)

        fake_client = object()
        try:
            result = page.ask("test?", client=fake_client, using="vision")
        finally:
            pdf.close()

        assert result.answer == "client-answer"
        assert captured_kwargs["client"] is fake_client
        assert captured_kwargs["using"] == "vision"

    def test_page_ask_with_engine_vlm(self, monkeypatch):
        """Passing engine='vlm' should forward it to .extract()."""
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        captured_kwargs = {}

        def capture_extract(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_answer_result("vlm-answer")

        monkeypatch.setattr(page, "extract", capture_extract)

        try:
            result = page.ask("test?", engine="vlm")
        finally:
            pdf.close()

        assert result.answer == "vlm-answer"
        assert captured_kwargs["engine"] == "vlm"
        assert captured_kwargs["using"] == "vision"

    def test_page_ask_default_uses_doc_qa(self, monkeypatch):
        """Default .ask() (no client, no engine) should use engine='doc_qa'."""
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        captured_kwargs = {}

        def capture_extract(**kwargs):
            captured_kwargs.update(kwargs)
            return _make_answer_result("docqa-answer")

        monkeypatch.setattr(page, "extract", capture_extract)

        try:
            result = page.ask("test?")
        finally:
            pdf.close()

        assert result.answer == "docqa-answer"
        assert captured_kwargs["engine"] == "doc_qa"

    def test_batch_questions(self, monkeypatch):
        """Passing a list of questions returns a list of results."""
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        call_count = 0

        def counting_extract(**kwargs):
            nonlocal call_count
            call_count += 1
            return _make_answer_result(f"answer-{call_count}")

        monkeypatch.setattr(page, "extract", counting_extract)

        try:
            results = page.ask(["q1", "q2", "q3"])
        finally:
            pdf.close()

        assert isinstance(results, list)
        assert len(results) == 3
        assert all(isinstance(r, StructuredDataResult) for r in results)
        assert results[0].answer == "answer-1"
        assert results[2].answer == "answer-3"


class TestQAServiceHelpers:
    """Test internal QAService helper methods."""

    def test_blank_structured_result(self):
        result = QAService._blank_structured_result("test question?")
        assert isinstance(result, StructuredDataResult)
        assert result.success is False
        assert result.error_message is not None
        assert result.answer is None

    def test_extract_confidence_from_answer_confidence(self):
        result = _make_answer_result("test", confidence=0.85)
        conf = QAService._extract_confidence(result)
        assert conf == 0.85

    def test_extract_confidence_from_fields(self):
        """Confidence from _fields should be preferred."""
        from unittest.mock import MagicMock

        result = _make_answer_result("test", confidence=0.5)
        field_info = MagicMock()
        field_info.confidence = 0.99
        result._fields = {"answer": field_info}
        conf = QAService._extract_confidence(result)
        assert conf == 0.99

    def test_extract_confidence_zero_when_answer_present(self):
        """An answer with no confidence data should return 0.0."""
        from pydantic import create_model

        schema = create_model("_QA", answer=(Optional[str], ...))
        instance = schema(answer="some answer")
        result = StructuredDataResult(data=instance, success=True, error_message=None)
        conf = QAService._extract_confidence(result)
        assert conf == 0.0

    def test_extract_confidence_neg_inf_no_answer(self):
        """No answer at all should return -inf."""
        from pydantic import create_model

        schema = create_model("_QA", answer=(Optional[str], ...))
        instance = schema(answer=None)
        result = StructuredDataResult(data=instance, success=True, error_message=None)
        conf = QAService._extract_confidence(result)
        assert conf == float("-inf")

    def test_extract_confidence_failed_result(self):
        result = StructuredDataResult(
            data=None,
            success=False,
            error_message="failed",
        )
        conf = QAService._extract_confidence(result)
        assert conf == float("-inf")

    def test_coerce_questions_single(self):
        questions, is_batch = QAService._coerce_questions("single")
        assert questions == ["single"]
        assert is_batch is False

    def test_coerce_questions_list(self):
        questions, is_batch = QAService._coerce_questions(["a", "b"])
        assert questions == ["a", "b"]
        assert is_batch is True

    def test_debug_forwarded_when_true(self, monkeypatch):
        """debug=True should be forwarded to .extract()."""
        import natural_pdf as npdf

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured = {}

        def capture_extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask("test?", debug=True)
        finally:
            pdf.close()
        assert captured.get("debug") is True

    def test_debug_not_forwarded_when_false(self, monkeypatch):
        """debug=False (default) should not add debug to extract kwargs."""
        import natural_pdf as npdf

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured = {}

        def capture_extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask("test?")
        finally:
            pdf.close()
        assert "debug" not in captured

    def test_document_qa_options_are_forwarded_to_extract(self, monkeypatch):
        """Model-specific QA controls should survive the public wrapper."""
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured = {}

        def capture_extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask(
                "test?",
                handle_impossible_answer=False,
                max_answer_len=12,
            )
        finally:
            pdf.close()

        assert captured["handle_impossible_answer"] is False
        assert captured["max_answer_len"] == 12

    def test_citations_default_false(self, monkeypatch):
        """Default .ask() should pass citations=False to .extract()."""
        import natural_pdf as npdf

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured = {}

        def capture_extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask("test?")
        finally:
            pdf.close()
        assert captured["citations"] is False

    def test_citations_passthrough(self, monkeypatch):
        """citations=True should be forwarded to .extract()."""
        import natural_pdf as npdf

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured = {}

        def capture_extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask("test?", citations=True)
        finally:
            pdf.close()
        assert captured["citations"] is True

    def test_ask_uses_fixed_private_analysis_key_with_overwrite(self, monkeypatch):
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        captured_calls = []

        def capture_extract(**kwargs):
            captured_calls.append(kwargs)
            return _make_answer_result("ok")

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            page.ask("first?")
            page.ask("second?")
        finally:
            pdf.close()

        assert len(captured_calls) == 2
        assert all(call["analysis_key"] == "_qa" for call in captured_calls)
        assert all(call["overwrite"] is True for call in captured_calls)

    def test_page_ask_overwrites_existing_private_qa_analysis(self, monkeypatch):
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        page.analyses["_qa"] = _make_answer_result("stale")

        def capture_extract(**kwargs):
            page.analyses[kwargs["analysis_key"]] = _make_answer_result("fresh")
            return page.analyses[kwargs["analysis_key"]]

        monkeypatch.setattr(page, "extract", capture_extract)
        try:
            result = page.ask("fresh?")
        finally:
            pdf.close()

        assert result.answer == "fresh"
        assert page.analyses["_qa"].answer == "fresh"

    def test_page_ask_dependency_error_mentions_core_complete_install(self, monkeypatch):
        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        monkeypatch.setattr(page, "extract", lambda **kwargs: (_ for _ in ()).throw(ImportError()))

        try:
            with pytest.raises(RuntimeError, match=r"natural-pdf\[all\]"):
                page.ask("test?")
        finally:
            pdf.close()


class TestIntegration:
    """End-to-end integration test: .ask() → QAService → extract() → doc_qa."""

    def test_ask_full_delegation_chain(self, monkeypatch):
        """Verify the full .ask() → QAService → ExtractionService → doc_qa chain.

        Uses a real PDF but mocks the DocumentQA engine to avoid model deps.
        """
        from unittest.mock import MagicMock

        import natural_pdf as npdf

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]

        mock_engine = MagicMock()
        mock_engine.ask_pdf_page.return_value = {
            "answer": "mocked answer",
            "confidence": 0.95,
            "start": 0,
            "end": 10,
        }

        # Patch the extraction service's doc_qa engine resolution
        monkeypatch.setattr(
            "natural_pdf.qa.document_qa.get_qa_engine",
            lambda **kwargs: mock_engine,
        )

        try:
            result = page.ask(
                "What is the title?",
                handle_impossible_answer=False,
                max_answer_len=12,
            )
        finally:
            pdf.close()

        assert isinstance(result, StructuredDataResult)
        assert result.answer == "mocked answer"
        mock_engine.ask_pdf_page.assert_called_once_with(
            page,
            "What is the title?",
            min_confidence=0.1,
            debug=False,
            handle_impossible_answer=False,
            max_answer_len=12,
        )

    def test_region_ask_forwards_document_qa_options(self, monkeypatch):
        """Region and Page should expose the same adapter controls."""
        from unittest.mock import MagicMock

        pdf = npdf.PDF("pdfs/01-practice.pdf")
        page = pdf.pages[0]
        region = page.region(top=0, bottom=page.height, width="full")
        mock_engine = MagicMock()
        mock_engine.ask_pdf_region.return_value = {
            "answer": "mocked region answer",
            "confidence": 0.9,
            "start": 0,
            "end": 1,
        }
        monkeypatch.setattr(
            "natural_pdf.qa.document_qa.get_qa_engine",
            lambda **kwargs: mock_engine,
        )

        try:
            result = region.ask(
                "What is in this region?",
                handle_impossible_answer=False,
                max_answer_len=9,
            )
        finally:
            pdf.close()

        assert result.answer == "mocked region answer"
        mock_engine.ask_pdf_region.assert_called_once_with(
            region,
            "What is in this region?",
            min_confidence=0.1,
            debug=False,
            handle_impossible_answer=False,
            max_answer_len=9,
        )


def test_explicit_engine_wins_over_client(monkeypatch):
    with npdf.PDF("pdfs/01-practice.pdf") as pdf:
        page = pdf[0]
        captured = {}
        def extract(**kwargs):
            captured.update(kwargs)
            return _make_answer_result("local")
        monkeypatch.setattr(page, "extract", extract)
        page.ask("Where?", engine="doc_qa", client=object())
        assert captured["engine"] == "doc_qa"
        assert captured["question_map"] == {"answer": "Where?"}
        with pytest.raises(ValueError, match="no 'client'"):
            page.ask("Where?", engine="llm")


def test_document_qa_cache_respects_device_and_can_be_cleared(monkeypatch):
    from natural_pdf.qa import document_qa as qa
    monkeypatch.setattr(qa, "DocumentQA", lambda **kwargs: object())
    qa.clear_qa_cache()
    try:
        cpu = qa.get_qa_engine("model", device="cpu")
        assert qa.get_qa_engine("model", device="cpu") is cpu
        gpu = qa.get_qa_engine("model", device="cuda")
        assert gpu is not cpu
        qa.clear_qa_cache()
        assert qa.get_qa_engine("model", device="cuda") is not gpu
    finally:
        qa.clear_qa_cache()
