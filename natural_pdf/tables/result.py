"""Sequence wrapper for table data with convenient DataFrame helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, Iterable, Iterator, List, Optional
from typing import Sequence as TypingSequence
from typing import Union, cast, overload


class TableResult(Sequence):
    """List-of-rows plus `.df` / `.to_df()` helpers.

    The object behaves like an immutable sequence of rows (each row is a
    list of cell values) but offers an easy hand-off to *pandas*.
    """

    _IMMUTABLE_MESSAGE = "TableResult is read-only; convert to list(result) if you need to mutate"

    def __init__(self, rows: Optional[List[List[Any]]] = None) -> None:
        # Normalise to list of list so that Sequence operations work as expected
        self._rows: List[List[Any]] = list(rows or [])
        self._headers: Optional[List[Any]] = None

    # ---------------------------------------------------------------------
    # Sequence API
    # ---------------------------------------------------------------------
    @overload
    def __getitem__(self, index: int) -> List[Any]: ...

    @overload
    def __getitem__(self, index: slice) -> List[List[Any]]: ...

    def __getitem__(self, index: Union[int, slice]) -> Union[List[Any], List[List[Any]]]:
        return self._rows[index]

    def __len__(self) -> int:  # type: ignore[override]
        return len(self._rows)

    def __iter__(self) -> Iterator[List[Any]]:  # type: ignore[override]
        return iter(self._rows)

    @property
    def rows(self) -> List[List[Any]]:
        """The table's rows as lists of cell values, header row included."""
        return [list(row) for row in self._rows]

    @property
    def headers(self) -> Optional[List[Any]]:
        """Return stored header values if available, otherwise fallback to the first row."""
        if self._headers is not None:
            return list(self._headers)
        if not self._rows:
            return None
        return list(self._rows[0])

    @headers.setter
    def headers(self, values: Optional[TypingSequence[Any]]) -> None:
        self._headers = list(values) if values is not None else None

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------
    @property
    def df(self):
        """Quick property alias → calls :py:meth:`to_df` with default args."""
        return self.to_df()

    def to_df(
        self,
        header: Union[str, int, List[int], List[str], Sequence[Any], None] = "first",
        index_col=None,
        skip_repeating_headers=None,
        skiprows: Optional[Union[int, Iterable[int]]] = None,
        keep_blank: bool = False,
        dtype: Optional[Any] = None,
        copy: Optional[bool] = None,
    ):
        """Convert to *pandas* DataFrame.

        Parameters
        ----------
        header : "first" | int | list[int] | list[str] | ElementCollection | None, default "first"
            • "first" – use row 0 as column names.
            • int       – use that row index.
            • list[int] – multi-row header.
            • list[str] – custom column names.
            • ElementCollection/list of elements – extract text from elements, sorted by x0.
            • None/False– no header.

            Note: If the header row has a different number of columns than the
            body rows, the method will automatically fall back to header=None
            to prevent pandas errors. This commonly occurs when headers are
            merged into a single cell during PDF extraction.

        index_col : same semantics as pandas, forwarded.
        skip_repeating_headers : bool, optional
            Whether to remove body rows that exactly match the header row(s).
            Defaults to True when header is truthy, False otherwise.
            Useful for PDFs where headers repeat throughout the table body.
        skiprows : int | Iterable[int], optional
            Remove the specified row indices before header resolution. When an integer is
            provided, the first ``skiprows`` rows are dropped. When an iterable is supplied,
            those positional indices are dropped.
        keep_blank : bool, default False
            Whether to preserve empty strings ('') as-is in the DataFrame.
            When False (default), empty cells become pd.NA for better pandas integration
            with numerical operations and missing data functions (.dropna(), .fillna(), etc.).
            When True, empty strings are preserved as empty strings.
        dtype : Any, optional
            Optional dtype forwarded to :class:`pandas.DataFrame`.
        copy : bool, optional
            When provided, forwarded to :class:`pandas.DataFrame`.
        """
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError as exc:
            raise ImportError(
                "pandas is required for TableResult.to_df(); install via `pip install pandas`."
            ) from exc

        # Handle ElementCollection or sequence of elements with x0 attribute
        # Convert to list of strings sorted by x0 position
        header = self._resolve_header_elements(header)

        rows = list(self._rows)

        if skiprows is not None:
            skip_indices = self._normalize_skiprows(skiprows)
            if skip_indices:
                rows = [row for idx, row in enumerate(rows) if idx not in skip_indices]

        if not rows:
            return pd.DataFrame()

        # Determine default for skip_repeating_headers based on header parameter
        if skip_repeating_headers is None:
            skip_repeating_headers = (
                header is not None
                and header is not False
                and not (isinstance(header, (list, tuple)) and len(header) == 0)
            )

        # Determine header rows and body rows
        body = rows
        hdr = None
        if header == "first":
            hdr = rows[0]
            body = rows[1:]
        elif header is None or header is False:
            hdr = None
        elif isinstance(header, int):
            hdr = rows[header]
            idx = header % len(rows)
            body = rows[:idx] + rows[idx + 1 :]
        elif isinstance(header, (list, tuple)) and all(isinstance(i, int) for i in header):
            # List of integers - multi-row header
            header_indices = [int(i) for i in header]
            hdr_rows = [rows[i] for i in header_indices]
            selected = {i % len(rows) for i in header_indices}
            body = [r for idx, r in enumerate(rows) if idx not in selected]
            hdr = hdr_rows
        elif (
            isinstance(header, (list, tuple))
            and len(header) > 0
            and all(isinstance(i, str) for i in header)
        ):
            # List of strings - custom column names
            hdr = list(header)
            body = rows
            # Validate column count matches
            if body:
                max_cols = max(len(row) for row in body)
                if len(hdr) != max_cols:
                    raise ValueError(
                        f"Number of column names ({len(hdr)}) must match "
                        f"number of columns in data ({max_cols})"
                    )
        elif isinstance(header, (list, tuple)) and len(header) == 0:
            # Empty list behaves like None
            hdr = None
            body = rows
        else:
            raise ValueError("Invalid value for header parameter")

        # Skip repeating headers in body if requested
        if skip_repeating_headers and hdr is not None and body:
            original_body_len = len(body)
            if isinstance(hdr, list) and len(hdr) > 0 and not isinstance(hdr[0], list):
                # Single header row (most common case)
                body = [row for row in body if row != hdr]
            elif isinstance(hdr, list) and len(hdr) > 0 and isinstance(hdr[0], list):
                # Multi-row header (less common)
                hdr_set = {tuple(h) if isinstance(h, list) else h for h in hdr}
                body = [
                    row
                    for row in body
                    if (tuple(row) if isinstance(row, list) else row) not in hdr_set
                ]

            skipped_count = original_body_len - len(body)
            if skipped_count > 0:
                # Could add logging here if desired
                pass

        # Check for header/body column count mismatch and fallback to no header
        if (
            hdr is not None
            and body
            and not (isinstance(header, (list, tuple)) and all(isinstance(i, str) for i in header))
        ):
            # Skip this check for custom string headers
            # Get the maximum number of columns from all body rows
            # This handles cases where some rows have different column counts
            max_cols = max(len(row) for row in body) if body else 0

            # Check if header matches the maximum column count
            header_cols = 0
            if isinstance(hdr, list) and hdr and not isinstance(hdr[0], list):
                # Single header row
                header_cols = len(hdr)
            elif isinstance(hdr, list) and len(hdr) > 0 and isinstance(hdr[0], list):
                # Multi-row header - check first header row
                header_cols = len(hdr[0])

            if header_cols != max_cols:
                # Column count mismatch - fallback to no header
                hdr = None
                body = rows  # Use available rows as body

        # Handle empty list case - pandas needs None not empty list
        if isinstance(hdr, list) and len(hdr) == 0:
            hdr = None

        df_kwargs: Dict[str, Any] = {}
        if dtype is not None:
            df_kwargs["dtype"] = dtype
        if copy is not None:
            df_kwargs["copy"] = copy

        columns = None
        if hdr is not None:
            if (
                isinstance(hdr, Sequence)
                and hdr
                and isinstance(hdr[0], Sequence)
                and not isinstance(hdr[0], (str, bytes))
            ):
                try:
                    columns = pd.MultiIndex.from_arrays(
                        cast(TypingSequence[TypingSequence[Any]], hdr)
                    )
                except Exception:
                    columns = pd.Index(cast(TypingSequence[Any], hdr[0]))
            elif isinstance(hdr, Sequence):
                columns = pd.Index(cast(TypingSequence[Any], hdr))
            else:
                columns = hdr  # Fallback for already-compatible axes

        df = pd.DataFrame(body, columns=columns, **df_kwargs)

        # Convert empty strings to NaN by default
        if not keep_blank:
            df = df.replace("", pd.NA)

        if index_col is not None and not df.empty:
            df.set_index(
                df.columns[index_col] if isinstance(index_col, int) else index_col, inplace=True
            )

        return df

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_header_elements(header: Any) -> Any:
        """Convert element collections to sorted list of header strings.

        If header is an ElementCollection or sequence of elements with x0 attributes,
        sort by x0 position and extract text. Otherwise return as-is.
        """
        if header is None or isinstance(header, (str, int)):
            return header

        # Check if it looks like an ElementCollection or list of elements
        if hasattr(header, "__iter__") and not isinstance(header, (str, bytes)):
            items = list(header)
            if items and hasattr(items[0], "x0") and hasattr(items[0], "extract_text"):
                # Sort by x0 position and extract text
                sorted_items = sorted(items, key=lambda e: e.x0)
                return [e.extract_text().strip().replace("\n", " ") for e in sorted_items]

        return header

    # ------------------------------------------------------------------
    # Block mutating operations to keep result read-only
    # ------------------------------------------------------------------
    def _readonly(self, *args, **kwargs):
        raise TypeError(self._IMMUTABLE_MESSAGE)

    append = extend = insert = __setitem__ = __delitem__ = clear = pop = remove = _readonly  # type: ignore

    # Nice repr in notebooks
    def __repr__(self) -> str:  # noqa: D401 (simple)
        preview = "…" if len(self._rows) > 5 else ""
        return f"TableResult(rows={len(self._rows)}{preview})"

    @staticmethod
    def _normalize_skiprows(skiprows: Union[int, Iterable[int]]) -> List[int]:
        """Normalise skiprows to a sorted, unique list of non-negative indices."""
        if isinstance(skiprows, int):
            if skiprows < 0:
                raise ValueError("skiprows must be >= 0 when provided as an integer.")
            return list(range(skiprows))

        if isinstance(skiprows, Iterable) and not isinstance(skiprows, (str, bytes)):
            indices = set()
            for item in skiprows:
                if not isinstance(item, int):
                    raise TypeError("skiprows iterable must contain integers only.")
                if item < 0:
                    raise ValueError("skiprows iterable cannot contain negative values.")
                indices.add(item)
            return sorted(indices)

        raise TypeError("skiprows must be an integer or an iterable of integers.")
