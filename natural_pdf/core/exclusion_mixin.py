from __future__ import annotations

import contextlib
import itertools
from typing import Any, Iterable, Iterator, List, Optional, Tuple, Union

ExclusionEntry = Tuple[Any, Optional[str], str]
ExclusionSpec = Union[ExclusionEntry, Tuple[Any, Optional[str]]]

__all__ = [
    "ExclusionEntry",
    "ExclusionList",
    "ExclusionSpec",
    "as_exclusion_list",
    "exclusion_evaluation_scope",
    "exclusion_list_version",
]

# One process-wide counter: a version is never reused, even by a new list
# that happens to occupy a freed list's address.
_EXCLUSION_VERSIONS = itertools.count(1)


class ExclusionList(list):
    """A list of exclusion entries that records a new version on every change."""

    __slots__ = ("version",)

    def __init__(self, entries: Iterable[Any] = ()) -> None:
        super().__init__(entries)
        self.version = next(_EXCLUSION_VERSIONS)

    def _bump(self) -> None:
        self.version = next(_EXCLUSION_VERSIONS)

    def __setitem__(self, index, value):  # type: ignore[override]
        super().__setitem__(index, value)
        self._bump()

    def __delitem__(self, index):  # type: ignore[override]
        super().__delitem__(index)
        self._bump()

    def __iadd__(self, other):  # type: ignore[override]
        result = super().__iadd__(other)
        self._bump()
        return result

    def __imul__(self, count):  # type: ignore[override]
        result = super().__imul__(count)
        self._bump()
        return result

    def append(self, item) -> None:
        super().append(item)
        self._bump()

    def extend(self, items) -> None:
        super().extend(items)
        self._bump()

    def insert(self, index, item) -> None:
        super().insert(index, item)
        self._bump()

    def pop(self, *args):
        result = super().pop(*args)
        self._bump()
        return result

    def remove(self, item) -> None:
        super().remove(item)
        self._bump()

    def clear(self) -> None:
        super().clear()
        self._bump()

    def sort(self, *args, **kwargs) -> None:
        super().sort(*args, **kwargs)
        self._bump()

    def reverse(self) -> None:
        super().reverse()
        self._bump()


def as_exclusion_list(entries: Any) -> "ExclusionList":
    """Return ``entries`` as a versioned list (a new version unless already one)."""

    if isinstance(entries, ExclusionList):
        return entries
    return ExclusionList(entries if entries is not None else ())


def exclusion_list_version(entries: Any) -> Optional[int]:
    """Version of a versioned exclusion list, or None for untracked containers."""

    if isinstance(entries, ExclusionList):
        return getattr(entries, "version", None)
    return None


def _supports_scope(candidate: Any) -> bool:
    return candidate is not None and callable(
        getattr(type(candidate), "_exclusion_evaluation_scope", None)
    )


def _add_page(page: Any, pages: List[Any], seen: set) -> None:
    if id(page) not in seen:
        seen.add(id(page))
        pages.append(page)


def _collect_pages(target: Any, pages: List[Any], seen: set, depth: int = 0) -> None:
    if _supports_scope(target):
        _add_page(target, pages, seen)
        return
    # Multi-page hosts (FlowRegion) list their parts; check before ``.page``,
    # which only names the first page.
    constituents = getattr(target, "constituent_regions", None)
    if isinstance(constituents, (list, tuple)):
        members: Any = constituents
    else:
        page = getattr(target, "page", None)
        if _supports_scope(page):
            _add_page(page, pages, seen)
            return
        if isinstance(target, (str, bytes, dict)) or not hasattr(type(target), "__len__"):
            # Never consume one-shot iterators the caller still needs.
            return
        members = target
    if depth >= 2:
        return
    try:
        member_list = list(members)
    except TypeError:
        return
    for member in member_list:
        _collect_pages(member, pages, seen, depth + 1)


@contextlib.contextmanager
def exclusion_evaluation_scope(*targets: Any) -> Iterator[None]:
    """Evaluate each touched page's exclusions at most once inside this block.

    ``targets`` may be pages, regions, flow regions, or collections of them.
    Hosts without a Page behind them are ignored. Scopes nest: an inner scope
    on an already scoped page reuses the outer memo.
    """

    pages: List[Any] = []
    seen: set = set()
    for target in targets:
        _collect_pages(target, pages, seen)
    with contextlib.ExitStack() as stack:
        for page in pages:
            stack.enter_context(page._exclusion_evaluation_scope())
        yield
