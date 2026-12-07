# Changelog

## 0.8.4 - 2026-12-07

### Fixes

- `pip install natural-pdf` on a Python that onnxruntime has no build for
  (3.15, or 3.14 on macOS older than 14) silently installed natural-pdf 0.4.1.
  onnxruntime is no longer a core dependency; it moved to the `ai` extra, so
  the plain install now gets the current release on any Python.

### Changes

- Checkbox detection runs its model on a small bundled numpy runner when
  onnxruntime is not installed (about 1 s a page; same detections).
- An exclusion function that raises (for example `find_all(...)[-1]` on a page
  where nothing matches) no longer stops the whole call with `ExclusionError`.
  The exclusion is skipped on that page, still applies on the others, and one
  warning names the page and the error. Exclusions that return something other
  than a region still raise.
- RapidOCR runs on OpenVINO when onnxruntime is not installed. If neither is
  installed, OCR says to `pip install rapidocr onnxruntime` instead of failing
  inside RapidOCR.

## 0.8.3 - 2026-12-07

### Fixes

- AI OCR with `gemini-3.5-flash` returned no text: the model answers with a
  `box` key, which the parser didn't recognise. `box` is now accepted with
  `text` or `label`.

## 0.8.2 - 2026-12-07

### Fixes

- AI OCR dropped every line when Gemini answered with `box_2d` and `text`
  instead of `box_2d` and `label`, leaving the page with no OCR text. The
  parser now accepts any of `box_2d`, `bbox_2d` or `bbox` together with
  either `label` or `text`.

## 0.8.1 - 2026-12-07

### Fixes

- `text[underline=true]` (lowercase) returned nothing for `underline`,
  `strike` and `highlight`; only `bold`, `italic` and `checked` accepted it.
  Boolean attributes now compare as booleans for `=` and `!=`.
- A bare `[underline]` matched every word, because a `False` flag still
  counted as present. It now matches only words where the flag is set.
- `text[highlight]` matched every word, because it read the `.highlight()`
  drawing method. It now reads `is_highlighted`.
- A misspelled boolean such as `text[underline=tru]` raises
  `SelectorMatchError` instead of matching like `false`. Accepted values are
  true/false, 1/0 and yes/no, in any case.
- On a multi-page Flow, `extract_table(merge_headers=True)` dropped the first
  row of every later page, even on pages that don't repeat the header. On a
  27-page gift registry it lost 6 real rows. It now drops only rows that
  match the header.
- A Flow table no longer prints "No table found." once for every page
  without a table (170 times on a 340-page blotter). It warns once, and only
  when no page has a table.
- The "Inconsistent header pattern" error now says to pass
  `merge_headers=True` or `merge_headers=False`.
- `pdf.extract_tables(merge_across_pages=True)` logged "not implemented" and
  returned per-page tables. It now returns one table for the whole document,
  the same as `pdf.pages.to_flow().extract_table(merge_headers=True)`.

## 0.8.0 - 2026-12-07

### Breaking changes

- Plain `extract_text()` (`layout=False`) now builds text from the word
  engine's lines instead of re-clustering characters with pdfplumber's char
  map. Text is unchanged on 78.0% of 4,794 test pages, and no page loses or
  gains characters. The differences are in line grouping: overlapping lines no
  longer interleave letter by letter, a label and value a few points apart
  stay on one line, stacked lines are never joined through a taller item
  beside them, and superscripts stay inside their phrase. `bidi` now defaults to
  off for plain text, which is built from words already in reading order, and
  on for `layout=True`, which still uses the char map. Right-to-left text comes
  out in reading order either way without setting it. The text step is about
  twice as fast (median 4.3 ms to 2.0 ms per page). Char-map options
  (`split_at_punctuation`, `keep_blank_chars`, `expand_ligatures`, the densities,
  and `line_dir`/`char_dir` with their `_rotated`/`_render` variants) now require
  `layout=True`, and a non-default value with layout off raises `ValueError`.

- In 0.8, OCR replaces native and previously recognized text within the target by
  default. Pass `replace="ocr"` to keep native text or `replace="none"` to append.

- `font_attrs` now controls decoration word boundaries as well as font and
  style boundaries, defaulting to
  `["fontname", "size", "bold", "italic", "strike", "underline", "highlight"]`.
  Default `PDF(path)` behaviour is unchanged, while callers passing a custom
  `font_attrs` list now need to include `"strike"`, `"underline"`, or
  `"highlight"` explicitly to keep splitting words on those decorations. Pass
  `font_attrs=[]` to split only at spaces and spatial gaps; character-level
  decoration flags are still populated either way.
- On pages with a CropBox, or a MediaBox that does not start at (0, 0), element
  coordinates now start at the top-left of the visible page (the CropBox
  clipped to the MediaBox, after `/Rotate`), and `page.width`/`page.height` are
  the visible size, which is the size of `page.render(resolution=72)`. A bbox
  drawn straight onto `render()` output, scaled by `resolution / 72`, now lands
  on its ink. Hard-coded coordinates for these pages move by the visible
  origin: on `pdfs/arabic.pdf` (CropBox `[27, 18, 454.89, 671.315]`) every x
  is 27 pt smaller and every y 9 pt smaller, and the page is 427.89 x 653.315
  instead of 481.89 x 680.315. `page.region()`, `to_region()`, `expand()` and
  crops clamp to `(0, 0, width, height)`. Content drawn outside the CropBox
  is kept, with coordinates outside the page (negative, or past `width` or
  `height`), and `page.extract_text()` still includes it. Pages without a
  CropBox whose MediaBox starts at (0, 0) are unchanged.

- Words are now grouped along each line's text direction using baselines,
  instead of by box top. Words keep the PDF's own spaces, no longer split inside
  rotated or letter-spaced text, no longer split on a subset-font prefix
  (`RVPZFF+ArialMT`) or a skip-ink underline gap, and their boxes end at the
  last letter instead of the trailing space. On a held-out set of 144 pages,
  words split between two letters went from 172 to 10 and merged lines from 31
  to 0.
- Passing `client=` to layout, checkbox or extraction calls now requires
  `model=`, or a default set with
  `natural_pdf.set_default_client(client, model=...)`.
- Reading a page that was never loaded after `pdf.close()` raises
  `ClosedPDFError` (a `RuntimeError`).

### Features and performance

- Glyphs drawn twice at the same spot (fake bold, duplicate text layers) are
  read once. On `mr_175765.pdf` page 5, 36 duplicates are dropped and the
  heading reads `PARADISE VALLEY POLICE Order Number`. Dotted leaders and
  underline runs are unaffected.
- `extract_table()` on dense text-strategy tables is 7-19x faster (a tiny-text
  page went from 22-27 s to 1.2 s), and line/rect decoration detection is about
  2x faster, with identical results on 17 PDFs. pdfplumber's table code is
  adapted under its MIT licence (notice in
  `natural_pdf/tables/utils/plumber_index.py`).
- Pages parse lazily on first use, exclusions are evaluated once per page per
  extract, and `extract_text()` filters characters through a row-bucketed
  exclusion index (7.2 s to 0.65 s on a page with 307 exclusion regions).
  Output is byte-identical on a 599-page corpus.

### Fixes

- `extract_table()` now tries the auto engine by default, including its text-based
  fallback for unruled tables. Automatic dividers respect word boxes and require
  repeated columns. A page without enough table evidence returns an empty result.
  Pass `method="pdfplumber"` for the previous engine.
- Guides now retain per-page rows, extraction settings and saved grids when
  extracting across pages. Repeated headers can be kept with
  `skip_repeating_headers=False`. Flow tables handle empty and header-only segments,
  and negative DataFrame header indices remove the selected row exactly once.

- On pages with a CropBox, a MediaBox that does not start at (0, 0), or a
  `/Rotate`, OCR placement, highlights, `show()`/`render()`, crops,
  `page.rotate()`, the region-PDF and searchable-PDF exporters, and code that
  maps `render()` pixels back with `page.width` (layout, checkbox and
  form-cell detection, `detect_lines()`, correction-task packages) now use
  the page's element coordinates (see Breaking changes). Before this, OCR
  text, highlights and crops on such pages landed in the wrong place: on
  `pdfs/arabic.pdf` every highlight was about 27 pt right and 9 pt low, and
  on a MediaBox shifted 100 pt down OCR words sat 100 pt above their ink.
- `page.rotate(90)` on a page that already has `/Rotate 90` now gives a
  180-degree view. It used to replace the page's rotation, so the text
  and the rendered image disagreed. Crop renders of a rotated view are
  rotated too.
- `region.save_pdf()` (crop and whiteout) and annotated-PDF highlights no
  longer add the CropBox origin twice and now account for `/Rotate`; the
  exported CropBox is the region's own box. The export now matches
  `region.render(crop=True)`: a region that extends past the page's CropBox
  is clipped to it instead of exposing the hidden margins, a region outside
  the CropBox raises `ValueError` as rendering does, and a region from a
  `page.rotate()` view keeps that rotation. The searchable-PDF text layer
  lines up with the page image on cropped pages.
- `Region(...)` with negative coordinates no longer raises
  `bbox[0] must be nonnegative`, so text drawn left of or above the visible
  page can be selected and extracted.
- OCR on a region that extends past the page's CropBox only covers the
  visible part, and the OCR words are placed there.
- Hosted LLM/VLM calls (layout, checkbox detection, and structured extraction)
  no longer hardcode retired defaults (`gemini-2.0-flash`, `gpt-4o`,
  `gpt-4o-mini`); pass `model=` explicitly or configure a default via
  `natural_pdf.set_default_client(client, model=...)`. `Page.analyze_layout`
  and `detect_checkboxes` now both honor `model=` (keeping `model_name=`
  supported).
- Pinned `rapidocr>=3.10,<4` (PP-OCRv6 default) with proper `OCRVersion` and
  `ModelType` enum mapping. On PP-OCRv6, `mobile` maps to `small` (also the
  default when size is omitted), `server` maps to `medium`, and `tiny` is
  available explicitly by name. Languages absent from PP-OCRv6 (such as `ko`,
  `ru`, `ar`, `hi`) automatically switch to `PP-OCRv5` `mobile` when
  `ocr_version` is unspecified; explicit `ocr_version="PP-OCRv6"` keeps the
  clear error.

## 0.7.0 - 2026-08-01

### Breaking changes

- Exporters now raise `ExportError` (instead of bare `RuntimeError`) and fail
  closed: a page that cannot be processed raises with page context instead of
  being silently skipped (`create_searchable_pdf` accepts `on_error="skip"` to
  opt back into skipping). Exporter options are keyword-only and validated
  (`pages`, `legend_scope`, `output_format`, `method`, `dpi`). All PDF outputs
  are written atomically (temp file + rename). `pikepdf.PasswordError`
  propagates from `create_original_pdf` as documented.
- `export_training_data(overwrite=True)` refuses to delete a non-empty
  directory it did not create (a `.natural-pdf-export` marker file identifies
  previous exports). CSV metadata columns are now `x0, top, x1, bottom`
  (previously mislabeled `y0`/`y1` for values that were top/bottom).
- Classification is fail-closed end to end: malformed or non-numeric provider
  payloads raise `ClassificationError` instead of silently producing
  `category=None`; batch paths (`pdf.classify_pages`, `classify_all`) raise on
  result-count mismatches and on content errors other than genuinely empty
  documents; an unrecognized model id raises instead of downloading the model
  to probe its mode; `multi_label=True` is rejected in vision mode (the
  pipeline silently ignored it). Classification signatures are keyword-only
  after `labels`, and `Region.classify`/`Element.classify` have real
  signatures. `device=` now works (it previously crashed with a duplicate
  keyword or was silently ignored).
- `to_llm()` validates `detail` and `include_hints` and rejects unknown values;
  all five builders (page/region/collection/element/pdf) accept `max_chars`
  and cap output; `pdf.to_llm()` bounds page iteration with `max_pages=50` by
  default. Layout-extraction failures inside `to_llm` degrade to plain text
  with an explicit marker instead of raising or silently changing shape.
- Deskew: `deskew_kwargs` are validated per engine (unknown keys raise);
  `grayscale=` is honored instead of silently ignored; deskew/skew-detection
  signatures are keyword-only; a `None` detection result (blank page) is
  cached instead of re-running the sweep on every access; the projection
  engine's sweep parameters are tunable via `deskew_kwargs`.
- Search: `pdf.search()` embedding caches are invalidated when page text
  changes (previously results were silently stale after `apply_ocr()` etc.);
  `PDFCollection.search()` reuses per-PDF caches; `top_k < 1` and empty
  queries raise `ValueError`.
- Directional methods reject a number in the cross-direction mode slot:
  `.below(width=200)` / `.above(width=200)` / `.left(height=50)` /
  `.right(height=50)` now raise `TypeError` (the value was silently treated
  like `"element"`, producing a plausible but wrong region). `width` on
  above/below and `height` on left/right are mode strings (`"full"` /
  `"element"`); the numeric extent parameter is the other one.
- Removed the inert `tolerance`/`row_tolerance` parameters from
  `Guides.from_content`, `add_content`, `from_headers_and_row_anchors`, and
  `page.extract_table_guided` — they were accepted and never used.
- Removed `page.filter_elements()` (raised `NameError` on any call; nothing
  used it) and `page.annotate_checkboxes()` plus the `CheckboxAnnotator`
  widget (its drawn boxes never reached Python; it always returned zero
  regions).
- `ElementCollection.viewer()` no longer accepts `title=` and raises
  `ValueError` for empty collections instead of returning `None`; it now
  works again (it had been passing arguments a zero-argument `Page.viewer()`
  rejected, silently returning `None`). `Page.viewer()` accepts `resolution`,
  `elements_to_render`, and `include_attributes`, shows excluded elements
  (it is a debugging view), and `Region.viewer()` raises on render failure
  instead of returning `None`.
- `extract(engine="vlm")` now honors `client=` and
  `natural_pdf.set_default_client()` with the same semantics as
  `apply_ocr(engine="vlm")` (an explicit `client=` is used; the default
  client applies only when neither `model=` nor `client=` is passed), and
  runs through the shared VLM client stack — gaining MLX model support and
  the same processor pixel caps as OCR. The internal `HFVLMAdapter`
  (`natural_pdf.extraction.vlm_adapter`) was removed; previously a `client=`
  passed with `engine="vlm"` was silently ignored.
- Removed import paths (internal modules with no documented API):
  `natural_pdf.ocr.ocr_manager` (re-export shim), `natural_pdf.ocr.ocr_factory`
  (`OCRFactory` — superseded by the engine registry), the per-capability
  `natural_pdf.engine_registry.{checkbox,classification,deskew,guides,layout,
  selectors}` submodules (their registration functions remain importable from
  `natural_pdf.engine_registry`), and `natural_pdf.templates`. The
  `natural_pdf.analyzers.{guides,layout,checkbox}` packages are permanent
  re-export shims for the new top-level packages; `GuidesOcrResult` remains
  importable there as an alias of `GuideOCRResult` (renamed earlier with a
  changed field shape).
- `natural_pdf.set_default_client()` can no longer receive document images
  from calls that pin a model: `extract(engine="vlm", model=...)`,
  `apply_ocr(engine="vlm", model=...)`, and shorthand VLM OCR engines
  (`glm_ocr`, ...) now always run locally unless a client is passed
  explicitly. Previously the shared generate() path backfilled the global
  default client, sending pages to a remote endpoint despite an explicitly
  local model.
- `export_training_data(overwrite=True)` builds into a staging directory and
  replaces the previous export only after the new one succeeds — validation
  errors, empty sources, and mid-build failures leave the prior export
  untouched (previously it was deleted up front).
- `ElementCollection.viewer()` raises `ValueError` for collections spanning
  multiple pages (previously every element was overlaid on the first page).

- Text extraction now has four explicit, shared signature families: spatial,
  scalar, ordered aggregate, and selected aggregate. Common options have one
  spelling and meaning on every host that advertises them.
- `extract_text()` always returns `str`. Use `extract_text_result()` for raw
  text plus source spans, text maps, and word provenance.
- Spatial extraction defaults to `layout=False`; advanced layout controls now
  live in `TextLayoutOptions`. Layout failures raise `TextExtractionError`
  instead of silently returning a different representation.
- Removed text-extraction aliases and overloaded modes, including
  `use_exclusions=`, `page_separator=`, `preserve_line_breaks=`, selector/word
  modes, and `return_textmap=` on host methods. `PDFCollection` now exposes
  `extract_each_text()` rather than flattening document boundaries.
- OCR now has three explicit modes: recognition (the default), detection via
  `detect_only=True`, and custom function mode via `function=`. The old
  `ocr_function=` spelling is removed and rejected. `engine` is the only
  positional argument after the host; `function` and all other controls are
  keyword-only.
- OCR mutation APIs now use explicit `replace="ocr" | "all" | "none"` modes;
  boolean replacement values are rejected. The default is `"ocr"`.
- Detection refreshes geometry without deleting recognized or native text.
- `PDF.apply_ocr` accepts `pages=` and `show_progress=`; `PDFCollection.apply_ocr`
  additionally accepts `max_workers=`.
- OCR on guide grids is scoped through `guides.cells`, `guides.rows`, and
  `guides.columns`; use `guides.cells.plan_ocr(...)` and
  `guides.cells.apply_ocr(...)`. `Guides.apply_ocr` is no longer public.
- OCR corrections are explicit with `ElementCollection.correct_ocr(...)`.
- Region, Flow, guide-window, and comparison replacement is scoped to the
  processed geometry. `detect_only=True` never removes native or recognized
  text.
- Removed the inert `PDF(reading_order=...)` option. Remaining `PDF` constructor
  settings are keyword-only, so an old positional value cannot silently bind to
  a different option. Text ordering continues to use the existing geometric
  behavior.

### Fixes

- Searchable PDF text layers no longer double-escape `&`, `<`, and `>`
  (previously every affected word contained literal `&amp;`), and words on the
  same visual line are grouped into one hOCR line again, restoring inter-word
  spaces in extracted text. Both regressions are covered by new round-trip
  tests.
- `pdf.to_llm()` headers show the source filename (previously always the
  literal "PDF"); typography summaries count strikethrough text (the counter
  read a nonexistent attribute and was permanently zero); checkbox regions in
  `.inspect()` get their `state` column (the guard was unreachable); region
  stat summaries run for layout-detected regions.
- The garble-rate diagnostics dependencies (`pyspellchecker`, `langdetect`)
  are included in `natural-pdf[all]` via the `quality` extra; the feature was
  previously unreachable on every documented install path. The reported
  language is labeled "assumed from script" when langdetect did not run.
- `HocrTransform` deprecation warning no longer crashes the logging machinery;
  an hOCR file with no `ocr_page` element raises `HocrTransformError` instead
  of `AttributeError`; URL downloads in exporters have timeouts.
- `optional_imports` distinguishes installed-but-broken packages from missing
  ones instead of reporting both as "not installed".
- `.describe()` reports text sources whenever any text is non-native, so a
  fully-OCR'd page says so; broken element properties render as `<error>` in
  `.inspect()` instead of an empty cell; `_color_to_hex` honors its "hex or
  None" contract with consistent casing.
- Guide-grid OCR resolves engine, languages, min_confidence, device, and
  resolution from the host page/region instead of from freshly constructed
  probe regions, and windowed OCR honors the host's exclusions — a Region
  configured for e.g. French at 333 DPI no longer silently OCRs in English
  at 150 DPI with masked content exposed. Auto window batching enforces
  `max_area_px` on the initial row window (individually compliant cells can
  no longer merge past the pixel budget).
- `PDFCollection.classify_all()` and `PDF.classify_pages()` resolve the
  classification engine once (previously twice, creating duplicate instances
  under context-scoped caching) and route kwargs correctly: `device=` and
  other engine options reach the engine, `resolution=` reaches content
  rendering. Mismatched label/score array lengths in provider payloads raise
  `ClassificationError` instead of silently truncating; unsupported classic
  OCR payload shapes raise `OCRError` instead of becoming an empty page.
- `to_llm(max_chars=N)` is a hard cap even for tiny N (the truncation suffix
  no longer overflows the limit, and empty-collection output is capped too).
- Search argument validation (empty query, `top_k < 1`) applies before the
  empty-collection early return, so empty and populated collections reject
  the same inputs; embedding-cache fingerprints are length-prefixed so texts
  containing separator bytes cannot collide across page boundaries.
- The interactive viewer emits valid markup: element hit-target `<div>`s
  live in the elements layer and highlight `<rect>`s inside the SVG
  (previously divs inside `<svg>` aborted browser SVG parsing, breaking
  click highlighting). Exporter temp files use unique per-call names so
  concurrent writers to the same output path cannot delete each other's
  work.
- The `register_*_engine` helpers forward the engine-lifecycle controls
  (`lifetime`, `cache_key`), so third-party engines registered through them
  can opt into singleton reuse (including `register_ocr_engine`,
  `register_table_engine`, and `register_structure_engine`).
- Tables spanning a column or page seam no longer lose the first row after
  the break: `FlowRegion.extract_table()` detects the seam pattern (the
  ruling that closes the row's cells lives in the previous segment) and
  recovers the row, accepting the retry only when it is strictly better.
- `export_training_data` revalidates the destination at promotion time, so
  files created there by another process during the build are never deleted
  (the staged export is preserved and named in the error).
- Guide-grid callable exclusions resolve against the original host lazily
  and only when OCR applies exclusions — plain `guides.cells[...]` access
  never invokes them, and `apply_ocr(apply_exclusions=False)` skips them.
- Classification engines are checked out once per call across all four entry
  points, a selected custom engine is actually used for classification (not
  just mode inference), and transient-lifetime engine instances are cleaned
  up after use. Classification payloads reject empty label sets, non-string
  labels, boolean or non-finite scores, and mismatched container types.
- PDF URL downloads send a `natural-pdf/<version>` User-Agent; CDN-fronted
  hosts (e.g. Cloudflare R2) that reject Python's default agent now work.


- Text filtering, newline handling, whitespace normalization, stripping, bidi,
  exclusions, and separators now follow one validated order. Aggregate filters
  run per leaf, so they cannot consume structural separators or cross source
  boundaries.
- Citation provenance now uses exact result spans, including arbitrary
  separators and repeated identical lines.
- Kept edited words, characters, selectors, extraction, and Flow views coherent;
  removed stale Flow text/element caches.
- Applied exclusions to the image actually sent to OCR and made pure OCR
  extraction non-mutating.
- Included effective OCR options, crop/exclusion geometry, and runtime identity
  in cache/engine reuse decisions, avoiding unsafe reuse when identity is unknown.
- Validate and materialize complete classic and VLM OCR payloads before caching,
  extraction, or replacement; malformed provider output now raises `OCRError`
  without partially mutating text or table regions.
- Propagate table-cell extraction failures with row/column context instead of
  turning failed cells into blanks.
- Keep text classification fail-closed on extraction errors; only genuinely
  empty text falls back to vision, with a warning.
- Keep successful primary structured extraction results when the optional
  citation/confidence pass fails, while discarding partial metadata and emitting
  a `RuntimeWarning`.
- Declared `openpyxl` in the `export` extra, exposed `set_option` from the package
  root, and removed obsolete pytest asyncio configuration.

## 0.6.5 - 2026-06-17

- Fixed word fragmentation on decorated text: underlines/strikes drawn as
  multiple overlapping line segments no longer shatter words at segment joins
  (per-char decoration coverage is now measured against the merged segments).
- Thread-safety hardening: locks around the PDF context, engine registries, and
  the OCR engine cache, including a fix for a double-build memory leak when a
  creation race was lost.
- Silent failures now surface: stream byte-capture, shadowed exclusions, and QA
  segment errors warn or propagate instead of passing silently, and engine
  lookup errors list the available engines.
- Added a bare-install test session and CI job; pinned lint tooling.

## 0.6.4 - 2026-05-27

- Fixed OCR cache scoping and guide line detection regressions introduced in
  0.6.3.

## 0.6.3 - 2026-05-27

- Tables: anchored-row table recovery, fixed the fallback for partial guide
  table extraction, normalized VLM OCR table markup, and preserved inferred
  spaces in region text extraction.
- Guides: line detection shares both-axis results, the pixel line detection
  pipeline is faster, and detection no longer mutates pages; added a
  guide-window OCR workflow.
- Checkboxes: v2 detector model plus a magnified detection pass.
- Rendering and performance: cropped pages render directly with pdfium,
  describe paths avoid materializing chars, improved highlight rendering and
  legends, and added a performance harness.
- Fixed TATR config loading and region OCR cache scoping; capped `to_llm` dense
  previews; folded MLX VLM support into the `ai` extra; CI and workflow
  dependency fixes.

## 0.6.2 - 2026-05-06

- RapidOCR is now the default OCR install.
- Faster word extraction for guide table cells; typing overloads for textmap
  extraction.
- Docs now point at the standalone extractor platform repo.

## 0.6.1 - 2026-04-09

Patch release focused on correctness, stability, and internal cleanup.

- Stabilized core state semantics around exclusions, cached pages, and partial-close behavior.
- Tightened selector execution and extraction service contracts for more consistent branch execution, dispatch, and mode resolution.
- Refactored guides generation and grid internals without changing the public guides/table API.
- Fixed release-blocking regressions in closest-string utilities, lazy page loading, and `to_llm()` garble-rate reporting.
- Added regression coverage around selectors, extraction wrappers, OCR/text updates, and lazy-page exclusion behavior.
