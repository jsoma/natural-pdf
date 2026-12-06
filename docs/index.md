# Natural PDF

A Python library for PDF extraction built on [pdfplumber](https://github.com/jsvine/pdfplumber). Find and extract content using CSS-like selectors and spatial navigation. Simple code that makes sense.

Demos from the Natural PDF workshop (Colab notebooks with answers):

- [Basics](https://colab.research.google.com/github/jsoma/natural-pdf-workshop/blob/main/docs/natural-pdf/01-natural-pdf-basics-with-text-and-tables-ANSWERS.ipynb)
- [OCR and scanned PDFs](https://colab.research.google.com/github/jsoma/natural-pdf-workshop/blob/main/docs/natural-pdf/02-ocr-and-ai-magic-ANSWERS.ipynb)
- [AI and data extraction](https://colab.research.google.com/github/jsoma/natural-pdf-workshop/blob/main/docs/natural-pdf/03-ai-and-data-extraction-ANSWERS.ipynb)
- [Columns, multi-page flows](https://colab.research.google.com/github/jsoma/natural-pdf-workshop/blob/main/docs/natural-pdf/04-page-structure-ANSWERS.ipynb)
- [Putting it all together](https://colab.research.google.com/github/jsoma/natural-pdf-workshop/blob/main/docs/natural-pdf/05-final-boss-ANSWERS.ipynb)

<div style="max-width: 400px; margin: auto"><a href="assets/sample-screen.png"><img src="assets/sample-screen.png"></a></div>

## Installation

```
pip install natural-pdf
# All the extras
pip install "natural-pdf[all]"
```

## Quick Example

```python
from natural_pdf import PDF

pdf = PDF('https://github.com/jsoma/natural-pdf/raw/refs/heads/main/pdfs/01-practice.pdf')
page = pdf.pages[0]

# Find the "Summary:" label and get the paragraph below it, down to the next rule
summary = page.find('text:contains("Summary"):bold')
content = summary.below(until='line', include_source=True).extract_text()

# Exclude the letterhead above "Site:" and everything below the last line on the page
page.add_exclusion(page.find('text:contains("Site:")').above())
page.add_exclusion(page.find_all('line')[-1].below())

# Get the clean text without header/footer
clean_text = page.extract_text()
```

## Where to Go

The documentation is organized into six sections:

- **[Get Started](get-started/index.md)** - Install Natural PDF (base vs. `[all]`), open a PDF, and extract your first value and table. Includes a [translation guide for pdfplumber users](get-started/from-pdfplumber.md).
- **[Learn](learn/index.md)** - A six-part course: [text and tables](learn/01-text-and-tables.md), [OCR](learn/02-ocr.md), [AI extraction](learn/03-ai-extraction.md), [page structure](learn/04-page-structure.md), [grids](learn/05-grids.md), and [putting it together across whole documents](learn/06-putting-it-together.md).
- **[Concepts](concepts/index.md)** - How the library actually works: the [spatial model](concepts/spatial-model.md), [how text becomes elements](concepts/text-and-elements.md), [exclusions](concepts/exclusions.md), [selectors](concepts/selectors.md), [a table-extraction decision guide](concepts/tables.md), and [engines and models](concepts/engines-and-models.md).
- **[Solve](solve/index.md)** - Worked solutions to real problem documents: zebra-stripe tables, pixelated scans, multi-page tables, and more.
- **[Troubleshooting](troubleshooting/index.md)** - Symptom-indexed fixes for empty extractions, garbled text, missed rows, and OCR failures.
- **[For Agents](for-agents/index.md)** - Canonical patterns, return types, and anti-patterns for LLMs and coding agents writing Natural PDF code.

## Key Features

### Find Elements with Selectors

Use CSS-like selectors to find text, shapes, and more.

```python
# Find bold text containing "Violations"
page.find('text:contains("Violations"):bold').extract_text()

# Find all large text
page.find_all('text[size>=12]').extract_text()
```

### Navigate Spatially

Move around the page relative to elements, not just coordinates.

```python
# Extract text below a specific heading
table_text = page.find('text:contains("Violations")').below().extract_text()

# Extract text from one label down to the next
details = page.find('text:contains("Site:")').below(
    until='text:contains("Summary")', include_endpoint=False
).extract_text()
```

### Extract Clean Text

Easily extract text content, automatically handling common page elements like headers and footers (if exclusions are set).

```python
# Extract all text from the page (respecting exclusions)
page_text = page.extract_text()

# Extract text from a specific region
summary_region = page.find('text:contains("Summary")').below(until='line')
region_text = summary_region.extract_text()
```

### Apply OCR

Extract text from scanned documents using various OCR engines.

```python
# Apply OCR to a scanned page using the default engine
scan = PDF('https://github.com/jsoma/natural-pdf/raw/refs/heads/main/pdfs/needs-ocr.pdf').pages[0]
scan.apply_ocr()

# Select the OCR text if you need the created elements
ocr_elements = scan.find_all("text[source=ocr]")

# Extract text (will use OCR results if available)
text = scan.extract_text()
```

OCR supports recognition (default), detection refresh (`detect_only=True`),
and custom recognition (`function=`). By default, `replace="all"` replaces native and OCR text inside the target.
Use `replace="ocr"` to replace previous OCR and keep native text.
Use `replace="none"` to append results alongside existing text. Booleans and the removed
`ocr_function=` keyword are rejected. Detection preserves existing native and
recognized text. `PDF.apply_ocr` also supports `pages=` and `show_progress=`;
`PDFCollection.apply_ocr` supports `max_workers=`.

### Analyze Document Layout

Use AI models to detect document structures like titles, paragraphs, and tables.

```python {.skip-execution}
# Detect document structure
page.analyze_layout()

# Highlight titles and tables
page.find_all('region[type=title]').show()
page.find_all('region[type=table]').show()

# Extract data from the first table
table_data = page.find('region[type=table]').extract_table()
```

### Recover Difficult Tables

Use guides and row anchors when a table is visually clear but automatic table
extraction misses rows or columns.

```python
header = page.find('text:contains("Statute")')
table_area = header.below(include_source=True)

# Column boundaries come from the header words, row boundaries from the statute numbers
header_row = table_area.find_all("text").filter(lambda el: abs(el.top - header.top) <= 2)
row_anchors = table_area.find_all("text[x0<90]").filter(lambda el: el.top > header.top)

guides = table_area.guides().from_headers_and_row_anchors(
    header_row, row_anchors, row_align="top"
)
df = guides.extract_table().to_df()
```

For row-shaped content that is not a full table, use stable visual anchors:

```python
rows = pdf.pages.extract_anchored_rows(
    lambda page: [
        el
        for el in page.find_all("text")
        if el.extract_text()[:1].isdigit() and el.x1 < 100
    ],
    side="right",
)
clean_lines = [row.text for row in rows]
```

### Document Question Answering

Ask natural language questions directly to your documents.

```python {.skip-execution}
# Ask a question (downloads a local question-answering model on first use)
result = page.ask("What is the violation count?")
print(f"Answer: {result.answer}")
```

### Visualize Your Work

Debug and understand your extractions visually.

```python
# Highlight headings
page.find_all('text[size>=12]').show(color="red", label="Headings")

# Launch the interactive viewer (Jupyter)
page.viewer()
```

## Reference

- **[Selector Reference](reference/selectors.md)** - Every selector, pseudo-class, and attribute filter
- **[Engine Reference](reference/engines.md)** - OCR, layout, and extraction engines with install commands
- **[Installation Extras](reference/installation-extras.md)** - What each `pip install "natural-pdf[...]"` extra contains
- **[API Reference](api/index.md)** - Complete library documentation
