# Document-Highlighter

A small offline tool that scans a folder of PDF documents for a given text and copies the documents where something was found into a separate folders. It supports fuzzy text search and optional semantic search (the last one is experimental).

## Features

- Fuzzy search (RapidFuzz): finds the target even with typos or small differences
- Optional semantic search (multilingual E5-small, ONNX): finds passages that are close in meaning, not only in spelling
- Prints the page numbers where the target was found and what was found
- Case-insensitive search (can be switched to case-sensitive)
- Automatically copies matching documents to the output folders
- Runs on CPU, no GPU or internet connection required (the model is downloaded once)
- Scanned PDFs without a text layer are supported (but require much more time)

## Tech Stack

- Python 3.12+
- [PyMuPDF](https://pymupdf.readthedocs.io/): PDF text extraction
- [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz): fuzzy string matching
- [ONNX Runtime](https://onnxruntime.ai/) + [Transformers](https://github.com/huggingface/transformers) (tokenizer): semantic search
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [NumPy](https://github.com/numpy/numpy)

## Project Structure

```
│
├── src/
│   ├── main.py                  # Run for search
│   └── model_download.py        # Run to download the model for semantic search
│
├── models/                      # ONNX-models will be downloaded there
│
├── input-data/                  # Folder with .pdf docs (searched recursively). Other types will be ignored
│   └── *.pdf
├── output-data/
│   └── run_%Y-%m-%dT%H-%M-%S    # Folder with the docs, where something was found
│
├── LICENSE
└── README.md
```

## Configuration

Inside "main.py":
```python
USE_SEMANTIC_SEARCH = False # Set to True to enable semantic search
THRESHOLD = 80 # Set the threshold of the direct search between 0 and 100. Recommended: 80 - 100
SEMANTIC_THRESHOLD = 0.84 # Set the threshold of the search between 0 and 1. Recommended: 0.84 - 0.85
CASE_SENSITIVE = False # Disable case sensitivity (e.g., 'A' and 'a' are treated as equal)
SAVE_PASSED_DOCS = True # Set to False to disable saving of passed documents in the output folder
DELETE_HISTORY = True # Set to False to save previous runs

OCR_DPI = 150 # Recommended: 100 - 300. Lower values may result in lower accuracy, but faster processing.

# If USE_SEMANTIC_SEARCH is True, then don't use small TARGET, because the semantic search is more effective with longer queries.
TARGET = "money"
```

| Option | Description |
|---|---|
| `USE_SEMANTIC_SEARCH` | `False` – fuzzy text search, `True` – semantic search (requires the model) |
| `THRESHOLD` | Minimum similarity (0–100) for the fuzzy search. Higher = stricter |
| `SEMANTIC_THRESHOLD` | Minimum cosine similarity (0–1) for the semantic search. Higher = stricter (I recommend minimum 0.83) |
| `CASE_SENSITIVE` | Whether upper/lower case matters |
| `SAVE_PASSED_DOCS` | Copy documents with matches in `output-data/run_Y-m-dTH-M-S`, where Y-m-dTH-M-S is Year-month-dayThour-minute-second |
| `DELETE_HISTORY` | Deletes all run-folders in the `output-data`|
| `OCR_DPI` | Resolution (DPI) used for rendering scanned PDF pages before OCR. Higher = better, but slower |
| `TARGET` | The text you are searching for |

## Installation


1. Install the dependencies:
Fuzzy search only
```bash
pip install pymupdf rapidfuzz rapidocr
```

Fuzzy search + semantic search
```bash
pip install onnxruntime transformers tokenizers numpy pymupdf rapidfuzz rapidocr huggingface_hub
```

2. *(Only for semantic search)* Download the model:
```bash
python src/model_download.py
```

The fuzzy search works without the model.

## Usage

1. Put your PDF files into `input-data/`
2. Open `src/main.py`
3. Change the configuration if needed
4. Change the `TARGET`
5. Run the program:
```bash
python src/main.py
```
6. The program will:
   - clear the folder `output-data` if `DELETE_HISTORY = True`
   - read all the PDF files in the folder `input-data`
   - search for the `TARGET`
   - print its findings in the terminal (file name, pages and what was found)
   - if enabled: copy the files that passed the search into the folder `output-data/run_%Y-%m-%dT%H-%M-%S`

Example output (not semantic):
```
Searching in 'analytical_report_20240605.pdf':
Found in analytical_report_20240605.pdf, in pages: [[14, [' mone']], [15, ['money']], [17, ['money']], [19, ['money', 'monet']], [21, ['money']]]
Done
```
or
```
Searching in 'analytical_report_20240605.pdf':
Nothing found in 'analytical_report_20240605.pdf'
Done
```

Example output (semantic):
```
Searching in 'analytical_report_20240605.pdf':
analytical_report_20240605.pdf: best score: 0.85
    Score: 0.85 | page. 19 | > 45 «Annual Economic Report. III. The future monetary system», BIS, 2022.
    Score: 0.84 | page. 14 | > 29 «Guidelines for Effective Open Banking / Finance Adoption» / Arab Monetary Fund, 2023.
Found in 'analytical_report_20240605.pdf', in pages: [14, 19]
Done
```
or
```
Searching in 'analytical_report_20240605.pdf':
Nothing found in 'analytical_report_20240605.pdf'
Done
```

## How it works

**Fuzzy search (`USE_SEMANTIC_SEARCH = False`)**

1. The text of every page is extracted with PyMuPDF.
2. The pages are joined into one text, and the start position of each page is remembered.
3. RapidFuzz (`partial_ratio_alignment`) looks for the best match of the target in the text. If its score is at least `THRESHOLD`, the match position is mapped back to a page number and this match is linked with that page.
4. The found area (plus a small margin) is masked with `#`, and the search repeats until no more matches are left.

**Semantic search (`USE_SEMANTIC_SEARCH = True`)**

1. Each page is split into paragraphs, and the paragraphs into overlapping chunks (1000 characters, 200 overlap).
2. The chunks (`passage: ...`) and the target (`query: ...`) are converted to embeddings by the E5-small model running in ONNX Runtime (mean pooling + normalization).
3. The cosine similarity between the target and every chunk is calculated.
4. Pages with chunks scoring at least `SEMANTIC_THRESHOLD` are reported. The top matching chunks are printed with their scores.

## Notes
- Fully offline after model download (the fuzzy search needs no model at all)
- Accuracy in semantic-mode depends much on the size of "Target" (bigger is better)
- The semantic mode is experimental: its performance is questionable (it is much slower than the fuzzy search, and results may be inconsistent)
- I had no experience with ONNX Runtime and tokenization, so a large part of the semantic-search code was written with the help of AI :(
- With a very short `TARGET` and a low `THRESHOLD` the fuzzy search may give false positives, so raise the threshold in that case

## Author

Bogdan Lomp  
GitHub: [Document-Highlighter](https://github.com/nskbogdanl/Document-Highlighter)