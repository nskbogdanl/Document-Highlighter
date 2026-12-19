from pathlib import Path
import shutil
import os
from datetime import datetime
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import pymupdf
from pymupdf4llm.ocr import rapidocr_api
from rapidocr import EngineType, RapidOCR, LangRec, OCRVersion, ModelType
from rapidfuzz import fuzz, utils

BASE_DIR = Path(__file__).parent.parent
INPUT_DIR = BASE_DIR / "input-data"
OUTPUT_DIR = BASE_DIR / "output-data" / f"run_{datetime.now().strftime("%Y-%m-%dT%H-%M-%S")}"
RUNS_DIR = OUTPUT_DIR.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "e5-small" / "onnx"
ONNX_MODEL_PATH = MODEL_PATH / "model.onnx"

USE_SEMANTIC_SEARCH = False # Set to True to enable semantic search
THRESHOLD = 80 # Set the threshold of the direct search between 0 and 100. Recommended: 80 - 100
SEMANTIC_THRESHOLD = 0.84 # Set the threshold of the search between 0 and 1. Recommended: 0.84 - 0.85
CASE_SENSITIVE = False # Disable case sensitivity (e.g., 'A' and 'a' are treated as equal)
SAVE_PASSED_DOCS = True # Set to False to disable saving of passed documents in the output folder
DELETE_HISTORY = True # Set to False to save previous runs

OCR_DPI = 150 # Recommended: 100 - 300. Lower values may result in lower accuracy, but faster processing.

# If USE_SEMANTIC_SEARCH is True, then don't use small TARGET, because the semantic search is more effective with longer queries.
TARGET = "API"

if CASE_SENSITIVE:
    target_search = TARGET
else:
    target_search = TARGET.lower()

if DELETE_HISTORY:
    for item in RUNS_DIR.glob("run*"):
        if item.is_dir():
            shutil.rmtree(item)

if SAVE_PASSED_DOCS:
    Path.mkdir(OUTPUT_DIR, parents=True)

ocr_engine = RapidOCR(
    params={
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Rec.model_type": ModelType.MOBILE,
    }
)

if USE_SEMANTIC_SEARCH:
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    if not ONNX_MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {ONNX_MODEL_PATH}\nRun src/model_download.py first.")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        providers=["CPUExecutionProvider"]  # Use "CUDAExecutionProvider" if you have NVIDIA GPU
    )

    def embed(texts: list[str]) -> np.ndarray:
        inputs = tokenizer(
            texts,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=512,
            return_token_type_ids=True
        )

        model_inputs = {
            item.name: inputs[item.name]
            for item in session.get_inputs()
            if item.name in inputs
        }

        token_embeddings = session.run(None, model_inputs)[0]

        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        embedding = (token_embeddings * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)

        embedding /= np.maximum(
            np.linalg.norm(embedding, axis=1, keepdims=True),
            1e-12
        )
        return embedding


def extract_chunks(pdf_path: Path, max_chars: int = 1000, overlap: int = 200):
    chunks = []
    step = max_chars - overlap
    with pymupdf.open(pdf_path) as doc:
        page_markdowns = doc.to_markdown(
            ocr_function=rapidocr_api.exec_ocr,
            ocr_engine=ocr_engine,
            ocr_language="rus",
            page_chunks=True,
            dpi=OCR_DPI
        )

        for page_num, page_md in enumerate(page_markdowns, start=1):
            text = page_md.get("text", "")
            if not text:
                continue

            for para in text.split("\n\n"):
                para = " ".join(para.split())
                if not para:
                    continue

                for j in range(0, len(para), step):
                    piece = para[j:j + max_chars]
                    if len(piece) >= 30:
                        chunks.append((page_num, piece))
                    if j + max_chars >= len(para):
                        break
    return chunks


def semantic_pages(pdf_path: Path, top_k: int = 10):
    chunks = extract_chunks(pdf_path)
    if not chunks:
        return [], 0.0, []

    passages = [f"passage: {text}" for _, text in chunks]
    embs = np.vstack([embed(passages[i:i + 16]) for i in range(0, len(passages), 16)])
    query = embed([f"query: {TARGET}"])

    scores = (embs @ query.T).ravel()
    pages = sorted({chunks[i][0] for i in np.where(scores >= SEMANTIC_THRESHOLD)[0]})
    top = [(float(scores[i]), *chunks[i]) for i in np.argsort(scores)[::-1][:top_k]]
    return pages, float(scores.max()), top


filenames = sorted(INPUT_DIR.rglob("*.pdf"))

for path in filenames:
    print(f"\033[1;96m\nSearching in '{path.name}':\033[0m")

    if USE_SEMANTIC_SEARCH:
        pages, best, top = semantic_pages(path)
        if best >= SEMANTIC_THRESHOLD:
            print(f"{path.name}: best score: {best:.2f}")
            for score, page, text in top:
                if score >= SEMANTIC_THRESHOLD:
                    print(f"    Score: {score:.2f} | page. {page} | {text[:100]}")

                print(f"\033[48;2;20;70;35;97mFound in '{path.name}', in pages: {pages}\033[0m")
                if SAVE_PASSED_DOCS:
                    shutil.copy2(path, OUTPUT_DIR / path.name)
            continue
        else:
            print(f"\033[1;93mNothing found in '{path.name}'\033[0m")
    else:
        doc = pymupdf.open(path)
        full_text = ""
        page_starts = []

        chunks = doc.to_markdown(ocr_function=rapidocr_api.exec_ocr, ocr_engine=ocr_engine, ocr_language="rus", page_chunks=True, dpi=OCR_DPI)
        for chunk in chunks:
            page_starts.append(len(full_text))
            full_text += chunk["text"] + " "

        doc.close()
        if CASE_SENSITIVE:
            searchable = full_text
        else:
            searchable = full_text.lower()
        pages_dict = {}
        
        while(True):
            result = fuzz.partial_ratio_alignment(target_search, searchable, score_cutoff=THRESHOLD)
            if result is None:
                break

            word = searchable[result.dest_start:result.dest_end]

            for i in range (len(page_starts)):
                if i + 1 < len(page_starts):
                    page_end = page_starts[i + 1]
                else:
                    page_end = len(full_text)

                if page_starts[i] <= result.dest_start and page_end >= result.dest_end:
                    words_on_page = pages_dict.setdefault(i + 1, [])
                    if word not in words_on_page:
                        words_on_page.append(word)
                    break

            margin = len(target_search) // 2
            start = max(0, result.dest_start - margin)
            end = min(len(searchable), result.dest_end + margin)
            searchable = searchable[:start] + "#" * (end - start) + searchable[end:]

        pages = [[page_num, words] for page_num, words in sorted(pages_dict.items())]

        if len(pages) != 0:
            print(f"\033[48;2;20;70;35;97m Found in '{path.name}', in pages: {sorted(pages)} \033[0m")
            if SAVE_PASSED_DOCS:
                shutil.copy2(path, OUTPUT_DIR / path.name)
        else:
            print(f"\033[1;93mNothing found in '{path.name}'\033[0m")

print("Done")