from huggingface_hub import snapshot_download
from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent / "models"

snapshot_download(
    repo_id="intfloat/multilingual-e5-small",
    allow_patterns=[
        "onnx/model.onnx",
        "onnx/config.json",
        "onnx/tokenizer.json",
        "onnx/tokenizer_config.json",
        "onnx/special_tokens_map.json",
        "onnx/sentencepiece.bpe.model"
    ],
    local_dir=MODEL_DIR/"e5-small"
)

print("Model downloaded!")