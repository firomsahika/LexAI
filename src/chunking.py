
import os
import sys
import json
import pathlib
from dotenv import load_dotenv

# ------------------------------------------------------------------
# Ensure project root is in Python path
# ------------------------------------------------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from transformers import AutoTokenizer

# ------------------------------------------------------------------
# 1. Increase recursion limit for deep document trees
# ------------------------------------------------------------------
sys.setrecursionlimit(10_000)

# ------------------------------------------------------------------
# 2. Load environment
# ------------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------------
# 3. Configuration
# ------------------------------------------------------------------
FOLDER_PATH = "./converted_markdown"
MAX_TOKENS = 8191
CHUNK_BATCH_SIZE = 400
OUTPUT_DIR = "./chunks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 4. Initialize Hugging Face Tokenizer (REQUIRED for semchunk)
# ------------------------------------------------------------------
# bert-base-uncased is fast and compatible with semchunk
# You can also use: "google/gemma-2b", "sentence-transformers/all-MiniLM-L6-v2", etc.
try:
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
except Exception as e:
    print(f"Failed to load tokenizer: {e}")
    print("Install with: pip install transformers torch")
    sys.exit(1)

# ------------------------------------------------------------------
# 5. Initialize Chunker & Converter
# ------------------------------------------------------------------
chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=MAX_TOKENS,
    merge_peers=True,
)

converter = DocumentConverter()

# ------------------------------------------------------------------
# 6. Helper: List all .md files
# ------------------------------------------------------------------
def read_markdown_files(folder_path: str):
    if not os.path.isdir(folder_path):
        print(f"Folder not found: {folder_path}")
        return []
    files = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(".md"):
            fpath = os.path.join(folder_path, fname)
            files.append((fname, fpath))
    return files

# ------------------------------------------------------------------
# 7. Stream chunks in batches (memory-safe)
# ------------------------------------------------------------------
def stream_chunks_in_batches(dl_doc, batch_size=CHUNK_BATCH_SIZE):
    chunk_gen = chunker.chunk(dl_doc=dl_doc)
    batch = []
    for chunk in chunk_gen:
        batch.append(chunk)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

# ------------------------------------------------------------------
# 8. Main: Chunk all Markdown files
# ------------------------------------------------------------------
def chunk_markdown_folder(folder_path: str = FOLDER_PATH):
    md_files = read_markdown_files(folder_path)
    if not md_files:
        print("No .md files found in folder.")
        return {}

    all_chunks = {}  # Optional: keep in memory

    for idx, (fname, fpath) in enumerate(md_files, 1):
        print(f"\n[{idx}/{len(md_files)}] Processing: {fname}")

        try:
            # --- Convert Markdown to Docling Document ---
            print("  Converting with Docling...")
            result = converter.convert(fpath)
            dl_doc = result.document
            if not dl_doc:
                raise ValueError("Document conversion returned empty result")

            # --- Output directory per file ---
            file_out_dir = pathlib.Path(OUTPUT_DIR) / fname.replace(".md", "")
            file_out_dir.mkdir(parents=True, exist_ok=True)

            total_chunks = 0
            for batch in stream_chunks_in_batches(dl_doc):
                for chunk in batch:
                    # Use existing file count to name chunks
                    chunk_idx = len(list(file_out_dir.iterdir()))
                    chunk_path = file_out_dir / f"chunk_{chunk_idx:05d}.json"

                    # FIXED: Use .text and .data (not .metadata)
                    chunk_data = {
                        "text": chunk.text,
                        "data": getattr(chunk, "data", {}),  # .data is a dict in new Docling
                        "token_count": getattr(chunk, "token_count", None)
                    }

                    with open(chunk_path, "w", encoding="utf-8") as f:
                        json.dump(chunk_data, f, ensure_ascii=False, indent=2)

                total_chunks += len(batch)
                all_chunks.setdefault(fname, []).extend(batch)

            print(f"  Created {total_chunks} chunks → {file_out_dir}")

        except Exception as e:
            print(f"  FAILED {fname}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            continue

    return all_chunks

# ------------------------------------------------------------------
# 9. Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("Starting Markdown chunking pipeline...\n")
    results = chunk_markdown_folder()

    total_chunks = sum(len(v) for v in results.values())
    total_files = len(results)

    print("\n" + "="*60)
    print("CHUNKING COMPLETE")
    print(f"  Processed files : {total_files}")
    print(f"  Total chunks    : {total_chunks}")
    print(f"  Output folder   : {OUTPUT_DIR}")
    print("="*60)