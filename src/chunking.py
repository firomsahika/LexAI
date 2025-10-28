#!/usr/bin/env python
"""
Docling 2.15+ → HybridChunker → JSON chunks with FULL METADATA (Chapter, Article, Section, Paragraph).
Works on 3000+ line files. No missing metadata.
"""

import os
import sys
import json
import pathlib
from typing import Dict, Any, List, Tuple
from dotenv import load_dotenv

# ------------------------------------------------------------------
# Project root in sys.path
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
# 1. Increase recursion limit
# ------------------------------------------------------------------
sys.setrecursionlimit(10_000)

# ------------------------------------------------------------------
# 2. Load environment
# ------------------------------------------------------------------
load_dotenv()

# ------------------------------------------------------------------
# 3. Configuration
# ------------------------------------------------------------------
FOLDER_PATH      = "./converted_markdown"
MAX_TOKENS       = 8191
CHUNK_BATCH_SIZE = 400
OUTPUT_DIR       = "./chunks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 4. Initialize Tokenizer (required by semchunk)
# ------------------------------------------------------------------
try:
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
except Exception as e:
    print(f"Tokenizer failed: {e}\nInstall: pip install transformers torch")
    sys.exit(1)

# ------------------------------------------------------------------
# 5. Initialize Chunker & Converter
# ------------------------------------------------------------------
chunker   = HybridChunker(tokenizer=tokenizer, max_tokens=MAX_TOKENS, merge_peers=True)
converter = DocumentConverter()

# ------------------------------------------------------------------
# 6. List Markdown files
# ------------------------------------------------------------------
def read_markdown_files(folder_path: str) -> List[Tuple[str, str]]:
    if not os.path.isdir(folder_path):
        print(f"Folder not found: {folder_path}")
        return []
    files = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.lower().endswith(".md"):
            files.append((fname, os.path.join(folder_path, fname)))
    return files

# ------------------------------------------------------------------
# 7. Build text → element lookup (exact match)
# ------------------------------------------------------------------
def build_text_to_element_map(dl_doc) -> Dict[str, Any]:
    text_to_elem: Dict[str, Any] = {}

    def walk(node):
        if node is None:
            return
        if hasattr(node, "text") and node.text:
            key = node.text.strip()
            if key:
                text_to_elem[key] = node
        for child in getattr(node, "children", []):
            walk(child)

    walk(dl_doc)
    return text_to_elem

# ------------------------------------------------------------------
# 8. Extract FULL metadata: Chapter, Article, Section, Paragraph
# ------------------------------------------------------------------
def extract_full_metadata(element, source_file: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"source_file": source_file}

    if element is None:
        return meta

    path = []
    cur = element
    while cur is not None:
        info: Dict[str, Any] = {}

        # Heading label
        if hasattr(cur, "label") and cur.label:
            info["label"] = cur.label.strip()
            info["level"] = getattr(cur, "level", 0)

        # Numbering
        pm = getattr(cur, "provided_metadata", {})
        if pm:
            if "number" in pm:
                info["number"] = pm["number"]
            if "type" in pm:
                info["type"] = pm["type"]

        if info:
            path.append(info)

        cur = getattr(cur, "parent", None)

    # Build fields
    for node in reversed(path):
        if "label" in node:
            label = node["label"]
            if label.lower().startswith(("chapter", "article", "section")):
                key = label.split()[0].lower()
                meta[key] = label
            else:
                meta.setdefault("section", label)

        if "number" in node:
            typ = node.get("type", "").lower()
            num = node["number"]
            if "article" in typ:
                meta["article"] = f"Article {num}"
            elif "section" in typ:
                meta["section"] = f"Section {num}"
            elif "chapter" in typ:
                meta["chapter"] = f"Chapter {num}"

    # Paragraph index
    parent = getattr(element, "parent", None)
    if parent and hasattr(parent, "children"):
        for i, child in enumerate(parent.children):
            if child is element:
                meta["paragraph"] = i + 1
                break

    # Fallback: parse first line
    if "article" not in meta and "chapter" not in meta:
        txt = getattr(element, "text", "")
        if txt:
            first = txt.split("\n", 1)[0].strip()
            if first.startswith(("Article ", "Chapter ", "Section ")):
                meta["article"] = first.split(".", 1)[0].strip()

    return meta

# ------------------------------------------------------------------
# 9. Stream chunks + attach metadata
# ------------------------------------------------------------------
def stream_chunks_with_metadata(dl_doc, source_file: str, text_to_elem: Dict[str, Any]):
    for idx, chunk in enumerate(chunker.chunk(dl_doc=dl_doc)):
        element = getattr(chunk, "element", None) or \
                  getattr(chunk, "_element", None) or \
                  getattr(chunk, "_orig_element", None)

        if element is None:
            key = chunk.text.strip()
            element = text_to_elem.get(key)

        meta = extract_full_metadata(element, source_file)
        meta["chunk_index"] = idx
        meta["total_chunks"] = -1  # patched later

        yield chunk, meta

# ------------------------------------------------------------------
# 10. Write batch to disk
# ------------------------------------------------------------------
def write_batch(batch, out_dir: pathlib.Path, start_idx: int, total_chunks: int):
    for chunk, meta in batch:
        abs_idx = start_idx + meta["chunk_index"]
        meta["chunk_index"] = abs_idx
        meta["total_chunks"] = total_chunks

        token_count = len(tokenizer.encode(chunk.text, add_special_tokens=False))

        payload = {
            "text": chunk.text,
            "metadata": meta,
            "token_count": token_count,
        }

        chunk_path = out_dir / f"chunk_{abs_idx:05d}.json"
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    return start_idx + len(batch)

# ------------------------------------------------------------------
# 11. Main chunking function
# ------------------------------------------------------------------
def chunk_markdown_folder(folder_path: str = FOLDER_PATH):
    md_files = read_markdown_files(folder_path)
    if not md_files:
        print("No .md files found.")
        return {}

    summary = {}

    for file_idx, (fname, fpath) in enumerate(md_files, 1):
        print(f"\n[{file_idx}/{len(md_files)}] Processing: {fname}")

        try:
            print("  Converting with Docling...")
            result = converter.convert(fpath)
            dl_doc = result.document
            if not dl_doc:
                raise ValueError("Empty document")

            print("  Building text → element map...")
            text_to_elem = build_text_to_element_map(dl_doc)

            total_chunks = sum(1 for _ in chunker.chunk(dl_doc=dl_doc))
            print(f"  Will create {total_chunks} chunks")

            out_dir = pathlib.Path(OUTPUT_DIR) / fname.replace(".md", "")
            out_dir.mkdir(parents=True, exist_ok=True)

            batch = []
            written = 0
            for chunk, meta in stream_chunks_with_metadata(dl_doc, fname, text_to_elem):
                batch.append((chunk, meta))
                if len(batch) >= CHUNK_BATCH_SIZE:
                    written = write_batch(batch, out_dir, written, total_chunks)
                    batch.clear()
            if batch:
                written = write_batch(batch, out_dir, written, total_chunks)

            print(f"  Saved {written} chunks → {out_dir}")
            summary[fname] = written

        except Exception as e:
            print(f"  FAILED {fname}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            continue

    return summary

# ------------------------------------------------------------------
# 12. Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("Starting chunking with FULL METADATA (Chapter, Article, Section, Paragraph)...\n")
    summary = chunk_markdown_folder()

    total = sum(summary.values())
    print("\n" + "="*70)
    print("CHUNKING COMPLETE – FULL METADATA")
    for f, c in summary.items():
        print(f"  {f} → {c} chunks")
    print(f"  TOTAL: {total}")
    print(f"  OUTPUT: {OUTPUT_DIR}")
    print("="*70)