import os
import sys
from dotenv import load_dotenv
from docling.chunking import HybridChunker
from utils.tokenizer import GeminiTokenizerWrapper

# Ensure the project root is in Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# New Docling imports for recent versions
try:
    from docling.datamodel.document import Document
    from docling.datamodel.section import Section
    from docling.datamodel.paragraph import Paragraph
except ImportError:
    # Fallback minimal classes if Docling changed again
    class Paragraph:
        def __init__(self, text: str):
            self.text = text

    class Section:
        def __init__(self, title: str, paragraphs=None):
            self.title = title
            self.paragraphs = paragraphs or []

    class Document:
        def __init__(self, name: str, sections=None):
            self.name = name
            self.sections = sections or []

# --------------------------------------------------------------
# Load environment variables
# --------------------------------------------------------------
load_dotenv()

# --------------------------------------------------------------
# Configuration
# --------------------------------------------------------------
FOLDER_PATH = "./converted_markdown"
MAX_TOKENS = 8191

# --------------------------------------------------------------
# Initialize Gemini Tokenizer
# --------------------------------------------------------------
tokenizer = GeminiTokenizerWrapper(api_key=os.getenv("GEMINI_API_KEY"))

# --------------------------------------------------------------
# Initialize Hybrid Chunker
# --------------------------------------------------------------
chunker = HybridChunker(
    tokenizer=tokenizer,
    max_tokens=MAX_TOKENS,
    merge_peers=True,
)

# --------------------------------------------------------------
# Helper: Read Markdown files
# --------------------------------------------------------------
def read_markdown_files(folder_path: str):
    files = []
    if not os.path.isdir(folder_path):
        return files
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".md"):
            path = os.path.join(folder_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                files.append((fname, f.read()))
    return files

# --------------------------------------------------------------
# Helper: Convert Markdown text to a Docling Document
# --------------------------------------------------------------
def markdown_to_doc(filename: str, text: str):
    paragraph = Paragraph(text=text)
    section = Section(title=filename.replace(".md", ""), paragraphs=[paragraph])
    document = Document(name=filename, sections=[section])
    return document

# --------------------------------------------------------------
# Main: Chunk Markdown files
# --------------------------------------------------------------
def chunk_markdown_folder(folder_path: str = FOLDER_PATH):
    md_files = read_markdown_files(folder_path)
    all_chunks = {}
    for fname, content in md_files:
        print(f"Processing: {fname}")
        dl_doc = markdown_to_doc(fname, content)
        chunks = list(chunker.chunk(dl_doc=dl_doc))
        print(f"Created {len(chunks)} chunks from {fname}")
        all_chunks[fname] = chunks
    return all_chunks

# --------------------------------------------------------------
# Run
# --------------------------------------------------------------
if __name__ == "__main__":
    results = chunk_markdown_folder()
    total = sum(len(v) for v in results.values())
    print(f"Finished. Total chunks: {total}")
