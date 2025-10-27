import sys
import os

# Ensure project root is in the Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from docling.document_converter import DocumentConverter

print("extraction.py started")


doc_path = "./data/criminal_law/criminal_code.pdf"  # <-- change this filename for each run

if not os.path.exists(doc_path):
    print(f"❌ File not found: {doc_path}")
    sys.exit(1)

# === 2️⃣ Create output folder for markdown ===
output_dir = os.path.join(project_root, "converted_markdown")
os.makedirs(output_dir, exist_ok=True)

# === 3️⃣ Convert document ===
converter = DocumentConverter()
result = converter.convert(doc_path)

if result.document:
    document = result.document
    base_name = os.path.splitext(os.path.basename(doc_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}.md")

    markdown_output = document.export_to_markdown()

    # Save to markdown file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(markdown_output)

    print(f"✅ Successfully converted and saved: {output_path}")
else:
    print(f"⚠️ Failed to convert: {doc_path}")
