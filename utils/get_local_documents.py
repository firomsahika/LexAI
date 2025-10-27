import os
from typing import List

def get_local_documents(folder_path: str, extensions: List[str] = None) -> List[str]:
    """
    Retrieve a list of document file paths from a local folder.

    Args:
        folder_path (str): The path to the folder containing documents.
        extensions (List[str], optional): A list of file extensions to filter by. 
                                          If None, all files are returned.

    Returns:
        List[str]: A list of file paths to the documents in the folder.
    """
    if extensions is None:
        extensions = [ "pdf", "docx", "txt", "md", "html", "csv", "json", "xml", "xlsx", "pptx"]

    document_paths = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions):
                document_paths.append(os.path.join(root, file))

    return document_paths   


if __name__ == "__main__":
    folder = "./data"
    docs = get_local_documents(folder)
    print("Documents found:")
    for doc in docs:
        print(doc)