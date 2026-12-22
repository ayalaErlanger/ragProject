import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader

load_dotenv()

print("API key found:", bool(os.getenv("OPENAI_API_KEY")))

for pdf in Path("docs").glob("*.pdf"):
    pages = PyMuPDFLoader(str(pdf)).load()
    chars = sum(len(p.page_content) for p in pages)
    print(f"{pdf.name}: {len(pages)} pages, {chars} characters")