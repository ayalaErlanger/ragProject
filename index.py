from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# קריאת הקבצים
pages = []
for pdf in Path("docs").glob("*.pdf"):
    for page in PyMuPDFLoader(str(pdf)).load():
        page.metadata = {
            "source": pdf.name,
            "page": page.metadata["page"] + 1,
        }
        pages.append(page)

print("Pages:", len(pages))

# חלוקה למקטעים
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(pages)

print("Chunks:", len(chunks))
print(chunks[0].metadata)


# שמירה ב-ChromaDB
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    check_embedding_ctx_length=False,
)
db = Chroma(
    collection_name="project_docs",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)

db.reset_collection()
db.add_documents(chunks)

print("Saved:", len(chunks), "chunks")