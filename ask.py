from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel

load_dotenv()

# פתיחת המאגר
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    check_embedding_ctx_length=False,
)

db = Chroma(
    collection_name="project_docs",
    embedding_function=embeddings,
    persist_directory="chroma_db",
)

# קבלת שאלה
question = input("Question: ")

# שליפת 3 המקטעים הקרובים
results = db.similarity_search(question, k=3)

# הדפסת המקטעים
for doc in results:
    print("-----")
    print(doc.metadata["source"], "page", doc.metadata["page"])
    print(doc.page_content)
    # מבנה התשובה
class Answer(BaseModel):
    found_in_docs: bool
    result: str
    source: str

# חיבור המקטעים לטקסט אחד
context = ""
for doc in results:
    context += f"[{doc.metadata['source']}, page {doc.metadata['page']}]\n"
    context += doc.page_content + "\n\n"

# ההנחיה למודל
prompt = ChatPromptTemplate.from_messages([
    ("system", """Answer ONLY from the context below.
Do not use your general knowledge.
If the answer is not in the context:
set found_in_docs to false, say in result that the information
was not found, and leave source empty.
If it is, write source as: filename.pdf, page X.

Context:
{context}"""),
    ("human", "{question}"),
])

# הפנייה למודל
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
chain = prompt | llm.with_structured_output(Answer)
answer = chain.invoke({"context": context, "question": question})

print("===== ANSWER =====")
print(answer.model_dump_json(indent=2))