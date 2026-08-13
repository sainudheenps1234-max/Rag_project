import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError(
        "OPENROUTER_API_KEY not found. Make sure it is set in your .env file "
        "(as OPENROUTER_API_KEY=your_key_here)."
    )

PERSIST_DIR = "students_mark_db"

# Create embeddings model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Only build the vector DB if it doesn't already exist, otherwise reuse it.
# This avoids re-embedding and duplicating documents on every run.
if not os.path.exists(PERSIST_DIR):
    print("Building vector database from students_mark.txt ...")
    loader = TextLoader("students_mark.txt")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=20,
        separators=["\n", ".", " "]
    )
    docs = splitter.split_documents(documents)

    db = Chroma.from_documents(
        docs,
        embedding,
        persist_directory=PERSIST_DIR
    )
else:
    print("Loading existing vector database ...")
    db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embedding
    )

retriever = db.as_retriever(search_kwargs={"k": 4})

question = input("Ask your question: ")

results = retriever.invoke(question)

context = "\n".join([doc.page_content for doc in results])

print("\nRetrieved Context\n")
print(context)

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

prompt = f"""
Answer ONLY from the context.

Context:
{context}

Question:
{question}
"""

response = client.chat.completions.create(
    model="openai/gpt-4.1-mini",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    max_tokens=300
)

print("\nAnswer\n")
print(response.choices[0].message.content)