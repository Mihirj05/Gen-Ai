
# =========================================================
# RAG SYSTEM FOR JOB LISTINGS — EVALUATION COMPLETE CODE
# =========================================================

# ------------------ IMPORT LIBRARIES ------------------
import requests
from bs4 import BeautifulSoup
import json
import time

from jsonschema import validate, ValidationError

from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

from transformers import pipeline


# ------------------ DATA SCRAPING ------------------
print("Scraping Job Listings...")

url = "https://realpython.github.io/fake-jobs/"
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

jobs = []

for card in soup.select(".card-content"):
    job = {
        "title": card.select_one("h2.title").text.strip(),
        "company": card.select_one("h3.company").text.strip(),
        "location": card.select_one("p.location").text.strip(),
        "description": card.select_one(".description").text.strip()
    }
    jobs.append(job)

print("Total Jobs Scraped:", len(jobs))


# ------------------ JSON VALIDATION ------------------
print("\nValidating JSON Data...")

schema = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location": {"type": "string"},
        "description": {"type": "string"}
    },
    "required": ["title", "company", "location", "description"]
}

valid_jobs = []
invalid_jobs = []

for job in jobs:
    try:
        validate(instance=job, schema=schema)
        valid_jobs.append(job)
    except ValidationError as e:
        invalid_jobs.append({"job": job, "error": str(e)})

print("Valid Jobs:", len(valid_jobs))
print("Invalid Jobs:", len(invalid_jobs))


# ------------------ DOCUMENT CREATION ------------------
print("\nCreating Documents...")

documents = []

for job in valid_jobs:
    text = f"""
    Job Title: {job['title']}
    Company: {job['company']}
    Location: {job['location']}
    Description: {job['description']}
    """
    documents.append(text)


# ------------------ CHUNKING ------------------
print("Chunking Documents...")

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.create_documents(documents)
print("Total Chunks:", len(chunks))


# ------------------ EMBEDDINGS + VECTOR DB ------------------
print("\nGenerating Embeddings & Creating FAISS Index...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(
    chunks,
    embedding_model
)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})


# ------------------ RETRIEVAL SPEED TEST ------------------
query = "Remote Python developer jobs"

print("\nTesting Retrieval Speed...")

start_time = time.time()
docs = retriever.get_relevant_documents(query)
end_time = time.time()

print("Retrieval Time (seconds):", end_time - start_time)


# ------------------ LLM INTEGRATION ------------------
print("\nLoading LLM Model...")

generator = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_length=200
)


# ------------------ SYSTEM PROMPT ------------------
system_prompt = """
You are an AI Job Assistant.

Rules:
- Answer only using provided context
- Do not hallucinate
- If not found say:
  'No matching jobs found'
"""


# ------------------ RAG ANSWER GENERATION ------------------
print("\nGenerating Answer...")

context = "\n".join([doc.page_content for doc in docs])

final_prompt = f"""
{system_prompt}

Context:
{context}

Question:
{query}
"""

response = generator(final_prompt)

print("\nFinal Answer:\n")
print(response[0]["generated_text"])


# ------------------ QUERY FUNCTION ------------------
def ask_question(user_query):

    docs = retriever.get_relevant_documents(user_query)
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    {system_prompt}

    Context:
    {context}

    Question:
    {user_query}
    """

    answer = generator(prompt)

    return answer[0]["generated_text"]


# Example Usage
print("\nCustom Query Result:\n")
print(ask_question("Entry level data analyst jobs"))
