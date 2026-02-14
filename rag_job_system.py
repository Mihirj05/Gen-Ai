

# RAG SYSTEM FOR JOB LISTINGS — COMPLETE CODE


import requests
from bs4 import BeautifulSoup
import json
from jsonschema import validate, ValidationError
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from transformers import pipeline


# 1. DATA SCRAPING


url = "https://realpython.github.io/fake-jobs/"
response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")

jobs = []
cards = soup.select(".card-content")

for card in cards:
    title = card.select_one("h2.title").text.strip()
    company = card.select_one("h3.company").text.strip()
    location = card.select_one("p.location").text.strip()
    description = card.select_one(".description").text.strip()

    jobs.append({
        "title": title,
        "company": company,
        "location": location,
        "description": description
    })

with open("jobs.json", "w") as f:
    json.dump(jobs, f, indent=4)

# 2. JSON VALIDATION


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

for job in jobs:
    try:
        validate(instance=job, schema=schema)
        valid_jobs.append(job)
    except ValidationError:
        pass


# 3. DOCUMENT CREATION


documents = []

for job in valid_jobs:
    text = f"""
    Job Title: {job['title']}
    Company: {job['company']}
    Location: {job['location']}
    Description: {job['description']}
    """
    documents.append(text)


# 4. CHUNKING

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.create_documents(documents)


# 5. EMBEDDINGS + VECTOR DB

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_documents(
    chunks,
    embedding_model
)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})


# 6. LLM INTEGRATION


generator = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_length=200
)

# 7. RAG QUERY FUNCTION

def ask_job_question(query):

    docs = retriever.get_relevant_documents(query)
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    You are an AI Job Assistant.

    Context:
    {context}

    Question:
    {query}
    """

    response = generator(prompt)

    return response[0]["generated_text"]


# Example
print(ask_job_question("Python developer jobs"))
