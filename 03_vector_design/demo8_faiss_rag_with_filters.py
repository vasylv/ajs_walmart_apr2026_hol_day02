from dotenv import load_dotenv
from openai import OpenAI
import numpy as np
import faiss

# Set env vars from config.py.
import sys
import os

# Add the folder path (use absolute or relative path)
folder_path = os.path.join(os.path.dirname(__file__), '../')
sys.path.insert(0, folder_path)

import config

# Start.
client = OpenAI()

index = None
documents = []

def get_embedding(text):
    """Generate embedding"""
    # TODO: Create embeddings for the provided text by using the OpenAI client.
    # Set the following propreties for the client:
    #   - model = TEXT_EMBEDDING_MODEL environment variable.
    #   input = the text parameter.
    # Store the result in a variable named "response".
    
    response = client.embeddings.create(
        model=os.getenv("TEXT_EMBEDDING_MODEL"),
        input=text
    )
 
    return np.array(response.data[0].embedding, dtype="float32")

def add_document(doc_id, text, metadata):
    """Add document"""
    global index

    embedding = get_embedding(text)

    if index is None:
        index = faiss.IndexFlatL2(len(embedding))

    index.add(np.array([embedding]))

    # TODO: Add the doc_id, text and metadata to the documents collection.
    # Each new entry will be a set of key-value pairs with the following keys:
    #   - id -> the document id.
    #   - text -> the text.
    #   - metadata -> the metadata

    documents.append({
        "id": doc_id,
        "text": text,
        "metadata": metadata
    })



def filter_metadata(doc, filters):
    """Apply metadata filter"""
    return all(doc["metadata"].get(k) == v for k, v in filters.items())

def search(query, top_k=5, filters=None):
    """Retrieve relevant docs"""
    query_embedding = get_embedding(query)

    # TODO: Search the index and return the distances and indices
    # for the matching query embedding.
    # Limit to the top_k results.
    # Store the values in variables named "distances" and "indices".

    distances, indices = index.search(
        np.array([query_embedding]),
        top_k
    )
    print(f"\n Distances: {distances}")
    print(f"\n Indices: {indices}")

    results = []
    for i, idx in enumerate(indices[0]):
        doc = documents[idx]

        if filters and not filter_metadata(doc, filters):
            continue

        results.append(doc)

    # print(f"Results: {results}")
    # print(f"Results: {results[:2]}")

    return results[:2]

def generate_answer(query, docs):
    """Generate answer using LLM"""
    context = "\n".join([doc["text"] for doc in docs])

    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model=os.getenv("MODEL_NAME"),
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ---- Add documents ----
add_document("doc1", "Walmart uses AI for inventory optimization.", {"category": "supply_chain", "region": "US"})
add_document("doc2", "Demand forecasting improves supply chain efficiency in India.", {"category": "supply_chain", "region": "India"})
add_document("doc3", "Personalization drives e-commerce growth.", {"category": "marketing", "region": "US"})

query = "How is AI used in supply chain?"

# Without filter
docs = search(query)
print("\nAnswer (Unfiltered):")
print(generate_answer(query, docs))

# With filter
docs_filtered = search(query, filters={"region": "India"})
print("\nAnswer (Filtered - India):")
print(generate_answer(query, docs_filtered))
