from pypdf import PdfReader
import os
from sentence_transformers import SentenceTransformer
import nltk
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import chromadb

# Download NLTK data
# nltk.download("punkt")

# Initialize PDF reader
reader = PdfReader("The Rust Programming Language.pdf")
number_of_pages = len(reader.pages)

# Initialize an empty string to store text from all pages
all_text = ""

# Extract text from the first 3 pages
for i in range(0, 3):
    page = reader.pages[i]
    all_text += page.extract_text()

# Tokenize the text into sentences
sentences = nltk.sent_tokenize(all_text)

# Initialize the SentenceTransformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings for the sentences
embeddings = model.encode(sentences)

# Print the shape of the embeddings
print(embeddings.shape)

# Calculate similarities using cosine similarity
similarities = cosine_similarity(embeddings)

# Print the similarities
print(similarities)

chroma_client = chromadb.Client()

collection = chroma_client.create_collection(name="embeddings")

collection.add(documents=sentences, ids=["id1"])

results = collection.query(
    query_texts=[
        "This is a query document about hawaii"
    ],  # Chroma will embed this for you
    n_results=2,  # how many results to return
)
print(results)
