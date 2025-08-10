from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import numpy as np

# Ensure NLTK data is downloaded
nltk.download("punkt", quiet=True)

# Initialize PDF reader
reader = PdfReader("CheatSheet.pdf")
number_of_pages = len(reader.pages)

# Extract text from the first page
all_text = ""
for i in range(number_of_pages):
    page = reader.pages[i]
    all_text += page.extract_text()

# Tokenize the text into sentences
sentences = nltk.sent_tokenize(all_text)

# Initialize the SentenceTransformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings for the sentences
embeddings = model.encode(sentences)

print(f"Generated {len(sentences)} embeddings of shape {embeddings.shape}")

# Initialize ChromaDB client
chroma_client = chromadb.Client()

# Create a collection with a custom embedding function
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.create_collection(
    name="Haskell_book_embeddings", embedding_function=sentence_transformer_ef
)

# Add embeddings and sentences to the collection
collection.add(
    embeddings=embeddings.tolist(),
    documents=sentences,
    ids=[f"id{i}" for i in range(len(sentences))],
)

print(f"Added {len(sentences)} sentences to the ChromaDB collection.")

# Example query
query_text = "what is Ownership in Haskell?"
results = collection.query(query_texts=[query_text], n_results=3)

print("\nQuery Results:")
for i, (doc, distance) in enumerate(
    zip(results["documents"][0], results["distances"][0])
):
    print(f"{i+1}. Distance: {distance:.4f}")
    print(f"   Sentence: {doc}\n")

# Optional: Demonstrate metadata usage
collection.add(
    documents=["Haskell is a systems programming language."],
    metadatas=[{"source": "additional_info"}],
    ids=["additional_1"],
)

# Query with metadata filter
filtered_results = collection.query(
    query_texts=["Haskell programming"],
    n_results=1,
    where={"source": "additional_info"},
)

print("\nFiltered Query Result:")
if filtered_results["documents"][0]:
    print(f"Sentence: {filtered_results['documents'][0][0]}")
else:
    print("No results found with the given metadata filter.")
