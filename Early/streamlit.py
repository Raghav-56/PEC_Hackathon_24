import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

# Initialize ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="pdf_embeddings")

# Initialize SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

st.title("ChromaDB Viewer")

# Query input
query = st.text_input("Enter your query:")

if query:
    # Encode the query
    query_embedding = model.encode(query).tolist()

    # Query the collection
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )

    # Display results
    for i, (doc, metadata, distance) in enumerate(zip(results['documents'][0], results['metadatas'][0], results['distances'][0])):
        st.write(f"**Result {i+1}**")
        st.write(f"Document: {doc[:200]}...")
        st.write(f"Source: {metadata['source']}")
        st.write(f"Distance: {distance:.4f}")
        st.write("---")

# Display all documents
if st.button("Show all documents"):
    all_docs = collection.get(include=["documents", "metadatas"])
    for i, (doc, metadata) in enumerate(zip(all_docs['documents'], all_docs['metadatas'])):
        st.write(f"**Document {i+1}**")
        st.write(f"Content: {doc[:200]}...")
        st.write(f"Source: {metadata['source']}")
        st.write("---")
