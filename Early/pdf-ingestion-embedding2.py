import PyPDF2
from sentence_transformers import SentenceTransformer
import chromadb

# ... [previous code remains the same] ...

def query_chromadb(query_text, n_results=5):
    """Query ChromaDB and return results"""
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection(name="pdf_embeddings")

    # Encode the query text
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode(query_text).tolist()

    # Query the collection
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    return results

def main(pdf_path):
    # ... [previous main function code remains the same] ...

    # 4. Query the database (example)
    query = "Your query here"  # Replace with an actual query
    results = query_chromadb(query)
    
    print(f"\nQuery results for '{query}':")
    for i, (doc, metadata, distance) in enumerate(zip(results['documents'][0], results['metadatas'][0], results['distances'][0])):
        print(f"{i+1}. Document: {doc[:50]}... (Source: {metadata['source']}, Distance: {distance:.4f})")

if __name__ == "__main__":
    pdf_path = "CheatSheet.pdf"
    main(pdf_path)
