import PyPDF2
import chromadb
from chromadb.utils import embedding_functions

def ingest_pdf(file_path):
    """Extract text from PDF"""
    with open(file_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def store_in_chromadb(text, document_name):
    """Store text in ChromaDB"""
    client = chromadb.PersistentClient(path="./chroma_db")
    
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    
    collection = client.get_or_create_collection(
        name="pdf_embeddings",
        embedding_function=sentence_transformer_ef
    )
    
    # Add the text to the collection
    collection.add(
        documents=[text],
        metadatas=[{"source": document_name}],
        ids=[f"{document_name}"]
    )

def main(pdf_path):
    # 1. Ingest PDF
    text = ingest_pdf(pdf_path)
    
    # 2. Store in ChromaDB
    store_in_chromadb(text, pdf_path)

    print(f"Processed {pdf_path} and stored in ChromaDB")

if __name__ == "__main__":
    pdf_path = "path/to/your/document.pdf"
    main(pdf_path)
