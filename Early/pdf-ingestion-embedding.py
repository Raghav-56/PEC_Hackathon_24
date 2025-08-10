import PyPDF2
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


def ingest_pdf(file_path):
    """Extract text from PDF"""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text


def generate_embeddings(text, model_name="all-MiniLM-L6-v2"):
    """Generate embeddings using SentenceTransformer"""
    model = SentenceTransformer(model_name)
    sentences = text.split(
        "\n"
    )  # Simple split, you might want to use a more sophisticated method
    embeddings = model.encode(sentences)
    return sentences, embeddings


def store_in_chromadb(sentences, embeddings, document_name):
    """Store embeddings in ChromaDB"""
    client = chromadb.Client(
        Settings(chroma_db_impl="duckdb+parquet", persist_directory="./chroma_db")
    )

    collection = client.create_collection(name="pdf_embeddings")

    # Add the embeddings to the collection
    collection.add(
        embeddings=embeddings.tolist(),
        documents=sentences,
        metadatas=[{"source": document_name} for _ in sentences],
        ids=[f"{document_name}_{i}" for i in range(len(sentences))],
    )


def main(pdf_path):
    # 1. Ingest PDF
    text = ingest_pdf(pdf_path)

    # 2. Generate Embeddings
    sentences, embeddings = generate_embeddings(text)

    # 3. Store in ChromaDB
    store_in_chromadb(sentences, embeddings, pdf_path)

    print(f"Processed {pdf_path} and stored embeddings in ChromaDB")


if __name__ == "__main__":
    pdf_path = "CheatSheet.pdf"
    main(pdf_path)
