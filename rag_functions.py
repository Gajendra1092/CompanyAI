import os
import sys
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_compressors import FlashrankRerank

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chroma_db"
)

# setting up vector DB.
vector_store = Chroma(
    collection_name="CompanyAI",
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR
)

# Global variables for caching retrievers and rerankers
_cached_bm25_retriever = None

try:
    global_compressor = FlashrankRerank(top_n=3)
except Exception as e:
    print(f"Warning: Failed to pre-load FlashrankRerank: {e}")
    global_compressor = None


def process_document(file_path: str, original_filename: str = None):
    """Load, split, and index a PDF, DOCX, TXT, or MD document."""
    ext = os.path.splitext(file_path)[1].lower()
    
    # if status_container: 
    #     status_container.write(f"Loading document ({ext})...")
    
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext in [".txt", ".md"]:
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
        
    docs = loader.load()
    
    # Override source metadata with original filename to avoid temporary path names
    if original_filename:
        for doc in docs:
            doc.metadata["source"] = original_filename
            
    # if status_container: 
    #     status_container.write("Performing recursive character chunking...")
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)
    
    # if status_container: 
    #     status_container.write(f"Generating embeddings and storing {len(all_splits)} chunks in Vector DB...")
    
    vector_store.add_documents(documents=all_splits)
    
    # Invalidate BM25 cache since new documents have been added
    invalidate_bm25_cache()
    
    return len(all_splits)


def retrieve_context(query: str):
    """Retrieve information to help answer a query from the indexed documents using hybrid search and reranking."""
    global _cached_bm25_retriever
    
    data = vector_store.get()
    if not data or not data.get('documents'):
        return "No documents have been indexed yet.", []
        
    # Reconstruct/Build BM25 Retriever if cache is empty
    if _cached_bm25_retriever is None:
        docs = []
        for i in range(len(data['documents'])):
            content = data['documents'][i]
            meta = data['metadatas'][i] if data['metadatas'] else {}
            docs.append(Document(page_content=content, metadata=meta))
            
        _cached_bm25_retriever = BM25Retriever.from_documents(docs)
        _cached_bm25_retriever.k = 4
        
    chroma_retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    
    # Combine into Ensemble Retriever
    ensemble_retriever = EnsembleRetriever(
        retrievers=[_cached_bm25_retriever, chroma_retriever],
        weights=[0.5, 0.5]
    )
    
    # FlashRank Reranker (select top 3)
    try:
        if global_compressor is not None:
            compression_retriever = ContextualCompressionRetriever(
                base_compressor=global_compressor,
                base_retriever=ensemble_retriever
            )
            retrieved_docs = compression_retriever.invoke(query)
        else:
            retrieved_docs = ensemble_retriever.invoke(query)[:3]
    except Exception as e:
        # Fallback if reranker fails
        retrieved_docs = ensemble_retriever.invoke(query)[:3]
        
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'unknown')}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs


# @tool
# def web_search(query: str) -> str:
#     """Search the web for real-time information when the uploaded documents do not contain the answer."""
#     search = DuckDuckGoSearchRun()
#     try:
#         return search.run(query)
#     except Exception as e:


    