from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate

import os
import shutil
import uvicorn

app = FastAPI(title="RAG Document Summarizer")

UPLOAD_DIR = "uploads"
CHROMA_DIR = "chroma_db"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

llm = Ollama(model="qwen2.5:0.5b")

# --- Pydantic Schema ---
class QuestionRequest(BaseModel):
    question: str
    document_name: str

class SummarizeRequest(BaseModel):
    document_name: str



def load_document(file_path: str):
    """Load PDF, DOCX, or TXT file and return documents"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return loader.load()

def split_documents(documents):
    """Split documents into smaller chunks for better retrieval"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      
        chunk_overlap=50       
    )
    return splitter.split_documents(documents)

def get_vectorstore(document_name: str):
    """Get or create a vector store for a specific document"""
    collection_name = document_name.replace(".", "_").replace(" ", "_")
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=CHROMA_DIR
    )

def store_document_in_vectorstore(chunks, document_name: str):
    """Store document chunks in ChromaDB"""
    collection_name = document_name.replace(".", "_").replace(" ", "_")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        collection_name=collection_name,
        persist_directory=CHROMA_DIR
    )
    return vectorstore



@app.get("/")
def home():
    return {"message": "RAG Document Summarizer is running"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    allowed = [".pdf", ".docx", ".txt"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"File type {ext} not supported. Use PDF, DOCX, or TXT.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        documents = load_document(file_path)
        chunks = split_documents(documents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

    store_document_in_vectorstore(chunks, file.filename)

    return {
        "message": f"Document '{file.filename}' uploaded and indexed successfully",
        "chunks_created": len(chunks)
    }


@app.post("/summarize")
def summarize_document(request: SummarizeRequest):
 
    file_path = os.path.join(UPLOAD_DIR, request.document_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Document not found. Upload it first.")

    # Load full document text
    try:
        documents = load_document(file_path)
        full_text = " ".join([doc.page_content for doc in documents])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading document: {str(e)}")

    full_text = full_text[:6000]

    prompt = f"""You are a helpful assistant. Please provide a clear and concise summary of the following document.
    
Document:
{full_text}

Summary:"""

    try:
        summary = llm.invoke(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}. Make sure Ollama is running.")

    return {
        "document": request.document_name,
        "summary": summary
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    file_path = os.path.join(UPLOAD_DIR, request.document_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Document not found. Upload it first.")

    vectorstore = get_vectorstore(request.document_name)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # Get top 3 relevant chunks

    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""Use the following context from the document to answer the question.
If the answer is not in the context, say "I don't know based on this document."

Context:
{context}

Question: {question}

Answer:"""
    )

    try:
        if hasattr(retriever, "invoke"):
            docs = retriever.invoke(request.question)
        else:
            docs = retriever.get_relevant_documents(request.question)

        context = "\n\n".join(
            doc.page_content for doc in docs if hasattr(doc, "page_content") and doc.page_content
        )
        if not context:
            context = "No relevant context found in this document."

        prompt = prompt_template.format(context=context, question=request.question)
        answer = llm.invoke(prompt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}. Make sure Ollama is running.")

    return {
        "document": request.document_name,
        "question": request.question,
        "answer": str(answer)
    }


@app.get("/documents")
def list_documents():
    """List all uploaded documents"""
    files = os.listdir(UPLOAD_DIR)
    if not files:
        return {"documents": [], "message": "No documents uploaded yet"}
    return {"documents": files, "total": len(files)}


@app.delete("/documents/{document_name}")
def delete_document(document_name: str):
    """Delete an uploaded document and its vector store"""
    file_path = os.path.join(UPLOAD_DIR, document_name)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Document not found")

    os.remove(file_path)
    return {"message": f"Document '{document_name}' deleted successfully"}


if __name__ == "__main__":
    uvicorn.run("document_summary:app", host="127.0.0.1", port=8000, reload=True)