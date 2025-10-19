import os
import tempfile
from fastapi import FastAPI, UploadFile, Form
from backend.utils.pdf_loader import extract_text_from_pdf
from backend.utils.embeddings import embed_paragraphs
from backend.utils.vector_store import VectorStore
from backend.llm.hf_chat import ask_hf_chat_model

app = FastAPI(title="AskYourDocs Backend")

# Global vector store (in-memory for now)
vector_store = None

@app.post("/upload/")
async def upload_file(file: UploadFile):
    global vector_store
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        text = extract_text_from_pdf(tmp_path)
        os.remove(tmp_path)

        # Split text into paragraphs
        paragraphs = [p for p in text.split("\n") if p.strip()]
        embeddings = embed_paragraphs(paragraphs)

        # Create vector store
        vector_store = VectorStore(embedding_dim=embeddings.shape[1])
        vector_store.add(embeddings, paragraphs)

        return {
            "text_length": len(text),
            "num_paragraphs": len(paragraphs),
            "preview": text[:500],
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/ask/")
async def ask_question(question: str = Form(...)):
    global vector_store
    if vector_store is None:
        return {"error": "No document uploaded yet."}

    # Generate embedding for the question
    from backend.utils.embeddings import embedder
    query_embedding = embedder.encode([question], convert_to_numpy=True)

    # Retrieve top relevant paragraphs
    top_paragraphs = vector_store.search(query_embedding, top_k=5)

    # Combine into a single prompt
    prompt = "Use the following context to answer the question.\n\n"
    prompt += "\n\n".join(top_paragraphs)
    prompt += f"\n\nQuestion: {question}"

    # Ask the model
    answer = ask_hf_chat_model(prompt)
    return {"answer": answer}

@app.get("/")
def root():
    return {"message": "AskYourDocs backend is running!"}
