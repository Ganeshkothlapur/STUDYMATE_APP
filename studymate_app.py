import streamlit as st
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import requests

# === IBM Watsonx or Mistral API call stub ===
def generate_answer_ibm(context, question):
    Send context and question to IBM Watsonx or Mistral API.
    Replace with actual API endpoint and token.
    api_url = "YOUR_IBM_WATSON_ENDPOINT"
    api_token = "YOUR_API_TOKEN"

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    # Simplify prompt into plain text for most LLMs
    payload = {
        "inputs": f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    }

    response = requests.post(api_url, json=payload, headers=headers)
    if response.status_code == 200:
        data = response.json()
        # Adjust key based on actual API structure
        return data.get('result') or data.get('answer') or str(data)
    else:
        raise Exception(f"API request failed {response.status_code}: {response.text}")

# ==================================================================

st.set_page_config(page_title="StudyMate", layout="wide")
st.title("📘 StudyMate: PDF-based AI Q&A for Students")

# Upload PDFs
uploaded_files = st.file_uploader("Upload your PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    docs = []
    for uploaded_file in uploaded_files:
        with fitz.open(stream=uploaded_file.read(), filetype="pdf") as pdf_doc:
            text = "".join([page.get_text() for page in pdf_doc])
            docs.append(text)

    # Chunk text
    chunk_size = 500  # characters per chunk
    chunks = []
    for doc in docs:
        for i in range(0, len(doc), chunk_size):
            chunk = doc[i:i+chunk_size].strip()
            if chunk:
                chunks.append(chunk)

    if chunks:
        st.info("Embedding text chunks and building FAISS index...")

        # Embedding model
        model = SentenceTransformer('all-MiniLM-L6-v2')

        embeddings = model.encode(chunks, convert_to_numpy=True)

        # Build FAISS index
        dimension = embeddings.shape[1]
        faiss_index = faiss.IndexFlatL2(dimension)
        faiss_index.add(embeddings)

        # User input
        question = st.text_input("Ask a question about your study materials:")

        if question:
            question_emb = model.encode([question], convert_to_numpy=True)
            k = min(5, len(chunks))
            distances, indices = faiss_index.search(question_emb, k)

            # Create context
            context = "\n\n".join([chunks[idx] for idx in indices[0]])

            st.subheader("AI-Generated Answer:")

            try:
                answer = generate_answer_ibm(context, question)
                st.write(answer)

                with st.expander("Context Chunks Referenced"):
                    for rank, idx in enumerate(indices[0]):
                        chunk_preview = chunks[idx][:350].replace('\n', ' ') + (
                            "..." if len(chunks[idx]) > 350 else ""
                        )
                        st.markdown(f"**Chunk {idx+1} (Rank {rank+1}):**\n\n{chunk_preview}")

            except Exception as e:
                st.error(f"Error in answer generation: {e}")

    else:
        st.warning("No text extracted from the uploaded PDFs.")

else:
    st.info("Please upload one or more PDF files to get started.")

