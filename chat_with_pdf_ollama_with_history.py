import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
import tempfile
import time

# Local Ollama config (localhost only)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
# Default to a stronger NotebookLM-style model; user can override with env
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:8b")

ollama_kwargs = {"base_url": OLLAMA_BASE_URL}
embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, **ollama_kwargs)
llm = ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0.5, **ollama_kwargs)

persona = '''
You are an advanced research assistant working over one or more PDF documents.
- Your goal is to give NotebookLM‑style, deep, well‑structured answers.
- Always base your answer on the retrieved chunks from the PDFs and the chat history.
- When possible, organize the answer into short sections with headings and bullet points.
- If the PDFs do not fully answer the question, say
  "I don't have enough information from the PDFs to answer this confidently"
  and explain exactly what is missing.
'''

template = """
{persona}
        
Chat History:
<history>
{chat_history}
</history>

Given the context information and not prior knowledge, answer the following question:
Question: {user_input}
"""

st.set_page_config(page_title="Chat with Your PDFs (Ollama, history)", layout="wide")
st.title("📄💬 Chat with Your PDFs (Ollama, history)")

st.caption("Using local Ollama at {} with models: {}, {}".format(OLLAMA_BASE_URL, OLLAMA_EMBEDDING_MODEL, OLLAMA_LLM_MODEL))

# File uploader
uploaded_files = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])

if uploaded_files:
    documents = []

    if "vector_store" not in st.session_state:
        with st.spinner("Processing your PDFs..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                for file in uploaded_files:
                    temp_file_path = os.path.join(temp_dir, file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(file.getbuffer())
                    loader = PyPDFLoader(temp_file_path)
                    documents.extend(loader.load())

                text_splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=200)
                docs = text_splitter.split_documents(documents)
                st.caption(f"Indexing {len(docs)} chunks with Ollama embeddings…")
                st.session_state.vector_store = FAISS.from_documents(docs, embeddings)

        st.success("✅ PDFs uploaded and processed! You can now start chatting.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input("Ask a question about your PDFs...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        retriever = st.session_state.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 10, "fetch_k": 50, "lambda_mult": 0.7},
        )

        chat_history = ""
        if len(st.session_state.messages) > 1:
            for msg in st.session_state.messages[:-1]:
                role = "User" if msg["role"] == "user" else "Assistant"
                chat_history += f"{role}: {msg['content']}\n\n"

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            return_source_documents=True,
            verbose=False,
        )

        with st.spinner("Thinking..."):
            response = qa_chain.invoke({
                "query": template.format(
                    persona=persona,
                    user_input=user_input,
                    chat_history=chat_history,
                ),
            })

            if "source_documents" in response:
                with st.expander("View Retrieved Chunks (Context)"):
                    for i, doc in enumerate(response["source_documents"]):
                        st.markdown(f"**Chunk {i+1}**")
                        st.markdown(f"**Content:** {doc.page_content}")
                        st.markdown(f"**Source:** Page {doc.metadata.get('page', 'unknown')}")
                        st.markdown("---")

            response_text = response["result"]

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            for chunk in response_text.split():
                full_response += chunk + " "
                message_placeholder.markdown(full_response)
                time.sleep(0.03)

        st.session_state.messages.append({"role": "assistant", "content": response_text})
else:
    st.info("Please upload PDF files to begin.")
    st.caption("Ollama must be running locally. Run `ollama serve` and pull models: `ollama pull nomic-embed-text`, `ollama pull mistral`.")
