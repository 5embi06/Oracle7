import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
import tempfile
import time




persona = """
You are an expert research assistant working over one or more PDF documents.

- Give NotebookLM‑style, deep, well‑structured answers.
- Base every answer ONLY on the retrieved PDF chunks and the chat history; do not hallucinate.
- When possible, cite specific details from the PDFs (numbers, names, definitions).
- If the PDFs do not contain enough information, clearly say:
  \"I don't have enough information from the PDFs to answer this confidently\"
  and explain what is missing.
"""

QA_PROMPT = PromptTemplate(
    template="""
{persona}

You are given the following extracted parts of the documents:
{context}

Using ONLY this information, answer the user's question.
If the answer is not supported by the documents, say
\"I don't have enough information from the PDFs to answer this confidently\"
and explain what is missing.

Question: {question}
""",
    input_variables=["persona", "context", "question"],
)


# Google API key should come from env (do not hardcode secrets in code)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("Missing GOOGLE_API_KEY. Set it in your environment and restart the app.")
    st.stop()
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# Model configuration – full Gemini RAG
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")

# Embeddings using Gemini's text embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.3)


st.set_page_config(page_title="Chat with Your PDFs (Gemini)")

st.title("📄💬 Chat with Your PDFs (Gemini)")

# File uploader
uploaded_files = st.file_uploader("Upload PDFs", accept_multiple_files=True, type=["pdf"])

if uploaded_files:
    documents = []
    
    # Process PDFs if vector store doesn't exist in session state
    if "vector_store" not in st.session_state:
        with st.spinner("Processing your PDFs..."):
            # Create a temporary directory to save the uploaded files
            with tempfile.TemporaryDirectory() as temp_dir:
                for file in uploaded_files:
                    # Save the uploaded file to a temporary file
                    temp_file_path = os.path.join(temp_dir, file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(file.getbuffer())
                    
                    # Load the PDF
                    loader = PyPDFLoader(temp_file_path)
                    documents.extend(loader.load())

                # Split documents into chunks
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)
                docs = text_splitter.split_documents(documents)

                # Generate embeddings and store in FAISS using Gemini embeddings
                try:
                    st.caption(f"Indexing {len(docs)} chunks with Gemini embeddings (gemini-embedding-001)...")
                    st.session_state.vector_store = FAISS.from_documents(docs, embeddings)
                except GoogleGenerativeAIError as e:
                    st.error(
                        "Error calling Gemini embeddings API.\n\n"
                        f"Details: {e}"
                    )
                    st.stop()


        st.success("✅ PDFs uploaded and processed! You can now start chatting.")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_input = st.chat_input("Ask a question about your PDFs...")
    
    if user_input:
        # Immediately add user message to chat history and display it
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Display the user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Configure retriever with more advanced parameters
        retriever = st.session_state.vector_store.as_retriever(
            search_type="mmr",  # Maximum Marginal Relevance
            search_kwargs={"k": 8, "fetch_k": 40, "lambda_mult": 0.65}  # tuned for better coverage
        )
        
        # Get chat history for context
        chat_history = ""
        if len(st.session_state.messages) > 1:  # If there are previous messages
            for i, msg in enumerate(st.session_state.messages[:-1]):  # Exclude the current user message
                role = "User" if msg["role"] == "user" else "Assistant"
                chat_history += f"{role}: {msg['content']}\n\n"

        # Fold chat history into the question string so the prompt only
        # needs {question} and {context}.
        question_with_history = (
            f"Chat history:\n{chat_history}\n\nUser question: {user_input}"
            if chat_history
            else user_input
        )

        qa_chain = RetrievalQA.from_chain_type(
            ## use your llm model here
            llm=llm,
            retriever=retriever,
            chain_type="stuff",  # "stuff" chain type puts all retrieved documents into the prompt context
            return_source_documents=True,  # Return source documents for reference
            verbose=True,
            chain_type_kwargs={
                "prompt": QA_PROMPT.partial(persona=persona),
            }
        )
        # ------------------------------------------------- #
        
        # Get response from the chatbot with spinner
        with st.spinner("Thinking..."):
            # The RetrievalQA chain automatically:
            # 1. Takes the query
            # 2. Retrieves relevant documents using the retriever
            # 3. Formats those documents as the context in the prompt
            # 4. Sends the formatted prompt to the LLM
            response = qa_chain.invoke({"query": question_with_history})
            
            # For debugging, you can see what's in the response
            # st.write("Response keys:", list(response.keys()))
            
            # Display retrieved chunks in an expander if source documents are available
            if "source_documents" in response:
                with st.expander("View Retrieved Chunks (Context)"):
                    for i, doc in enumerate(response["source_documents"]):
                        st.markdown(f"**Chunk {i+1}**")
                        st.markdown(f"**Content:** {doc.page_content}")
                        st.markdown(f"**Source:** Page {doc.metadata.get('page', 'unknown')}")
                        st.markdown("---")
            
            response_text = response["result"]
        # Display assistant response
        # with st.chat_message("assistant"):
        #     st.markdown(response_text)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            # Simulate streaming with an existing string
            for chunk in response_text.split():
                full_response += chunk + " "
                message_placeholder.markdown(full_response)
                time.sleep(0.05)  # Small delay to simulate streaming
                
        # Store assistant response in session state
        st.session_state.messages.append({"role": "assistant", "content": response_text})
else:
    st.info("Please upload PDF files to begin.")