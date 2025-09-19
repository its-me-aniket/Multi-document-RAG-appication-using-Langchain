import streamlit as st
import os
from io import BytesIO
from typing import List
from dotenv import load_dotenv
load_dotenv()
print("Is the API key loaded?", bool(os.getenv("GOOGLE_API_KEY")))

# Import components from your utility files
from prompt import contextualize_q_prompt, qa_prompt
from langchain_utils import (
    AppState,
    initialize_models,
    process_documents,
    create_rag_chain,
    get_chatbot_response,
)
from langchain_core.messages import AIMessage, HumanMessage

# --- 1. Streamlit Page Configuration ---
st.set_page_config(page_title="RAG Chatbot with Gemini & LangChain", layout="wide")
st.title("📄 Multi-Document RAG Chatbot with Gemini")
st.markdown("Ask questions from your uploaded PDF or text files!")

# --- 2. Initialize Session State ---
# This ensures that our application state (chat history, vector store, chain)
# persists across Streamlit reruns.
if "app_state" not in st.session_state:
    st.session_state.app_state = AppState()

# Initialize LLM and embeddings models once globally
# These are costly to re-initialize, so we do it outside of the main loop
# and store them directly in session state.
if "llm" not in st.session_state or "embeddings" not in st.session_state:
    st.session_state.llm, st.session_state.embeddings = initialize_models()
    if st.session_state.llm is None or st.session_state.embeddings is None:
        st.error("Failed to initialize LLM or Embeddings. Please check your GOOGLE_API_KEY environment variable.")
        st.stop()


# --- 3. Sidebar for File Upload and Clear Options ---
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
    )

    # Clear button to reset everything
    if st.button("Clear All & Upload New Docs"):
        st.session_state.app_state = AppState.reset() # Reset the entire app state
        st.experimental_rerun() # Rerun the app to clear UI components and state fully


# --- 4. Document Processing Logic ---
# Process documents only if new files are uploaded and the vector store is not yet initialized
if uploaded_files and not st.session_state.app_state.vector_store:
    # Indicate that documents are being processed
    with st.spinner("Processing documents... This might take a moment!"):
        try:
            # Call the utility function to process documents
            st.session_state.app_state.vector_store = process_documents(
                uploaded_files, st.session_state.embeddings
            )
            # Once vector store is ready, create the RAG chain
            st.session_state.app_state.chain = create_rag_chain(
                st.session_state.llm,
                st.session_state.app_state.vector_store,
                contextualize_q_prompt,
                qa_prompt,
            )
            st.success("Documents processed and ready for questions!")
        except Exception as e:
            st.error(f"Error processing documents: {e}")
            st.session_state.app_state.vector_store = None # Ensure state is cleared on error

# --- 5. Chat Interface ---
# Display previous chat messages
for msg in st.session_state.app_state.chat_history.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        st.chat_message("assistant").write(msg.content)

# User input for new questions
user_query = st.chat_input("Ask a question about the documents...")

if user_query:
    st.chat_message("user").write(user_query) # Display user's question immediately

    # Get response from the RAG chain
    with st.spinner("Thinking..."):
        try:
            response = get_chatbot_response(st.session_state.app_state, user_query)
            st.chat_message("assistant").write(response) # Display AI's response
        except Exception as e:
            st.error(f"Error getting response: {e}")
            st.chat_message("assistant").write("Sorry, I couldn't process that request.")

# Information about current documents
if st.session_state.app_state.vector_store:
    st.sidebar.markdown("---")
    st.sidebar.success("Documents loaded and ready!")
    st.sidebar.info(f"You can now ask questions based on the {len(uploaded_files) if uploaded_files else 'previous'} uploaded files.")
else:
    st.sidebar.warning("Please upload PDF or TXT files to start.")