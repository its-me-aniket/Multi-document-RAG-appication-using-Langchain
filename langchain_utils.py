import os
import tempfile
from typing import List, Optional
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.memory import ChatMessageHistory
from pydantic import BaseModel, Field, ValidationError, ConfigDict

# --- 1. State Management with Pydantic ---
# This class defines the application's state, which we will store in Streamlit's session state.
# It helps keep track of the conversation history and the vector store.
class AppState(BaseModel):
    """Represents the state of the RAG application."""
    
    # This configuration tells Pydantic to allow complex types it doesn't know.
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    chat_history: ChatMessageHistory = Field(default_factory=ChatMessageHistory)
    vector_store: Optional[Chroma] = None
    chain: Optional[any] = None
    
    @classmethod
    def reset(cls):
        """Creates a fresh, empty state."""
        return cls()

# --- 2. LLM and Embeddings Initialization ---
# This function initializes the language model (LLM) and the embeddings model.
# We'll use Gemini for both.

def initialize_models():
    """Initializes and returns the LLM and embeddings models."""
    # Temporarily remove the try...except block to reveal any new errors
    # try:
    if "GOOGLE_API_KEY" not in os.environ:
        raise ValueError("GOOGLE_API_KEY environment variable is not set.")
    
    # Use the correct, publicly available model name
    # gemini-1.5-pro is a good choice for general use
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash"
    ) 
    
    # Use a text-optimized model for creating embeddings from documents
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        transport="grpc"
    )
    return llm, embeddings
    # except (ValueError, Exception) as e:
    #     print(f"Error initializing models: {e}")
    #     return None, None

# --- 3. Document Processing ---
# This is the core function for loading, splitting, and vectorizing documents.
def process_documents(uploaded_files: List, embeddings) -> Chroma:
    """
    Loads, splits, and creates a vector store from uploaded files.
    
    Args:
        uploaded_files (List): List of file-like objects from Streamlit.
        embeddings: The embeddings model to use.
    
    Returns:
        Chroma: A vector store containing the document embeddings.
    """
    documents = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    # Use a temporary directory to save the uploaded files
    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            file_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Load based on file type
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            if file_extension == ".pdf":
                loader = PyPDFLoader(file_path)
            elif file_extension == ".txt":
                loader = TextLoader(file_path)
            else:
                continue # Skip unsupported file types

            documents.extend(loader.load())

    # Split documents into smaller, manageable chunks
    splits = text_splitter.split_documents(documents)
    
    # Create a vector store from the document chunks. We use an in-memory Chroma DB for simplicity.
    vector_store = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    return vector_store

# --- 4. Chain Creation ---
# This function creates the conversational RAG chain.
def create_rag_chain(llm, vectorstore, contextualize_q_prompt, qa_prompt):
    """
    Creates and returns a complete conversational RAG chain.
    Accepts the already-created vectorstore.
    """
    retriever = vectorstore.as_retriever()
    
    # Create a history-aware retriever
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Create a document stuffing chain
    document_chain = create_stuff_documents_chain(llm, qa_prompt)

    # Create the final retrieval chain
    rag_chain = create_retrieval_chain(history_aware_retriever, document_chain)
    
    return rag_chain

# --- 5. Main Processing Function ---
def get_chatbot_response(app_state: AppState, user_question: str):
    """
    Processes a user question, runs the RAG chain, and updates the chat history.
    
    Args:
        app_state (AppState): The current state of the application.
        user_question (str): The user's question.
    
    Returns:
        str: The chatbot's response.
    """
    if not app_state.chain:
        return "Please upload documents first to start the conversation."
        
    try:
        # Invoke the chain with the user's question and chat history
        response = app_state.chain.invoke({
            "chat_history": app_state.chat_history.messages, 
            "input": user_question
        })
        
        # Add the user's question and the chatbot's response to the chat history
        app_state.chat_history.add_user_message(user_question)
        app_state.chat_history.add_ai_message(response["answer"])

        return response["answer"]
    except Exception as e:
        print(f"Error getting chatbot response: {e}")
        return "Sorry, I encountered an error while processing your request."