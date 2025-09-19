# RAG using Langchain

This project implements a Retrieval-Augmented Generation (RAG) chatbot using Langchain and Google's Gemini models. The application allows users to upload documents (PDF and TXT) and ask questions based on their content.

## Features

- **Document Upload:** Supports PDF and plain text file uploads.
- **Conversational AI:** Utilizes a conversational RAG chain to answer questions based on the uploaded documents and chat history.
- **State Management:** Employs Pydantic for robust application state management.
- **Efficient Document Processing:** Uses `RecursiveCharacterTextSplitter` for optimal document chunking and `Chroma` for in-memory vector storage.
- **Powered by Gemini:** Leverages `ChatGoogleGenerativeAI` for language modeling and `GoogleGenerativeAIEmbeddings` for creating document embeddings.

## Project Structure

- **`app.py`**: The main Streamlit application file.
- **`langchain_utils.py`**: Contains the core logic for document processing, RAG chain creation, and model initialization.
- **`prompt.py`**: Defines the prompts used for the history-aware retriever and the final question-answering chain.
- **`requirements.txt`**: Lists the project dependencies.

## How it Works

1.  **Document Loading and Processing:** Uploaded files are loaded, split into manageable chunks, and converted into vector embeddings.
2.  **Vector Store:** The embeddings are stored in a Chroma vector store for efficient retrieval.
3.  **Conversational RAG Chain:**
    - A history-aware retriever rephrases the user's question into a standalone query.
    - The retriever fetches relevant document chunks from the vector store.
    - A document stuffing chain combines the retrieved context with the original question to generate a final answer.

## Getting Started

### Prerequisites

- Python 3.9+
- Google API Key

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/your-username/RAG_using_Langchain.git
    cd RAG_using_Langchain
    ```
2.  Create and activate a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```
3.  Install the dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Create a `.env` file and add your Google API key:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY"
    ```

### Running the Application

```bash
streamlit run app.py
```

## Screenshot

![Screenshot](Screenshot.png)
