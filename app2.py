import streamlit as st
import tempfile
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_community.tools import DuckDuckGoSearchRun

# Streamlit Page
st.set_page_config(page_title="AI PDF Assistant",layout="centered")
st.title("AI PDF Assistant")
st.caption("Powered by LangChain + Ollama + FAISS")

# Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation" not in st.session_state:
    st.session_state.conversation = None

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file",type="pdf")

# Process PDF
if uploaded_file:

    try:

        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            temp_pdf_path = tmp_file.name


        # Load PDF
        loader = PyPDFLoader(temp_pdf_path)
        documents = loader.load()


        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

        docs = text_splitter.split_documents(documents)

        # Embeddings
        embeddings = OllamaEmbeddings(model="nomic-embed-text")

        # Vector Store
        vectorstore = FAISS.from_documents(docs,embeddings)

        # Retriever
        retriever = vectorstore.as_retriever()

        # LLM
        llm = OllamaLLM(model="llama3:8b")

        # Retrieval QA Chain
        conversation_chain = RetrievalQA.from_chain_type(llm=llm,retriever=retriever)

        # Save chain
        st.session_state.conversation = conversation_chain
        st.success("PDF processed successfully!")

    except Exception as e:
        st.error(f"Error processing PDF: {e}")

# Display Chat History
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Input
user_question = st.chat_input("Ask about the PDF, math, or latest news...")

# Chat Logic
if user_question:

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.markdown(user_question)


    # No PDF uploaded
    if st.session_state.conversation is None:

        with st.chat_message("assistant"):
            st.error("Please upload a PDF first.")
    else:

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    # Ask PDF
                    response = st.session_state.conversation.invoke(
                        {
                            "query": user_question
                        }
                    )
                    answer = response["result"]

                    # Calculator Tool
                    math_pattern = r'^[0-9+\-*/(). ]+$'
                    if re.match(math_pattern, user_question.strip()):
                        try:
                            result = eval(user_question)
                            answer = f"Calculator Result: {result}" 
                        
                        except:
                            answer = "Invalid expression" 

                    # Internet Search Tool
                    keywords = ["weather","today","latest","news","current"]

                    if any(word in user_question.lower() for word in keywords):

                        search = DuckDuckGoSearchRun()

                        search_result = search.run(user_question)

                        answer = ("Internet Search Result:\n\n"f"{search_result}")

                    # Show answer
                    st.markdown(answer)

                    # Save assistant response
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )
                except Exception as e:
                        st.error(f"Error generating response: {e}")