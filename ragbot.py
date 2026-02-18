import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_community.llms import Ollama
st.set_page_config(page_title="c++ RAG ChatBot",layout = "wide")
st.title("💭 C++ RAG ChatBot using Ollama")

#step2: load environment variables
load_dotenv()

#step3: use cache(important for performance) to load and process documents
@st.cache_resource

#MAIN RAG PIPELINE
def load_vectorstore():
    
    #load documents
    loader = TextLoader("C++_Introduction.txt",encoding="utf-8")
    documents = loader.load()

    #split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=20)
    final_docs = text_splitter.split_documents(documents)

    #create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    #create FAISS vectorstore
    db = FAISS.from_documents(final_docs,embeddings)
    return db

db = load_vectorstore()

#extra step- load  LLM(OLLAMA)
llm= Ollama(model="gemma2:2b")

#last step -chat interface 
user_question = st.text_input("Ask the question about c++ : ")

if user_question :
    with st.spinner("Thinking....."):
        docs = db.similarity_search(user_question)

        #Combine context (construction)
        #1.Extracts text from received documents
        #2. them into single string 
        #3.This becomes context of LLM

        context = "\n".join([doc.page_content for doc in docs])

        #prompt engineering
        prompt = f"""
        Answer the question using only the context below.

        context : 
        {context}

        Question :
        {user_question}

        Answer:
        """


        #Created structure prompts
        #1.Provide context
        #2.provides question
        #3.ask for answer

        #This is how hallucination effect is reduced .

        response = llm.invoke(prompt)
        st.subheader("Answer:")
        st.write(response)




    

