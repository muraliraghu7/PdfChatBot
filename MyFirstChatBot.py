import streamlit as st
import pdfplumber
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.header("My First ChatBot")
with st.sidebar:
    st.title("Your Document")
    file=st.file_uploader("Upload your input file",type="pdf")

if file is not None:
    with pdfplumber.open(file) as pdf:
        text=""
        for page in pdf.pages:
            text += page.extract_text() + "\n"

    #st.write(text)
    #Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    #st.write(chunks)

    # Free embeddings: EmbeddingGemma (768D, 100+ langs, no API key)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},  # 'cuda' for GPU
        encode_kwargs={'normalize_embeddings': True}  # Cosine sim ready
    )

    # store embeddings in vector db
    vector_store = FAISS.from_texts(chunks, embeddings)
    #st.success("Vector store created with free embeddings!")

    #get user question
    user_question = st.text_input("Type your question here")


    # generate answer
    # question -> embeddings -> similiairty search -> results to LLM -> response (CHAIN)

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])


    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4}
    )

    # define the LLM and prompts
    llm = ChatOllama(
        model="llama3.2:1b",  # Full tag from 'ollama list'
        temperature=0.3,
        num_ctx=4096
    )

    # provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )

    if user_question:
        response = chain.invoke(user_question)
        st.write(response)




