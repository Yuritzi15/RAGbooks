import os
import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Load environment variables from .env file
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY", "")

def load_data_from_txt(file_path):
    columns = ['wiki_id', 'freebase_id', 'title', 'autor', 'pub_date', 'genres', 'summary']
    return pd.read_csv(file_path, sep='\t', names=columns, header=None)

def documents_from_dataframe(df):
    documents = []
    for _, row in df.iterrows():
        text = f"Title: {row['title']}\nAuthor: {row['autor']}\nSummary: {row['summary']}"
        doc = Document(page_content=text, metadata={"title": row['title'], "autor": row['autor']})
        documents.append(doc)
    return documents

def segmentation(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    segmented_documents = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
        for i, chunk in enumerate(chunks):
            segmented_doc = Document(page_content=chunk, metadata={**doc.metadata, "chunk_index": i})
            segmented_documents.append(segmented_doc)
    return segmented_documents

def main():
    # Load and preprocess data
    df = load_data_from_txt('booksummaries.txt')
    df = df.dropna(subset=['summary', 'title'])
    sample = df.sample(n=50, random_state=42) # Muestra pequeña para evitar errores de API
    docs = documents_from_dataframe(sample)
    segmented_docs = segmentation(docs)

    # we use the "text-embedding-004" model for embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    # 3. Vectorstore
    print("Creando base de datos vectorial...")
    vectorstore = Chroma.from_documents(segmented_docs, embeddings, persist_directory="vectorstore")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Choose the LLM model for the RAG chain. Here we use "gemini-1.5-flash" for generating answers.
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)
    prompt = ChatPromptTemplate.from_template("Answer based only on: {context}\n\nQuestion: {question}")
    
    rag_chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))

    # Query the RAG chain
    print("PIPELINE READY.")
    q = input("Question: ")
    res = rag_chain.invoke({"question": q})
    print("Answer:", res['answer'])

if __name__ == "__main__":
    main()