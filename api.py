# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# Import your existing setup from query.py
# We need to do a slight refactor to make query.py importable without running the loop
# BUT for now, we will copy the essential setup parts here to keep it simple.

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_pinecone import PineconeVectorStore
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. SETUP
load_dotenv()
app = FastAPI()

# Global Chat History (For simple demo purposes - resets on restart)
chat_history = [] 

# Initialize RAG Logic (Same as your query.py)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_db = PineconeVectorStore.from_existing_index(index_name="rag-gemini-index", embedding=embeddings)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0) # Using 1.5 to save quota

# Prompts
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
history_aware_retriever = create_history_aware_retriever(
    llm, vector_db.as_retriever(search_kwargs={"k": 5}), contextualize_q_prompt
)

qa_system_prompt = (
    "You are a technical assistant. Use the following context to answer. "
    "If you don't know, say you don't know. "
    "\n\n"
    "{context}"
)
qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# 2. DEFINE INPUT FORMAT
class QueryRequest(BaseModel):
    question: str
    reset_history: bool = False

# 3. THE ENDPOINT (This is what n8n will hit)
@app.post("/chat")
async def chat_endpoint(request: QueryRequest):
    global chat_history
    
    if request.reset_history:
        chat_history = []
        return {"answer": "Conversation history cleared."}

    try:
        response = rag_chain.invoke({"input": request.question, "chat_history": chat_history})
        answer = response["answer"]
        
        # Update History
        chat_history.extend([HumanMessage(content=request.question), AIMessage(content=answer)])
        if len(chat_history) > 6: # Keep last 3 exchanges
            chat_history = chat_history[-6:]
            
        return {"answer": answer}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("🚀 Server starting at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)