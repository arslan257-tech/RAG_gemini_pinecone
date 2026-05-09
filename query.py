import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables from .env file
load_dotenv()

# Pinecone setup
index_name = "rag-gemini-index"
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_db = PineconeVectorStore.from_existing_index(index_name, embeddings)

# Retriever
retriever = vector_db.as_retriever(search_kwargs={"k": 5})

# LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# Contextualize question prompt
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do not answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Contextualize chain
contextualize_chain = contextualize_q_prompt | llm | StrOutputParser()

# History aware retriever
history_aware_retriever = RunnableBranch(
    (RunnableLambda(lambda x: not x.get("chat_history", False)), RunnableLambda(lambda x: x["input"])),
    contextualize_chain
) | retriever

# QA system prompt
qa_system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "Use the chat history to understand follow-up questions. "
    "If the answer is not contained in the provided context, state that you do not know. "
    "Do not use external knowledge. "
    "Cite the source page number from the context in your answer. "
    "\n\n"
    "{context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# QA chain
qa_chain = RunnablePassthrough.assign(context=history_aware_retriever) | qa_prompt | llm | StrOutputParser()

# Chat history
chat_history = []

# Query function
def query_rag(question):
    response = qa_chain.invoke({"input": question, "chat_history": chat_history})
    return response

if __name__ == "__main__":
    while True:
        question = input("Enter your question (or 'exit' to quit): ")
        if question.lower() == 'exit':
            break
        answer = query_rag(question)
        print(answer)
        # Update chat history
        chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=answer),
        ])
        # Sliding window: keep last 10 messages (5 exchanges)
        if len(chat_history) > 10:
            chat_history = chat_history[-10:]