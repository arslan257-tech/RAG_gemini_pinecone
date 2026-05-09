import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

# 1. SECURITY: Use .env instead of hardcoding keys
load_dotenv()
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")

# Pinecone setup
index_name = "rag-gemini-index"
pc = Pinecone(api_key=PINECONE_KEY)

# Create index or clear existing one
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=3072,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print(f"Created new index: {index_name}")
else:
    # IMPORTANT: Delete existing vectors to avoid mixing old/new chunks
    print(f"Clearing existing vectors from {index_name} for clean re-indexing...")
    index = pc.Index(index_name)
    index.delete(delete_all=True)

# Wait for index readiness
while not pc.describe_index(index_name).status['ready']:
    time.sleep(1)

# 2. OPTIMIZED LOADING & CHUNKING
loader = PyPDFLoader("Dsa.pdf")
documents = loader.load()

# INCREASED size and overlap for technical definitions
# This prevents a definition from being split across two chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,     # Increased from 1000
    chunk_overlap=300,   # Increased from 100 to catch definitions
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = text_splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")

# 3. EMBEDDINGS SETUP
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# 4. BATCH PROCESSING WITH RATE-LIMIT PROTECTION
batch_size = 30  # Reduced from 50 to respect free tier limits
max_retries = 3
retry_delay = 30  # Start with 30 seconds between retries

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i+batch_size]
    batch_num = i//batch_size + 1
    print(f"Uploading batch {batch_num}...")
    
    retry_count = 0
    while retry_count < max_retries:
        try:
            PineconeVectorStore.from_documents(
                batch,
                embeddings,
                index_name=index_name
            )
            print(f"✅ Batch {batch_num} uploaded successfully!")
            # Longer sleep to respect free tier rate limits (100 req/min = ~600ms per request)
            time.sleep(5)  # 5 seconds between batches
            break
            
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                retry_count += 1
                if retry_count < max_retries:
                    wait_time = retry_delay * retry_count  # Exponential backoff
                    print(f"⚠️  Rate limit hit. Waiting {wait_time}s before retry {retry_count}/{max_retries}...")
                    time.sleep(wait_time)
                else:
                    print(f"❌ Batch {batch_num} failed after {max_retries} retries. Skipping...")
                    break
            else:
                print(f"❌ Error in batch {batch_num}: {e}")
                break

print("✅ Successfully updated Indexing with optimized chunks.")