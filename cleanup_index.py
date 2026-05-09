import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
index_name = "rag-gemini-index"

pc = Pinecone(api_key=PINECONE_KEY)

print(f"🔍 Checking for existing index: {index_name}")

if index_name in pc.list_indexes().names():
    print(f"❌ Found old index with incompatible dimensions (768)")
    print(f"🗑️  Deleting {index_name}...")
    pc.delete_index(index_name)
    print(f"✅ Index deleted!")
    print(f"\n▶️  Now run: python indexing.py")
    print(f"   This will create a new index with 3072 dimensions")
else:
    print(f"✅ No existing index found. Ready to create new index!")
    print(f"\n▶️  Run: python indexing.py")
