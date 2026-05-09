import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

print("🧪 Testing embedding model configuration...")
print("-" * 60)

try:
    # Test with the corrected model name
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    print("✅ Embedding model initialized successfully!")
    print(f"   Model: models/gemini-embedding-001")
    
    # Try to embed a test query
    test_text = "What is DSA?"
    print(f"\n📝 Testing embedding with: '{test_text}'")
    
    embedded = embeddings.embed_query(test_text)
    print(f"✅ Embedding successful!")
    print(f"   Embedding dimension: {len(embedded)}")
    print(f"   Sample values: {embedded[:5]}")
    
    print("\n" + "=" * 60)
    print("✅ SUCCESS! The embedding model is working correctly.")
    print("=" * 60)
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("\nTroubleshooting:")
    print("  1. Check that GOOGLE_API_KEY is set in .env")
    print("  2. Ensure the API key has Gemini API access")
    print("  3. Check your internet connection")
