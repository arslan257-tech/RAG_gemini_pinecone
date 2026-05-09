import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ GOOGLE_API_KEY not found in .env file")
    exit(1)

genai.configure(api_key=api_key)

print("🔍 Checking available Google Gemini models...\n")

try:
    models = genai.list_models()
    embedding_models = []
    
    for model in models:
        # Print all models for debugging
        print(f"Model: {model.name}")
        if "embed" in model.name.lower():
            embedding_models.append(model.name)
            print(f"  ✓ EMBEDDING MODEL FOUND")
        
    print("\n" + "="*60)
    print("📊 SUMMARY:")
    print("="*60)
    
    if embedding_models:
        print(f"\n✅ Available Embedding Models ({len(embedding_models)}):")
        for model in embedding_models:
            print(f"   - {model}")
    else:
        print("\n❌ No embedding models found!")
        print("\n⚠️  Common Embedding Models (for reference):")
        print("   - models/embedding-001")
        print("   - models/text-embedding-004")
        print("   - embedding-001")
        
except Exception as e:
    print(f"❌ Error listing models: {e}")
    print("\nThis might indicate:")
    print("  1. Invalid API key")
    print("  2. API key doesn't have permissions")
    print("  3. Rate limit exceeded")
