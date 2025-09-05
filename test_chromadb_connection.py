"""
Test ChromaDB connection and search
Usage: python test_chromadb_connection.py
"""

import chromadb
import os

def test_chromadb():
    """Test ChromaDB connection and search"""
    print("🔍 Testing ChromaDB connection...")
    
    # Try both possible paths
    possible_paths = ["data/chroma_db", "data/embeddings"]
    
    for path in possible_paths:
        print(f"\n🔍 Trying path: {path}")
        if os.path.exists(path):
            print(f"✅ Path exists")
            try:
                # Connect to ChromaDB
                client = chromadb.PersistentClient(path=path)
                print("✅ Connected to ChromaDB")
                
                # List collections
                collections = client.list_collections()
                print(f"📋 Found {len(collections)} collections:")
                for collection in collections:
                    print(f"   - {collection.name}")
                
                if collections:
                    # Get the clinical trials collection
                    collection = client.get_collection(name="clinical_trials")
                    count = collection.count()
                    print(f"📊 Collection 'clinical_trials' has {count} documents")
                    
                    if count > 0:
                        # Test search
                        print("\n🔍 Testing search...")
                        results = collection.query(
                            query_texts=["breast cancer treatment"],
                            n_results=3
                        )
                        
                        print(f"✅ Search returned {len(results['documents'][0])} results")
                        
                        # Show sample results
                        for i, metadata in enumerate(results['metadatas'][0]):
                            print(f"\n📋 Result {i+1}:")
                            print(f"   Title: {metadata.get('title', 'N/A')[:60]}...")
                            print(f"   Cancer Type: {metadata.get('cancer_type_display', 'N/A')}")
                            print(f"   Recruiting: {metadata.get('is_recruiting', 'N/A')}")
                            print(f"   NCT ID: {metadata.get('nct_id', 'N/A')}")
                        
                        print(f"\n🎉 SUCCESS! Database working at: {path}")
                        return True, path
                    else:
                        print("❌ Collection is empty!")
                else:
                    print("❌ No collections found!")
                    
            except Exception as e:
                print(f"❌ Error with path {path}: {e}")
        else:
            print(f"❌ Path does not exist: {path}")
    
    print("\n❌ No working ChromaDB found!")
    return False, None

if __name__ == "__main__":
    success, working_path = test_chromadb()
    if success:
        print(f"\n✅ Use this path in Streamlit: {working_path}")
    else:
        print("\n🔧 Need to re-run vector database setup")