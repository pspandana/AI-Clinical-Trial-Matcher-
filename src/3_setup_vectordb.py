"""
File 3: 3_setup_vectordb_FIXED.py
Purpose: Create ChromaDB vector database with trial embeddings
Usage: python src/3_setup_vectordb_FIXED.py
Input: data/processed_trials.csv
Output: data/chroma_db/ (ChromaDB collection)
"""

import pandas as pd
import chromadb
from chromadb.config import Settings
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from typing import List, Dict, Any
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ClinicalTrialsVectorDB:
    def __init__(self, db_path: str = "data/chroma_db", collection_name: str = "clinical_trials"):
        """Initialize ChromaDB client and collection"""
        self.db_path = db_path
        self.collection_name = collection_name
        
        # Create directory if it doesn't exist
        os.makedirs(db_path, exist_ok=True)
        
        # Initialize ChromaDB client
        print("🔧 Setting up ChromaDB...")
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Load embedding model
        print("🔧 Loading embedding model: sentence-transformers/all-MiniLM-L6-v2")
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("✅ Embedding model loaded")
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"✅ Found existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Clinical trials embeddings for RAG matching"}
            )
            print(f"✅ Created new collection: {collection_name}")

    def create_search_text(self, row: pd.Series) -> str:
        """Create comprehensive search text for each trial"""
        # Use existing processed search text first
        if 'search_text_processed' in row.index and pd.notna(row.get('search_text_processed', '')):
            search_text = str(row['search_text_processed'])
            if len(search_text) > 50:  # Good processed text exists
                return search_text
        
        # Use existing searchable_text if available
        if 'searchable_text' in row.index and pd.notna(row.get('searchable_text', '')):
            search_text = str(row['searchable_text'])
            if len(search_text) > 50:  # Good searchable text exists
                return search_text
        
        # Fallback: create from available columns
        parts = []
        
        # Basic info
        if pd.notna(row.get('title', '')):
            parts.append(f"Title: {row['title']}")
        if pd.notna(row.get('official_title', '')) and str(row.get('official_title', '')) != str(row.get('title', '')):
            parts.append(f"Official Title: {row['official_title']}")
        if pd.notna(row.get('brief_summary', '')):
            parts.append(f"Summary: {row['brief_summary']}")
        
        # Medical info
        if pd.notna(row.get('cancer_type', '')):
            parts.append(f"Cancer Type: {row['cancer_type']}")
        if pd.notna(row.get('phase', '')):
            parts.append(f"Phase: {row['phase']}")
        if pd.notna(row.get('study_type', '')):
            parts.append(f"Study Type: {row['study_type']}")
        if pd.notna(row.get('primary_purpose', '')):
            parts.append(f"Purpose: {row['primary_purpose']}")
        
        # Eligibility
        if pd.notna(row.get('eligibility_criteria', '')):
            eligibility = str(row['eligibility_criteria'])[:500]  # Limit length
            parts.append(f"Eligibility: {eligibility}")
        
        # Age and gender
        if pd.notna(row.get('age_range_processed', '')):
            parts.append(f"Age: {row['age_range_processed']}")
        elif pd.notna(row.get('min_age', '')):
            min_age = str(row.get('min_age', ''))
            max_age = str(row.get('max_age', ''))
            if max_age and max_age != 'nan':
                parts.append(f"Age: {min_age} - {max_age}")
            else:
                parts.append(f"Min Age: {min_age}")
        
        if pd.notna(row.get('gender', '')):
            parts.append(f"Gender: {row['gender']}")
        
        # Location
        if pd.notna(row.get('primary_location', '')):
            parts.append(f"Location: {row['primary_location']}")
        
        search_text = " | ".join(parts)
        return search_text[:2000]  # Limit total length

    def prepare_metadata(self, row: pd.Series) -> Dict[str, Any]:
        """Prepare metadata for ChromaDB storage"""
        metadata = {}
        
        # Required fields
        if pd.notna(row.get('nct_id', '')):
            metadata['nct_id'] = str(row['nct_id'])
        if pd.notna(row.get('cancer_type', '')):
            metadata['cancer_type'] = str(row['cancer_type'])
        if pd.notna(row.get('recruitment_status', '')):
            metadata['recruitment_status'] = str(row['recruitment_status'])
        
        # Optional fields
        if pd.notna(row.get('phase', '')):
            metadata['phase'] = str(row['phase'])
        if pd.notna(row.get('study_type', '')):
            metadata['study_type'] = str(row['study_type'])
        if pd.notna(row.get('gender', '')):
            metadata['gender'] = str(row['gender'])
        if pd.notna(row.get('enrollment', '')) and str(row['enrollment']) != 'nan':
            metadata['enrollment'] = str(row['enrollment'])
        if pd.notna(row.get('sponsor', '')):
            metadata['sponsor'] = str(row['sponsor'])[:200]  # Limit length
        if pd.notna(row.get('primary_location', '')):
            metadata['primary_location'] = str(row['primary_location'])[:200]  # Limit length
        
        # Age range
        if pd.notna(row.get('age_range_processed', '')):
            metadata['age_range'] = str(row['age_range_processed'])
        elif pd.notna(row.get('min_age', '')):
            min_age = str(row.get('min_age', ''))
            max_age = str(row.get('max_age', ''))
            if max_age and max_age != 'nan':
                metadata['age_range'] = f"{min_age} - {max_age}"
            else:
                metadata['age_range'] = f"{min_age}+"
        
        # Scores
        if pd.notna(row.get('trial_score', '')) and str(row['trial_score']) != 'nan':
            try:
                metadata['trial_score'] = float(row['trial_score'])
            except (ValueError, TypeError):
                pass
        
        if pd.notna(row.get('urgency_score', '')) and str(row['urgency_score']) != 'nan':
            try:
                metadata['urgency_score'] = float(row['urgency_score'])
            except (ValueError, TypeError):
                pass
        
        # Recruiting status
        if pd.notna(row.get('is_recruiting', '')):
            metadata['is_recruiting'] = bool(row['is_recruiting'])
        
        # Remove empty values and ensure all are strings/numbers
        clean_metadata = {}
        for k, v in metadata.items():
            if v and str(v) not in ['nan', 'None', '']:
                clean_metadata[k] = v
        
        return clean_metadata

    def add_trials_to_vectordb(self, df: pd.DataFrame, batch_size: int = 50):
        """Add clinical trials to ChromaDB with embeddings"""
        print(f"🔮 Creating embeddings for {len(df)} trials...")
        
        # Process in batches for memory efficiency
        total_batches = (len(df) + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(total_batches), desc="Processing batches"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(df))
            batch_df = df.iloc[start_idx:end_idx]
            
            # Create search texts for this batch
            search_texts = []
            metadatas = []
            ids = []
            
            for idx, row in batch_df.iterrows():
                try:
                    search_text = self.create_search_text(row)
                    search_texts.append(search_text)
                    
                    metadata = self.prepare_metadata(row)
                    metadatas.append(metadata)
                    
                    # Use NCT ID as unique identifier
                    nct_id = row.get('nct_id', f'trial_{idx}')
                    ids.append(f"trial_{nct_id}")
                    
                except Exception as e:
                    print(f"⚠️ Error processing row {idx}: {e}")
                    continue
            
            if not search_texts:
                continue
                
            # Create embeddings for this batch
            try:
                embeddings = self.model.encode(search_texts, show_progress_bar=False)
                
                # Add to ChromaDB
                self.collection.add(
                    documents=search_texts,
                    embeddings=embeddings.tolist(),
                    metadatas=metadatas,
                    ids=ids
                )
            except Exception as e:
                print(f"⚠️ Error adding batch {batch_idx}: {e}")
                continue
        
        print(f"✅ Added trials to ChromaDB collection")

    def test_search(self, query: str, n_results: int = 5):
        """Test vector search functionality"""
        print(f"\n🔍 Testing vector search functionality...")
        print(f"🔎 Test query: '{query}'")
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['metadatas', 'documents', 'distances']
            )
            
            if results['ids'][0]:
                print("   ✅ Search results found:")
                for i, (id_, metadata, distance) in enumerate(zip(
                    results['ids'][0], 
                    results['metadatas'][0], 
                    results['distances'][0]
                )):
                    status = metadata.get('recruitment_status', 'Unknown')
                    status_emoji = "🟢" if 'recruiting' in status.lower() else "🟡"
                    cancer_type = metadata.get('cancer_type', 'Unknown')
                    nct_id = metadata.get('nct_id', 'Unknown')
                    
                    print(f"   {i+1}. {cancer_type} | {status_emoji} {status}")
                    print(f"      NCT ID: {nct_id} | Distance: {distance:.3f}")
            else:
                print("   ❌ No results found")
                
        except Exception as e:
            print(f"   ❌ Search error: {e}")

    def get_collection_stats(self):
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            print(f"\n📊 VECTOR DATABASE SUMMARY")
            print(f"================================")
            print(f"📁 Database path: {self.db_path}")
            print(f"📚 Collection name: {self.collection_name}")
            print(f"🔢 Total trials in vector DB: {count}")
            
            # Get some sample metadata to show distribution
            if count > 0:
                sample_results = self.collection.get(limit=min(count, 100), include=['metadatas'])
                
                if sample_results['metadatas']:
                    # Cancer type distribution
                    cancer_types = [m.get('cancer_type', 'Unknown') for m in sample_results['metadatas'] if m.get('cancer_type')]
                    if cancer_types:
                        cancer_dist = pd.Series(cancer_types).value_counts()
                        print(f"🎯 Cancer types (sample of {len(cancer_types)}):")
                        for cancer, count in cancer_dist.head().items():
                            print(f"   {cancer}: {count}")
                    
                    # Recruitment status
                    statuses = [m.get('recruitment_status', 'Unknown') for m in sample_results['metadatas'] if m.get('recruitment_status')]
                    if statuses:
                        status_dist = pd.Series(statuses).value_counts()
                        print(f"📊 Recruitment status (sample):")
                        for status, count in status_dist.items():
                            emoji = "🟢" if 'recruiting' in status.lower() else "🟡"
                            print(f"   {emoji} {status}: {count}")
            
        except Exception as e:
            print(f"❌ Error getting stats: {e}")

def main():
    """Main function to set up vector database"""
    print("🚀 Clinical Trials Vector Database Setup")
    print("=" * 50)
    
    # Load processed data
    data_path = "data/processed_trials.csv"
    if not os.path.exists(data_path):
        print(f"❌ Error: {data_path} not found!")
        print("🔄 Please run 'python src/2_data_processing.py' first")
        return
    
    print(f"📁 Loading processed data from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"✅ Loaded {len(df)} processed trials")
    
    # Show column info for debugging
    print(f"📋 Available columns: {list(df.columns)}")
    
    # Initialize vector database
    vector_db = ClinicalTrialsVectorDB()
    
    # Add trials to vector database
    vector_db.add_trials_to_vectordb(df)
    
    # Test search functionality
    test_queries = [
        "breast cancer treatment for women",
        "lung cancer immunotherapy",
        "brain cancer clinical trial",
        "blood cancer CAR-T therapy"
    ]
    
    for query in test_queries:
        vector_db.test_search(query, n_results=3)
    
    # Show final statistics
    vector_db.get_collection_stats()
    
    print(f"\n🎉 Vector database setup complete!")
    print(f"📁 Database stored at: data/chroma_db/")
    print(f"🔍 Ready for RAG-powered clinical trial matching!")

if __name__ == "__main__":
    main()