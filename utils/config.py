"""
File: utils/config.py
Purpose: Configuration settings for the Clinical Trial Matcher
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Data files
RAW_DATA_FILE = DATA_DIR / "raw_clinical_trials.csv"
PROCESSED_DATA_FILE = DATA_DIR / "processed_trials.csv"

# ChromaDB settings
CHROMA_DB_PATH = str(EMBEDDINGS_DIR)
COLLECTION_NAME = "clinical_trials"

# Embedding settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Free option
# EMBEDDING_MODEL = "text-embedding-3-small"  # OpenAI option (requires API key)

# OpenAI API Key (optional - set your own or use sentence transformers)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", None)

# Cancer types
CANCER_TYPES = {
    "breast_cancer": "Breast Cancer",
    "lung_cancer": "Lung Cancer", 
    "colorectal_cancer": "Colorectal Cancer",
    "prostate_cancer": "Prostate Cancer",
    "blood_cancer": "Blood Cancer",
    "brain_cancer": "Brain Cancer",
    "skin_cancer": "Skin Cancer",
    "pancreatic_cancer": "Pancreatic Cancer",
    "ovarian_cancer": "Ovarian Cancer",
    "liver_cancer": "Liver Cancer"
}

# Recruitment status colors for UI
STATUS_COLORS = {
    '🟢 Actively Recruiting': 'success',
    '🟡 Active, Not Recruiting': 'warning',
    '🟡 By Invitation Only': 'warning',
    '🟠 Suspended': 'warning',
    '🔴 Completed': 'error',
    '🔴 Terminated': 'error',
    '🔴 Withdrawn': 'error',
    '❓ Unknown': 'info'
}

# Search settings
MAX_SEARCH_RESULTS = 10
SIMILARITY_THRESHOLD = 0.7

# Location settings
MAX_TRAVEL_DISTANCE = 500  # miles

# Streamlit settings
PAGE_TITLE = "Clinical Trial Matcher"
PAGE_ICON = "🏥"
LAYOUT = "wide"

print(f"✅ Config loaded - Data directory: {DATA_DIR}")