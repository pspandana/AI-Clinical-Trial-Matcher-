"""
File 2: 2_data_processing.py (COMPLETELY FIXED)
Purpose: Clean and prepare clinical trial data for RAG processing
Usage: python src/2_data_processing_FIXED.py
Input: data/raw_clinical_trials.csv (your 510 trials)
Output: data/processed_trials.csv
"""

import pandas as pd
import json
import numpy as np
import re
import os
from typing import List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class ClinicalTrialsProcessor:
    def __init__(self, data_dir: str = "data"):
        """Initialize the processor"""
        self.data_dir = data_dir
        self.input_file = os.path.join(data_dir, "raw_clinical_trials.csv")
        self.output_file = os.path.join(data_dir, "processed_trials.csv")
        
        # Create data directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)

    def load_raw_data(self) -> pd.DataFrame:
        """Load raw clinical trials data"""
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Raw data not found: {self.input_file}")
        
        print(f"📁 Loading raw data from: {self.input_file}")
        df = pd.read_csv(self.input_file)
        print(f"✅ Loaded {len(df)} trials")
        
        return df

    def clean_text(self, text) -> str:
        """Clean and standardize text data"""
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string
        text = str(text)
        
        # Remove extra whitespace and newlines
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\-\(\)]', ' ', text)
        
        # Remove extra spaces
        text = text.strip()
        
        return text

    def process_locations_json(self, locations_json_str) -> Dict[str, Any]:
        """Process location information from JSON format"""
        if pd.isna(locations_json_str) or locations_json_str == '':
            return {
                'states': [],
                'cities': [],
                'countries': [],
                'total_locations': 0,
                'has_recruiting': False
            }
        
        try:
            # Parse JSON string
            locations = json.loads(str(locations_json_str))
            if not isinstance(locations, list):
                locations = []
        except (json.JSONDecodeError, TypeError):
            return {
                'states': [],
                'cities': [],
                'countries': [],
                'total_locations': 0,
                'has_recruiting': False
            }
        
        states = []
        cities = []
        countries = []
        has_recruiting = False
        
        for loc in locations:
            if not isinstance(loc, dict):
                continue
                
            # Check if recruiting
            if loc.get('recruiting', False) or 'recruiting' in str(loc.get('status', '')).lower():
                has_recruiting = True
            
            # Extract state
            if loc.get('state'):
                states.append(str(loc['state']))
            
            # Extract city
            if loc.get('city'):
                cities.append(str(loc['city']))
            
            # Extract country
            if loc.get('country'):
                countries.append(str(loc['country']))
        
        return {
            'states': list(set(states)),
            'cities': list(set(cities)),
            'countries': list(set(countries)),
            'total_locations': len(locations),
            'has_recruiting': has_recruiting
        }

    def process_eligibility(self, eligibility_str) -> Dict[str, Any]:
        """Process eligibility criteria"""
        if pd.isna(eligibility_str) or eligibility_str == '':
            return {
                'age_min': None,
                'age_max': None,
                'age_range': '',
                'gender_processed': 'All',
                'key_requirements': []
            }
        
        eligibility_str = str(eligibility_str).lower()
        
        # Extract age information
        age_min, age_max = None, None
        age_range = ''
        
        # Look for age patterns
        age_patterns = [
            r'(\d+)\s*to\s*(\d+)\s*years?',
            r'ages?\s*(\d+)\s*-\s*(\d+)',
            r'(\d+)\s*-\s*(\d+)\s*years?'
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, eligibility_str)
            if match:
                age_min = int(match.group(1))
                age_max = int(match.group(2))
                age_range = f"{age_min}-{age_max}"
                break
        
        # Single age mentions
        if not age_range:
            single_age = re.search(r'(\d+)\s*years?\s*or\s*older', eligibility_str)
            if single_age:
                age_min = int(single_age.group(1))
                age_range = f"{age_min}+"
        
        # Extract gender
        gender_processed = 'All'
        if 'female' in eligibility_str and 'male' not in eligibility_str:
            gender_processed = 'Female'
        elif 'male' in eligibility_str and 'female' not in eligibility_str:
            gender_processed = 'Male'
        
        # Extract key requirements
        key_requirements = []
        requirement_keywords = [
            'histologically confirmed', 'metastatic', 'advanced', 'recurrent',
            'previously treated', 'untreated', 'ecog', 'performance status',
            'adequate organ function', 'life expectancy'
        ]
        
        for keyword in requirement_keywords:
            if keyword in eligibility_str:
                key_requirements.append(keyword)
        
        return {
            'age_min': age_min,
            'age_max': age_max,
            'age_range': age_range,
            'gender_processed': gender_processed,
            'key_requirements': key_requirements
        }

    def compute_features(self, row: pd.Series) -> Dict[str, Any]:
        """Compute additional features for ML and ranking"""
        # Trial score (quality/completeness indicator)
        score = 0.0
        
        # Add points for completeness based on actual columns
        if pd.notna(row.get('brief_summary')) and len(str(row.get('brief_summary', ''))) > 50:
            score += 2.0
        if pd.notna(row.get('official_title')) and len(str(row.get('official_title', ''))) > 20:
            score += 1.0
        if pd.notna(row.get('eligibility_criteria')) and len(str(row.get('eligibility_criteria', ''))) > 50:
            score += 1.5
        if pd.notna(row.get('locations_json')) and len(str(row.get('locations_json', ''))) > 10:
            score += 1.0
        if pd.notna(row.get('phase')) and str(row.get('phase', '')) not in ['Not Applicable', 'UNKNOWN']:
            score += 1.0
        if pd.notna(row.get('enrollment')) and float(row.get('enrollment', 0)) > 0:
            score += 0.5
        
        # Urgency score (recruiting status)
        urgency = 0.0
        status = str(row.get('recruitment_status', '')).lower()
        if 'recruiting' in status or row.get('is_recruiting', False):
            urgency = 3.0
        elif 'not yet recruiting' in status:
            urgency = 2.0
        elif 'active' in status:
            urgency = 1.0
        
        # Create comprehensive search text (use existing searchable_text if available)
        if 'searchable_text' in row.index and pd.notna(row.get('searchable_text')):
            search_text = str(row.get('searchable_text', ''))
        else:
            # Fallback: create from available columns
            search_parts = []
            for col in ['title', 'official_title', 'brief_summary', 'eligibility_criteria']:
                if col in row.index and pd.notna(row.get(col)) and str(row.get(col, '')) != '':
                    search_parts.append(str(row.get(col, '')))
            search_text = ' '.join(search_parts)
        
        search_text = self.clean_text(search_text)
        
        return {
            'trial_score': round(score, 2),
            'urgency_score': round(urgency, 2),
            'search_text': search_text[:2000]  # Limit length
        }

    def process_data(self) -> pd.DataFrame:
        """Main processing function"""
        print("🧹 Processing clinical trials data...")
        
        # Load data
        df = self.load_raw_data()
        
        # Clean text columns based on actual columns
        text_columns = ['title', 'official_title', 'brief_summary', 'eligibility_criteria']
        
        print("🧹 Cleaning text data...")
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].apply(self.clean_text)
        
        # Process locations (from JSON format)
        print("📍 Processing location data...")
        if 'locations_json' in df.columns:
            location_data = df['locations_json'].apply(self.process_locations_json)
            df['states'] = location_data.apply(lambda x: ','.join(x['states']))
            df['cities'] = location_data.apply(lambda x: ','.join(x['cities']))
            df['countries'] = location_data.apply(lambda x: ','.join(x['countries']))
            df['total_locations_processed'] = location_data.apply(lambda x: x['total_locations'])
            df['has_recruiting_location_processed'] = location_data.apply(lambda x: x['has_recruiting'])
        else:
            # Use existing location data if available
            df['states'] = ''
            df['cities'] = ''
            df['countries'] = ''
            df['total_locations_processed'] = df.get('location_count', 0)
            df['has_recruiting_location_processed'] = df.get('has_recruiting_locations', False)
        
        # Process eligibility
        print("📋 Processing eligibility data...")
        if 'eligibility_criteria' in df.columns:
            eligibility_data = df['eligibility_criteria'].apply(self.process_eligibility)
            df['age_min_processed'] = eligibility_data.apply(lambda x: x['age_min'])
            df['age_max_processed'] = eligibility_data.apply(lambda x: x['age_max'])
            df['age_range_processed'] = eligibility_data.apply(lambda x: x['age_range'])
            df['gender_processed'] = eligibility_data.apply(lambda x: x['gender_processed'])
            df['key_requirements'] = eligibility_data.apply(lambda x: ','.join(x['key_requirements']))
        
        # Compute additional features
        print("🔢 Adding computed features...")
        computed_data = df.apply(self.compute_features, axis=1)
        df['trial_score'] = computed_data.apply(lambda x: x['trial_score'])
        df['urgency_score'] = computed_data.apply(lambda x: x['urgency_score'])
        df['search_text_processed'] = computed_data.apply(lambda x: x['search_text'])
        
        return df

    def quality_checks(self, df: pd.DataFrame):
        """Perform quality checks on processed data"""
        print("🔍 Performing quality checks...")
        
        # Check for duplicates
        if 'nct_id' in df.columns:
            duplicates = df.duplicated(subset=['nct_id']).sum()
            if duplicates > 0:
                print(f"⚠️ Found {duplicates} duplicate NCT IDs")
                df = df.drop_duplicates(subset=['nct_id'], keep='first')
        
        # Check for missing critical data
        critical_cols = ['nct_id', 'title', 'cancer_type']
        for col in critical_cols:
            if col in df.columns:
                missing = df[col].isna().sum()
                if missing > 0:
                    print(f"⚠️ Missing {col}: {missing} trials")
        
        # Check data ranges
        if 'age_min_processed' in df.columns:
            invalid_ages = ((df['age_min_processed'] < 0) | (df['age_min_processed'] > 120)).sum()
            if invalid_ages > 0:
                print(f"⚠️ Invalid age_min values: {invalid_ages}")
        
        print("✅ Quality checks completed")
        return df

    def generate_summary_report(self, df: pd.DataFrame):
        """Generate processing summary report"""
        print("\n📊 DATA PROCESSING SUMMARY REPORT")
        print("=" * 50)
        print(f"📁 Input file: {self.input_file}")
        print(f"💾 Output file: {self.output_file}")
        print(f"🔢 Total trials processed: {len(df)}")
        
        # Cancer type distribution
        if 'cancer_type' in df.columns:
            print(f"\n🎯 Cancer type distribution:")
            cancer_dist = df['cancer_type'].value_counts()
            for cancer, count in cancer_dist.head(10).items():
                print(f"   {cancer}: {count}")
        
        # Recruitment status
        if 'recruitment_status' in df.columns:
            print(f"\n📊 Recruitment status:")
            status_dist = df['recruitment_status'].value_counts()
            for status, count in status_dist.items():
                emoji = "🟢" if 'recruiting' in status.lower() else "🟡"
                print(f"   {emoji} {status}: {count}")
        
        # Age ranges
        if 'age_range_processed' in df.columns:
            age_ranges = df[df['age_range_processed'] != '']['age_range_processed'].value_counts()
            if len(age_ranges) > 0:
                print(f"\n👥 Common age ranges:")
                for age_range, count in age_ranges.head(5).items():
                    print(f"   {age_range}: {count}")
        
        # Locations
        if 'total_locations_processed' in df.columns:
            avg_locations = df['total_locations_processed'].mean()
            print(f"\n📍 Average locations per trial: {avg_locations:.1f}")
        
        # Scores
        if 'trial_score' in df.columns:
            avg_score = df['trial_score'].mean()
            print(f"\n⭐ Average trial score: {avg_score:.2f}")

    def save_processed_data(self, df: pd.DataFrame):
        """Save processed data to CSV"""
        print(f"💾 Saving processed data to: {self.output_file}")
        df.to_csv(self.output_file, index=False)
        print(f"✅ Saved {len(df)} processed trials")

def main():
    """Main processing function"""
    print("🚀 Clinical Trials Data Processing")
    print("=" * 50)
    
    # Initialize processor
    processor = ClinicalTrialsProcessor()
    
    try:
        # Process data
        processed_df = processor.process_data()
        
        # Quality checks
        processed_df = processor.quality_checks(processed_df)
        
        # Save processed data
        processor.save_processed_data(processed_df)
        
        # Generate summary report
        processor.generate_summary_report(processed_df)
        
        print(f"\n🎉 Data processing complete!")
        print(f"📁 Processed data saved to: {processor.output_file}")
        print(f"🔍 Ready for vector database creation!")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure you have run the data collection script first")
        print("   Expected file: data/raw_clinical_trials.csv")
        
    except Exception as e:
        print(f"❌ Processing error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()