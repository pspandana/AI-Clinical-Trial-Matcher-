"""
Enhanced Data Collection - Get 500+ Trials
Purpose: More aggressive data collection to reach 500+ trials
Usage: python enhanced_data_collection.py
"""

import requests
import json
import pandas as pd
import time
import os
from typing import List, Dict

class EnhancedClinicalTrialsCollector:
    def __init__(self):
        self.base_url = "https://clinicaltrials.gov/api/v2/studies"
        
        # More comprehensive cancer search terms
        self.cancer_search_terms = [
            # Breast cancer
            "breast cancer", "breast carcinoma", "breast neoplasm", "BRCA",
            # Lung cancer  
            "lung cancer", "lung carcinoma", "NSCLC", "SCLC", "lung adenocarcinoma",
            # Blood cancers
            "leukemia", "lymphoma", "multiple myeloma", "AML", "CML", "ALL", "CLL",
            # Brain cancer
            "brain cancer", "glioblastoma", "brain tumor", "glioma", "meningioma",
            # Skin cancer
            "melanoma", "skin cancer", "basal cell carcinoma", "squamous cell carcinoma",
            # GI cancers
            "colorectal cancer", "colon cancer", "rectal cancer", "pancreatic cancer", 
            "liver cancer", "hepatocellular carcinoma", "stomach cancer", "gastric cancer",
            # Prostate
            "prostate cancer", "prostate carcinoma", "prostate adenocarcinoma",
            # Gynecologic
            "ovarian cancer", "cervical cancer", "endometrial cancer", "uterine cancer",
            # Other common
            "kidney cancer", "renal cancer", "bladder cancer", "thyroid cancer",
            # General terms
            "cancer", "carcinoma", "neoplasm", "tumor", "oncology"
        ]
        
        os.makedirs('data', exist_ok=True)
    
    def fetch_trials_comprehensive(self, target_trials: int = 500) -> List[Dict]:
        """Comprehensive trial collection with multiple strategies"""
        print(f"🚀 Starting comprehensive collection - Target: {target_trials} trials")
        
        all_trials = []
        seen_nct_ids = set()
        
        # Strategy 1: Search by individual cancer terms
        for i, search_term in enumerate(self.cancer_search_terms, 1):
            if len(all_trials) >= target_trials:
                break
                
            print(f"\n[{i}/{len(self.cancer_search_terms)}] Searching: '{search_term}'")
            trials = self.fetch_by_search_term(search_term, max_results=100)
            
            # Add unique trials
            new_trials = 0
            for trial in trials:
                if trial['nct_id'] not in seen_nct_ids:
                    all_trials.append(trial)
                    seen_nct_ids.add(trial['nct_id'])
                    new_trials += 1
            
            print(f"   ✅ Added {new_trials} new trials (Total: {len(all_trials)})")
            time.sleep(1)  # Rate limiting
            
            if len(all_trials) >= target_trials:
                print(f"🎯 Target reached! Collected {len(all_trials)} trials")
                break
        
        # Strategy 2: If still short, try broader searches
        if len(all_trials) < target_trials:
            print(f"\n🔄 Need more trials. Trying broader searches...")
            broader_terms = ["oncology", "cancer treatment", "malignancy", "chemotherapy", "immunotherapy"]
            
            for term in broader_terms:
                if len(all_trials) >= target_trials:
                    break
                    
                print(f"🔍 Broad search: '{term}'")
                trials = self.fetch_by_search_term(term, max_results=150)
                
                new_trials = 0
                for trial in trials:
                    if trial['nct_id'] not in seen_nct_ids:
                        all_trials.append(trial)
                        seen_nct_ids.add(trial['nct_id'])
                        new_trials += 1
                
                print(f"   ✅ Added {new_trials} new trials (Total: {len(all_trials)})")
                time.sleep(2)
        
        print(f"\n🎉 Collection complete: {len(all_trials)} unique trials")
        return all_trials
    
    def fetch_by_search_term(self, search_term: str, max_results: int = 100) -> List[Dict]:
        """Fetch trials for a specific search term"""
        trials = []
        
        # Try multiple API parameter combinations
        param_sets = [
            {'query.cond': search_term, 'pageSize': min(50, max_results), 'format': 'json'},
            {'query.term': search_term, 'pageSize': min(50, max_results), 'format': 'json'},
            {'query.intr': search_term, 'pageSize': min(50, max_results), 'format': 'json'}
        ]
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'application/json',
        }
        
        for param_set in param_sets:
            try:
                response = requests.get(self.base_url, params=param_set, headers=headers, timeout=30)
                
                if response.status_code == 200:
                    data = response.json()
                    if 'studies' in data and len(data['studies']) > 0:
                        for study in data['studies'][:max_results]:
                            trial_info = self.extract_trial_info(study, search_term)
                            if trial_info:
                                trials.append(trial_info)
                        break  # Success with this parameter set
                else:
                    continue  # Try next parameter set
                    
            except Exception as e:
                continue  # Try next parameter set
        
        return trials
    
    def extract_trial_info(self, study: Dict, search_term: str) -> Dict:
        """Extract trial information with cancer type classification"""
        try:
            protocol_section = study.get('protocolSection', {})
            identification = protocol_section.get('identificationModule', {})
            status_module = protocol_section.get('statusModule', {})
            design_module = protocol_section.get('designModule', {})
            eligibility = protocol_section.get('eligibilityModule', {})
            contacts_locations = protocol_section.get('contactsLocationsModule', {})
            
            # Classify cancer type based on title and summary
            title = identification.get('briefTitle', '').lower()
            summary = protocol_section.get('descriptionModule', {}).get('briefSummary', '').lower()
            combined_text = f"{title} {summary}"
            
            cancer_type = self.classify_cancer_type(combined_text, search_term)
            
            # Extract locations
            locations = []
            if 'locations' in contacts_locations:
                for loc in contacts_locations['locations'][:5]:
                    location_info = {
                        'facility': loc.get('facility', ''),
                        'city': loc.get('city', ''),
                        'state': loc.get('state', ''),
                        'country': loc.get('country', 'United States'),
                        'status': loc.get('status', 'Unknown'),
                        'recruiting': loc.get('status', '') == 'RECRUITING'
                    }
                    locations.append(location_info)
            
            # Create searchable text
            brief_summary = protocol_section.get('descriptionModule', {}).get('briefSummary', '')
            eligibility_text = eligibility.get('eligibilityCriteria', '')
            
            searchable_text = f"""
            Title: {identification.get('briefTitle', '')} 
            Official Title: {identification.get('officialTitle', '')}
            Cancer Type: {cancer_type}
            Study Type: {design_module.get('studyType', '')}
            Phase: {design_module.get('phases', ['N/A'])[0] if design_module.get('phases') else 'N/A'}
            Summary: {brief_summary}
            Eligibility: {eligibility_text}
            """.strip()
            
            trial_data = {
                'nct_id': identification.get('nctId', ''),
                'title': identification.get('briefTitle', ''),
                'official_title': identification.get('officialTitle', ''),
                'cancer_type': cancer_type,
                'phase': design_module.get('phases', ['N/A'])[0] if design_module.get('phases') else 'N/A',
                'status': status_module.get('overallStatus', 'Unknown'),
                'recruitment_status': self.get_recruitment_status(status_module.get('overallStatus', 'Unknown')),
                'is_recruiting': status_module.get('overallStatus', '') == 'RECRUITING',
                'start_date': status_module.get('startDateStruct', {}).get('date', ''),
                'completion_date': status_module.get('primaryCompletionDateStruct', {}).get('date', ''),
                'enrollment': status_module.get('enrollmentInfo', {}).get('count', 0),
                'study_type': design_module.get('studyType', 'Interventional'),
                'primary_purpose': design_module.get('designInfo', {}).get('primaryPurpose', ''),
                'eligibility_criteria': eligibility_text[:500],
                'min_age': eligibility.get('minimumAge', ''),
                'max_age': eligibility.get('maximumAge', ''),
                'gender': eligibility.get('sex', 'All'),
                'locations_json': json.dumps(locations),
                'sponsor': protocol_section.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {}).get('name', ''),
                'brief_summary': brief_summary[:500],
                'searchable_text': searchable_text,
                'has_recruiting_locations': any(loc.get('recruiting', False) for loc in locations),
                'location_count': len(locations),
                'primary_location': f"{locations[0]['city']}, {locations[0]['state']}" if locations else 'Unknown',
                'search_term_found': search_term  # Track what search term found this
            }
            
            return trial_data
            
        except Exception as e:
            return None
    
    def classify_cancer_type(self, text: str, search_term: str) -> str:
        """Classify cancer type from text content"""
        text = text.lower()
        
        # Define cancer type patterns
        cancer_patterns = {
            'breast_cancer': ['breast', 'brca'],
            'lung_cancer': ['lung', 'nsclc', 'sclc', 'pulmonary'],
            'blood_cancer': ['leukemia', 'lymphoma', 'myeloma', 'aml', 'cml', 'all', 'cll'],
            'brain_cancer': ['brain', 'glioblastoma', 'glioma', 'meningioma'],
            'skin_cancer': ['melanoma', 'skin', 'basal cell', 'squamous cell'],
            'colorectal_cancer': ['colorectal', 'colon', 'rectal'],
            'prostate_cancer': ['prostate'],
            'pancreatic_cancer': ['pancreatic', 'pancreas'],
            'liver_cancer': ['liver', 'hepatocellular', 'hepatic'],
            'ovarian_cancer': ['ovarian', 'ovary'],
            'kidney_cancer': ['kidney', 'renal'],
            'bladder_cancer': ['bladder'],
            'stomach_cancer': ['stomach', 'gastric'],
            'cervical_cancer': ['cervical', 'cervix'],
            'thyroid_cancer': ['thyroid']
        }
        
        # Check for specific cancer type patterns
        for cancer_type, patterns in cancer_patterns.items():
            if any(pattern in text for pattern in patterns):
                return cancer_type
        
        # If no specific match, use search term to guess
        search_term = search_term.lower()
        for cancer_type, patterns in cancer_patterns.items():
            if any(pattern in search_term for pattern in patterns):
                return cancer_type
        
        # Default to general cancer
        return 'general_cancer'
    
    def get_recruitment_status(self, overall_status: str) -> str:
        """Convert overall status to recruitment status with emojis"""
        status_mapping = {
            'RECRUITING': '🟢 Actively Recruiting',
            'ACTIVE_NOT_RECRUITING': '🟡 Active, Not Recruiting',
            'COMPLETED': '🔴 Completed',
            'SUSPENDED': '🟠 Suspended',
            'TERMINATED': '🔴 Terminated',
            'WITHDRAWN': '🔴 Withdrawn',
            'ENROLLING_BY_INVITATION': '🟡 By Invitation Only'
        }
        return status_mapping.get(overall_status, '❓ Unknown')
    
    def save_enhanced_data(self, trials: List[Dict], filename: str = 'raw_clinical_trials.csv'):
        """Save enhanced trial data"""
        df = pd.DataFrame(trials)
        filepath = f'data/{filename}'
        df.to_csv(filepath, index=False)
        
        print(f"\n💾 Enhanced data saved to: {filepath}")
        print(f"📈 Total trials: {len(df)}")
        print(f"\n📊 Cancer type distribution:")
        print(df['cancer_type'].value_counts())
        print(f"\n🎯 Recruitment status distribution:")
        print(df['recruitment_status'].value_counts())
        print(f"\n📍 Recruiting trials: {df['is_recruiting'].sum()}")
        print(f"\n🎉 Ready for processing: Run 'python src/2_data_processing.py'")
        
        return filepath

def main():
    """Main enhanced collection function"""
    collector = EnhancedClinicalTrialsCollector()
    
    # Collect 500+ trials using comprehensive strategy
    trials = collector.fetch_trials_comprehensive(target_trials=500)
    
    # Save enhanced dataset
    collector.save_enhanced_data(trials)

if __name__ == "__main__":
    main()