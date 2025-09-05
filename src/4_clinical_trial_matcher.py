

"""
File 4: 4_clinical_trial_matcher.py
Purpose: LangGraph-powered Clinical Trial Matching System
Usage: python src/4_clinical_trial_matcher.py
Features: Patient intake, vector search, geographic filtering, recruitment status
"""

import os
import re
import json
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any, Optional, TypedDict
from dataclasses import dataclass
from langgraph.graph import StateGraph, END
import warnings
warnings.filterwarnings('ignore')

# State Management
class MatcherState(TypedDict):
    """State for the clinical trial matcher workflow"""
    # Input
    patient_query: str
    
    # Extracted patient info
    age: Optional[int]
    gender: Optional[str]
    cancer_type: Optional[str]
    cancer_stage: Optional[str]
    location_preferences: List[str]
    treatment_history: List[str]
    other_conditions: List[str]
    
    # Search parameters
    search_query: str
    location_filters: List[str]
    recruitment_filter: str  # "recruiting", "all", "not_recruiting"
    
    # Results
    vector_results: List[Dict[str, Any]]
    filtered_results: List[Dict[str, Any]]
    final_matches: List[Dict[str, Any]]
    
    # Status
    processing_status: str
    error_message: Optional[str]

@dataclass
class TrialMatch:
    """Structured trial match result"""
    nct_id: str
    title: str
    cancer_type: str
    phase: str
    recruitment_status: str
    is_recruiting: bool
    locations: List[str]
    nearby_locations: List[str]
    eligibility_match_score: float
    location_match_score: float
    overall_score: float
    age_compatible: bool
    gender_compatible: bool
    summary: str
    why_matched: List[str]

class ClinicalTrialMatcher:
    """Main clinical trial matching system"""
    
    def __init__(self, db_path: str = "data/chroma_db", processed_data_path: str = "data/processed_trials.csv"):
        """Initialize the matcher with vector DB and processed data"""
        self.db_path = db_path
        self.processed_data_path = processed_data_path
        
        # Load processed data for detailed filtering
        print("📁 Loading processed trial data...")
        if os.path.exists(processed_data_path):
            self.trials_df = pd.read_csv(processed_data_path)
            print(f"✅ Loaded {len(self.trials_df)} trials for filtering")
        else:
            print(f"⚠️ Processed data not found at {processed_data_path}")
            self.trials_df = pd.DataFrame()
        
        # Initialize ChromaDB
        print("🔧 Connecting to vector database...")
        self.client = chromadb.PersistentClient(path=db_path)
        try:
            self.collection = self.client.get_collection(name="clinical_trials")
            trial_count = self.collection.count()
            print(f"✅ Connected to vector DB with {trial_count} trials")
        except Exception as e:
            print(f"❌ Error connecting to vector DB: {e}")
            raise
        
        # Load embedding model
        print("🔧 Loading embedding model...")
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("✅ Embedding model ready")
        
        # US state abbreviations for location matching
        self.state_abbreviations = {
            'alabama': 'al', 'alaska': 'ak', 'arizona': 'az', 'arkansas': 'ar', 'california': 'ca',
            'colorado': 'co', 'connecticut': 'ct', 'delaware': 'de', 'florida': 'fl', 'georgia': 'ga',
            'hawaii': 'hi', 'idaho': 'id', 'illinois': 'il', 'indiana': 'in', 'iowa': 'ia',
            'kansas': 'ks', 'kentucky': 'ky', 'louisiana': 'la', 'maine': 'me', 'maryland': 'md',
            'massachusetts': 'ma', 'michigan': 'mi', 'minnesota': 'mn', 'mississippi': 'ms',
            'missouri': 'mo', 'montana': 'mt', 'nebraska': 'ne', 'nevada': 'nv', 'new hampshire': 'nh',
            'new jersey': 'nj', 'new mexico': 'nm', 'new york': 'ny', 'north carolina': 'nc',
            'north dakota': 'nd', 'ohio': 'oh', 'oklahoma': 'ok', 'oregon': 'or', 'pennsylvania': 'pa',
            'rhode island': 'ri', 'south carolina': 'sc', 'south dakota': 'sd', 'tennessee': 'tn',
            'texas': 'tx', 'utah': 'ut', 'vermont': 'vt', 'virginia': 'va', 'washington': 'wa',
            'west virginia': 'wv', 'wisconsin': 'wi', 'wyoming': 'wy'
        }
        
        # Create the workflow graph
        self.workflow = self.create_workflow()

    def create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(MatcherState)
        
        # Add nodes
        workflow.add_node("extract_patient_info", self.extract_patient_info)
        workflow.add_node("perform_vector_search", self.perform_vector_search)
        workflow.add_node("apply_filters", self.apply_filters)
        workflow.add_node("rank_and_score", self.rank_and_score)
        workflow.add_node("format_results", self.format_results)
        
        # Define the flow
        workflow.set_entry_point("extract_patient_info")
        workflow.add_edge("extract_patient_info", "perform_vector_search")
        workflow.add_edge("perform_vector_search", "apply_filters")
        workflow.add_edge("apply_filters", "rank_and_score")
        workflow.add_edge("rank_and_score", "format_results")
        workflow.add_edge("format_results", END)
        
        return workflow.compile()

    def extract_patient_info(self, state: MatcherState) -> MatcherState:
        """Extract structured information from patient query"""
        print("🔍 Extracting patient information...")
        
        query = state["patient_query"].lower()
        
        # Extract age
        age_match = re.search(r'(\d+)[-\s]?year[-\s]?old|age\s*(\d+)|(\d+)\s*years?\s*old', query)
        age = None
        if age_match:
            age = int(age_match.group(1) or age_match.group(2) or age_match.group(3))
        
        # Extract gender
        gender = None
        if any(word in query for word in ['woman', 'female', 'lady', 'she', 'her']):
            gender = 'Female'
        elif any(word in query for word in ['man', 'male', 'gentleman', 'he', 'him']):
            gender = 'Male'
        
        # Extract cancer type
        cancer_type = None
        cancer_keywords = {
            'breast': 'breast_cancer',
            'lung': 'lung_cancer',
            'blood': 'blood_cancer',
            'leukemia': 'blood_cancer',
            'lymphoma': 'blood_cancer',
            'brain': 'brain_cancer',
            'liver': 'liver_cancer',
            'pancreatic': 'pancreatic_cancer',
            'skin': 'skin_cancer',
            'melanoma': 'skin_cancer'
        }
        
        for keyword, cancer_type_value in cancer_keywords.items():
            if keyword in query:
                cancer_type = cancer_type_value
                break
        
        # Extract cancer stage
        cancer_stage = None
        stage_match = re.search(r'stage\s*([i1-4]+|[iv]+)', query)
        if stage_match:
            cancer_stage = stage_match.group(1).upper()
        
        # Extract location preferences
        location_preferences = []
        
        # Look for states
        for state_name, state_abbr in self.state_abbreviations.items():
            if state_name in query or f' {state_abbr} ' in f' {query} ':
                location_preferences.append(state_name.title())
        
        # Look for major cities
        major_cities = [
            'new york', 'los angeles', 'chicago', 'houston', 'phoenix', 'philadelphia',
            'san antonio', 'san diego', 'dallas', 'san jose', 'austin', 'jacksonville',
            'fort worth', 'columbus', 'charlotte', 'san francisco', 'indianapolis',
            'seattle', 'denver', 'washington', 'boston', 'el paso', 'detroit',
            'nashville', 'portland', 'memphis', 'oklahoma city', 'las vegas',
            'louisville', 'baltimore', 'milwaukee', 'albuquerque', 'tucson',
            'fresno', 'sacramento', 'mesa', 'kansas city', 'atlanta', 'long beach',
            'colorado springs', 'raleigh', 'miami', 'virginia beach', 'omaha',
            'oakland', 'minneapolis', 'tulsa', 'arlington', 'tampa'
        ]
        
        for city in major_cities:
            if city in query:
                location_preferences.append(city.title())
        
        # Extract treatment history
        treatment_history = []
        if any(word in query for word in ['previous', 'prior', 'already', 'had']):
            if 'chemotherapy' in query or 'chemo' in query:
                treatment_history.append('chemotherapy')
            if 'radiation' in query or 'radiotherapy' in query:
                treatment_history.append('radiation')
            if 'surgery' in query:
                treatment_history.append('surgery')
        
        # Create search query for vector search
        search_parts = []
        if cancer_type:
            search_parts.append(cancer_type.replace('_', ' '))
        if cancer_stage:
            search_parts.append(f"stage {cancer_stage}")
        if gender:
            search_parts.append(gender.lower())
        if treatment_history:
            search_parts.extend(treatment_history)
        
        # Add treatment-related keywords from query
        treatment_keywords = ['immunotherapy', 'targeted therapy', 'clinical trial', 'treatment', 'therapy']
        for keyword in treatment_keywords:
            if keyword in query:
                search_parts.append(keyword)
        
        search_query = ' '.join(search_parts) if search_parts else state["patient_query"]
        
        # Determine recruitment filter preference
        recruitment_filter = "recruiting"  # Default to actively recruiting
        if any(phrase in query for phrase in ['any status', 'all trials', 'completed trials']):
            recruitment_filter = "all"
        
        # Update state
        state.update({
            "age": age,
            "gender": gender,
            "cancer_type": cancer_type,
            "cancer_stage": cancer_stage,
            "location_preferences": location_preferences,
            "treatment_history": treatment_history,
            "other_conditions": [],
            "search_query": search_query,
            "location_filters": location_preferences,
            "recruitment_filter": recruitment_filter,
            "processing_status": "patient_info_extracted"
        })
        
        print(f"✅ Extracted: Age={age}, Gender={gender}, Cancer={cancer_type}, Locations={location_preferences}")
        return state

    def perform_vector_search(self, state: MatcherState) -> MatcherState:
        """Perform semantic search using vector embeddings"""
        print(f"🔍 Performing vector search for: '{state['search_query']}'")
        
        try:
            # Perform vector search
            results = self.collection.query(
                query_texts=[state["search_query"]],
                n_results=50,  # Get more results for filtering
                include=['metadatas', 'documents', 'distances']
            )
            
            vector_results = []
            if results['ids'][0]:
                for i, (id_, metadata, document, distance) in enumerate(zip(
                    results['ids'][0],
                    results['metadatas'][0],
                    results['documents'][0],
                    results['distances'][0]
                )):
                    vector_results.append({
                        'id': id_,
                        'metadata': metadata,
                        'document': document,
                        'distance': distance,
                        'rank': i + 1
                    })
            
            state.update({
                "vector_results": vector_results,
                "processing_status": "vector_search_completed"
            })
            
            print(f"✅ Found {len(vector_results)} vector search results")
            
        except Exception as e:
            print(f"❌ Vector search error: {e}")
            state.update({
                "vector_results": [],
                "error_message": f"Vector search failed: {e}",
                "processing_status": "error"
            })
        
        return state

    def apply_filters(self, state: MatcherState) -> MatcherState:
        """Apply location, recruitment status, and eligibility filters"""
        print("🎯 Applying filters...")
        
        filtered_results = []
        
        for result in state["vector_results"]:
            metadata = result['metadata']
            
            # Recruitment status filter
            if state["recruitment_filter"] == "recruiting":
                recruitment_status = metadata.get('recruitment_status', '').lower()
                is_recruiting = metadata.get('is_recruiting', False)
                if not (is_recruiting or 'recruiting' in recruitment_status):
                    continue
            
            # Age filter
            if state["age"]:
                age_range = metadata.get('age_range', '')
                if age_range and not self.is_age_compatible(state["age"], age_range):
                    continue
            
            # Gender filter
            if state["gender"]:
                trial_gender = metadata.get('gender', 'ALL').upper()
                if trial_gender not in ['ALL', 'BOTH'] and trial_gender != state["gender"].upper():
                    continue
            
            # Location filter
            location_match_score = 0.0
            nearby_locations = []
            
            if state["location_filters"]:
                location_match_score, nearby_locations = self.calculate_location_match(
                    state["location_filters"], 
                    metadata, 
                    result['id']
                )
                
                # If location is specified but no match found, skip
                if location_match_score == 0.0:
                    continue
            
            # Add location info to result
            result['location_match_score'] = location_match_score
            result['nearby_locations'] = nearby_locations
            
            filtered_results.append(result)
        
        state.update({
            "filtered_results": filtered_results,
            "processing_status": "filters_applied"
        })
        
        print(f"✅ {len(filtered_results)} trials passed filters")
        return state

    def is_age_compatible(self, patient_age: int, age_range: str) -> bool:
        """Check if patient age is compatible with trial age requirements"""
        if not age_range or age_range == '':
            return True
        
        age_range = age_range.lower()
        
        # Handle "18+" format
        if '+' in age_range:
            min_age_match = re.search(r'(\d+)\+', age_range)
            if min_age_match:
                min_age = int(min_age_match.group(1))
                return patient_age >= min_age
        
        # Handle "18-65" format
        range_match = re.search(r'(\d+)\s*[-to]\s*(\d+)', age_range)
        if range_match:
            min_age = int(range_match.group(1))
            max_age = int(range_match.group(2))
            return min_age <= patient_age <= max_age
        
        # Handle single age
        age_match = re.search(r'(\d+)', age_range)
        if age_match:
            min_age = int(age_match.group(1))
            return patient_age >= min_age
        
        return True

    def calculate_location_match(self, patient_locations: List[str], metadata: Dict, trial_id: str) -> tuple:
        """Calculate location match score and find nearby locations"""
        location_score = 0.0
        nearby_locations = []
        
        # Get trial location data
        primary_location = metadata.get('primary_location', '')
        
        # Try to get detailed location data from processed trials
        if not self.trials_df.empty:
            trial_nct_id = metadata.get('nct_id', '')
            trial_row = self.trials_df[self.trials_df['nct_id'] == trial_nct_id]
            
            if not trial_row.empty:
                trial_data = trial_row.iloc[0]
                
                # Check states
                states = str(trial_data.get('states', '')).split(',') if pd.notna(trial_data.get('states')) else []
                cities = str(trial_data.get('cities', '')).split(',') if pd.notna(trial_data.get('cities')) else []
                
                # Clean location data
                states = [s.strip() for s in states if s.strip()]
                cities = [c.strip() for c in cities if c.strip()]
                
                # Check for matches
                for patient_location in patient_locations:
                    patient_location_lower = patient_location.lower()
                    
                    # Direct state match
                    for state in states:
                        if (state.lower() == patient_location_lower or 
                            self.state_abbreviations.get(patient_location_lower) == state.lower()):
                            location_score = max(location_score, 1.0)
                            nearby_locations.append(f"{state} (State Match)")
                    
                    # Direct city match
                    for city in cities:
                        if city.lower() == patient_location_lower:
                            location_score = max(location_score, 1.0)
                            nearby_locations.append(f"{city} (City Match)")
                    
                    # Partial matches in primary location
                    if primary_location:
                        if patient_location_lower in primary_location.lower():
                            location_score = max(location_score, 0.8)
                            nearby_locations.append(f"{primary_location} (Partial Match)")
        
        # Fallback: check primary location only
        if location_score == 0.0 and primary_location:
            for patient_location in patient_locations:
                if patient_location.lower() in primary_location.lower():
                    location_score = 0.6
                    nearby_locations.append(f"{primary_location} (Location Match)")
                    break
        
        # Remove duplicates
        nearby_locations = list(set(nearby_locations))
        
        return location_score, nearby_locations

    def rank_and_score(self, state: MatcherState) -> MatcherState:
        """Rank and score the filtered results"""
        print("🏆 Ranking and scoring results...")
        
        scored_results = []
        
        for result in state["filtered_results"]:
            metadata = result['metadata']
            
            # Calculate eligibility match score
            eligibility_score = 1.0 - min(result['distance'] / 2.0, 1.0)  # Convert distance to similarity
            
            # Location score (already calculated)
            location_score = result.get('location_match_score', 0.0)
            
            # Recruitment urgency score
            recruitment_status = metadata.get('recruitment_status', '').lower()
            urgency_score = 0.0
            if 'actively recruiting' in recruitment_status:
                urgency_score = 1.0
            elif 'recruiting' in recruitment_status:
                urgency_score = 0.8
            elif 'not yet recruiting' in recruitment_status:
                urgency_score = 0.6
            elif 'active' in recruitment_status:
                urgency_score = 0.4
            
            # Trial quality score (from metadata)
            quality_score = metadata.get('trial_score', 0.0) / 10.0  # Normalize to 0-1
            
            # Calculate overall score
            weights = {
                'eligibility': 0.4,
                'location': 0.3,
                'urgency': 0.2,
                'quality': 0.1
            }
            
            overall_score = (
                weights['eligibility'] * eligibility_score +
                weights['location'] * location_score +
                weights['urgency'] * urgency_score +
                weights['quality'] * quality_score
            )
            
            # Create structured result
            trial_match = {
                'nct_id': metadata.get('nct_id', ''),
                'title': self.get_trial_title(metadata.get('nct_id', '')),
                'cancer_type': metadata.get('cancer_type', ''),
                'phase': metadata.get('phase', ''),
                'recruitment_status': metadata.get('recruitment_status', ''),
                'is_recruiting': metadata.get('is_recruiting', False),
                'locations': result.get('nearby_locations', []),
                'eligibility_match_score': round(eligibility_score, 3),
                'location_match_score': round(location_score, 3),
                'urgency_score': round(urgency_score, 3),
                'quality_score': round(quality_score, 3),
                'overall_score': round(overall_score, 3),
                'age_compatible': True,  # Already filtered
                'gender_compatible': True,  # Already filtered
                'summary': result['document'][:200] + "..." if len(result['document']) > 200 else result['document'],
                'why_matched': self.generate_match_reasons(state, result, eligibility_score, location_score),
                'distance': result['distance'],
                'rank': result['rank']
            }
            
            scored_results.append(trial_match)
        
        # Sort by overall score
        scored_results.sort(key=lambda x: x['overall_score'], reverse=True)
        
        state.update({
            "final_matches": scored_results,
            "processing_status": "scoring_completed"
        })
        
        print(f"✅ Ranked {len(scored_results)} trial matches")
        return state

    def get_trial_title(self, nct_id: str) -> str:
        """Get trial title from processed data"""
        if self.trials_df.empty or not nct_id:
            return "Clinical Trial"
        
        trial_row = self.trials_df[self.trials_df['nct_id'] == nct_id]
        if not trial_row.empty:
            title = trial_row.iloc[0].get('title', 'Clinical Trial')
            return str(title)[:100]  # Limit length
        
        return "Clinical Trial"

    def generate_match_reasons(self, state: MatcherState, result: Dict, eligibility_score: float, location_score: float) -> List[str]:
        """Generate reasons why this trial matched"""
        reasons = []
        
        if eligibility_score > 0.7:
            reasons.append("High relevance to your medical condition")
        
        if location_score > 0.8:
            reasons.append("Available in your preferred location")
        elif location_score > 0.0:
            reasons.append("Available in nearby locations")
        
        metadata = result['metadata']
        if 'actively recruiting' in metadata.get('recruitment_status', '').lower():
            reasons.append("Currently actively recruiting patients")
        elif 'recruiting' in metadata.get('recruitment_status', '').lower():
            reasons.append("Currently recruiting patients")
        
        cancer_type = metadata.get('cancer_type', '')
        if state["cancer_type"] and cancer_type:
            if state["cancer_type"].replace('_', ' ') in cancer_type.replace('_', ' '):
                reasons.append(f"Specifically targets {cancer_type.replace('_', ' ')}")
        
        phase = metadata.get('phase', '')
        if phase and phase not in ['UNKNOWN', 'Not Applicable']:
            reasons.append(f"Phase {phase} clinical trial")
        
        if not reasons:
            reasons.append("Matches your search criteria")
        
        return reasons

    def format_results(self, state: MatcherState) -> MatcherState:
        """Format the final results for presentation"""
        print("📋 Formatting results...")
        
        state.update({
            "processing_status": "completed"
        })
        
        return state

    def search_trials(self, patient_query: str) -> Dict[str, Any]:
        """Main entry point for searching trials"""
        print(f"\n🚀 Starting clinical trial search...")
        print(f"📝 Patient query: '{patient_query}'")
        
        # Initialize state
        initial_state = MatcherState(
            patient_query=patient_query,
            age=None,
            gender=None,
            cancer_type=None,
            cancer_stage=None,
            location_preferences=[],
            treatment_history=[],
            other_conditions=[],
            search_query="",
            location_filters=[],
            recruitment_filter="recruiting",
            vector_results=[],
            filtered_results=[],
            final_matches=[],
            processing_status="initialized",
            error_message=None
        )
        
        # Run the workflow
        try:
            final_state = self.workflow.invoke(initial_state)
            
            return {
                'success': True,
                'patient_info': {
                    'age': final_state.get('age'),
                    'gender': final_state.get('gender'),
                    'cancer_type': final_state.get('cancer_type'),
                    'cancer_stage': final_state.get('cancer_stage'),
                    'location_preferences': final_state.get('location_preferences', []),
                    'treatment_history': final_state.get('treatment_history', [])
                },
                'search_summary': {
                    'search_query': final_state.get('search_query'),
                    'total_vector_results': len(final_state.get('vector_results', [])),
                    'total_filtered_results': len(final_state.get('filtered_results', [])),
                    'final_matches': len(final_state.get('final_matches', []))
                },
                'matches': final_state.get('final_matches', []),
                'status': final_state.get('processing_status'),
                'error': final_state.get('error_message')
            }
            
        except Exception as e:
            print(f"❌ Workflow error: {e}")
            return {
                'success': False,
                'error': str(e),
                'matches': [],
                'status': 'error'
            }

def print_results(results: Dict[str, Any]):
    """Pretty print the search results"""
    if not results['success']:
        print(f"❌ Search failed: {results.get('error', 'Unknown error')}")
        return
    
    print(f"\n{'='*80}")
    print(f"🎯 CLINICAL TRIAL SEARCH RESULTS")
    print(f"{'='*80}")
    
    # Patient info
    patient_info = results['patient_info']
    print(f"\n👤 PATIENT PROFILE:")
    if patient_info['age']:
        print(f"   Age: {patient_info['age']} years old")
    if patient_info['gender']:
        print(f"   Gender: {patient_info['gender']}")
    if patient_info['cancer_type']:
        print(f"   Cancer Type: {patient_info['cancer_type'].replace('_', ' ').title()}")
    if patient_info['cancer_stage']:
        print(f"   Stage: {patient_info['cancer_stage']}")
    if patient_info['location_preferences']:
        print(f"   Preferred Locations: {', '.join(patient_info['location_preferences'])}")
    if patient_info['treatment_history']:
        print(f"   Treatment History: {', '.join(patient_info['treatment_history'])}")
    
    # Search summary
    summary = results['search_summary']
    print(f"\n📊 SEARCH SUMMARY:")
    print(f"   Search Query: '{summary['search_query']}'")
    print(f"   Vector Results: {summary['total_vector_results']}")
    print(f"   After Filtering: {summary['total_filtered_results']}")
    print(f"   Final Matches: {summary['final_matches']}")
    
    # Matches
    matches = results['matches']
    if not matches:
        print(f"\n❌ No matching trials found.")
        print(f"💡 Try expanding your search criteria or location preferences.")
        return
    
    print(f"\n🏆 TOP CLINICAL TRIAL MATCHES:")
    print(f"{'─'*80}")
    
    for i, match in enumerate(matches[:10], 1):  # Show top 10
        # Status emoji
        status = match['recruitment_status'].lower()
        if 'actively recruiting' in status:
            status_emoji = "🟢"
        elif 'recruiting' in status:
            status_emoji = "🟡"
        else:
            status_emoji = "🔴"
        
        print(f"\n{i}. {status_emoji} {match['title']}")
        print(f"   📋 NCT ID: {match['nct_id']}")
        print(f"   🎯 Cancer Type: {match['cancer_type'].replace('_', ' ').title()}")
        print(f"   🔬 Phase: {match['phase']}")
        print(f"   📊 Status: {match['recruitment_status']}")
        
        if match['locations']:
            print(f"   📍 Locations: {', '.join(match['locations'])}")
        
        print(f"   ⭐ Overall Score: {match['overall_score']:.3f}")
        print(f"      • Eligibility: {match['eligibility_match_score']:.3f}")
        print(f"      • Location: {match['location_match_score']:.3f}")
        print(f"      • Urgency: {match['urgency_score']:.3f}")
        
        if match['why_matched']:
            print(f"   ✅ Why it matches:")
            for reason in match['why_matched']:
                print(f"      • {reason}")
        
        if i < len(matches):  # Don't print separator after last item
            print(f"   {'-'*40}")
    
    print(f"\n💡 NEXT STEPS:")
    print(f"   1. Review the trial details on ClinicalTrials.gov")
    print(f"   2. Discuss options with your healthcare provider")
    print(f"   3. Contact trial coordinators for eligibility screening")
    print(f"   4. Consider geographic preferences and travel logistics")

def main():
    """Main function to run the clinical trial matcher"""
    print("🏥 Clinical Trial Matcher - LangGraph Powered")
    print("=" * 60)
    
    # Initialize the matcher
    try:
        matcher = ClinicalTrialMatcher()
    except Exception as e:
        print(f"❌ Failed to initialize matcher: {e}")
        print("💡 Make sure you have run the previous steps:")
        print("   1. python src/2_data_processing.py")
        print("   2. python src/3_setup_vectordb.py")
        return
    
    # Example searches
    example_queries = [
        "45-year-old woman with stage II breast cancer in California looking for treatment options",
        "30-year-old man with blood cancer in New York, previous chemotherapy",
        "60-year-old female with lung cancer in Texas, actively recruiting trials",
        "brain cancer patient in Illinois, any phase trials",
        "pancreatic cancer treatment options in Florida"
    ]
    
    print("\n🔍 EXAMPLE PATIENT QUERIES:")
    for i, query in enumerate(example_queries, 1):
        print(f"   {i}. {query}")
    
    # Interactive mode
    print(f"\n{'='*60}")
    print("💬 INTERACTIVE MODE")
    print("Enter a patient description to find matching clinical trials.")
    print("Type 'quit' to exit, 'example X' to run example X, or 'help' for tips.")
    print(f"{'='*60}")
    
    while True:
        try:
            user_input = input("\n🩺 Patient query: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("👋 Thank you for using Clinical Trial Matcher!")
                break
            
            if user_input.lower() == 'help':
                print("\n💡 SEARCH TIPS:")
                print("   • Include age, gender, and cancer type")
                print("   • Mention your location (city, state)")
                print("   • Specify treatment history if relevant")
                print("   • Examples:")
                print("     - '55-year-old woman with breast cancer in Boston'")
                print("     - 'lung cancer patient in California, previous surgery'")
                print("     - 'blood cancer treatment options in New York'")
                continue
            
            if user_input.lower().startswith('example'):
                try:
                    example_num = int(user_input.split()[-1]) - 1
                    if 0 <= example_num < len(example_queries):
                        user_input = example_queries[example_num]
                        print(f"🔍 Running example: {user_input}")
                    else:
                        print(f"❌ Invalid example number. Choose 1-{len(example_queries)}")
                        continue
                except (ValueError, IndexError):
                    print(f"❌ Invalid format. Use 'example 1' to 'example {len(example_queries)}'")
                    continue
            
            # Perform the search
            print(f"\n⏳ Searching clinical trials...")
            results = matcher.search_trials(user_input)
            
            # Display results
            print_results(results)
            
        except KeyboardInterrupt:
            print(f"\n\n👋 Search interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error during search: {e}")
            print("💡 Please try again with a different query.")

def batch_demo():
    """Run a batch demonstration of the matcher"""
    print("🚀 BATCH DEMONSTRATION MODE")
    print("=" * 60)
    
    # Initialize the matcher
    try:
        matcher = ClinicalTrialMatcher()
    except Exception as e:
        print(f"❌ Failed to initialize matcher: {e}")
        return
    
    # Demo queries
    demo_queries = [
        "45-year-old woman with breast cancer in California",
        "30-year-old man with blood cancer in New York",
        "60-year-old female with lung cancer in Texas"
    ]
    
    for i, query in enumerate(demo_queries, 1):
        print(f"\n{'='*80}")
        print(f"🔍 DEMO SEARCH {i}/{len(demo_queries)}")
        print(f"{'='*80}")
        
        results = matcher.search_trials(query)
        print_results(results)
        
        if i < len(demo_queries):
            input(f"\n⏸️  Press Enter to continue to next demo...")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        batch_demo()
    else:
        main()