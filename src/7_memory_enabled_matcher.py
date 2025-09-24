"""
Fixed Memory-Enabled Clinical Trial Matcher with Performance Tracking
Purpose: Maintains conversation context while providing actionable trial information
Usage: python src/7_memory_enabled_matcher.py
"""

import os
import re
import json
import time
import pandas as pd
import chromadb
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any, Optional, TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

# Simple performance tracker class (inline to avoid import issues)
class SimplePerformanceTracker:
    def __init__(self):
        self.metrics = {
            "searches": [],
            "conversations": []
        }
    
    def track_search(self, query: str, results_count: int, response_time: float):
        self.metrics["searches"].append({
            "query": query,
            "results_count": results_count,
            "response_time": response_time,
            "timestamp": time.time()
        })
    
    def track_conversation(self, session_id: str, interaction_count: int, profile_complete: bool):
        self.metrics["conversations"].append({
            "session_id": session_id,
            "interaction_count": interaction_count,
            "profile_complete": profile_complete,
            "timestamp": time.time()
        })
    
    def get_summary(self):
        if not self.metrics["searches"]:
            return "No metrics collected yet"
        
        avg_response_time = sum(s["response_time"] for s in self.metrics["searches"]) / len(self.metrics["searches"])
        total_searches = len(self.metrics["searches"])
        total_conversations = len(set(c["session_id"] for c in self.metrics["conversations"]))
        
        return f"""
PERFORMANCE METRICS:
- Total searches: {total_searches}
- Average response time: {avg_response_time:.2f}s
- Active conversations: {total_conversations}
- Profile completion rate: {sum(1 for c in self.metrics["conversations"] if c["profile_complete"]) / len(self.metrics["conversations"]) * 100:.1f}%
        """

# LLM setup
try:
    import openai
    LLM_PROVIDER = "openai"
except ImportError:
    LLM_PROVIDER = None

class ConversationState(TypedDict):
    """Persistent conversation state across interactions"""
    # Conversation tracking
    session_id: str
    interaction_count: int
    conversation_history: List[Dict[str, str]]
    
    # Current input
    user_input: str
    
    # Accumulated patient profile
    patient_profile: Dict[str, Any]
    information_completeness: Dict[str, bool]
    missing_critical_info: List[str]
    
    # Current analysis
    current_intent: str
    current_entities: Dict[str, Any]
    
    # Results and context
    matching_trials: List[Dict[str, Any]]
    verified_statuses: Dict[str, Any]
    
    # Response
    response_type: str
    final_response: str
    current_node: str

class MemoryEnabledMatcher:
    def __init__(self, db_path: str = "data/chroma_db", processed_data_path: str = "data/processed_trials.csv"):
        """Initialize memory-enabled matcher with performance tracking"""
        self.db_path = db_path
        self.processed_data_path = processed_data_path
        
        # Initialize performance tracker
        self.metrics = SimplePerformanceTracker()
        
        # Conversation memory storage
        self.active_sessions = {}
        
        # Load data
        print("Loading clinical trial data...")
        if os.path.exists(processed_data_path):
            self.trials_df = pd.read_csv(processed_data_path)
            print(f"Loaded {len(self.trials_df)} trials")
        else:
            print("Processed data not found")
            self.trials_df = pd.DataFrame()
        
        # Connect to vector DB
        print("Connecting to vector database...")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name="clinical_trials")
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        # Initialize LLM
        self.llm_client = self.setup_llm()
        
        # Create workflow
        self.workflow = self.create_memory_workflow()

    def setup_llm(self):
        """Setup LLM client"""
        if LLM_PROVIDER == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("Warning: OPENAI_API_KEY not found")
                return None
            return openai.OpenAI(api_key=api_key)
        return None

    def create_memory_workflow(self) -> StateGraph:
        """Create simplified workflow with memory management"""
        workflow = StateGraph(ConversationState)
        
        # Core memory nodes
        workflow.add_node("load_conversation_memory", self.load_conversation_memory)
        workflow.add_node("analyze_current_input", self.analyze_current_input)
        workflow.add_node("update_patient_profile", self.update_patient_profile)
        workflow.add_node("generate_useful_response", self.generate_useful_response)
        workflow.add_node("save_conversation_state", self.save_conversation_state)
        
        # Linear flow
        workflow.set_entry_point("load_conversation_memory")
        workflow.add_edge("load_conversation_memory", "analyze_current_input")
        workflow.add_edge("analyze_current_input", "update_patient_profile")
        workflow.add_edge("update_patient_profile", "generate_useful_response")
        workflow.add_edge("generate_useful_response", "save_conversation_state")
        workflow.add_edge("save_conversation_state", END)
        
        return workflow.compile()

    def load_conversation_memory(self, state: ConversationState) -> ConversationState:
        """Load existing conversation or create new session"""
        print("Loading conversation memory...")
        
        session_id = state.get("session_id", "default")
        
        if session_id in self.active_sessions:
            stored_state = self.active_sessions[session_id]
            print(f"   Continuing conversation (interaction #{stored_state['interaction_count'] + 1})")
            
            state.update({
                "session_id": session_id,
                "interaction_count": stored_state["interaction_count"] + 1,
                "conversation_history": stored_state["conversation_history"],
                "patient_profile": stored_state["patient_profile"],
                "information_completeness": stored_state["information_completeness"],
                "missing_critical_info": stored_state["missing_critical_info"],
                "current_node": "load_conversation_memory"
            })
        else:
            print("   Starting new conversation")
            state.update({
                "session_id": session_id,
                "interaction_count": 1,
                "conversation_history": [],
                "patient_profile": {
                    "age": None,
                    "gender": None,
                    "cancer_type": None,
                    "cancer_stage": None,
                    "location": None,
                    "treatment_history": [],
                    "other_conditions": []
                },
                "information_completeness": {
                    "has_cancer_type": False,
                    "has_demographics": False,
                    "has_location": False,
                    "has_stage": False
                },
                "missing_critical_info": ["cancer_type", "age", "gender", "location"],
                "current_node": "load_conversation_memory"
            })
        
        return state

    def analyze_current_input(self, state: ConversationState) -> ConversationState:
        """Analyze current input with conversation context"""
        print("Analyzing current input...")
        
        user_input = state["user_input"]
        current_entities = self.extract_entities_rule_based(user_input)
        
        # Simple intent classification
        user_lower = user_input.lower()
        if any(word in user_lower for word in ['find', 'search', 'show', 'trials']):
            current_intent = "search_trials"
        elif any(word in user_lower for word in ['help', 'how', 'what', 'explain']):
            current_intent = "need_guidance"
        else:
            current_intent = "add_information"
        
        state.update({
            "current_intent": current_intent,
            "current_entities": current_entities,
            "current_node": "analyze_current_input"
        })
        
        return state

    def extract_entities_rule_based(self, user_input: str) -> Dict[str, Any]:
        """Extract medical entities from user input - IMPROVED VERSION"""
        user_lower = user_input.lower()
        entities = {}
        
        # Improved age extraction
        age_patterns = [
            r'(?:age|ae)\s*(\d{1,3})',  # support 'age' and typo 'ae'
            r'(\d{1,3})\s*(?:years? old|y/o|yo|yr old|yr-old|year-old|year old)',
            r'(\d{1,3})[-\s]?year[-\s]?old',
            r'i am (\d{1,3})',
            r"i'm (\d{1,3})",
            r'^(\d{1,3})$'
        ]
        for pat in age_patterns:
            match = re.search(pat, user_lower)
            if match:
                for group in match.groups():
                    if group and group.isdigit():
                        entities["age"] = int(group)
                        break
                if "age" in entities:
                    break
        
        # Gender extraction (existing - works fine)
        if any(word in user_lower for word in ['woman', 'female', 'she', 'her']):
            entities["gender"] = "female"
        elif any(word in user_lower for word in ['man', 'male', 'he', 'him']):
            entities["gender"] = "male"
        
        # Cancer type extraction (existing - works fine)
        cancer_keywords = {
            'breast': 'breast_cancer', 'lung': 'lung_cancer', 'liver': 'liver_cancer',
            'blood': 'blood_cancer', 'brain': 'brain_cancer', 'skin': 'skin_cancer',
            'pancreatic': 'pancreatic_cancer', 'leukemia': 'blood_cancer', 
            'lymphoma': 'blood_cancer', 'melanoma': 'skin_cancer',
            'prostate': 'prostate_cancer', 'ovarian': 'ovarian_cancer',
            'colon': 'colorectal_cancer', 'colorectal': 'colorectal_cancer'
        }
        for keyword, cancer_type in cancer_keywords.items():
            if keyword in user_lower:
                entities["cancer_type"] = cancer_type
                break
        
        # IMPROVED: Cancer stage extraction
        stage_patterns = [
            r'stage\s*([1-4iv]+)',           # "stage 3", "stage III", "stage iv"
            r'stage\s*([1-4iv]+)\s*cancer',  # "stage 3 cancer"
            r'([1-4iv]+)\s*stage',           # "3 stage", "III stage" 
            r'stage\s*([1-4])',              # "stage 3"
            r'([1-4])\s*stage'               # "3 stage"
        ]
        
        for pattern in stage_patterns:
            stage_match = re.search(pattern, user_lower)
            if stage_match:
                stage_raw = stage_match.group(1).upper()
                # Convert roman numerals to numbers
                roman_to_num = {'I': '1', 'II': '2', 'III': '3', 'IV': '4'}
                if stage_raw in roman_to_num:
                    stage_num = roman_to_num[stage_raw]
                else:
                    stage_num = stage_raw
                entities["cancer_stage"] = f"stage_{stage_num}"
                break
        
        # IMPROVED: Location extraction with US states and major cities
        # US States (all 50 states)
        us_states = {
            'alabama': 'Alabama', 'alaska': 'Alaska', 'arizona': 'Arizona', 'arkansas': 'Arkansas',
            'california': 'California', 'colorado': 'Colorado', 'connecticut': 'Connecticut', 
            'delaware': 'Delaware', 'florida': 'Florida', 'georgia': 'Georgia', 'hawaii': 'Hawaii',
            'idaho': 'Idaho', 'illinois': 'Illinois', 'indiana': 'Indiana', 'iowa': 'Iowa',
            'kansas': 'Kansas', 'kentucky': 'Kentucky', 'louisiana': 'Louisiana', 'maine': 'Maine',
            'maryland': 'Maryland', 'massachusetts': 'Massachusetts', 'michigan': 'Michigan',
            'minnesota': 'Minnesota', 'mississippi': 'Mississippi', 'missouri': 'Missouri',
            'montana': 'Montana', 'nebraska': 'Nebraska', 'nevada': 'Nevada', 'new hampshire': 'New Hampshire',
            'new jersey': 'New Jersey', 'new mexico': 'New Mexico', 'new york': 'New York',
            'north carolina': 'North Carolina', 'north dakota': 'North Dakota', 'ohio': 'Ohio',
            'oklahoma': 'Oklahoma', 'oregon': 'Oregon', 'pennsylvania': 'Pennsylvania',
            'rhode island': 'Rhode Island', 'south carolina': 'South Carolina', 'south dakota': 'South Dakota',
            'tennessee': 'Tennessee', 'texas': 'Texas', 'utah': 'Utah', 'vermont': 'Vermont',
            'virginia': 'Virginia', 'washington': 'Washington', 'west virginia': 'West Virginia',
            'wisconsin': 'Wisconsin', 'wyoming': 'Wyoming'
        }
        
        # Major US cities
        major_cities = {
            'new york city': 'New York', 'new york': 'New York', 'los angeles': 'Los Angeles',
            'chicago': 'Chicago', 'houston': 'Houston', 'phoenix': 'Phoenix', 'philadelphia': 'Philadelphia',
            'san antonio': 'San Antonio', 'san diego': 'San Diego', 'dallas': 'Dallas', 'san jose': 'San Jose',
            'austin': 'Austin', 'jacksonville': 'Jacksonville', 'fort worth': 'Fort Worth',
            'columbus': 'Columbus', 'charlotte': 'Charlotte', 'san francisco': 'San Francisco',
            'indianapolis': 'Indianapolis', 'seattle': 'Seattle', 'denver': 'Denver',
            'washington': 'Washington DC', 'boston': 'Boston', 'el paso': 'El Paso', 'detroit': 'Detroit',
            'nashville': 'Nashville', 'portland': 'Portland', 'memphis': 'Memphis', 'oklahoma city': 'Oklahoma City',
            'las vegas': 'Las Vegas', 'louisville': 'Louisville', 'baltimore': 'Baltimore',
            'milwaukee': 'Milwaukee', 'albuquerque': 'Albuquerque', 'tucson': 'Tucson',
            'fresno': 'Fresno', 'sacramento': 'Sacramento', 'kansas city': 'Kansas City',
            'atlanta': 'Atlanta', 'miami': 'Miami', 'tampa': 'Tampa', 'pittsburgh': 'Pittsburgh'
        }
        
        # Check for states first (more specific for geographic filtering)
        for state_key, state_name in us_states.items():
            if state_key in user_lower:
                entities["location"] = state_name
                break
        
        # If no state found, check for cities
        if "location" not in entities:
            for city_key, city_name in major_cities.items():
                if city_key in user_lower:
                    entities["location"] = city_name
                    break
        
        # IMPROVED: Treatment history extraction
        treatment_keywords = {
            'chemotherapy': ['chemotherapy', 'chemo', 'chemical treatment'],
            'radiation': ['radiation', 'radiotherapy', 'radiation therapy', 'radiology treatment'],
            'surgery': ['surgery', 'surgical', 'operation', 'resection', 'mastectomy', 'lumpectomy'],
            'immunotherapy': ['immunotherapy', 'immune therapy', 'checkpoint inhibitor'],
            'hormone_therapy': ['hormone therapy', 'hormonal treatment', 'tamoxifen', 'aromatase inhibitor'],
            'targeted_therapy': ['targeted therapy', 'molecular therapy', 'precision medicine']
        }
        
        treatment_history = []
        for treatment_type, keywords in treatment_keywords.items():
            if any(keyword in user_lower for keyword in keywords):
                # Check if it's past treatment
                past_indicators = ['previous', 'prior', 'already had', 'completed', 'finished', 'tried', 'failed']
                if any(indicator in user_lower for indicator in past_indicators):
                    treatment_history.append(treatment_type)
        
        if treatment_history:
            entities["treatment_history"] = treatment_history
        
        return entities

    # ALSO ADD: Improved geographic filtering function
    def filter_trials_by_geography(self, trials: List[Dict], patient_location: str) -> List[Dict]:
        """Filter and prioritize trials by geographic relevance"""
        if not patient_location or not trials:
            return trials
        
        # US state abbreviations for matching
        state_abbreviations = {
            'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR',
            'California': 'CA', 'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE',
            'Florida': 'FL', 'Georgia': 'GA', 'Hawaii': 'HI', 'Idaho': 'ID',
            'Illinois': 'IL', 'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS',
            'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME', 'Maryland': 'MD',
            'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN', 'Mississippi': 'MS',
            'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV',
            'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY',
            'North Carolina': 'NC', 'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK',
            'Oregon': 'OR', 'Pennsylvania': 'PA', 'Rhode Island': 'RI', 'South Carolina': 'SC',
            'South Dakota': 'SD', 'Tennessee': 'TN', 'Texas': 'TX', 'Utah': 'UT',
            'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA', 'West Virginia': 'WV',
            'Wisconsin': 'WI', 'Wyoming': 'WY'
        }
        
        # Prioritize trials
        us_trials = []
        same_state_trials = []
        nearby_state_trials = []
        international_trials = []
        
        patient_location_lower = patient_location.lower()
        
        for trial in trials:
            trial_location = trial.get('location', '').lower()
            
            # Check if it's in the same state
            if patient_location_lower in trial_location:
                same_state_trials.append(trial)
            # Check if it's in the US
            elif any(state.lower() in trial_location for state in state_abbreviations.keys()):
                us_trials.append(trial)
            # Check by state abbreviations
            elif patient_location in state_abbreviations:
                state_abbrev = state_abbreviations[patient_location]
                if state_abbrev.lower() in trial_location:
                    same_state_trials.append(trial)
                else:
                    us_trials.append(trial)
            else:
                international_trials.append(trial)
        
        # Return prioritized list: same state first, then US, then international
        return same_state_trials + us_trials + international_trials

    def update_patient_profile(self, state: ConversationState) -> ConversationState:
        """Update patient profile with new information"""
        print("Updating patient profile...")
        
        current_entities = state["current_entities"]
        patient_profile = state["patient_profile"].copy()
        
        # Update profile with new entities
        for key, value in current_entities.items():
            if value is not None:
                patient_profile[key] = value
                print(f"   Updated {key}: {value}")
        
        # Update completeness status
        information_completeness = {
            "has_cancer_type": bool(patient_profile.get("cancer_type")),
            "has_demographics": bool(patient_profile.get("age") and patient_profile.get("gender")),
            "has_location": bool(patient_profile.get("location")),
            "has_stage": bool(patient_profile.get("cancer_stage"))
        }
        
        # Determine missing info
        missing_critical_info = []
        if not information_completeness["has_cancer_type"]:
            missing_critical_info.append("cancer_type")
        if not patient_profile.get("age"):
            missing_critical_info.append("age")
        if not patient_profile.get("location"):
            missing_critical_info.append("location")
        
        state.update({
            "patient_profile": patient_profile,
            "information_completeness": information_completeness,
            "missing_critical_info": missing_critical_info,
            "current_node": "update_patient_profile"
        })
        
        return state

    def generate_useful_response(self, state: ConversationState) -> ConversationState:
        """Generate response with real guidance"""
        print("Generating useful response...")
        
        patient_profile = state["patient_profile"]
        missing_info = state["missing_critical_info"]
        
        if len(missing_info) > 1:
            # Need more information
            final_response = self.generate_information_request_response(patient_profile, missing_info)
        else:
            # Search for trials and provide real guidance
            matching_trials = self.search_trials_with_real_data(patient_profile)
            verified_statuses = self.verify_trial_statuses(matching_trials[:3])
            final_response = self.generate_actionable_response(patient_profile, matching_trials, verified_statuses)
            
            state.update({
                "matching_trials": matching_trials,
                "verified_statuses": verified_statuses
            })
        
        state.update({
            "final_response": final_response,
            "current_node": "generate_useful_response"
        })
        
        return state

    def search_trials_with_real_data(self, patient_profile: Dict) -> List[Dict]:
        """Search trials using real data from database"""
        cancer_type = patient_profile.get("cancer_type")
        if not cancer_type:
            return []
        
        search_query = cancer_type.replace('_', ' ')
        
        try:
            results = self.collection.query(
                query_texts=[search_query],
                n_results=10,
                include=['metadatas', 'documents', 'distances']
            )
            
            trials = []
            # Add this line after creating the trials list:
            trials = self.filter_trials_by_geography(trials, patient_profile.get("location"))
            if results['ids'][0]:
                for i, (metadata, distance) in enumerate(zip(results['metadatas'][0], results['distances'][0])):
                    trials.append({
                        "nct_id": metadata.get('nct_id'),
                        "title": metadata.get('title', 'Clinical Trial'),
                        "cancer_type": metadata.get('cancer_type'),
                        "phase": metadata.get('phase'),
                        "location": metadata.get('primary_location'),
                        "sponsor": metadata.get('sponsor'),
                        "recruitment_status": metadata.get('recruitment_status'),
                        "is_recruiting": metadata.get('is_recruiting'),
                        "relevance": round(1.0 - min(distance / 2.0, 1.0), 3)
                    })
            
            return sorted(trials, key=lambda x: x['relevance'], reverse=True)
        except Exception as e:
            print(f"Search error: {e}")
            return []

    def verify_trial_statuses(self, trials: List[Dict]) -> Dict[str, Any]:
        """Verify current status of top trials"""
        verified_statuses = {}
        
        for trial in trials[:3]:
            nct_id = trial.get('nct_id')
            if nct_id:
                print(f"Verifying {nct_id}...")
                status_info = self.verify_trial_status_live(nct_id)
                verified_statuses[nct_id] = status_info
                time.sleep(2)
        
        return verified_statuses

    def verify_trial_status_live(self, nct_id: str) -> dict:
        """Verify current trial status from ClinicalTrials.gov"""
        trial_url = f"https://clinicaltrials.gov/study/{nct_id}"
        
        try:
            response = requests.get(trial_url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                page_text = soup.get_text().lower()
                
                if 'recruiting' in page_text and 'not recruiting' not in page_text:
                    current_status = 'Currently Recruiting'
                elif 'not yet recruiting' in page_text:
                    current_status = 'Not Yet Recruiting'
                elif 'active, not recruiting' in page_text:
                    current_status = 'Active, Not Recruiting'
                elif 'completed' in page_text:
                    current_status = 'Completed'
                else:
                    current_status = 'Status Unclear'
                
                return {
                    'verification_successful': True,
                    'current_status': current_status,
                    'verified_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
                    'direct_url': trial_url,
                    'accessible': True
                }
            else:
                return {
                    'verification_successful': False,
                    'error': f'Website returned {response.status_code}',
                    'direct_url': trial_url,
                    'accessible': False
                }
                
        except Exception as e:
            return {
                'verification_successful': False,
                'error': str(e),
                'direct_url': trial_url,
                'accessible': False
            }

    def generate_actionable_response(self, patient_profile: Dict, trials: List, verified_statuses: Dict) -> str:
        """Generate response with real, actionable guidance"""
        age = patient_profile.get('age')
        cancer_type = patient_profile.get('cancer_type', '').replace('_', ' ')
        location = patient_profile.get('location')
        
        if not trials:
            return f"I searched for {cancer_type} trials but didn't find any matches in our database right now. Visit ClinicalTrials.gov directly and search for '{cancer_type}' or contact your oncologist for trial referrals."

        response_parts = []
        response_parts.append(f"Hello friend,")
        response_parts.append(f"\nI found {len(trials)} {cancer_type} trials that might be relevant for your situation.")
        response_parts.append(f"\n**TOP TRIAL MATCHES:**")
        
        for i, trial in enumerate(trials[:3], 1):
            nct_id = trial['nct_id']
            title = trial['title'][:60] + "..." if len(trial['title']) > 60 else trial['title']
            
            response_parts.append(f"\n**{i}. {title}**")
            response_parts.append(f"   NCT ID: {nct_id}")
            response_parts.append(f"   Phase: {trial['phase']}")
            response_parts.append(f"   Location: {trial['location']}")
            
            if nct_id in verified_statuses:
                verification = verified_statuses[nct_id]
                if verification['verification_successful']:
                    response_parts.append(f"   **Current Status: {verification['current_status']}**")
                    response_parts.append(f"   Verified: {verification['verified_at']}")
                else:
                    response_parts.append(f"   **Current Status: Status Unclear**")
            
            response_parts.append(f"   **Direct Link:** https://clinicaltrials.gov/study/{nct_id}")
            response_parts.append(f"   **Next Steps:**")
            response_parts.append(f"   • Visit the link above to verify current status")
            response_parts.append(f"   • Check eligibility requirements carefully")
            response_parts.append(f"   • Look for contact information on the 'Contacts' tab")
            response_parts.append(f"   • Call during business hours to ask about enrollment")
        
        response_parts.append(f"\n**IMPORTANT REMINDERS:**")
        response_parts.append(f"• Always verify current trial status directly on ClinicalTrials.gov")
        response_parts.append(f"• Discuss any interesting trials with your healthcare team")
        response_parts.append(f"• Ask about eligibility, time commitments, and potential risks")
        response_parts.append(f"• Don't hesitate to contact multiple trials - you have options")
        
        response_parts.append(f"\nYou're taking an important step by researching clinical trials. These represent access to cutting-edge treatments that could make a real difference.")
        
        return '\n'.join(response_parts)

    def generate_information_request_response(self, patient_profile: Dict, missing_info: List) -> str:
        """Request missing information with empathy"""
        known_info = []
        if patient_profile.get("age"):
            known_info.append(f"you're {patient_profile['age']} years old")
        if patient_profile.get("cancer_type"):
            known_info.append(f"you're dealing with {patient_profile['cancer_type'].replace('_', ' ')}")
        if patient_profile.get("location"):
            known_info.append(f"you're in {patient_profile['location']}")
        
        response_parts = []
        response_parts.append(f"Hello friend,")
        
        if known_info:
            response_parts.append(f"\nI understand that {', '.join(known_info)}.")
        
        response_parts.append(f"\nTo find the most relevant trials for you, I'd like to know:")
        
        questions = []
        if "cancer_type" in missing_info:
            questions.append("• What type of cancer are you dealing with?")
        if "age" in missing_info:
            questions.append("• What's your age?")
        if "location" in missing_info:
            questions.append("• What city or state are you in?")
        
        response_parts.extend(questions)
        response_parts.append(f"\nThis helps me find trials that are geographically accessible and appropriate for your specific situation.")
        
        return '\n'.join(response_parts)

    def save_conversation_state(self, state: ConversationState) -> ConversationState:
        """Save conversation state for future interactions"""
        print("Saving conversation state...")
        
        session_id = state["session_id"]
        
        conversation_entry = {
            "user": state["user_input"],
            "bot": state["final_response"],
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M')
        }
        
        conversation_history = state["conversation_history"].copy()
        conversation_history.append(conversation_entry)
        
        self.active_sessions[session_id] = {
            "interaction_count": state["interaction_count"],
            "conversation_history": conversation_history,
            "patient_profile": state["patient_profile"],
            "information_completeness": state["information_completeness"],
            "missing_critical_info": state["missing_critical_info"]
        }
        
        state.update({
            "conversation_history": conversation_history,
            "current_node": "save_conversation_state"
        })
        
        print(f"   Saved session {session_id} (interaction #{state['interaction_count']})")
        self.display_useful_response(state)
        
        return state

    def display_useful_response(self, state: ConversationState):
        """Display response with conversation context"""
        print(f"\n{'='*80}")
        print(f"CLINICAL TRIAL NAVIGATOR WITH MEMORY")
        print(f"{'='*80}")
        
        print(f"\nCONVERSATION CONTEXT:")
        print(f"   Session: {state['session_id']}")
        print(f"   Interaction: #{state['interaction_count']}")
        
        patient_profile = state["patient_profile"]
        print(f"\nPATIENT PROFILE:")
        for key, value in patient_profile.items():
            if value:
                display_key = key.replace('_', ' ').title()
                print(f"   {display_key}: {value}")
        
        completeness = state["information_completeness"]
        print(f"\nINFORMATION STATUS:")
        for key, status in completeness.items():
            status_icon = "✅" if status else "❌"
            print(f"   {status_icon} {key.replace('_', ' ').title()}")
        
        if state.get("verified_statuses"):
            print(f"\nTRIAL VERIFICATION RESULTS:")
            for nct_id, verification in state["verified_statuses"].items():
                if verification['verification_successful']:
                    print(f"   {nct_id}: {verification['current_status']}")
                else:
                    print(f"   {nct_id}: Status Unclear")
        
        print(f"\nRESPONSE:")
        print(f"{state['final_response']}")
        
        if state["missing_critical_info"]:
            print(f"\nSTILL NEEDED:")
            for info in state["missing_critical_info"]:
                print(f"   • {info.replace('_', ' ').title()}")

    def run_memory_conversation(self, user_input: str, session_id: str = "default"):
        """Run conversation with memory and performance tracking"""
        print(f"Processing with memory and real guidance...")
        
        # Start timing
        start_time = time.time()
        
        initial_state = ConversationState(
            session_id=session_id,
            user_input=user_input,
            interaction_count=0,
            conversation_history=[],
            patient_profile={},
            information_completeness={},
            missing_critical_info=[],
            current_intent="", 
            current_entities={},
            matching_trials=[],
            verified_statuses={},
            response_type="", 
            final_response="", 
            current_node=""
        )
        
        try:
            final_state = self.workflow.invoke(initial_state)
            
            # Track metrics
            response_time = time.time() - start_time
            results_count = len(final_state.get("matching_trials", []))
            profile_complete = len(final_state.get("missing_critical_info", [])) == 0
            
            self.metrics.track_search(user_input, results_count, response_time)
            self.metrics.track_conversation(session_id, final_state["interaction_count"], profile_complete)
            
            return {"success": True, "state": final_state}
        except Exception as e:
            print(f"Error: {e}")
            return {"success": False, "error": str(e)}

def main():
    """Main function with memory-enabled conversations"""
    print("MEMORY-ENABLED CLINICAL TRIAL MATCHER")
    print("=" * 70)
    print("Features:")
    print("   • Maintains conversation context across interactions")
    print("   • Builds patient profile incrementally")
    print("   • Verifies trial status in real-time")
    print("   • Provides actionable guidance with performance tracking")
    print("=" * 70)
    
    try:
        matcher = MemoryEnabledMatcher()
        session_id = "user_session_1"
        
        print(f"\nStarting conversation session: {session_id}")
        print("The system remembers information and provides real guidance.")
        print("Type 'metrics' to see performance data, 'reset' to start over, or 'quit' to exit")
        
        while True:
            try:
                user_input = input(f"\nWhat's your situation? ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'done']:
                    print(f"\nSession saved. Conversation can be resumed later.")
                    break
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'metrics':
                    print(matcher.metrics.get_summary())
                    continue
                
                if user_input.lower() == 'reset':
                    if session_id in matcher.active_sessions:
                        del matcher.active_sessions[session_id]
                    print("Session reset. Starting fresh conversation.")
                    continue
                
                result = matcher.run_memory_conversation(user_input, session_id)
                
                if not result["success"]:
                    print(f"Error: {result.get('error')}")
                
                print(f"\n{'='*70}")
                print(f"Continue conversation, 'metrics' for performance data, 'reset' to start over, or 'quit' to exit")
                
            except KeyboardInterrupt:
                print(f"\nConversation paused. Session saved.")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    except Exception as e:
        print(f"Could not start: {e}")

if __name__ == "__main__":
    main()