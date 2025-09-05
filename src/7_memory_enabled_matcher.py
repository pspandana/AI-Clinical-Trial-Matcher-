"""
Memory-Enabled Clinical Trial Matcher with Conversational State
Maintains context across multiple interactions
Usage: python src/11_memory_enabled_matcher.py
"""

import os
import re
import json
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any, Optional, TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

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
    database_stats: Dict[str, Any]
    matching_trials: List[Dict[str, Any]]
    recommendations: List[str]
    
    # Memory management
    needs_profile_update: bool
    profile_conflicts: List[str]
    
    # Response
    response_type: str
    final_response: str
    
    current_node: str

class MemoryEnabledMatcher:
    def __init__(self, db_path: str = "data/chroma_db", processed_data_path: str = "data/processed_trials.csv"):
        """Initialize memory-enabled matcher"""
        self.db_path = db_path
        self.processed_data_path = processed_data_path
        
        # Conversation memory storage
        self.active_sessions = {}  # In production, this would be a database
        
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
        
        # Create memory-enabled workflow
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
        """Create workflow with memory management nodes"""
        workflow = StateGraph(ConversationState)
        
        # Memory management nodes
        workflow.add_node("load_conversation_memory", self.load_conversation_memory)
        workflow.add_node("analyze_current_input", self.analyze_current_input)
        workflow.add_node("update_patient_profile", self.update_patient_profile)
        workflow.add_node("assess_completeness", self.assess_completeness)
        workflow.add_node("generate_contextual_response", self.generate_contextual_response)
        workflow.add_node("save_conversation_state", self.save_conversation_state)
        
        # Conditional routing
        workflow.add_conditional_edges(
            "assess_completeness",
            self.route_based_on_completeness,
            {
                "complete_profile": "generate_contextual_response",
                "need_more_info": "generate_contextual_response",
                "conflicting_info": "generate_contextual_response"
            }
        )
        
        # Linear flow with decision points
        workflow.set_entry_point("load_conversation_memory")
        workflow.add_edge("load_conversation_memory", "analyze_current_input")
        workflow.add_edge("analyze_current_input", "update_patient_profile")
        workflow.add_edge("update_patient_profile", "assess_completeness")
        workflow.add_edge("generate_contextual_response", "save_conversation_state")
        workflow.add_edge("save_conversation_state", END)
        
        return workflow.compile()

    def load_conversation_memory(self, state: ConversationState) -> ConversationState:
        """Load existing conversation or create new session"""
        print("Loading conversation memory...")
        
        session_id = state.get("session_id", "default")
        
        if session_id in self.active_sessions:
            # Load existing conversation
            stored_state = self.active_sessions[session_id]
            print(f"   Continuing conversation (interaction #{stored_state['interaction_count'] + 1})")
            
            # Merge stored state with current input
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
            # Create new conversation
            print(f"   Starting new conversation")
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
        print("Analyzing current input with conversation context...")
        
        user_input = state["user_input"]
        conversation_history = state["conversation_history"]
        
        # Build context for LLM including conversation history
        conversation_context = ""
        if conversation_history:
            conversation_context = "Previous conversation:\n"
            for entry in conversation_history[-3:]:  # Last 3 interactions
                conversation_context += f"User: {entry['user']}\nBot: {entry['bot']}\n"
            conversation_context += f"\nCurrent input: {user_input}"
        else:
            conversation_context = f"First interaction. User input: {user_input}"
        
        # Call LLM for intent and entity analysis
        if self.llm_client:
            llm_analysis = self.call_llm_with_context(conversation_context, state["patient_profile"])
        else:
            llm_analysis = self.rule_based_analysis(user_input)
        
        # Parse LLM response
        try:
            analysis = json.loads(llm_analysis)
            current_intent = analysis.get("intent", "continue_conversation")
            current_entities = analysis.get("entities", {})
        except:
            current_intent = "continue_conversation"
            current_entities = self.extract_entities_rule_based(user_input)
        
        state.update({
            "current_intent": current_intent,
            "current_entities": current_entities,
            "current_node": "analyze_current_input"
        })
        
        return state

    def call_llm_with_context(self, conversation_context: str, existing_profile: Dict) -> str:
        """Call LLM with full conversation context"""
        system_prompt = f"""You are analyzing a clinical trial consultation conversation.

EXISTING PATIENT PROFILE: {json.dumps(existing_profile, indent=2)}

Analyze the current input in context and extract:
1. Intent: new_search, add_information, clarify_question, request_details
2. New entities: any medical/demographic information mentioned
3. Profile updates: what should be added/updated in patient profile

Return JSON:
{{
    "intent": "intent_type",
    "entities": {{"age": null, "gender": null, "cancer_type": null, "stage": null, "location": null}},
    "profile_updates": {{"field": "new_value"}},
    "reasoning": "explanation"
}}"""
        
        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": conversation_context}
                ],
                max_tokens=400,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM error: {e}")
            return '{"intent": "continue_conversation", "entities": {}, "reasoning": "LLM unavailable"}'

    def rule_based_analysis(self, user_input: str) -> str:
        """Fallback rule-based analysis"""
        entities = self.extract_entities_rule_based(user_input)
        intent = "add_information" if entities else "continue_conversation"
        
        return json.dumps({
            "intent": intent,
            "entities": entities,
            "reasoning": "Rule-based analysis"
        })

    def extract_entities_rule_based(self, user_input: str) -> Dict[str, Any]:
        """Rule-based entity extraction"""
        user_lower = user_input.lower()
        entities = {}
        
        # Age
        age_match = re.search(r'(\d+)[-\s]?year[-\s]?old|age\s*(\d+)', user_lower)
        if age_match:
            entities["age"] = int(age_match.group(1) or age_match.group(2))
        
        # Gender
        if any(word in user_lower for word in ['woman', 'female', 'she', 'her']):
            entities["gender"] = "female"
        elif any(word in user_lower for word in ['man', 'male', 'he', 'him']):
            entities["gender"] = "male"
        
        # Cancer type
        cancer_keywords = {
            'breast': 'breast_cancer', 'lung': 'lung_cancer', 'liver': 'liver_cancer',
            'blood': 'blood_cancer', 'brain': 'brain_cancer', 'skin': 'skin_cancer'
        }
        for keyword, cancer_type in cancer_keywords.items():
            if keyword in user_lower:
                entities["cancer_type"] = cancer_type
                break
        
        # Stage
        stage_match = re.search(r'stage\s*([1-4i]+)', user_lower)
        if stage_match:
            entities["cancer_stage"] = f"stage_{stage_match.group(1)}"
        
        # Location
        major_cities = ['chicago', 'new york', 'los angeles', 'houston', 'phoenix', 'philadelphia', 'san antonio', 'san diego', 'dallas', 'san jose', 'austin', 'jacksonville', 'fort worth', 'columbus', 'charlotte', 'san francisco', 'indianapolis', 'seattle', 'denver', 'washington', 'boston', 'el paso', 'detroit', 'nashville', 'memphis', 'portland', 'oklahoma city', 'las vegas', 'baltimore', 'milwaukee']
        for city in major_cities:
            if city in user_lower:
                entities["location"] = city.title()
                break
        
        return entities

    def update_patient_profile(self, state: ConversationState) -> ConversationState:
        """Update patient profile with new information"""
        print("Updating patient profile...")
        
        current_entities = state["current_entities"]
        patient_profile = state["patient_profile"].copy()
        profile_conflicts = []
        
        # Update profile with new entities
        for key, value in current_entities.items():
            if value is not None:
                if patient_profile.get(key) and patient_profile[key] != value:
                    # Conflict detected
                    profile_conflicts.append(f"Conflicting {key}: was {patient_profile[key]}, now {value}")
                    print(f"   Conflict detected: {key} was {patient_profile[key]}, now {value}")
                
                patient_profile[key] = value
                print(f"   Updated {key}: {value}")
        
        # Update completeness status
        information_completeness = {
            "has_cancer_type": bool(patient_profile.get("cancer_type")),
            "has_demographics": bool(patient_profile.get("age") and patient_profile.get("gender")),
            "has_location": bool(patient_profile.get("location")),
            "has_stage": bool(patient_profile.get("cancer_stage"))
        }
        
        # Determine missing critical info
        missing_critical_info = []
        if not information_completeness["has_cancer_type"]:
            missing_critical_info.append("cancer_type")
        if not information_completeness["has_demographics"]:
            if not patient_profile.get("age"):
                missing_critical_info.append("age")
            if not patient_profile.get("gender"):
                missing_critical_info.append("gender")
        if not information_completeness["has_location"]:
            missing_critical_info.append("location")
        
        state.update({
            "patient_profile": patient_profile,
            "information_completeness": information_completeness,
            "missing_critical_info": missing_critical_info,
            "profile_conflicts": profile_conflicts,
            "needs_profile_update": bool(current_entities),
            "current_node": "update_patient_profile"
        })
        
        return state

    def assess_completeness(self, state: ConversationState) -> ConversationState:
        """Assess profile completeness and determine response type"""
        print("Assessing profile completeness...")
        
        missing_info = state["missing_critical_info"]
        profile_conflicts = state["profile_conflicts"]
        
        if profile_conflicts:
            response_type = "conflicting_info"
        elif len(missing_info) == 0:
            response_type = "complete_profile"
        else:
            response_type = "need_more_info"
        
        print(f"   Profile assessment: {response_type}")
        print(f"   Missing info: {missing_info}")
        
        state.update({
            "response_type": response_type,
            "current_node": "assess_completeness"
        })
        
        return state

    def route_based_on_completeness(self, state: ConversationState) -> str:
        """Route based on profile completeness"""
        return state["response_type"]

    def generate_contextual_response(self, state: ConversationState) -> ConversationState:
        """Generate response based on conversation context and profile completeness"""
        print("Generating contextual response...")
        
        response_type = state["response_type"]
        patient_profile = state["patient_profile"]
        missing_info = state["missing_critical_info"]
        
        # Generate statistics if we have enough info
        if patient_profile.get("cancer_type"):
            database_stats, matching_trials = self.generate_targeted_statistics(patient_profile)
        else:
            database_stats, matching_trials = self.generate_general_statistics()
        
        # Generate appropriate response
        if response_type == "complete_profile":
            final_response = self.generate_complete_profile_response(patient_profile, database_stats, matching_trials)
        elif response_type == "need_more_info":
            final_response = self.generate_information_request_response(patient_profile, missing_info, database_stats)
        else:  # conflicting_info
            final_response = self.generate_conflict_resolution_response(state["profile_conflicts"], patient_profile)
        
        state.update({
            "database_stats": database_stats,
            "matching_trials": matching_trials,
            "final_response": final_response,
            "current_node": "generate_contextual_response"
        })
        
        return state

    def generate_targeted_statistics(self, patient_profile: Dict) -> tuple:
        """Generate statistics targeted to patient profile"""
        if self.trials_df.empty:
            return {"error": "No data"}, []
        
        # Filter by cancer type
        cancer_type = patient_profile.get("cancer_type")
        if cancer_type:
            filtered_df = self.trials_df[self.trials_df['cancer_type'] == cancer_type]
            recruiting_df = filtered_df[filtered_df['recruitment_status'].str.contains('Recruiting', na=False)]
            
            stats = {
                "cancer_specific": {
                    "total": len(filtered_df),
                    "recruiting": len(recruiting_df),
                    "phases": dict(filtered_df['phase'].value_counts()) if 'phase' in filtered_df.columns else {}
                }
            }
            
            # Get matching trials via vector search
            matching_trials = self.search_trials_for_profile(patient_profile)
            
            return stats, matching_trials
        
        return self.generate_general_statistics()

    def generate_general_statistics(self) -> tuple:
        """Generate general database statistics"""
        if self.trials_df.empty:
            return {"error": "No data"}, []
        
        total_trials = len(self.trials_df)
        recruiting = len(self.trials_df[self.trials_df['recruitment_status'].str.contains('Recruiting', na=False)])
        
        stats = {
            "total_trials": total_trials,
            "recruiting_trials": recruiting,
            "cancer_types": dict(self.trials_df['cancer_type'].value_counts().head(5))
        }
        
        return stats, []

    def search_trials_for_profile(self, patient_profile: Dict) -> List[Dict]:
        """Search trials based on complete patient profile"""
        cancer_type = patient_profile.get("cancer_type")
        if not cancer_type:
            return []
        
        search_query = cancer_type.replace('_', ' ')
        location = patient_profile.get("location")
        
        results = self.collection.query(
            query_texts=[search_query],
            n_results=10,
            include=['metadatas', 'documents', 'distances']
        )
        
        trials = []
        if results['ids'][0]:
            for i, (id_, metadata, document, distance) in enumerate(zip(
                results['ids'][0], results['metadatas'][0],
                results['documents'][0], results['distances'][0]
            )):
                if 'recruiting' in metadata.get('recruitment_status', '').lower():
                    # Location filtering if specified
                    trial_location = metadata.get('primary_location', '').lower()
                    location_match = True
                    if location and location.lower() not in trial_location:
                        location_match = False
                    
                    if location_match or not location:  # Include if location matches or no location specified
                        trials.append({
                            "nct_id": metadata.get('nct_id'),
                            "cancer_type": metadata.get('cancer_type'),
                            "phase": metadata.get('phase'),
                            "location": metadata.get('primary_location'),
                            "status": metadata.get('recruitment_status'),
                            "relevance": round(1.0 - min(distance / 2.0, 1.0), 3)
                        })
        
        return sorted(trials, key=lambda x: x['relevance'], reverse=True)

    def generate_complete_profile_response(self, patient_profile: Dict, stats: Dict, trials: List) -> str:
        """Generate deeply empathetic response as a caring companion"""
        age = patient_profile.get("age")
        gender = patient_profile.get("gender")
        cancer_type = patient_profile.get("cancer_type", "").replace('_', ' ')
        stage = patient_profile.get("cancer_stage", "")
        location = patient_profile.get("location")
        
        # Try to use LLM with enhanced empathy prompting
        try:
            import openai
            import os
            
            client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            
            # Enhanced empathy-focused prompt
            system_prompt = """You are a deeply compassionate and caring companion helping someone facing cancer find clinical trials. This is one of the most difficult moments in their life.

CRITICAL EMOTIONAL REQUIREMENTS:
- Speak like a caring friend who truly understands their fear and uncertainty
- Acknowledge their bravery in seeking options during this scary time
- Use warm, personal language that makes them feel seen and supported
- Show genuine care for their wellbeing, not just medical information
- Validate their feelings - this is terrifying and overwhelming
- Offer hope while being realistic
- Make them feel less alone in this journey
- Use phrases like "I'm here with you", "You're so brave", "I understand this is scary"

TONE: Warm, caring, personal, like talking to a beloved family member
AVOID: Clinical language, overly medical terms, cold statistics
INCLUDE: Emotional support, personal acknowledgment, gentle encouragement

Remember: They are scared, overwhelmed, and looking for hope. Be their emotional anchor."""
            
            # More personal, emotional context
            user_prompt = f"""A brave person is facing cancer and trusting me to help them. Here's who they are:

This is a {age}-year-old {gender} facing {cancer_type} {stage}, living in {location}. 

They've shared their most personal medical information with me because they're scared and looking for hope. They need to feel understood, supported, and less alone.

Available options for them:
- {stats.get('cancer_specific', {}).get('total', 0)} total trials exist for their cancer type
- {stats.get('cancer_specific', {}).get('recruiting', 0)} are actively accepting new patients
- {len(trials)} specific trials could be perfect matches for them

Please respond with deep empathy, acknowledging their courage, validating their fears, and offering genuine hope. Make them feel supported and less alone. Speak like you truly care about them as a person, not just a patient."""
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=350,
                temperature=0.8  # Higher temperature for more personal, varied responses
            )
            
            print(f"✅ Empathetic LLM response generated")
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"⚠️ LLM failed, using empathetic fallback: {e}")
            
            # Much more empathetic fallback response
            name_to_use = "dear friend" if not patient_profile.get("gender") else ("dear" if patient_profile.get("gender") == "female" else "friend")
            
            response_parts = []
            
            # Start with deep empathy and acknowledgment
            response_parts.append(f"First, I want you to know how incredibly brave you are for reaching out and exploring every possible option. Facing {cancer_type} takes tremendous courage, and I'm honored you've trusted me with your information.")
            
            response_parts.append(f"\nI see you - a {age}-year-old {gender} in {location} who refuses to give up. That strength is remarkable.")
            
            # Provide hope with the data
            if stats.get("cancer_specific"):
                cs = stats["cancer_specific"]
                response_parts.append(f"\nHere's some encouraging news: there are {cs['recruiting']} clinical trials actively looking for people just like you. These represent cutting-edge treatments that could change everything.")
                
                if trials:
                    response_parts.append(f"\nEven better - I found {len(trials)} trials that seem specifically suited for your situation. Each one represents a door of possibility, a chance for hope.")
            
            # End with emotional support
            response_parts.append(f"\nYou're not walking this path alone. Every day, researchers are working tirelessly to find better treatments. Your willingness to consider clinical trials doesn't just potentially help you - it helps every person who will face {cancer_type} in the future.")
            
            response_parts.append(f"\nTake this information to your healthcare team. Trust your instincts. And remember - hope is not just a feeling, it's a choice you make every day. I believe in your strength. 💙")
            
            return "\n".join(response_parts)

    def generate_information_request_response(self, patient_profile: Dict, missing_info: List, stats: Dict) -> str:
        """Generate empathetic response while requesting missing information"""
        response_parts = []
        
        # Start with empathy
        response_parts.append("Thank you for sharing what you have with me. I can only imagine how difficult this time is for you.")
        
        # Acknowledge what we know
        known_info = []
        if patient_profile.get("age"):
            known_info.append(f"you're {patient_profile['age']} years old")
        if patient_profile.get("gender"):
            known_info.append(f"you're {patient_profile['gender']}")
        if patient_profile.get("cancer_type"):
            known_info.append(f"you're dealing with {patient_profile['cancer_type'].replace('_', ' ')}")
        if patient_profile.get("location"):
            known_info.append(f"you're in {patient_profile['location']}")
        
        if known_info:
            response_parts.append(f"\nI understand that {', '.join(known_info)}.")
        
        # Gently request missing information
        response_parts.append(f"\nTo find the most relevant trials that could help you, I'd love to know a bit more:")
        
        questions = []
        if "cancer_type" in missing_info:
            questions.append("What type of cancer are you facing? (This helps me find the most targeted treatments)")
        if "age" in missing_info:
            questions.append("What's your age? (Different trials have different age requirements)")
        if "gender" in missing_info:
            questions.append("Are you male or female? (Some treatments are gender-specific)")
        if "location" in missing_info:
            questions.append("What city or state are you in? (So I can find trials close to you)")
        
        for q in questions:
            response_parts.append(f"• {q}")
        
        response_parts.append(f"\nTake your time - there's no pressure. I'm here to help when you're ready to share more. 💙")
        
        return "\n".join(response_parts)

    def generate_conflict_resolution_response(self, conflicts: List, patient_profile: Dict) -> str:
        """Generate response to resolve conflicts"""
        response_parts = []
        response_parts.append("I noticed some conflicting information:")
        
        for conflict in conflicts:
            response_parts.append(f"• {conflict}")
        
        response_parts.append("\nCould you clarify which information is correct?")
        
        return "\n".join(response_parts)

    def save_conversation_state(self, state: ConversationState) -> ConversationState:
        """Save conversation state for future interactions"""
        print("Saving conversation state...")
        
        session_id = state["session_id"]
        
        # Add current interaction to history
        conversation_entry = {
            "user": state["user_input"],
            "bot": state["final_response"],
            "timestamp": "now"  # In production, use real timestamp
        }
        
        conversation_history = state["conversation_history"].copy()
        conversation_history.append(conversation_entry)
        
        # Save state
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
        
        # Display the response
        self.display_memory_response(state)
        
        return state

    def display_memory_response(self, state: ConversationState):
        """Display response with conversation context"""
        print(f"\n{'='*80}")
        print(f"MEMORY-ENABLED CLINICAL TRIAL ASSISTANT")
        print(f"{'='*80}")
        
        # Show conversation context
        print(f"\nCONVERSATION CONTEXT:")
        print(f"   Session: {state['session_id']}")
        print(f"   Interaction: #{state['interaction_count']}")
        
        # Show accumulated patient profile
        patient_profile = state["patient_profile"]
        print(f"\nACCUMULATED PATIENT PROFILE:")
        for key, value in patient_profile.items():
            if value:
                display_key = key.replace('_', ' ').title()
                if isinstance(value, list):
                    print(f"   {display_key}: {', '.join(value) if value else 'None'}")
                else:
                    print(f"   {display_key}: {value}")
        
        # Show completeness status
        completeness = state["information_completeness"]
        print(f"\nINFORMATION STATUS:")
        for key, status in completeness.items():
            status_icon = "✅" if status else "❌"
            print(f"   {status_icon} {key.replace('_', ' ').title()}")
        
        # Show statistics if available
        if state.get("database_stats") and "cancer_specific" in state["database_stats"]:
            cs = state["database_stats"]["cancer_specific"]
            print(f"\nTARGETED STATISTICS:")
            print(f"   Total trials: {cs['total']}")
            print(f"   Currently recruiting: {cs['recruiting']}")
        
        # Show matching trials
        if state.get("matching_trials"):
            print(f"\nMATCHING TRIALS:")
            for i, trial in enumerate(state["matching_trials"][:3], 1):
                print(f"   {i}. {trial['nct_id']} - {trial['cancer_type'].replace('_', ' ').title()}")
                print(f"      Phase: {trial['phase']} | Location: {trial['location']}")
                print(f"      Relevance: {trial['relevance']}")
        
        # Show main response
        print(f"\nAI RESPONSE:")
        print(f"{state['final_response']}")
        
        # Show what's needed next
        if state["missing_critical_info"]:
            print(f"\nSTILL NEEDED:")
            for info in state["missing_critical_info"]:
                print(f"   • {info.replace('_', ' ').title()}")

    def run_memory_conversation(self, user_input: str, session_id: str = "default"):
        """Run conversation with memory"""
        print(f"Processing with conversation memory...")
        
        initial_state = ConversationState(
            session_id=session_id,
            user_input=user_input,
            interaction_count=0,
            conversation_history=[],
            patient_profile={},
            information_completeness={},
            missing_critical_info=[],
            current_intent="", current_entities={},
            database_stats={}, matching_trials=[], recommendations=[],
            needs_profile_update=False, profile_conflicts=[],
            response_type="", final_response="", current_node=""
        )
        
        try:
            final_state = self.workflow.invoke(initial_state)
            return {"success": True, "state": final_state}
        except Exception as e:
            print(f"Error: {e}")
            return {"success": False, "error": str(e)}

def main():
    """Main function with conversation memory"""
    print("MEMORY-ENABLED CLINICAL TRIAL MATCHER")
    print("=" * 70)
    print("Features:")
    print("   Maintains conversation context across interactions")
    print("   Builds patient profile incrementally")
    print("   Handles conflicting information")
    print("   Provides targeted recommendations")
    print("=" * 70)
    
    try:
        matcher = MemoryEnabledMatcher()
        session_id = "user_session_1"  # In production, generate unique IDs
        
        print(f"\nStarting conversation session: {session_id}")
        print("The system will remember information across interactions.")
        
        while True:
            try:
                user_input = input(f"\nWhat's your situation? ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'done']:
                    print(f"\nSession saved. Conversation can be resumed later.")
                    break
                
                if not user_input:
                    continue
                
                if user_input.lower() == 'reset':
                    # Clear session memory
                    if session_id in matcher.active_sessions:
                        del matcher.active_sessions[session_id]
                    print("Session reset. Starting fresh conversation.")
                    continue
                
                result = matcher.run_memory_conversation(user_input, session_id)
                
                if not result["success"]:
                    print(f"Error: {result.get('error')}")
                
                print(f"\n{'='*70}")
                print(f"Continue conversation, type 'reset' to start over, or 'quit' to exit")
                
            except KeyboardInterrupt:
                print(f"\nConversation paused. Session saved.")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    except Exception as e:
        print(f"Could not start: {e}")

if __name__ == "__main__":
    main()