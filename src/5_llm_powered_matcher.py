"""
LLM-Powered Clinical Trial Matcher
Uses OpenAI/Anthropic LLM for intelligent responses and reasoning
Usage: python src/9_llm_powered_matcher.py
"""

import os
import re
import json
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Any, Optional, TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv  # Add this line
import warnings
warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()  # Add this line
print("🔑 Loading environment variables from .env file...")

# Debug: Check if API key is loaded
api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    print(f"✅ API key loaded: {api_key[:10]}...")
else:
    print("❌ API key not found in environment")
# Choose your LLM provider
# Option 1: OpenAI
try:
    import openai
    LLM_PROVIDER = "openai"
    print("🤖 Using OpenAI GPT for intelligent responses")
except ImportError:
    LLM_PROVIDER = None
    print("⚠️ OpenAI not available - install with: pip install openai")

# Option 2: Anthropic Claude (alternative)
try:
    import anthropic
    if LLM_PROVIDER is None:
        LLM_PROVIDER = "anthropic"
        print("🤖 Using Anthropic Claude for intelligent responses")
except ImportError:
    if LLM_PROVIDER is None:
        print("⚠️ No LLM available - install with: pip install openai OR pip install anthropic")

class LLMState(TypedDict):
    """State with LLM integration"""
    user_input: str
    user_intent: str
    extracted_entities: Dict[str, Any]
    context_data: Dict[str, Any]
    llm_analysis: str
    llm_response: str
    search_results: List[Dict[str, Any]]
    final_response: str
    current_node: str

class LLMPoweredMatcher:
    def __init__(self, db_path: str = "data/chroma_db", processed_data_path: str = "data/processed_trials.csv"):
        """Initialize LLM-powered matcher"""
        self.db_path = db_path
        self.processed_data_path = processed_data_path
        
        # Load data
        print("📁 Loading clinical trial data...")
        if os.path.exists(processed_data_path):
            self.trials_df = pd.read_csv(processed_data_path)
            print(f"✅ Loaded {len(self.trials_df)} trials")
        else:
            print("❌ Processed data not found")
            self.trials_df = pd.DataFrame()
        
        # Connect to vector DB
        print("🔧 Connecting to vector database...")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_collection(name="clinical_trials")
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print(f"✅ Connected to vector DB with {self.collection.count()} trials")
        
        # Initialize LLM
        self.llm_client = self.setup_llm()
        
        # Create workflow
        self.workflow = self.create_llm_workflow()

    def setup_llm(self):
        """Setup LLM client"""
        if LLM_PROVIDER == "openai":
            # Set your OpenAI API key as environment variable: OPENAI_API_KEY
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                print("⚠️ Set OPENAI_API_KEY environment variable")
                return None
            return openai.OpenAI(api_key=api_key)
            
        elif LLM_PROVIDER == "anthropic":
            # Set your Anthropic API key as environment variable: ANTHROPIC_API_KEY
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                print("⚠️ Set ANTHROPIC_API_KEY environment variable")
                return None
            return anthropic.Anthropic(api_key=api_key)
        
        return None

    def create_llm_workflow(self) -> StateGraph:
        """Create LLM-powered workflow"""
        workflow = StateGraph(LLMState)
        
        # LLM-powered nodes
        workflow.add_node("llm_analyze_intent", self.llm_analyze_intent)
        workflow.add_node("extract_entities", self.extract_entities)
        workflow.add_node("gather_context", self.gather_context)
        workflow.add_node("llm_generate_response", self.llm_generate_response)
        workflow.add_node("present_final_response", self.present_final_response)
        
        # Workflow
        workflow.set_entry_point("llm_analyze_intent")
        workflow.add_edge("llm_analyze_intent", "extract_entities")
        workflow.add_edge("extract_entities", "gather_context")
        workflow.add_edge("gather_context", "llm_generate_response")
        workflow.add_edge("llm_generate_response", "present_final_response")
        workflow.add_edge("present_final_response", END)
        
        return workflow.compile()

    def call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
        """Call LLM with prompts"""
        if not self.llm_client:
            return "LLM not available - please set up API keys"
        
        try:
            if LLM_PROVIDER == "openai":
                response = self.llm_client.chat.completions.create(
                    model="gpt-4o-mini",  # or "gpt-3.5-turbo" for cheaper option
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.7
                )
                return response.choices[0].message.content
                
            elif LLM_PROVIDER == "anthropic":
                response = self.llm_client.messages.create(
                    model="claude-3-haiku-20240307",  # Fast and cost-effective
                    max_tokens=max_tokens,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}]
                )
                return response.content[0].text
                
        except Exception as e:
            print(f"❌ LLM Error: {e}")
            return f"Error calling LLM: {e}"
        
        return "LLM not configured"

    def llm_analyze_intent(self, state: LLMState) -> LLMState:
        """Use LLM to analyze user intent"""
        print("\n🤖 LLM analyzing user intent...")
        
        system_prompt = """You are an expert clinical trial assistant. Analyze the user's input and determine:
1. Their primary intent (educational, search_specific_trials, browse_by_location, emotional_support, general_exploration)
2. Their emotional state (confident, anxious, confused, overwhelmed, curious)
3. Their knowledge level (expert, intermediate, beginner, no_knowledge)
4. Urgency level (urgent, moderate, exploratory)

Respond in JSON format:
{
    "intent": "primary_intent",
    "emotional_state": "state",
    "knowledge_level": "level", 
    "urgency": "urgency_level",
    "reasoning": "brief explanation of your analysis"
}"""
        
        user_prompt = f"Analyze this user input: '{state['user_input']}'"
        
        llm_analysis = self.call_llm(system_prompt, user_prompt)
        
        # Parse LLM response
        try:
            analysis = json.loads(llm_analysis)
            intent = analysis.get("intent", "general_exploration")
        except:
            intent = "general_exploration"
            analysis = {"reasoning": "Could not parse LLM response"}
        
        state.update({
            "user_intent": intent,
            "llm_analysis": llm_analysis,
            "current_node": "llm_analyze_intent"
        })
        
        print(f"   🎯 Detected intent: {intent}")
        return state

    def extract_entities(self, state: LLMState) -> LLMState:
        """Use LLM to extract medical entities"""
        print("\n🔍 LLM extracting medical entities...")
        
        system_prompt = """Extract medical and demographic information from the user's input.
Return JSON with these fields (use null if not mentioned):
{
    "age": number or null,
    "gender": "male", "female", or null,
    "cancer_type": "breast_cancer", "lung_cancer", "blood_cancer", etc. or null,
    "cancer_stage": "stage_1", "stage_2", etc. or null,
    "location": "city, state" or "state" or null,
    "treatment_history": ["surgery", "chemotherapy", etc.] or [],
    "symptoms": ["fatigue", "pain", etc.] or [],
    "concerns": ["side_effects", "prognosis", etc.] or [],
    "timeline": "urgent", "soon", "future" or null
}"""
        
        user_prompt = f"Extract entities from: '{state['user_input']}'"
        
        entities_response = self.call_llm(system_prompt, user_prompt)
        
        # Parse entities
        try:
            entities = json.loads(entities_response)
        except:
            entities = {}
        
        state.update({
            "extracted_entities": entities,
            "current_node": "extract_entities"
        })
        
        print(f"   📋 Extracted: {list(entities.keys())}")
        return state

    def gather_context(self, state: LLMState) -> LLMState:
        """Gather relevant context from database"""
        print("\n📊 Gathering relevant context...")
        
        entities = state["extracted_entities"]
        context = {}
        
        # Get database statistics
        if not self.trials_df.empty:
            total_trials = len(self.trials_df)
            recruiting = len(self.trials_df[self.trials_df['recruitment_status'].str.contains('Recruiting', na=False)])
            
            context["database_stats"] = {
                "total_trials": total_trials,
                "recruiting_trials": recruiting
            }
            
            # Cancer-specific data
            cancer_type = entities.get("cancer_type")
            if cancer_type:
                cancer_trials = self.trials_df[self.trials_df['cancer_type'] == cancer_type]
                context["cancer_specific"] = {
                    "total": len(cancer_trials),
                    "recruiting": len(cancer_trials[cancer_trials['recruitment_status'].str.contains('Recruiting', na=False)])
                }
                
                # Get sample trials for LLM context
                if not cancer_trials.empty:
                    sample_trials = cancer_trials.head(3)
                    context["sample_trials"] = []
                    for _, trial in sample_trials.iterrows():
                        context["sample_trials"].append({
                            "nct_id": trial.get('nct_id'),
                            "title": str(trial.get('title', ''))[:100],
                            "phase": trial.get('phase'),
                            "status": trial.get('recruitment_status')
                        })
            
            # Location-specific data
            location = entities.get("location")
            if location:
                # Simple location search
                location_trials = self.trials_df[
                    self.trials_df['primary_location'].str.contains(location, case=False, na=False)
                ]
                context["location_specific"] = {
                    "trials_in_area": len(location_trials),
                    "recruiting_in_area": len(location_trials[location_trials['recruitment_status'].str.contains('Recruiting', na=False)])
                }
        
        # Perform vector search if we have specific medical info
        search_results = []
        if cancer_type:
            search_query = cancer_type.replace('_', ' ')
            results = self.collection.query(
                query_texts=[search_query],
                n_results=5,
                include=['metadatas', 'documents', 'distances']
            )
            
            if results['ids'][0]:
                for i, (id_, metadata, document, distance) in enumerate(zip(
                    results['ids'][0], results['metadatas'][0],
                    results['documents'][0], results['distances'][0]
                )):
                    if 'recruiting' in metadata.get('recruitment_status', '').lower():
                        search_results.append({
                            "nct_id": metadata.get('nct_id'),
                            "cancer_type": metadata.get('cancer_type'),
                            "phase": metadata.get('phase'),
                            "location": metadata.get('primary_location'),
                            "relevance": 1.0 - min(distance / 2.0, 1.0)
                        })
        
        state.update({
            "context_data": context,
            "search_results": search_results,
            "current_node": "gather_context"
        })
        
        print(f"   📈 Context gathered: {len(context)} categories")
        return state

    def llm_generate_response(self, state: LLMState) -> LLMState:
        """Use LLM to generate intelligent response"""
        print("\n🧠 LLM generating intelligent response...")
        
        # Build context for LLM
        intent = state["user_intent"]
        entities = state["extracted_entities"]
        context = state["context_data"]
        search_results = state["search_results"]
        
        system_prompt = f"""You are a compassionate, knowledgeable clinical trial assistant. 

USER ANALYSIS:
- Intent: {intent}
- Entities extracted: {json.dumps(entities, indent=2)}

DATABASE CONTEXT:
{json.dumps(context, indent=2)}

SEARCH RESULTS:
{json.dumps(search_results[:3], indent=2)}

Generate a helpful, empathetic response that:
1. Addresses their specific intent and emotional needs
2. Uses the database context to provide accurate information
3. Mentions specific trial data when relevant
4. Provides actionable next steps
5. Uses appropriate medical terminology for their knowledge level
6. Shows empathy for their situation

Keep response conversational, helpful, and under 300 words."""
        
        user_prompt = f"The user said: '{state['user_input']}'. Generate an appropriate response."
        
        llm_response = self.call_llm(system_prompt, user_prompt, max_tokens=500)
        
        state.update({
            "llm_response": llm_response,
            "current_node": "llm_generate_response"
        })
        
        print(f"   ✍️ Generated {len(llm_response)} character response")
        return state

    def present_final_response(self, state: LLMState) -> LLMState:
        """Present the final LLM-generated response"""
        print(f"\n{'='*80}")
        print(f"🤖 AI CLINICAL TRIAL ASSISTANT")
        print(f"{'='*80}")
        
        # Show analysis
        try:
            analysis = json.loads(state["llm_analysis"])
            print(f"\n🧠 AI ANALYSIS:")
            print(f"   Intent: {analysis.get('intent', 'Unknown')}")
            print(f"   Emotional state: {analysis.get('emotional_state', 'Unknown')}")
            print(f"   Knowledge level: {analysis.get('knowledge_level', 'Unknown')}")
            print(f"   Reasoning: {analysis.get('reasoning', 'Not available')}")
        except:
            print(f"\n🧠 AI detected intent: {state['user_intent']}")
        
        # Show extracted entities
        entities = state["extracted_entities"]
        if entities:
            print(f"\n📋 EXTRACTED INFORMATION:")
            for key, value in entities.items():
                if value:
                    print(f"   {key.replace('_', ' ').title()}: {value}")
        
        # Main LLM response
        print(f"\n💬 AI RESPONSE:")
        print(f"{state['llm_response']}")
        
        # Show specific trial data if available
        search_results = state["search_results"]
        if search_results:
            print(f"\n🔬 RELEVANT TRIALS:")
            for i, trial in enumerate(search_results[:3], 1):
                print(f"   {i}. {trial['nct_id']} - {trial['cancer_type'].replace('_', ' ').title()}")
                print(f"      Phase: {trial['phase']} | Location: {trial['location']}")
                print(f"      Relevance: {trial['relevance']:.3f}")
        
        # Context data summary
        context = state["context_data"]
        if context.get("database_stats"):
            stats = context["database_stats"]
            print(f"\n📊 DATABASE INFO:")
            print(f"   Total trials: {stats['total_trials']}")
            print(f"   Currently recruiting: {stats['recruiting_trials']}")
        
        state.update({
            "final_response": state["llm_response"],
            "current_node": "present_final_response"
        })
        
        return state

    def search_with_llm(self, user_input: str):
        """Main LLM-powered search function"""
        print(f"🚀 Starting AI-powered clinical trial search...")
        
        # Initialize state
        initial_state = LLMState(
            user_input=user_input,
            user_intent="", extracted_entities={}, context_data={},
            llm_analysis="", llm_response="", search_results=[],
            final_response="", current_node=""
        )
        
        # Run LLM workflow
        try:
            final_state = self.workflow.invoke(initial_state)
            return {"success": True, "state": final_state}
        except Exception as e:
            print(f"❌ Error: {e}")
            return {"success": False, "error": str(e)}

def main():
    """Main function"""
    print("🤖 LLM-Powered Clinical Trial Matcher")
    print("=" * 70)
    print("🧠 Features:")
    print("   🤖 AI intent analysis with GPT/Claude")
    print("   🔍 Intelligent entity extraction")  
    print("   📊 Context-aware database queries")
    print("   💬 Natural language responses")
    print("   🎯 Personalized recommendations")
    print("\n⚙️ Setup required:")
    print("   1. Set OPENAI_API_KEY environment variable, OR")
    print("   2. Set ANTHROPIC_API_KEY environment variable")
    print("   3. Install: pip install openai (or) pip install anthropic")
    print("=" * 70)
    
    try:
        matcher = LLMPoweredMatcher()
        
        if not matcher.llm_client:
            print("\n❌ LLM not configured. Please set up API keys:")
            print("   export OPENAI_API_KEY='your-key-here'")
            print("   OR")
            print("   export ANTHROPIC_API_KEY='your-key-here'")
            return
        
        # Example queries
        examples = [
            "I'm a 45-year-old woman recently diagnosed with breast cancer and I'm scared about treatment options",
            "What are clinical trials and how do they work?",
            "I have lung cancer and live in California - what's available for me?",
            "My doctor mentioned clinical trials but I don't understand what they are",
            "I'm looking for experimental treatments for brain cancer"
        ]
        
        print(f"\n🔍 EXAMPLE QUERIES (try these):")
        for i, example in enumerate(examples, 1):
            print(f"   {i}. {example}")
        
        # Interactive loop
        while True:
            try:
                user_input = input(f"\n🩺 What's your situation? ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'done', 'bye']:
                    print(f"\n👋 Thank you for using the AI Clinical Trial Matcher!")
                    break
                
                if not user_input:
                    print("🤗 Take your time. What would you like to know?")
                    continue
                
                # Handle examples
                if user_input.lower().startswith('example'):
                    try:
                        example_num = int(user_input.split()[-1]) - 1
                        if 0 <= example_num < len(examples):
                            user_input = examples[example_num]
                            print(f"🔍 Running example: {user_input}")
                        else:
                            print(f"❌ Choose example 1-{len(examples)}")
                            continue
                    except (ValueError, IndexError):
                        print(f"❌ Use: 'example 1' through 'example {len(examples)}'")
                        continue
                
                # Process with LLM
                result = matcher.search_with_llm(user_input)
                
                if not result["success"]:
                    print(f"❌ Error: {result.get('error')}")
                
                print(f"\n{'='*70}")
                print(f"🔄 Ready for another question or 'quit' to exit")
                
            except KeyboardInterrupt:
                print(f"\n\n👋 Take care!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Could not start: {e}")

if __name__ == "__main__":
    main()