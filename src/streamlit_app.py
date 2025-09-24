import streamlit as st
from typing import Dict, List, Any
import re
from datetime import datetime
import chromadb
import os
import openai
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup
import time

# IMPORT THE NEW FIXED SYSTEM - PROPER WAY TO IMPORT FROM NUMBERED FILES
from bs4 import BeautifulSoup
import time

# SIMPLE IMPORT NOW THAT FILE IS RENAMED
from data_collection import CompleteClinicalTrialMatcher

# Load environment variables from .env file
load_dotenv()

# Load environment variables from .env file

# IMPORT THE NEW FIXED SYSTEM
class PersonalizedResponseGenerator:
    def __init__(self, llm_client):
        self.llm_client = llm_client
        self.response_cache = {}
        
    def generate_personalized_response(self, 
                                     user_input: str,
                                     patient_profile: Dict,
                                     conversation_history: List,
                                     trial_results: List) -> str:
        """Generate contextually-aware, personalized responses"""
        
        # Build rich context
        context = self._build_response_context(user_input, patient_profile, conversation_history)
        
        # Determine response strategy
        response_strategy = self._select_response_strategy(context)
        
        # Generate personalized response with real guidance
        if self.llm_client:
            response = self._generate_llm_response(context, response_strategy, trial_results)
        else:
            response = self._generate_useful_fallback_response(context, response_strategy, trial_results)
            
        return self._post_process_response(response, context)
    
    def _build_response_context(self, user_input: str, patient_profile: Dict, conversation_history: List) -> Dict:
        """Build comprehensive context for response personalization"""
        
        # Analyze conversation patterns
        conversation_stage = self._determine_conversation_stage(conversation_history)
        emotional_state = self._assess_emotional_state(user_input, conversation_history)
        
        # Extract personal details for reference
        personal_context = {
            'name': patient_profile.get('preferred_name', 'friend'),
            'age': patient_profile.get('age'),
            'cancer_type': patient_profile.get('cancer_type', '').replace('_', ' '),
            'location': patient_profile.get('location'),
            'relationship': patient_profile.get('relationship_context', 'self'),
            'previous_treatments': patient_profile.get('treatment_history', []),
            'concerns_expressed': self._extract_concerns(conversation_history)
        }
        
        return {
            'conversation_stage': conversation_stage,
            'emotional_state': emotional_state,
            'personal_context': personal_context,
            'user_input': user_input,
            'interaction_count': len(conversation_history)
        }
    
    def _determine_conversation_stage(self, conversation_history: List) -> str:
        """Determine what stage of the conversation we're in"""
        if len(conversation_history) == 0:
            return 'first_contact'
        elif len(conversation_history) < 3:
            return 'information_gathering'
        elif any('trial' in msg.get('bot', '').lower() for msg in conversation_history[-2:]):
            return 'trial_exploration'
        else:
            return 'ongoing_support'
    
    def _assess_emotional_state(self, user_input: str, conversation_history: List) -> str:
        """Assess user's emotional state from language patterns"""
        user_text = user_input.lower()
        
        # Distress indicators
        if any(word in user_text for word in ['scared', 'terrified', 'overwhelmed', 'hopeless', 'desperate']):
            return 'high_distress'
        elif any(word in user_text for word in ['worried', 'anxious', 'uncertain', 'confused']):
            return 'moderate_concern'
        elif any(word in user_text for word in ['hopeful', 'optimistic', 'determined', 'fighting']):
            return 'positive_coping'
        else:
            return 'neutral'
    
    def _select_response_strategy(self, context: Dict) -> Dict:
        """Select appropriate response strategy based on context"""
        stage = context['conversation_stage']
        emotional_state = context['emotional_state']
        
        return {
            'primary_strategy': 'supportive_professional',
            'tone': self._determine_tone(emotional_state),
            'personalization_level': 'medium'
        }
    
    def _generate_llm_response(self, context: Dict, strategy: Dict, trial_results: List) -> str:
        """Generate response using LLM with personalized prompting"""
        
        system_prompt = f"""You are a compassionate clinical trial assistant. 
        
        The user is looking for {context['personal_context']['cancer_type']} trials for {context['personal_context']['relationship']}.
        They are feeling {context['emotional_state']}.
        
        Provide a warm, helpful response that:
        - Acknowledges their specific situation
        - References the {len(trial_results)} trials found
        - Gives actionable next steps
        - Keeps response under 300 words
        - Always includes medical disclaimer
        """
        
        user_prompt = f"""
        User input: {context['user_input']}
        Trials found: {len(trial_results)}
        """
        
        try:
            response = self.llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=350,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return self._generate_useful_fallback_response(context, strategy, trial_results)
    
    def _generate_useful_fallback_response(self, context: Dict, strategy: Dict, trial_results: List) -> str:
        """Generate useful fallback response with real guidance instead of fake data"""
        name = context['personal_context']['name']
        cancer_type = context['personal_context']['cancer_type']
        relationship = context['personal_context']['relationship']
        
        if not trial_results:
            return f"""Hello {name}, I searched for {cancer_type} trials but didn't find any matches in our database right now. Here's what I recommend:

• Visit ClinicalTrials.gov directly and search for "{cancer_type}"
• Contact your oncologist - they often know about trials not yet posted online
• Call the National Cancer Institute at 1-800-4-CANCER for trial referrals
• Check with major cancer centers in your area

Don't lose hope - new trials open regularly, and there may be options not in our current database.

*Please discuss all treatment options with your healthcare team.*"""
        
        # Build response with real guidance
        response_parts = []
        if relationship == 'My parent':
            response_parts.append(f"Hello {name}, I understand how difficult this must be, searching for treatment options for your parent.")
        elif relationship == 'My spouse':
            response_parts.append(f"Hello {name}, I know how challenging this is, looking for hope for your spouse.")
        elif relationship == 'My child':
            response_parts.append(f"Hello {name}, I can only imagine how heartbreaking this is as a parent.")
        else:
            response_parts.append(f"Hello {name}, I understand you're going through an incredibly difficult time.")
        
        response_parts.append(f"\nI found {len(trial_results)} {cancer_type} trials that might be relevant for your situation.")
        
        # Add actionable guidance
        response_parts.append(f"\n**NEXT STEPS:**")
        response_parts.append(f"• Review the trials below carefully")
        response_parts.append(f"• For each recruiting trial, click the ClinicalTrials.gov link")
        response_parts.append(f"• Look for the 'Contacts' tab on each trial page")
        response_parts.append(f"• Call during business hours to ask about enrollment")
        response_parts.append(f"• Have your medical records ready when you call")
        
        response_parts.append(f"\n**IMPORTANT REMINDERS:**")
        response_parts.append(f"• Trial eligibility can be very specific - read requirements carefully")
        response_parts.append(f"• Your oncologist can help determine which trials might be suitable")
        response_parts.append(f"• New trials open regularly, so check back if these don't work out")
        
        return "\n".join(response_parts) + "\n\n*Please discuss all treatment options with your healthcare team.*"

    # Helper methods
    def _extract_concerns(self, conversation_history: List) -> List[str]:
        concerns = []
        concern_keywords = ['worried', 'scared', 'afraid', 'anxious', 'uncertain', 'pain', 'side effects']
        for msg in conversation_history:
            user_text = msg.get('user', '').lower()
            for keyword in concern_keywords:
                if keyword in user_text:
                    concerns.append(keyword)
        return list(set(concerns))

    def _determine_tone(self, emotional_state: str) -> str:
        tone_map = {
            'high_distress': 'gentle and calming',
            'moderate_concern': 'reassuring and supportive',
            'positive_coping': 'encouraging and empowering',
            'neutral': 'professional yet warm'
        }
        return tone_map.get(emotional_state, 'supportive')

    def _post_process_response(self, response: str, context: Dict) -> str:
        if 'medical advice' not in response.lower():
            response += "\n\n*Please discuss all treatment options with your healthcare team.*"
        return response


class EnhancedClinicalTrialMatcher:
    def __init__(self):
        # Initialize the NEW FIXED clinical trial matcher
        self.fixed_matcher = CompleteClinicalTrialMatcher()
        
        # Keep the old ChromaDB for fallback (optional)
        self.collection = self.init_chromadb()
        
        # Initialize the personalized response generator
        if 'response_generator' not in st.session_state:
            llm_client = self.setup_llm_client()
            st.session_state.response_generator = PersonalizedResponseGenerator(llm_client)
    
    def setup_llm_client(self):
        """Setup OpenAI LLM client"""
        try:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                return None
            
            client = openai.OpenAI(api_key=api_key)
            
            # Silent test of the client
            try:
                test_response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "Hello"}],
                    max_tokens=5
                )
                return client
            except Exception as test_error:
                return None
            
        except Exception as e:
            return None
        
    @st.cache_resource
    def init_chromadb(_self):
        """Initialize ChromaDB connection (for fallback)"""
        try:
            client = chromadb.PersistentClient(path="data/chroma_db")
            collection = client.get_collection(name="clinical_trials")
            return collection
        except Exception as e:
            return None
    
    def extract_cancer_type_for_new_system(self, query):
        """Extract cancer type for the new system format"""
        cancer_mapping = {
            'breast': 'breast_cancer',
            'lung': 'lung_cancer', 
            'blood': 'blood_cancer',
            'leukemia': 'blood_cancer',
            'lymphoma': 'blood_cancer',
            'myeloma': 'blood_cancer',
            'brain': 'brain_cancer',
            'liver': 'liver_cancer',
            'pancreatic': 'pancreatic_cancer',
            'prostate': 'prostate_cancer',
            'ovarian': 'ovarian_cancer',
            'colorectal': 'colorectal_cancer',
            'colon': 'colorectal_cancer',
            'skin': 'skin_cancer',
            'melanoma': 'skin_cancer'
        }
        
        query_lower = query.lower()
        
        for keyword, cancer_type in cancer_mapping.items():
            if keyword in query_lower:
                return cancer_type
        
        return 'general_cancer'
    
    def search_trials_with_new_system(self, query, user_location=""):
        """Search using the NEW FIXED system"""
        
        # Extract cancer type
        cancer_type = self.extract_cancer_type_for_new_system(query)
        
        # Build user criteria for new system
        user_criteria = {
            'cancer_type': cancer_type,
            'location': user_location or st.session_state.get('user_location', ''),
        }
        
        # Add optional criteria from session state
        if st.session_state.get('user_age', 0) > 0:
            user_criteria['age'] = st.session_state['user_age']
        
        if st.session_state.get('user_gender'):
            user_criteria['gender'] = st.session_state['user_gender']
        
        try:
            # Use the NEW FIXED system
            with st.spinner("🔍 Searching with improved verification system..."):
                results = self.fixed_matcher.search_trials_for_user(user_criteria)
            
            return results, cancer_type
            
        except Exception as e:
            st.error(f"Error with new system: {e}")
            return [], cancer_type
    
    def generate_enhanced_ai_response(self, query, cancer_type, results_count, trial_results):
        """Generate enhanced AI response using PersonalizedResponseGenerator"""
        
        # Check if response generator exists
        if 'response_generator' not in st.session_state:
            return "Error: Response generator not initialized"
        
        response_generator = st.session_state.response_generator
        
        # Build patient profile from session state
        patient_profile = {
            'preferred_name': st.session_state.get('user_name', 'friend'),
            'age': st.session_state.get('user_age'),
            'cancer_type': cancer_type,
            'location': st.session_state.get('user_location'),
            'relationship_context': st.session_state.get('relationship', 'Myself').lower(),
            'treatment_history': st.session_state.get('treatment_history', []),
            'emotional_state': st.session_state.get('mood', 'Hopeful').lower()
        }
        
        # Get conversation history
        conversation_history = st.session_state.get('conversation_history', [])
        
        # Generate personalized response
        response = response_generator.generate_personalized_response(
            user_input=query,
            patient_profile=patient_profile,
            conversation_history=conversation_history,
            trial_results=trial_results
        )
        
        # Update conversation history
        conversation_history.append({
            'user': query,
            'bot': response,
            'timestamp': datetime.now().isoformat()
        })
        st.session_state.conversation_history = conversation_history
        
        return response

    def display_fixed_trial(self, trial_data, rank):
        """Display trial using the NEW FIXED format - no more contradictions!"""
        
        nct_id = trial_data.get('nct_id', 'Unknown')
        title = trial_data.get('title', 'Untitled Study')
        verification_status = trial_data.get('verification_status', '❓ UNKNOWN')
        last_verified = trial_data.get('last_verified', 'Never')
        
        cancer_type = trial_data.get('cancer_type', 'unknown').replace('_', ' ').title()
        phase = trial_data.get('phase', 'Not Specified')
        location = trial_data.get('primary_location', 'Location TBD')
        
        # FIXED: Single, clear status (no contradictions!)
        recruitment_status = trial_data.get('recruitment_status', '❓ Unknown')
        is_recruiting = trial_data.get('is_recruiting', False)
        
        sponsor = trial_data.get('sponsor', 'Unknown Sponsor')
        match_score = trial_data.get('match_score', 0)
        
        summary = trial_data.get('brief_summary', 'No summary available')
        if len(summary) > 200:
            summary = summary[:200] + "..."
        
        eligibility = trial_data.get('eligibility_criteria', '')
        if eligibility and len(eligibility) > 150:
            eligibility = eligibility[:150] + "..."
        
        with st.container():
            st.subheader(f"Trial #{rank}: {title}")
            
            # Display verification status
            if "✅ VERIFIED" in verification_status:
                st.success(f"{verification_status} (Last verified: {last_verified})")
            elif "⚠️ PARTIALLY VERIFIED" in verification_status:
                st.warning(f"{verification_status} (Last verified: {last_verified})")
            else:
                st.error(f"{verification_status} (Last verified: {last_verified})")
            
            # Display key information
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**NCT Number:** {nct_id}")
                st.write(f"**Cancer Type:** {cancer_type}")
                st.write(f"**Phase:** {phase}")
                st.write(f"**Location:** {location}")
            with col2:
                st.write(f"**Status:** {recruitment_status}")
                st.write(f"**Sponsor:** {sponsor}")
                
                # Star rating based on match score
                if match_score >= 80:
                    stars = "⭐⭐⭐⭐⭐"
                elif match_score >= 60:
                    stars = "⭐⭐⭐⭐"
                elif match_score >= 40:
                    stars = "⭐⭐⭐"
                elif match_score >= 20:
                    stars = "⭐⭐"
                else:
                    stars = "⭐"
                
                st.write(f"**Match Score:** {match_score}% {stars}")
            
            # Study summary
            if summary and summary != 'No summary available':
                with st.expander("📋 View Study Details"):
                    st.write(summary)
            
            # Eligibility criteria
            if eligibility:
                with st.expander("✅ Key Eligibility Criteria"):
                    st.write(eligibility)
            
            # Action buttons and guidance
            if is_recruiting:
                st.success("**📞 How to Apply:**")
                if nct_id != 'Unknown':
                    st.write(f"🔗 [**VIEW FULL DETAILS & APPLY**](https://clinicaltrials.gov/study/{nct_id})")
                    
                    with st.expander("📋 Next Steps Guide"):
                        st.info("""
                        **How to Apply for This Trial:**
                        • Click the link above to visit the official trial page
                        • Look for the 'Contacts' tab for real contact information
                        • Review eligibility requirements carefully
                        • Call during business hours to ask about enrollment
                        • Have your medical records ready when you call
                        • Discuss with your oncologist before applying
                        """)
                else:
                    st.info("Contact your oncologist for information about this trial.")
            else:
                st.info("**ℹ️ This trial is not currently recruiting new participants.**")
                if nct_id != 'Unknown':
                    st.write(f"🔗 [Check for Updates on ClinicalTrials.gov](https://clinicaltrials.gov/study/{nct_id})")
                st.write("💡 **Tip:** New trials open regularly - bookmark this search and check back weekly")
            
            st.divider()


def track_response_quality():
    """Track response personalization effectiveness"""
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👍 This felt personal and helpful"):
            st.session_state.response_feedback = 'positive'
            st.success("Thank you for your feedback!")
    with col2:
        if st.button("👎 This felt generic or unhelpful"):
            st.session_state.response_feedback = 'negative'
            st.info("Thank you - we'll work to improve the responses.")


def main():
    st.set_page_config(
        page_title="Clinical Trial Matcher",
        page_icon="🏥",
        layout="wide"
    )
    
    # Initialize the ENHANCED matcher with NEW FIXED system
    matcher = EnhancedClinicalTrialMatcher()
    
    # Enhanced header
    st.title("🏥 Cancer Clinical Trial Matcher")
    st.write("Find relevant cancer clinical trials with AI-powered personalized guidance and real-time verification")
    
    # Enhanced sidebar with more personal information
    st.sidebar.header("Personal Information")
    user_name = st.sidebar.text_input("What should I call you?", value="friend")
    st.session_state['user_name'] = user_name
    
    # Additional personal details for better AI responses
    user_age = st.sidebar.number_input("Age (optional)", min_value=0, max_value=120, value=0)
    if user_age > 0:
        st.session_state['user_age'] = user_age
    
    user_location = st.sidebar.text_input("Location (optional)", placeholder="e.g., New York, NY")
    if user_location:
        st.session_state['user_location'] = user_location
    
    user_gender = st.sidebar.selectbox("Gender (optional)", ["", "Male", "Female", "Other"])
    if user_gender:
        st.session_state['user_gender'] = user_gender.lower()
    
    relationship = st.sidebar.selectbox(
        "Looking for trials for:",
        ["Myself", "My spouse", "My parent", "My child", "A friend", "Family member"]
    )
    st.session_state['relationship'] = relationship
    
    mood = st.sidebar.select_slider(
        "How are you feeling?",
        options=["Overwhelmed", "Worried", "Hopeful", "Determined", "Optimistic"],
        value="Hopeful"
    )
    st.session_state['mood'] = mood
    
    if mood in ["Overwhelmed", "Worried"]:
        st.sidebar.info("You're not alone. Take things one step at a time.")
    
    # Main search
    st.header("Tell me about your situation")
    
    # Quick buttons
    col1, col2, col3 = st.columns(3)
    
    example_query = ""
    with col1:
        if st.button("Breast Cancer", use_container_width=True):
            example_query = "I'm looking for breast cancer immunotherapy trials"
    with col2:
        if st.button("Lung Cancer", use_container_width=True):
            example_query = "My husband has lung cancer and needs treatment options"
    with col3:
        if st.button("Blood Cancer", use_container_width=True):
            example_query = "Looking for leukemia trials for my daughter"
    
    # Search input
    user_query = st.text_area(
        "Describe your situation:",
        value=example_query,
        placeholder="Example: I'm a 52-year-old man with prostate cancer. I've tried hormone therapy but it's not working...",
        height=100
    )
    
    # Search button with NEW SYSTEM
    if st.button("🔍 Search for Trials", type="primary", use_container_width=True):
        if user_query.strip():
            
            # Use the NEW FIXED SYSTEM
            results, cancer_type = matcher.search_trials_with_new_system(user_query, user_location)
            results_count = len(results)
            
            # Enhanced AI response
            ai_response = matcher.generate_enhanced_ai_response(user_query, cancer_type, results_count, results)
            
            # Display with proper text color
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); 
                        padding: 20px; border-radius: 10px; margin: 20px 0; 
                        color: #000000; font-family: Arial, sans-serif; line-height: 1.6;">
                {ai_response}
            </div>
            """, unsafe_allow_html=True)
            
            # Add response quality tracking
            track_response_quality()
            
            # Display results with NEW FIXED FORMAT
            if results:
                st.header(f"Found {len(results)} Relevant Trial{'s' if len(results) != 1 else ''}")
                
                # Show summary statistics
                recruiting_count = sum(1 for trial in results if trial.get('is_recruiting', False))
                verified_count = sum(1 for trial in results if '✅ VERIFIED' in trial.get('verification_status', ''))
                avg_score = sum(trial.get('match_score', 0) for trial in results) / len(results) if results else 0
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Currently Recruiting", recruiting_count)
                with col2:
                    st.metric("Fully Verified", verified_count)
                with col3:
                    st.metric("Average Match Score", f"{avg_score:.1f}%")
                
                # Filter options
                show_recruiting_only = st.checkbox("Show only recruiting trials", value=True)
                
                # Display trials with NEW FIXED format
                displayed_count = 0
                for i, trial_data in enumerate(results, 1):
                    is_recruiting = trial_data.get('is_recruiting', False)
                    
                    if show_recruiting_only and not is_recruiting:
                        continue
                    
                    displayed_count += 1
                    matcher.display_fixed_trial(trial_data, displayed_count)
                
                if displayed_count == 0 and show_recruiting_only:
                    st.warning("No recruiting trials found. Uncheck the filter to see all trials.")
                    
            else:
                st.warning("No trials found. Try adjusting your search terms or checking for different cancer types.")
                st.info("""
                **Suggestions:**
                • Try different cancer type keywords
                • Search for more general terms like 'cancer' or 'oncology'
                • Check back later as new trials are added regularly
                • Contact your oncologist for local trial information
                """)
        else:
            st.warning("Please describe your situation so I can help find relevant trials.")
    
    # Resources
    st.sidebar.markdown("---")
    st.sidebar.write("**Additional Resources**")
    st.sidebar.write("📞 National Cancer Institute: 1-800-4-CANCER")
    st.sidebar.write("💬 CancerCare Helpline: 1-800-813-HOPE")
    st.sidebar.write("🌐 Clinical Trials: trials.cancer.gov")
    st.sidebar.write("🔍 Official Database: ClinicalTrials.gov")
    
    # Show conversation history if available
    if st.session_state.get('conversation_history'):
        with st.sidebar.expander("Conversation History"):
            for i, convo in enumerate(st.session_state.conversation_history[-3:]):  # Show last 3
                st.write(f"**You:** {convo['user'][:50]}...")
                st.write(f"**AI:** {convo['bot'][:50]}...")
                st.write("---")


if __name__ == "__main__":
    main()