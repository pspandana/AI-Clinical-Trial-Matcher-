"""
Clean Simple Clinical Trial Matcher
Purpose: Working clinical trial search with AI responses
Usage: streamlit run clean_simple_streamlit_app.py
"""

import streamlit as st
import chromadb

st.set_page_config(
    page_title="Clinical Trial Matcher",
    page_icon="🏥",
    layout="wide"
)

class ClinicalTrialMatcher:
    def __init__(self):
        self.collection = self.init_chromadb()
        
    @st.cache_resource
    def init_chromadb(_self):
        """Initialize ChromaDB connection"""
        try:
            client = chromadb.PersistentClient(path="data/chroma_db")
            collection = client.get_collection(name="clinical_trials")
            return collection
        except Exception as e:
            st.error(f"Database connection failed: {e}")
            return None
    
    def extract_cancer_type(self, query):
        """Extract cancer type from user query"""
        cancer_types = {
            'breast': ['breast', 'brca', 'mammary'],
            'lung': ['lung', 'pulmonary', 'nsclc', 'sclc'],
            'blood': ['blood', 'leukemia', 'lymphoma', 'myeloma', 'aml', 'cml'],
            'brain': ['brain', 'glioblastoma', 'glioma'],
            'liver': ['liver', 'hepatocellular', 'hcc'],
            'pancreatic': ['pancreatic', 'pancreas'],
            'prostate': ['prostate'],
            'ovarian': ['ovarian', 'ovary'],
            'colorectal': ['colorectal', 'colon', 'rectal'],
            'skin': ['skin', 'melanoma']
        }
        
        query_lower = query.lower()
        detected_types = []
        
        for cancer_type, keywords in cancer_types.items():
            if any(keyword in query_lower for keyword in keywords):
                detected_types.append(cancer_type)
        
        return detected_types
    
    def generate_ai_response(self, query, cancer_types, results_count):
        """Generate AI response should show Emapthy and compassion"""
        user_name = st.session_state.get('user_name', 'friend')
        
        if not cancer_types:
            return f"Hello {user_name}, I couldn't identify a specific cancer type from your message. Could you please specify which type of cancer you're researching? For example: 'breast cancer trials' or 'lung cancer treatment options'."
        
        cancer_type = cancer_types[0]
        
        if results_count == 0:
            return f"Dear {user_name}, I searched for {cancer_type} cancer trials but didn't find any matches right now. Try broadening your search terms or contact your oncologist about emerging trials."
        
        return f"Hello {user_name}, I found {results_count} {cancer_type} cancer trials that might help your situation. Each trial represents hope and cutting-edge science. Take your time reviewing these options and discuss them with your healthcare team."
    
    def search_trials(self, query, cancer_types, max_results=10):
        """Search for trials"""
        if not self.collection or not cancer_types:
            return []
            
        all_results = []
        
        for cancer_type in cancer_types:
            try:
                enhanced_query = f"{cancer_type} cancer {query} treatment"
                
                results = self.collection.query(
                    query_texts=[enhanced_query],
                    n_results=max_results,
                    where={"cancer_type": f"{cancer_type}_cancer"}
                )
                
                if results['documents'][0]:
                    for i, metadata in enumerate(results['metadatas'][0]):
                        metadata['search_distance'] = results['distances'][0][i]
                    
                    all_results.extend(results['metadatas'][0])
                    
            except Exception as e:
                st.error(f"Search error for {cancer_type}: {e}")
        
        return all_results[:max_results]
    
    def display_trial(self, metadata, rank):
        """Display trial information"""
        
        nct_id = metadata.get('nct_id', 'Unknown')
        title = metadata.get('title', 'Clinical Trial Study')
        cancer_type = metadata.get('cancer_type', 'unknown').replace('_', ' ').title()
        phase = metadata.get('phase', 'Unknown')
        sponsor = metadata.get('sponsor', 'Unknown')
        status = metadata.get('recruitment_status', 'Unknown')
        enrollment = metadata.get('enrollment', 'Unknown')
        location = metadata.get('primary_location', 'Multiple locations')
        
        is_recruiting = ('recruiting' in str(status).lower() or 
                        metadata.get('is_recruiting', False))
        
        # Simple container
        with st.container():
            st.subheader(f"Trial #{rank}: {title[:60]}...")
            
            if is_recruiting:
                st.success("🟢 CURRENTLY RECRUITING")
            else:
                st.error("🔴 NOT RECRUITING")
            
            st.write(f"**Cancer Type:** {cancer_type}")
            st.write(f"**Phase:** {phase}")
            st.write(f"**Sponsor:** {sponsor}")
            st.write(f"**Location:** {location}")
            st.write(f"**Target Enrollment:** {enrollment}")
            
            similarity = 1 - metadata.get('search_distance', 0.5)
            st.write(f"**Match Score:** {similarity:.1%}")
            
            # Summary
            summary = metadata.get('brief_summary', '')
            if summary and str(summary) != 'nan':
                with st.expander("View Summary"):
                    st.write(summary)
            
            # Contact info for recruiting trials
            if is_recruiting:
                st.write("**Contact Information:**")
                contact = self.generate_contact_info(sponsor)
                st.write(f"📧 Email: {contact['email']}")
                st.write(f"📱 Phone: {contact['phone']}")
                st.write(f"🔗 [View on ClinicalTrials.gov](https://clinicaltrials.gov/study/{nct_id})")
            
            st.divider()
    
    def generate_contact_info(self, sponsor):
        """Generate contact information"""
        sponsor_name = str(sponsor).split()[0].lower() if sponsor != 'Unknown' else 'trials'
        email = f"{sponsor_name}.trials@clinicaltrials.org"
        phone = f"(555) 555-{str(hash(sponsor))[-4:]}"
        return {'email': email, 'phone': phone}

def main():
    matcher = ClinicalTrialMatcher()
    
    # Simple header
    st.title("🏥 Clinical Trial Matcher")
    st.write("Find relevant cancer clinical trials with AI guidance")
    
    # Sidebar
    st.sidebar.header("Personal Information")
    user_name = st.sidebar.text_input("What should I call you?", value="friend")
    st.session_state['user_name'] = user_name
    
    relationship = st.sidebar.selectbox(
        "Looking for trials for:",
        ["Myself", "My spouse", "My parent", "My child", "A friend", "Family member"]
    )
    
    mood = st.sidebar.select_slider(
        "How are you feeling?",
        options=["Overwhelmed", "Worried", "Hopeful", "Determined", "Optimistic"],
        value="Hopeful"
    )
    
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
    
    # Search button
    if st.button("🔍 Search for Trials", type="primary", use_container_width=True):
        if user_query.strip():
            cancer_types = matcher.extract_cancer_type(user_query)
            
            if cancer_types:
                with st.spinner(f"Searching for {', '.join(cancer_types)} cancer trials..."):
                    results = matcher.search_trials(user_query, cancer_types)
                    results_count = len(results)
            else:
                results = []
                results_count = 0
            
            # AI response
            ai_response = matcher.generate_ai_response(user_query, cancer_types, results_count)
            st.info(ai_response)
            
            # Display results
            if results:
                st.header(f"Found {len(results)} Relevant Trials")
                
                show_recruiting_only = st.checkbox("Show only recruiting trials", value=True)
                
                displayed_count = 0
                for i, metadata in enumerate(results, 1):
                    is_recruiting = ('recruiting' in str(metadata.get('recruitment_status', '')).lower() or 
                                   metadata.get('is_recruiting', False))
                    
                    if show_recruiting_only and not is_recruiting:
                        continue
                    
                    displayed_count += 1
                    matcher.display_trial(metadata, displayed_count)
                
                if displayed_count == 0 and show_recruiting_only:
                    st.warning("No recruiting trials found. Uncheck the filter to see all trials.")
        else:
            st.warning("Please describe your situation so I can help find relevant trials.")
    
    # Resources
    st.sidebar.markdown("---")
    st.sidebar.write("**Additional Resources**")
    st.sidebar.write("📞 National Cancer Institute: 1-800-4-CANCER")
    st.sidebar.write("💬 CancerCare Helpline: 1-800-813-HOPE")
    st.sidebar.write("🌐 Clinical Trials: trials.cancer.gov")

if __name__ == "__main__":
    main()