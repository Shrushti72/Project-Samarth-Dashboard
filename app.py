import streamlit as st
import os
import sys

# --- Setup for Module Imports ---
sys.path.append(os.path.join(os.getcwd(), 'src'))
try:
    from qa_engine import QAEngine
    from vector_index import VECTOR_DIMENSION 
except ImportError as e:
    st.error(f"Error loading core modules: {e}")
    st.error("Please ensure all required scripts (retriever.py, vector_index.py, qa_engine.py) are in the 'src/' directory.")
    QAEngine = None 

# Initialize the QAEngine only once
@st.cache_resource
def initialize_qa_engine():
    """Initializes and returns the QAEngine instance."""
    if QAEngine:
        return QAEngine()
    return None

qa_engine = initialize_qa_engine()

# --- 1. AESTHETIC & LAYOUT CONFIGURATION ---

st.set_page_config(
    page_title="Project Samarth: Agri Data Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Placeholder URL for a subtle background image. 
BACKGROUND_IMAGE_URL = "https://images.unsplash.com/photo-1549490349-0f4f5d522960?q=80&w=2070&auto=format&fit=crop&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D"

# Inject Custom CSS for Styling and Visibility
st.markdown(
    f"""
    <style>
    /* 1. Full Page Background Wallpaper */
    .stApp {{
        background-image: url({BACKGROUND_IMAGE_URL});
        background-size: cover;
        background-attachment: fixed;
        background-repeat: no-repeat;
        color: #111; 
    }}
    
    /* 2. Main Content Container (Header Card for Title/Metrics) - Solid White */
    .header-card {{
        background: white; /* Solid white background for max visibility */
        border-radius: 10px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2); 
        padding: 20px;
        margin-top: 10px;
        margin-bottom: 20px;
        color: #111 !important; 
    }}

    /* 3. General Main Content Blocks (Chat & Data) - Solid White */
    [data-testid="stVerticalBlock"] {{
        background: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
        color: #111 !important; 
    }}

    /* 4. Sidebar styling - Solid White */
    [data-testid="stSidebar"] {{
        background-color: white;
        padding-top: 20px;
        border-right: 1px solid #ddd;
    }}
    
    /* 5. Ensure all core text elements are dark */
    h1, h2, h3, h4, h5, h6, p, div {{
        color: #111 !important;
    }}
    
    /* 6. Dashboard Content Padding */
    .block-container {{
        padding-top: 1rem;
        padding-bottom: 0rem;
        padding-left: 0rem; 
        padding-right: 0rem;
    }}
    
    /* 7. Metric Boxes Styling */
    [data-testid="stMetric"] {{
        background-color: #f0f2f6; 
        border: 1px solid #e6e6e6;
        padding: 15px;
        border-radius: 5px;
        box-shadow: none;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

# --- 2. SIDEBAR - The Dashboard Control Panel ---

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/Wheat_ear_close-up.jpg/800px-Wheat_ear_close-up.jpg", caption="Project Samarth", use_container_width=True)
    st.header("Project Samarth 🌾")
    st.markdown("---")
    st.subheader("System Status")
    
    if qa_engine and qa_engine.vector_index.df_index is not None and not qa_engine.vector_index.df_index.empty:
        st.success("QA Engine Loaded")
        st.info(f"Indexed Documents: **{len(qa_engine.vector_index.df_index):,}**")
        st.info(f"Crop Data Rows: **{len(qa_engine.retriever.get_crop_data()):,}**")
    else:
        st.warning("Index not found or empty.")

    st.markdown("---")
    st.caption("Developed for Data Retrieval and QA")

# --- 3. MAIN CONTENT AREA - Organized Layout ---

def main():
    if not qa_engine:
        st.stop()

    # --- ROW 1: HEADER & KEY METRICS ---
    
    # Removed the awkward centered header at the very top.
    
    with st.container():
        st.markdown('<div class="header-card">', unsafe_allow_html=True) # White Card Starts

        col1, col2, col3 = st.columns([0.6, 0.2, 0.2])
        
        with col1:
            # OPTIMIZED PLACEMENT: Use a subheader inside the column for clear branding
            st.subheader("Project Samarth 🌾") 
            st.title("Agricultural Data Query Dashboard")
            st.markdown("**Intelligent RAG System for Indian Crop Production and Rainfall Data**")
            
        with col2:
            st.metric(label="Data Coverage (Years)", value="1901 - 2020")
            
        with col3:
            st.metric(label="Total Subdivisions", value=len(qa_engine.retriever.get_rainfall_data()['state'].unique()))

        st.markdown('</div>', unsafe_allow_html=True) # White Card Ends
    
    st.divider()

    # --- ROW 2: PRIMARY INTERFACE (QA Chat) ---
    
    chat_container = st.container()
    
    with chat_container:
        chat_col, status_col = st.columns([0.8, 0.2])

        with chat_col:
            st.subheader("Chat Interface 💬")
            
            # --- Chat Logic ---
            if "messages" not in st.session_state:
                st.session_state.messages = []
                st.session_state.messages.append({"role": "assistant", "content": "Welcome to the Samarth QA system. Ask a question about crop yields or regional rainfall!"})

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            if prompt := st.chat_input("E.g., What was the total wheat production in Maharashtra for 2017?"):
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)

                with st.chat_message("assistant"):
                    with st.spinner("Searching and Generating Answer..."):
                        try:
                            response = qa_engine.answer_question(prompt)
                            st.markdown(response)
                        except Exception as e:
                            st.error(f"An error occurred while processing your query: {e}")
                            response = f"Error: {e}"
                
                st.session_state.messages.append({"role": "assistant", "content": response})

        with status_col:
            st.subheader("RAG Info")
            st.markdown(f"**Vector Dimensions:** {VECTOR_DIMENSION}")
            st.markdown("**Last Query Type:** Semantic/Structured (Mocked)")
            st.caption("This area can show retrieval steps and latency.")

    st.markdown("---")
    
    # --- ROW 3: VISUALIZATIONS/DATA PREVIEW (Optional) ---
    
    with st.expander("Explore Raw Data Preview"):
        st.subheader("DataFrames")
        col_crop, col_rain = st.columns(2)
        
        with col_crop:
            st.caption("Crop Production Data Sample")
            st.dataframe(qa_engine.retriever.get_crop_data().head(), use_container_width=True)
            
        with col_rain:
            st.caption("Rainfall Data Sample")
            st.dataframe(qa_engine.retriever.get_rainfall_data().head(), use_container_width=True)


if __name__ == "__main__":
    main()