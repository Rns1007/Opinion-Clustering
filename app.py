import streamlit as st
import pandas as pd
import plotly.express as px
import os
import json
import time
from processor import TweetProcessor
from db import DatabaseManager
from data_generator import TaxonomyAgent
from analytics_agent import SQLAnalyticsAgent

# --- Config & Styles ---
st.set_page_config(page_title="SAMARTH: Cognitive Twitter Engine", layout="wide", page_icon="🧠")

st.markdown("""
<style>
    /* Cyberpunk / Terminal Theme */
    .stApp {
        background-color: #0e1117;
        color: #00FF00;
    }
    .stButton>button {
        border: 1px solid #00FF00;
        background-color: transparent;
        color: #00FF00;
        font-family: 'Courier New', Courier, monospace;
    }
    .stButton>button:hover {
        background-color: #00FF00;
        color: #000000;
    }
    h1, h2, h3 {
        font-family: 'Courier New', Courier, monospace;
        color: #00FF00 !important;
    }
    .log-box {
        background-color: #000000;
        border: 1px solid #333;
        padding: 10px;
        font-family: 'Courier New', Courier, monospace;
        color: #00FF00;
        font-size: 12px;
        height: 200px;
        overflow-y: scroll;
    }
    .metric-box {
        border: 1px solid #333;
        padding: 10px;
        border-radius: 5px;
        background: #161b22;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State ---
if 'logs' not in st.session_state:
    st.session_state.logs = ["System Initialized..."]
if 'processed_df' not in st.session_state:
    st.session_state.processed_df = None

def log(message):
    ts = time.strftime("%H:%M:%S")
    st.session_state.logs.append(f"[{ts}] {message}")

# --- Sidebar ---
with st.sidebar:
    st.title("⚙️ SYSTEM KERNEL")
    api_key = st.text_input("Google API Key", type="password", help="Required for the Neural Core (Gemini)")
    if api_key:
        os.environ['GOOGLE_API_KEY'] = api_key
    
    st.divider()
    st.subheader("System Logs")
    log_container = st.container()
    with log_container:
        log_text = "<br>".join(st.session_state.logs[-15:])
        st.markdown(f"<div class='log-box'>{log_text}</div>", unsafe_allow_html=True)

# --- Main UI ---
st.title("🧠 SAMARTH: Opinion Clustering Engine")

tab1, tab2, tab3 = st.tabs(["DATA INGESTION (L1)", "NEURAL PROCESSING (L2)", "COGNITIVE ANALYTICS (L3)"])

# --- TAB 1: Ingestion & Physical Clustering ---
with tab1:
    st.header("Raw Data Processing")
    
    uploaded_file = st.file_uploader("Upload Tweet JSON", type=['json'])
    
    if uploaded_file:
        if st.button("Initiate HDBSCAN Protocol"):
            processor = TweetProcessor()
            with st.spinner("Decoding & Vectorizing..."):
                log("Loading data...")
                df = processor.load_and_clean(uploaded_file.name) # In real app, handle file object properly
                # For demo, we assume file exists locally or we save it temp
                # Workaround for Streamlit file uploader path
                with open("temp_upload.json", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                df = processor.load_and_clean("temp_upload.json")
                
                if not df.empty:
                    log(f"Loaded {len(df)} tweets.")
                    df, proc_logs = processor.generate_clusters(df)
                    for l in proc_logs: log(l)
                    
                    st.session_state.processed_df = df
                    log("Physical Clustering Complete.")
                    st.success("Clustering Complete")
    
    if st.session_state.processed_df is not None:
        df = st.session_state.processed_df
        
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader("Cluster Manifold (UMAP)")
            fig = px.scatter(
                df, x='umap_x', y='umap_y', color='hdbscan_label',
                hover_data=['cleaned_text'], template='plotly_dark',
                title="Semantic Proximity Map"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.metric("Total Tweets", len(df))
            st.metric("Clusters Found", df['hdbscan_label'].nunique())
            st.metric("Noise Points", len(df[df['hdbscan_label'] == -1]))

# --- TAB 2: Agentic Enrichment ---
with tab2:
    st.header("Agentic Synthetic Generation")
    
    if st.session_state.processed_df is None:
        st.warning("Upload and Process data in Tab 1 first.")
    else:
        db = DatabaseManager()
        
        # Show current DB Stats
        conn = db.get_connection()
        stats = pd.read_sql("SELECT COUNT(*) as c FROM fact_tweets", conn)
        conn.close()
        st.info(f"Current Database Records: {stats['c'].iloc[0]}")
        
        if st.button("Engage Taxonomy Agent"):
            if not api_key:
                st.error("API Key missing!")
            else:
                agent = TaxonomyAgent(api_key)
                df = st.session_state.processed_df
                
                # Filter out noise for agent processing usually, but maybe user wants to categorize noise too?
                # We'll stick to clusters for efficiency
                clusters = df[df['hdbscan_label'] != -1]['hdbscan_label'].unique()
                
                progress_bar = st.progress(0)
                
                for i, cluster_id in enumerate(clusters):
                    log(f"Processing Cluster Batch #{cluster_id}...")
                    
                    # Get batch
                    batch = df[df['hdbscan_label'] == cluster_id].head(10) # Limit to 10 per cluster for demo speed
                    
                    # Get DB context (prevent duplicates)
                    existing_taxonomy = db.get_existing_taxonomy()
                    
                    # Agent Work
                    enriched_data = agent.process_batch(batch, existing_taxonomy)
                    
                    if enriched_data:
                        log(f"Generated {len(enriched_data)} synthetic records for Batch #{cluster_id}")
                        db.insert_enriched_batch(enriched_data)
                    
                    progress_bar.progress((i + 1) / len(clusters))
                
                st.success("Synthetic Data Generation Complete. Database Updated.")

# --- TAB 3: SQL Analytics ---
with tab3:
    st.header("Cognitive Query Interface")
    
    if not api_key:
        st.warning("System Offline. Insert API Key.")
    else:
        sql_agent = SQLAnalyticsAgent(api_key)
        
        # Chat Interface
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message.get("type") == "plot":
                    # Re-render plot if stored
                    try:
                        # Re-execute the SQL to get data for plot
                        db = DatabaseManager()
                        conn = db.get_connection()
                        df_viz = pd.read_sql(message["sql"], conn)
                        conn.close()
                        
                        if message["chart_type"] == "bar":
                            fig = px.bar(df_viz, x=message["x"], y=message["y"], title=message["title"], template='plotly_dark')
                        elif message["chart_type"] == "pie":
                            fig = px.pie(df_viz, names=message["x"], values=message["y"], title=message["title"], template='plotly_dark')
                        else:
                            fig = px.line(df_viz, x=message["x"], y=message["y"], title=message["title"], template='plotly_dark')
                        
                        st.plotly_chart(fig)
                    except:
                        st.error("Could not regenerate chart from history.")
                else:
                    st.markdown(message["content"])

        query = st.chat_input("Query the Neural Database (e.g., 'Show distribution of emotions in political tweets')")
        
        if query:
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)
                
            with st.chat_message("assistant"):
                with st.spinner("Reasoning via Chain of Thought..."):
                    response_text = sql_agent.run(query)
                    
                    # Check for Visualization request in response
                    # (Simple parsing logic for the demo)
                    import re
                    json_match = re.search(r'```json\n({.*?})\n```', response_text, re.DOTALL)
                    
                    st.markdown(response_text.replace("```json", "").replace("```", "")) # Show text
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                    
                    if json_match:
                        try:
                            config = json.loads(json_match.group(1))
                            if config.get("type") == "plot":
                                db = DatabaseManager()
                                conn = db.get_connection()
                                df_viz = pd.read_sql(config["sql"], conn)
                                conn.close()
                                
                                if config["chart_type"] == "bar":
                                    fig = px.bar(df_viz, x=config["x_column"], y=config["y_column"], title=config["title"], template="plotly_dark")
                                elif config["chart_type"] == "pie":
                                    fig = px.pie(df_viz, names=config["x_column"], values=config["y_column"], title=config["title"], template="plotly_dark")
                                else:
                                    fig = px.line(df_viz, x=config["x_column"], y=config["y_column"], title=config["title"], template="plotly_dark")
                                
                                st.plotly_chart(fig)
                                # Store viz metadata in history
                                st.session_state.messages.append({
                                    "role": "assistant", 
                                    "type": "plot", 
                                    "sql": config["sql"],
                                    "chart_type": config["chart_type"],
                                    "x": config["x_column"],
                                    "y": config["y_column"],
                                    "title": config["title"]
                                })
                        except Exception as e:
                            st.error(f"Viz Error: {e}")