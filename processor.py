import json
import pandas as pd
import numpy as np
import umap.umap_ as umap
import hdbscan
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import Normalizer
import streamlit as st

class TweetProcessor:
    def __init__(self):
        # Initialize the embedding model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def load_and_clean(self, file_path):
        """Loads JSON and cleans text."""
        try:
            # FIX: Added encoding='utf-8' to handle emojis and special chars
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Handle different JSON structures
            if isinstance(data, list):
                raw_tweets = data
            elif isinstance(data, dict):
                # Try to find the list inside the dict (e.g., the "india" key in your file)
                keys = list(data.keys())
                # specific check to ensure we get a list
                if keys and isinstance(data[keys[0]], list):
                    raw_tweets = data[keys[0]]
                else:
                    # Fallback if structure is flat dict
                    raw_tweets = [data]
            
            df = pd.DataFrame(raw_tweets)
            
            # Normalize column names (Your JSON has 'text', app expects 'original_text')
            if 'text' in df.columns:
                df.rename(columns={'text': 'original_text'}, inplace=True)
            
            # Basic cleaning
            # Ensure text is string and handle missing values
            df['cleaned_text'] = df['original_text'].astype(str).fillna('')
            df['cleaned_text'] = df['cleaned_text'].str.replace(r'http\S+', '', regex=True)
            df['cleaned_text'] = df['cleaned_text'].str.replace(r'[^\w\s]', '', regex=True)
            df = df.dropna(subset=['cleaned_text'])
            
            return df
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return pd.DataFrame()

    def generate_clusters(self, df):
        """
        Runs the pipeline: Embed -> Normalize -> UMAP -> HDBSCAN
        """
        status_log = []
        
        # 1. Embed
        status_log.append("Generating embeddings (all-MiniLM-L6-v2)...")
        # Ensure we are passing a list of strings
        embeddings = self.model.encode(df['cleaned_text'].astype(str).tolist(), show_progress_bar=True)
        
        # 2. Normalize
        status_log.append("Normalizing vectors...")
        normalized_embeddings = Normalizer(norm='l2').fit_transform(embeddings)
        
        # 3. Reduce (UMAP)
        status_log.append("Reducing dimensions (UMAP)...")
        reducer = umap.UMAP(
            n_neighbors=15,
            n_components=5, 
            min_dist=0.0,
            metric='cosine',
            random_state=42
        )
        embedding_2d = reducer.fit_transform(normalized_embeddings)
        
        # 4. Cluster (HDBSCAN)
        status_log.append("Clustering (HDBSCAN)...")
        # Adjusted min_cluster_size slightly for smaller datasets
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=3, 
            min_samples=None,
            metric='euclidean',
            cluster_selection_method='eom'
        )
        cluster_labels = clusterer.fit_predict(embedding_2d)
        
        df['hdbscan_label'] = cluster_labels
        
        # Add UMAP coords for visualization
        if embedding_2d.shape[1] > 2:
            reducer_2d = umap.UMAP(n_neighbors=15, n_components=2, min_dist=0.0, metric='cosine', random_state=42)
            viz_2d = reducer_2d.fit_transform(normalized_embeddings)
            df['umap_x'] = viz_2d[:, 0]
            df['umap_y'] = viz_2d[:, 1]
        else:
            df['umap_x'] = embedding_2d[:, 0]
            df['umap_y'] = embedding_2d[:, 1]
            
        return df, status_log