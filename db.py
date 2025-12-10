import sqlite3
import pandas as pd
import json
from datetime import datetime

class DatabaseManager:
    def __init__(self, db_path="twitter_analytics.db"):
        self.db_path = db_path
        self.init_db()

    def get_connection(self):
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def init_db(self):
        """
        Initializes the Star Schema:
        - dim_taxonomy: Holds the unique 3-layer hierarchy (L1, L2, L3).
        - fact_tweets: Holds the tweet text, metrics, and FK to taxonomy.
        """
        conn = self.get_connection()
        cursor = conn.cursor()

        # 1. Dimension Table: Taxonomy (The "Opinion Structure")
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS dim_taxonomy (
                taxonomy_id INTEGER PRIMARY KEY AUTOINCREMENT,
                l1_macro TEXT,
                l2_meso TEXT,
                l3_micro TEXT,
                description TEXT,
                UNIQUE(l1_macro, l2_meso, l3_micro)
            )
        ''')

        # 2. Fact Table: Tweets & Metrics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS fact_tweets (
                tweet_id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT,
                cleaned_text TEXT,
                taxonomy_id INTEGER,
                
                -- The 10 Features
                metric_sentiment FLOAT,       -- -1.0 to 1.0
                metric_polarity FLOAT,        -- 0.0 to 1.0
                metric_subjectivity FLOAT,    -- 0.0 to 1.0
                metric_sarcasm_prob FLOAT,    -- 0.0 to 1.0
                metric_political_leaning TEXT,-- Left/Right/Center/None
                metric_emotion TEXT,          -- Joy, Anger, Disgust, etc.
                metric_virality_score INTEGER,-- 0 to 100
                metric_is_call_to_action BOOLEAN,
                metric_is_fact_or_opinion TEXT, -- 'Fact' or 'Opinion'
                metric_urgency_score INTEGER, -- 0 to 10
                
                hdbscan_cluster_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (taxonomy_id) REFERENCES dim_taxonomy (taxonomy_id)
            )
        ''')
        
        conn.commit()
        conn.close()

    def get_existing_taxonomy(self):
        """Returns current L1/L2 structure to help the Agent avoid duplicates."""
        conn = self.get_connection()
        df = pd.read_sql("SELECT DISTINCT l1_macro, l2_meso FROM dim_taxonomy", conn)
        conn.close()
        return df.to_dict(orient='records')

    def insert_enriched_batch(self, enriched_data):
        """
        Inserts a batch of synthetic data. 
        Handles Taxonomy deduplication automatically.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        
        for item in enriched_data:
            # 1. Resolve Taxonomy ID
            cursor.execute('''
                INSERT OR IGNORE INTO dim_taxonomy (l1_macro, l2_meso, l3_micro, description)
                VALUES (?, ?, ?, ?)
            ''', (item['l1'], item['l2'], item['l3'], item.get('description', '')))
            
            cursor.execute('''
                SELECT taxonomy_id FROM dim_taxonomy 
                WHERE l1_macro=? AND l2_meso=? AND l3_micro=?
            ''', (item['l1'], item['l2'], item['l3']))
            
            taxonomy_id = cursor.fetchone()[0]
            
            # 2. Insert Fact
            cursor.execute('''
                INSERT INTO fact_tweets (
                    original_text, cleaned_text, taxonomy_id,
                    metric_sentiment, metric_polarity, metric_subjectivity,
                    metric_sarcasm_prob, metric_political_leaning, metric_emotion,
                    metric_virality_score, metric_is_call_to_action,
                    metric_is_fact_or_opinion, metric_urgency_score,
                    hdbscan_cluster_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                item['original_text'], item['cleaned_text'], taxonomy_id,
                item['sentiment'], item['polarity'], item['subjectivity'],
                item['sarcasm_prob'], item['political_leaning'], item['emotion'],
                item['virality_score'], item['is_call_to_action'],
                item['fact_or_opinion'], item['urgency_score'],
                item['hdbscan_cluster_id']
            ))
            
        conn.commit()
        conn.close()

    def run_query(self, sql_query):
        """Safe execution of read-only queries for the Agent."""
        conn = self.get_connection()
        try:
            df = pd.read_sql(sql_query, conn)
            return df
        except Exception as e:
            return str(e)
        finally:
            conn.close()