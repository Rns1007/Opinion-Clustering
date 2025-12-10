import json
from langchain_google_genai import ChatGoogleGenerativeAI
# UPDATED: Import from langchain_core
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
import pandas as pd

# --- Pydantic Models for Strict JSON Output ---

class EnrichedTweet(BaseModel):
    original_text_snippet: str = Field(description="First 20 chars of original tweet for matching")
    
    # Hierarchy
    l1_macro: str = Field(description="Broadest category (e.g., 'Politics', 'Sports'). Reuse existing if applicable.")
    l2_meso: str = Field(description="Sub-category (e.g., 'Election 2024', 'Cricket World Cup'). Reuse existing if applicable.")
    l3_micro: str = Field(description="Specific opinion/nuance (e.g., 'Dissatisfaction with candidate selection').")
    description: str = Field(description="Short summary of the specific opinion.")
    
    # 10 Metrics
    sentiment: float = Field(description="Float between -1.0 (Negative) and 1.0 (Positive)")
    polarity: float = Field(description="Float 0.0 (Neutral) to 1.0 (Extreme/Radical)")
    subjectivity: float = Field(description="Float 0.0 (Objective) to 1.0 (Subjective)")
    sarcasm_prob: float = Field(description="Probability 0.0 to 1.0")
    political_leaning: str = Field(description="'Left', 'Right', 'Center', 'Libertarian', 'Authoritarian', or 'None'")
    emotion: str = Field(description="Dominant emotion: 'Joy', 'Anger', 'Sadness', 'Fear', 'Surprise', 'Disgust', 'Neutral'")
    virality_score: int = Field(description="Predicted virality potential 0-100 based on content provocativeness")
    is_call_to_action: bool = Field(description="Does the tweet ask users to do something?")
    fact_or_opinion: str = Field(description="'Fact' or 'Opinion'")
    urgency_score: int = Field(description="0-10 score of how urgent the tone is")

class BatchAnalysis(BaseModel):
    analysis: List[EnrichedTweet]

class TaxonomyAgent:
    def __init__(self, api_key):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0.2,
            google_api_key=api_key,
            max_output_tokens=8192
        )
        self.parser = PydanticOutputParser(pydantic_object=BatchAnalysis)

    def process_batch(self, batch_df, existing_taxonomy):
        """
        Processes a dataframe batch of tweets (belonging to one HDBSCAN cluster).
        Returns a list of dictionaries ready for DB insertion.
        """
        tweets_text = batch_df['cleaned_text'].tolist()
        
        # Format existing taxonomy for context
        taxonomy_str = "No existing topics yet."
        if existing_taxonomy:
            # Group by L1 to make it readable
            tax_dict = {}
            for item in existing_taxonomy:
                if item['l1_macro'] not in tax_dict:
                    tax_dict[item['l1_macro']] = set()
                tax_dict[item['l1_macro']].add(item['l2_meso'])
            
            taxonomy_str = json.dumps({k: list(v) for k,v in tax_dict.items()}, indent=2)

        prompt = ChatPromptTemplate.from_template("""
        You are an expert Social Media Taxonomist and Analyst.
        
        Your Goal: Analyze a batch of tweets that have been pre-clustered by an algorithm.
        They likely share a theme. Your job is to strictly categorize them and calculate metrics.
        
        CONTEXT - EXISTING TAXONOMY:
        {taxonomy_str}
        
        INSTRUCTIONS:
        1. For each tweet, assign a 3-level hierarchy:
           - L1 (Macro): High-level topic. USE EXISTING from context if it fits.
           - L2 (Meso): Sub-topic. USE EXISTING from context if it fits.
           - L3 (Micro): The specific opinion or nuance in this tweet.
        2. Calculate the 10 required metrics for each tweet.
        3. Output MUST be valid JSON matching the structure provided.
        
        TWEETS TO ANALYZE:
        {tweets}
        
        {format_instructions}
        """)

        formatted_prompt = prompt.format_prompt(
            taxonomy_str=taxonomy_str,
            tweets=json.dumps(tweets_text),
            format_instructions=self.parser.get_format_instructions()
        )

        try:
            response = self.llm.invoke(formatted_prompt.to_messages())
            parsed_result = self.parser.parse(response.content)
            
            # Merge results back with original IDs
            enriched_data = []
            for i, enriched in enumerate(parsed_result.analysis):
                # Robust matching or simple index matching (assuming LLM preserves order)
                # Since we send a list, we assume index correspondence for simplicity in this demo
                if i < len(batch_df):
                    original_row = batch_df.iloc[i]
                    data = enriched.dict()
                    data['original_text'] = original_row['original_text']
                    data['cleaned_text'] = original_row['cleaned_text']
                    data['hdbscan_cluster_id'] = int(original_row['hdbscan_label'])
                    
                    # Rename keys to match DB schema exactly
                    data['l1'] = data.pop('l1_macro')
                    data['l2'] = data.pop('l2_meso')
                    data['l3'] = data.pop('l3_micro')
                    
                    enriched_data.append(data)
            
            return enriched_data
            
        except Exception as e:
            print(f"Agent Error: {e}")
            return []