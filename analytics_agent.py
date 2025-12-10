import pandas as pd
import plotly.express as px
import plotly.io as pio
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.utilities import PythonREPL
import sqlite3

# --- Robust Import Logic for LangChain Agents ---
try:
    # Modern LangChain (0.1.0+)
    from langchain.agents import AgentExecutor, create_tool_calling_agent
except ImportError:
    try:
        # Legacy / Transition versions
        from langchain.agents.agent import AgentExecutor
        from langchain.agents import create_tool_calling_agent
    except ImportError:
        raise ImportError(
            "Could not import AgentExecutor. Please ensure langchain>=0.1.0 and langchain-community>=0.0.10 are installed.\n"
            "Run: pip install -U langchain langchain-community langchain-core"
        )

class SQLAnalyticsAgent:
    def __init__(self, api_key, db_path="twitter_analytics.db"):
        self.db_path = db_path
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0,
            google_api_key=api_key
        )
        self.repl = PythonREPL()

    def get_schema_info(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        schema = ""
        # Check if tables exist first to avoid errors on fresh start
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        
        target_tables = ['fact_tweets', 'dim_taxonomy']
        for table in target_tables:
            if table in tables:
                cursor.execute(f"PRAGMA table_info({table})")
                columns = [f"{row[1]} ({row[2]})" for row in cursor.fetchall()]
                schema += f"Table {table}: {', '.join(columns)}\n"
            else:
                schema += f"Table {table}: (Not created yet)\n"
        conn.close()
        return schema

    def run(self, user_query):
        schema = self.get_schema_info()
        
        @tool
        def execute_sql(query: str):
            """Executes a SQL query against the twitter_analytics.db database and returns the results as a string."""
            try:
                conn = sqlite3.connect(self.db_path)
                df = pd.read_sql(query, conn)
                conn.close()
                return df.to_markdown()
            except Exception as e:
                return f"SQL Error: {e}"

        @tool
        def generate_visualization(data_description: str, code: str):
            """
            Executes Python code to generate a Plotly figure. 
            The code MUST define a variable `fig` which is a plotly figure.
            """
            try:
                # Inject DB path into the code execution environment
                exec_globals = {"sqlite3": sqlite3, "pd": pd, "px": px, "db_path": self.db_path}
                exec(code, exec_globals)
                
                if 'fig' in exec_globals:
                    return exec_globals['fig']
                else:
                    return "Error: Code did not define a 'fig' variable."
            except Exception as e:
                return f"Visualization Error: {e}"

        tools = [execute_sql] 

        # --- FIX: Quadruple Braces for JSON inside f-string ---
        system_message = f"""
        You are a SQL Analytics Agent for a Twitter Database.
        
        DATABASE SCHEMA:
        {schema}
        
        INSTRUCTIONS:
        1. Think step-by-step (Chain of Thought).
        2. First, explore the data using `execute_sql` to understand values if needed.
        3. Generate a SQL query to answer the user's question.
        4. Join `fact_tweets` and `dim_taxonomy` on `taxonomy_id` to get topic names.
        5. If the user asks for a graph/chart, output a special JSON block at the end of your answer.
        
        Visualisation Format (Only if requested):
        ```json
        {{{{
            "type": "plot",
            "sql": "THE_SQL_QUERY_USED_FOR_DATA",
            "chart_type": "bar|line|scatter|pie",
            "x_column": "column_name",
            "y_column": "column_name",
            "title": "Chart Title"
        }}}}
        ```
        """

        # Use from_messages for proper structure
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])

        agent = create_tool_calling_agent(self.llm, tools, prompt)
        agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
        
        result = agent_executor.invoke({"input": user_query})
        return result['output']