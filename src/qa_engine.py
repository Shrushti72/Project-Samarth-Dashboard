import pandas as pd
import numpy as np
import random
from typing import List, Dict, Union

# Import necessary components from your project
from retriever import DataRetriever
from vector_index import VectorIndex, VECTOR_DIMENSION

# --- Mock LLM Functions (Replace with actual LLM calls) ---

def generate_mock_llm_response(prompt: str, context: str) -> str:
    """
    MOCK LLM FUNCTION: Generates a placeholder response based on the context.
    
    **NOTE**: In a real project, you would replace this with an API call 
    to a service like OpenAI, Gemini, or a locally hosted LLM.
    """
    
    if "production" in prompt.lower() and "crop" in prompt.lower():
        if context:
            # Simple summarization for the mock
            return f"Based on the retrieved data records, the crop production information is: {context.split('.')[0]} and other relevant records."
        else:
            return "I could not find specific crop production data related to your query in the index."
            
    elif "rainfall" in prompt.lower() or "rain" in prompt.lower():
        if context:
            return f"Analyzing the rainfall context: {context.split('.')[0]}. Please refer to the full retrieved context for details."
        else:
            return "No specific rainfall records were found for this query in the vector index."
            
    else:
        # Generic response for other queries
        return "I have received your query and retrieved context. Please replace this mock function with a call to an actual Large Language Model to generate a precise answer."


# --- Core QA Engine ---

class QAEngine:
    """
    The main class for the Question Answering system, combining structured
    and vector-based data retrieval with a generation model.
    """

    def __init__(self):
        """Initializes the retriever and loads the vector index."""
        self.retriever = DataRetriever()
        self.vector_index = VectorIndex()
        
        # Load the index (it should be built from the previous step)
        # We assume the index file path is correctly set in vector_index.py (now pointing to CSV)
        self.vector_index.load_index()
        
        # NOTE: In a real system, you would also initialize your embedding model here
        # self.embedding_model = SentenceTransformer(...) 

    def get_query_embedding(self, query: str) -> np.ndarray:
        """
        MOCK EMBEDDING FUNCTION: Generates a mock vector for the query.
        
        **NOTE**: This must be replaced with the *same* embedding model used 
        to build the vector index.
        """
        # We reuse the deterministic mock from vector_index.py
        return self.vector_index.generate_mock_embedding(query, VECTOR_DIMENSION)

    def retrieve_vector(self, query: str, k: int = 5) -> List[str]:
        """
        Retrieves the top k most relevant text chunks from the vector index.
        
        This mock uses a simple distance calculation (Euclidean) on the full 
        loaded DataFrame for demonstration.
        """
        df = self.vector_index.df_index
        if df.empty:
            print("Error: Vector index is empty.")
            return []

        query_embedding = self.get_query_embedding(query)
        
        # Convert the stored embedding string back to a NumPy array for calculation
        try:
            # This is complex in a mock setup. We'll simplify the distance calculation.
            # In reality, you'd load the FAISS index itself for fast search.
            
            # Since we stored the embeddings as strings, we perform a mock relevance
            # by comparing the text of the query and the documents.
            # In a production system, DO NOT do this; use a proper vector search library (FAISS).

            # Mock: Rank documents based on text similarity (for demonstration only)
            df['relevance'] = df['text'].apply(lambda x: len(set(query.lower().split()) & set(x.lower().split())))
            
            top_docs = df.sort_values(by='relevance', ascending=False).head(k)
            return top_docs['text'].tolist()
        
        except Exception as e:
            print(f"Error during mock vector retrieval: {e}")
            return []

    def answer_question(self, query: str) -> str:
        """
        The main RAG function: Retrieve relevant context and generate an answer.
        """
        print(f"--- Processing Query: {query} ---")
        
        # 1. Determine Query Type (Simple heuristic for demonstration)
        query_lower = query.lower()
        
        # Structured Query Heuristic (Example: "What was the crop production in UP in 2018?")
        if any(keyword in query_lower for keyword in ["what was the", "how much", "find the"]) and any(num.isdigit() for num in query_lower):
            print("Attempting Structured Retrieval...")
            # For a real implementation, you would use a tool-calling LLM 
            # or regex to extract state, year, crop/rainfall type.
            
            if "rainfall" in query_lower:
                # Mock structured call for rainfall (e.g., UP in 2018)
                df_res = self.retriever.query_rainfall(state="Uttar Pradesh", year=2018)
                if not df_res.empty:
                    structured_context = df_res.to_string(index=False)
                    print("Structured Data Found.")
                    return generate_mock_llm_response(query, structured_context)
                    
        # 2. Vector Retrieval (Semantic or fallback)
        print("Performing Semantic Retrieval...")
        retrieved_texts = self.retrieve_vector(query, k=5)
        
        if not retrieved_texts:
            return "I am sorry, I could not find any relevant information in the data index to answer your question."
        
        # 3. Augmentation (Create the final context prompt)
        context = "\n---\n".join(retrieved_texts)
        full_prompt = (
            f"You are an expert in Indian agricultural data. Answer the question based ONLY on the context provided:\n\n"
            f"QUESTION: {query}\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"ANSWER:"
        )
        
        # 4. Generation (Call the LLM)
        print(f"Context retrieved: {len(retrieved_texts)} documents.")
        final_answer = generate_mock_llm_response(query, context)
        
        return final_answer

# --- Example Usage ---
if __name__ == '__main__':
    print("--- Initializing QA Engine ---")
    
    # NOTE: Ensure you have run 01_data_prep.ipynb and vector_index.py 
    # before running this script!
    qa_engine = QAEngine()
    
    print("\n--- Running Queries ---")
    
    # Query 1: Semantic query about a specific crop
    query_1 = "Tell me about rice production in Andhra Pradesh."
    answer_1 = qa_engine.answer_question(query_1)
    print(f"\nQuery: {query_1}\nAnswer: {answer_1}")

    # Query 2: Semantic query about rainfall
    query_2 = "Which regions in the North received high rainfall around 2017?"
    answer_2 = qa_engine.answer_question(query_2)
    print(f"\nQuery: {query_2}\nAnswer: {answer_2}")
    
    # Query 3: Structured Query (Mocked extraction of State/Year)
    query_3 = "What was the annual rainfall in Maharashtra in 2016?"
    answer_3 = qa_engine.answer_question(query_3)
    print(f"\nQuery: {query_3}\nAnswer: {answer_3}")

    print("\n--- QA Engine Test Complete ---")