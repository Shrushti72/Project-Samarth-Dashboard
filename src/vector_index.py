import pandas as pd
import numpy as np
import os
from typing import List, Tuple, Dict
# Assuming 'retriever.py' is in the same directory
try:
    from retriever import DataRetriever 
except ImportError:
    # Fallback for execution environments
    print("Warning: Could not import DataRetriever. Ensure retriever.py is available.")
    # Define a mock class to prevent hard crash if DataRetriever cannot be found
    class DataRetriever:
        def __init__(self): pass
        def get_crop_data(self): return pd.DataFrame()
        def get_rainfall_data(self): return pd.DataFrame()


# Define constants
VECTOR_DIMENSION = 384 
VECTOR_INDEX_FILE = 'data/clean/vector_index_data.csv' # Changed to CSV for robust portability

class VectorIndex:
    """
    Handles the creation and storage of a vector index from the cleaned, 
    structured data.
    """

    def __init__(self, vector_dim: int = VECTOR_DIMENSION):
        """Initializes the VectorIndex and loads the data retriever."""
        self.retriever = DataRetriever()
        self.vector_dim = vector_dim
        self.df_index: pd.DataFrame = pd.DataFrame()

    @staticmethod
    def generate_mock_embedding(text: str, dim: int) -> np.ndarray:
        """
        MOCK EMBEDDING FUNCTION: Generates a random NumPy array 
        to simulate a real text embedding.
        """
        np.random.seed(hash(text) % (2**32 - 1))
        return np.random.rand(dim).astype(np.float32)

    def _create_crop_documents(self) -> List[Dict]:
        """Converts crop production DataFrame rows into textual documents."""
        df_crop = self.retriever.get_crop_data()
        
        documents = []
        if df_crop.empty:
            return documents
            
        for _, row in df_crop.iterrows():
            if pd.notna(row['production_tonnes']):
                text = (
                    f"The agricultural production data for the state of {row['state']} "
                    f"shows that the **{row['crop']}** production in the year {row['year']} "
                    f"was **{row['production_tonnes']:.2f} tonnes**."
                )
                
                documents.append({
                    'text': text,
                    'source': 'crop_production',
                    'state': row['state'],
                    'year': row['year'],
                    'metadata': {'crop': row['crop'], 'production_tonnes': row['production_tonnes']}
                })
        return documents

    def _create_rainfall_documents(self) -> List[Dict]:
        """Converts rainfall DataFrame rows into textual documents."""
        df_rainfall = self.retriever.get_rainfall_data()
        
        documents = []
        if df_rainfall.empty:
            return documents

        for _, row in df_rainfall.iterrows():
            if pd.notna(row['rainfall_mm']):
                text = (
                    f"The annual rainfall data for the region of {row['state']} "
                    f"in the year {row['year']} was **{row['rainfall_mm']:.2f} mm**."
                )
                documents.append({
                    'text': text,
                    'source': 'rainfall',
                    'state': row['state'],
                    'year': row['year'],
                    'metadata': {'rainfall_mm': row['rainfall_mm']}
                })
        return documents

    def build_index(self):
        """Builds the complete vector index by creating documents and embeddings."""
        print("Starting index building...")
        
        crop_docs = self._create_crop_documents()
        rainfall_docs = self._create_rainfall_documents()
        all_docs = crop_docs + rainfall_docs
        print(f"Total documents created: {len(all_docs)}")

        if not all_docs:
            print("No documents to index. Ensure data preparation is complete.")
            return

        data_for_df = []
        for doc in all_docs:
            embedding = self.generate_mock_embedding(doc['text'], self.vector_dim)
            
            row = {
                'text': doc['text'],
                'source': doc['source'],
                'state': doc['state'],
                'year': doc['year'],
                # Store embedding as a comma-separated string for CSV compatibility
                'embedding_str': ','.join(map(str, embedding.tolist())) 
            }
            data_for_df.append(row)
            
        self.df_index = pd.DataFrame(data_for_df)
        print("Embeddings generated and index DataFrame created.")

    def save_index(self, path: str = VECTOR_INDEX_FILE):
        """Saves the index DataFrame to a CSV file."""
        if self.df_index.empty:
            print("Index is empty. Build the index first.")
            return
            
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        try:
            # Save as CSV
            self.df_index.to_csv(path, index=False)
            print(f"Vector index data saved to {path}")
        except Exception as e:
            print(f"Error saving index to CSV: {e}")
            
    def load_index(self, path: str = VECTOR_INDEX_FILE):
        """Loads the vector index DataFrame from a CSV file."""
        try:
            # Load from CSV
            self.df_index = pd.read_csv(path)
            # You would typically convert 'embedding_str' back to a list/array here
            print(f"Vector index loaded successfully from {path}. Rows: {len(self.df_index)}")
        except FileNotFoundError:
            print(f"Index file not found at {path}. Please build the index first.")
            self.df_index = pd.DataFrame() # Ensure an empty DF is set on failure
        except Exception as e:
            print(f"Error loading index: {e}")
            self.df_index = pd.DataFrame() # Ensure an empty DF is set on failure

# --- Example Usage ---
if __name__ == '__main__':
    print("--- Testing VectorIndex Creation ---")
    
    # Instantiate and build
    index_builder = VectorIndex()
    index_builder.build_index()
    
    # Save the index
    # We use relative path for test block execution
    save_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), VECTOR_INDEX_FILE)
    index_builder.save_index(path=save_path)
    
    # Load and verify
    new_index_loader = VectorIndex()
    new_index_loader.load_index(path=save_path)

    if not new_index_loader.df_index.empty:
        print("\nSample Index Records:")
        # Note the column names are now 'text' and 'source'
        print(new_index_loader.df_index[['text', 'source']].head())
        print("\nVector Column Check (first 5 values of first vector string):")
        first_embedding_str = new_index_loader.df_index['embedding_str'].iloc[0]
        print(f"Type: {type(first_embedding_str)}")
        print(first_embedding_str.split(',')[:5])
    else:
        print("\nVerification failed: Index DataFrame is empty after load attempt.")
    
    print("--- VectorIndex Test Complete ---")