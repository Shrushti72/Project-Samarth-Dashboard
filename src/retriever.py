import pandas as pd
from typing import Optional, List, Dict, Union

# Define constants for file paths based on the project structure
# Assuming the script is run from the Project-Samarth/ directory
CLEAN_DATA_DIR = 'data/clean'
CROP_FILE_PATH = f'{CLEAN_DATA_DIR}/crop_production_clean.csv'
RAINFALL_FILE_PATH = f'{CLEAN_DATA_DIR}/rainfall_clean.csv'


class DataRetriever:
    """
    A class to load and retrieve data from the cleaned crop production and rainfall
    datasets. It acts as the source for the QA engine and vector index.
    """

    def __init__(self, crop_path: str = CROP_FILE_PATH, rainfall_path: str = RAINFALL_FILE_PATH):
        """
        Initializes the DataRetriever with file paths and pre-loads the data.
        """
        self.crop_path = crop_path
        self.rainfall_path = rainfall_path
        self.df_crop: Optional[pd.DataFrame] = None
        self.df_rainfall: Optional[pd.DataFrame] = None
        
        # Load data upon initialization
        self.load_data()

    def load_data(self):
        """
        Loads the cleaned CSV files into pandas DataFrames.
        """
        print("Loading cleaned data...")
        try:
            # Load Crop Production Data
            self.df_crop = pd.read_csv(
                self.crop_path,
                dtype={'state': str, 'year': 'Int64', 'crop': str, 'production_tonnes': float}
            )
            # Ensure state is in Title Case (redundant check, but good practice)
            self.df_crop['state'] = self.df_crop['state'].str.title()

            # Load Rainfall Data
            self.df_rainfall = pd.read_csv(
                self.rainfall_path,
                dtype={'state': str, 'year': 'Int64', 'rainfall_mm': float}
            )
            self.df_rainfall['state'] = self.df_rainfall['state'].str.title()

            print(f"Data loaded successfully. Crop: {len(self.df_crop)} rows, Rainfall: {len(self.df_rainfall)} rows.")
        except FileNotFoundError:
            print("Error: Cleaned data files not found. Please run '01_data_prep.ipynb' first.")
            self.df_crop = pd.DataFrame()
            self.df_rainfall = pd.DataFrame()
        except Exception as e:
            print(f"An unexpected error occurred during data loading: {e}")
            self.df_crop = pd.DataFrame()
            self.df_rainfall = pd.DataFrame()

    def get_crop_data(self) -> pd.DataFrame:
        """Returns the full cleaned crop production DataFrame."""
        return self.df_crop if self.df_crop is not None else pd.DataFrame()

    def get_rainfall_data(self) -> pd.DataFrame:
        """Returns the full cleaned rainfall DataFrame."""
        return self.df_rainfall if self.df_rainfall is not None else pd.DataFrame()

    def get_all_data(self) -> Dict[str, pd.DataFrame]:
        """Returns all loaded DataFrames as a dictionary."""
        return {
            'crop_production': self.get_crop_data(),
            'rainfall': self.get_rainfall_data()
        }

    def query_crop_production(
        self,
        state: Optional[str] = None,
        year: Optional[int] = None,
        crop: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Queries the crop production data based on state, year, and crop.
        """
        df = self.get_crop_data().copy()
        
        if df.empty:
            return df

        # Apply filters
        if state:
            state = state.title()
            df = df[df['state'] == state]
        if year is not None:
            df = df[df['year'] == year]
        if crop:
            crop = crop.strip()
            # Use contains for partial match if needed, but strict equality for now
            df = df[df['crop'].str.contains(crop, case=False, na=False)]

        return df

    def query_rainfall(
        self,
        state: Optional[str] = None,
        year: Optional[int] = None,
        min_rainfall: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Queries the rainfall data based on state, year, and minimum rainfall.
        """
        df = self.get_rainfall_data().copy()

        if df.empty:
            return df
        
        # Apply filters
        if state:
            state = state.title()
            df = df[df['state'] == state]
        if year is not None:
            df = df[df['year'] == year]
        if min_rainfall is not None:
            df = df[df['rainfall_mm'] >= min_rainfall]

        return df

# --- Example Usage (Optional, for testing the script locally) ---
if __name__ == '__main__':
    # Note: This block will only run if you execute 'python src/retriever.py'
    print("--- Testing DataRetriever ---")
    retriever = DataRetriever(
        # Adjust paths if running from 'src/' directory
        crop_path='../data/clean/crop_production_clean.csv',
        rainfall_path='../data/clean/rainfall_clean.csv'
    )

    # 1. Test full data retrieval
    print("\nFull Crop Production Data:")
    print(retriever.get_crop_data().head())

    # 2. Test filtered query
    print("\nQuery: Wheat Production in Uttar Pradesh for 2017")
    query_result = retriever.query_crop_production(
        state='Uttar Pradesh',
        year=2017,
        crop='Wheat'
    )
    print(query_result)
    
    print("\nQuery: Rainfall in Maharashtra in 2018")
    query_result = retriever.query_rainfall(
        state='Maharashtra',
        year=2018
    )
    print(query_result)
    
    print("--- DataRetriever Test Complete ---")