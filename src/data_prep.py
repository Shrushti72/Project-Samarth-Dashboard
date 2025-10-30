import pandas as pd
import numpy as np
from typing import Dict, List

# --- Utility Functions ---

def standardize_state_name(state_name: str) -> str:
    """Converts state names to Title Case and handles known abbreviations/exceptions."""
    if pd.isna(state_name):
        return state_name
    
    # Common cleaning steps
    cleaned_name = str(state_name).strip()
    
    # Handle acronyms/exceptions (e.g., 'ANDAMAN & NICOBAR ISLANDS' should become 'Andaman & Nicobar Islands')
    if cleaned_name.upper() in ['A & N ISLANDS', 'ANDAMAN & NICOBAR ISLANDS']:
        return 'Andaman & Nicobar Islands'
    elif cleaned_name.upper() == 'D & N HAVELI':
        return 'Dadra & Nagar Haveli'
    elif cleaned_name.upper() == 'DNH & DD':
        return 'Dadra and Nagar Haveli and Daman and Diu'
    elif cleaned_name.upper() == 'NCT OF DELHI':
        return 'NCT of Delhi'
    elif cleaned_name.upper() == 'SUBDIVISION':
        # This is the header in the rainfall file, not a state
        return cleaned_name
    elif cleaned_name.upper() == 'STATES/UT':
        # This is the header in the crop file, not a state
        return cleaned_name
    
    # Convert to Title Case
    return cleaned_name.title()


def create_crop_production_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and normalizes the crop production data.

    Tasks:
    1. Standardize column names.
    2. Melt the data from wide to long format.
    3. Extract year and crop type from the melted column.
    4. Convert data types.
    5. Filter out aggregate/non-state rows and clean state names.
    """
    # 1. Standardize column names and clean state name
    df = df_raw.rename(columns={'States/UT': 'state'})
    df['state'] = df['state'].apply(standardize_state_name)

    # Filter out total/aggregate rows from the crop production file
    # Assuming the total/all-India rows are at the end or marked explicitly
    # Based on snippet, we can use the original file structure for now.
    # We'll rely on the provided structure.

    # 2. Identify columns for melting (crop-year combinations)
    id_vars = ['state']
    value_vars = [col for col in df.columns if col != 'state']

    # 3. Melt the DataFrame
    df_long = df.melt(
        id_vars=id_vars,
        value_vars=value_vars,
        var_name='crop_year',
        value_name='production_tonnes'
    )

    # 4. Extract 'crop' and 'year' from 'crop_year'
    # Example format: 'Rice - 2016-17', 'Wheat - 2019-20**'
    df_long[['crop', 'year_range']] = df_long['crop_year'].str.split(' - ', expand=True)

    # Extract the first year of the range and clean up asterisks/hashes
    df_long['year'] = df_long['year_range'].str.split('-').str[0].str.replace(r'[^\d]', '', regex=True)

    # Final selection and renaming
    df_clean = df_long[[
        'state',
        'year',
        'crop',
        'production_tonnes'
    ]].copy()

    # 5. Convert data types
    df_clean['year'] = pd.to_numeric(df_clean['year'], errors='coerce').astype('Int64')
    df_clean['production_tonnes'] = pd.to_numeric(
        df_clean['production_tonnes'].replace(['#', 'NA', '0', '-'], np.nan),
        errors='coerce'
    )
    df_clean['crop'] = df_clean['crop'].str.strip()

    # Filter out rows where state is not a state/UT (like 'All India')
    # Based on the snippet, 'All India' is not present, but standardizing and removing NaNs for production is key.
    df_clean.dropna(subset=['production_tonnes', 'year'], inplace=True)
    df_clean['year'] = df_clean['year'].astype(int)

    # Rename column to match requirement (already done in melt but kept for clarity)
    # The requirement is 'production_tonnes' which is already the name.
    
    return df_clean


def create_rainfall_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and normalizes the rainfall data.

    Tasks:
    1. Standardize column names.
    2. Select the required columns ('SUBDIVISION', 'YEAR', 'ANNUAL').
    3. Rename columns to 'state', 'year', 'rainfall_mm'.
    4. Convert data types and clean state names.
    """
    # 1. Standardize column names
    df = df_raw.rename(columns={'SUBDIVISION': 'state', 'YEAR': 'year', 'ANNUAL': 'rainfall_mm'})

    # 2. Select required columns
    df_clean = df[['state', 'year', 'rainfall_mm']].copy()

    # 3. Clean state names
    df_clean['state'] = df_clean['state'].apply(standardize_state_name)

    # 4. Convert data types
    df_clean['year'] = pd.to_numeric(df_clean['year'], errors='coerce').astype('Int64')
    df_clean['rainfall_mm'] = pd.to_numeric(df_clean['rainfall_mm'], errors='coerce')
    
    df_clean.dropna(subset=['rainfall_mm', 'year'], inplace=True)
    df_clean['year'] = df_clean['year'].astype(int)

    # Note: 'SUBDIVISION' in this file refers to meteorological sub-divisions, 
    # which often correspond to states/regions. We treat them as 'state' for simplicity 
    # in this initial project phase as per the instruction.

    return df_clean


def ingest_and_normalize(crop_file_path: str, rainfall_file_path: str, output_dir: str = 'data/clean'):
    """Main function to ingest, normalize, and save the datasets."""
    print("Starting data ingestion and normalization...")

    # Load data
    try:
        df_crop_raw = pd.read_csv(crop_file_path)
        df_rainfall_raw = pd.read_csv(rainfall_file_path)
        print("Raw data loaded successfully.")
    except Exception as e:
        print(f"Error loading raw data: {e}")
        return

    # Process crop production data
    df_crop_clean = create_crop_production_df(df_crop_raw)
    crop_output_path = f'{output_dir}/crop_production_clean.csv'
    df_crop_clean.to_csv(crop_output_path, index=False)
    print(f"Cleaned crop production data saved to {crop_output_path}")

    # Process rainfall data
    df_rainfall_clean = create_rainfall_df(df_rainfall_raw)
    rainfall_output_path = f'{output_dir}/rainfall_clean.csv'
    df_rainfall_clean.to_csv(rainfall_output_path, index=False)
    print(f"Cleaned rainfall data saved to {rainfall_output_path}")

    print("Normalization complete.")

if __name__ == '__main__':
    # Adjust paths based on your execution environment (e.g., if running from src/)
    # For execution inside the notebook (as intended), use relative paths to 'data/raw'
    # If running 'python src/data_prep.py' from Project-Samarth/, use:
    # ingest_and_normalize('data/raw/RS_Session_250_AU641.csv', 'data/raw/Sub_Division_IMD_2017.csv')
    pass