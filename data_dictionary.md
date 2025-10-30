# Data Dictionary for Project Samarth

This dictionary describes the columns in the cleaned datasets.

## 1. `data/clean/rainfall_clean.csv`

**Source URL:** (Insert URL for IMD Rainfall Data Source)

| Column Name | Data Type | Description | Source Column |
| :--- | :--- | :--- | :--- |
| **state** | string | The name of the meteorological sub-division (treated as State/UT) in Title Case. | SUBDIVISION (Sub_Division_IMD_2017.csv) |
| **year** | integer | The year of observation. | YEAR (Sub_Division_IMD_2017.csv) |
| **rainfall_mm** | float | Annual rainfall in millimeters. | ANNUAL (Sub_Division_IMD_2017.csv) |

## 2. `data/clean/crop_production_clean.csv`

**Source URL:** (Insert URL for Crop Production Data Source)

| Column Name | Data Type | Description | Source Column |
| :--- | :--- | :--- | :--- |
| **state** | string | The name of the State/UT in Title Case. | States/UT (RS_Session_250_AU641.csv) |
| **year** | integer | The start year of the crop production period (e.g., 2016 for 2016-17). | Extracted from crop-year columns (e.g., Rice - 2016-17) |
| **crop** | string | The type of crop (e.g., Rice, Wheat, Pulses). | Extracted from crop-year columns (e.g., Rice - 2016-17) |
| **production_tonnes** | float | The production quantity in tonnes. | Values under crop-year columns (e.g., Rice - 2016-17) |