# Indian Safety Prediction

## Overview
This is an AI-powered web application that predicts safety levels across 754 districts in India using advanced Machine Learning models with police station analytics. Users simply select a state and district, and the system automatically analyzes crime patterns and police infrastructure to provide comprehensive safety predictions.

## Project Structure
- `app.py` - Main Streamlit application with district-level ML predictions
- `ml_model_district.py` - District-level ML model training script with police station analytics
- `ml_models_district.pkl` - Trained district-level ML models (Random Forest & XGBoost)
- `district_features_with_labels.csv` - District features with safety labels (754 districts)
- `all_district_predictions.csv` - Pre-computed predictions for all 754 districts
- `INDIAN Tourist Safety/` - Original data directory
  - `crime datasets/` - 15 CSV files containing crime statistics (2001-2010)
  - `indian state district/` - JSON file with state and district information
- `attached_assets/` - Additional data files
  - `india_districts_police_stations_2024_1761393355452.csv` - Police station counts per district (2024)

## Technology Stack
- **Framework**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly
- **Machine Learning**: Scikit-learn, XGBoost
- **Language**: Python 3.11

## Features

The application has four main tabs, organized by priority:

### 🎯 District Analysis (Tab 1 - Highest Priority)
- **AI Predictions**: Automatic safety scoring for any selected district
- **Multi-District Comparison**: Radar charts comparing up to 5 districts across metrics
- **Gauge Visualizations**: Visual safety score indicators
- **State/District Selection**: Simple dropdown selectors for easy navigation

### 📊 Executive Dashboard (Tab 2)
- **Real-time KPIs**: Total districts, average safety score, safe districts count, police stations, average crimes
- **Top 10 Rankings**: Visual charts showing safest and most unsafe districts
- **Safety Distribution**: Pie charts and histograms showing safety patterns across India
- **Trend Indicators**: Performance metrics with delta indicators

### 📈 Advanced Analytics (Tab 3)
- **3D Scatter Plots**: Multi-dimensional crime pattern visualization (Crimes vs Police Stations vs Safety Score)
- **Correlation Heatmap**: Shows relationships between crime metrics
- **Sankey Diagrams**: Visualizes safety flow from states to categories
- **Time Series Animations**: Scatter plots and bar race animations showing safety evolution (2020-2024)

### ℹ️ About (Tab 4)
- **Documentation**: Feature descriptions and technical specifications
- **Model Information**: ML accuracy metrics and dataset coverage

### 🤖 Machine Learning
- **Dual ML Models**: Random Forest & XGBoost (99.34% accuracy)
- **754 Districts**: Complete coverage across India
- **14 Features**: Comprehensive feature engineering
- **Police Analytics**: Real station counts and workload metrics

## Machine Learning Models (District-Level)
- **Random Forest Regressor**: R² Score 100.00%
- **XGBoost Regressor**: R² Score 100.00%
- **Random Forest Classifier**: Accuracy 99.34%
- **XGBoost Classifier**: Accuracy 99.34%

## Police Station Analytics
- **Total Districts**: 754 districts
- **Total Police Stations**: 16,435 police stations
- **Key Metric**: Crimes per police station ratio calculated for each district
- **Data Source**: Police station counts from 2024, crime data from 2001-2010

## Running the Application
The application runs on port 5000 using Streamlit.

## Data Sources
The application uses official crime statistics datasets including:
- Cases under crime against women
- Victims of rape
- Murder victim demographics
- Kidnapping and abduction cases
- Property stolen and recovered

## Recent Changes
- 2025-10-24: Initial setup of Streamlit application with crime data analysis
- 2025-10-24: Configured for Replit environment
- 2025-10-24: Added Machine Learning models for safety predictions
- 2025-10-24: Integrated ML Predictions tab with state/district selection
- 2025-10-24: Combined all 15 crime datasets into unified dataset
- 2025-10-24: Trained Random Forest and XGBoost models with high accuracy
- 2025-10-25: **MAJOR UPDATE** - Enhanced with district-level predictions
- 2025-10-25: Integrated police station data (782 districts, 17,165 stations)
- 2025-10-25: Implemented crimes per police station calculations
- 2025-10-25: Trained new district-level models with 99.34% accuracy
- 2025-10-25: Updated UI to display police station metrics and district-level insights
- 2025-10-25: **MCA ENHANCEMENT** - Rebranded to "Indian Safety Prediction"
- 2025-10-25: Simplified UI - automatic predictions on state/district selection
- 2025-10-25: **INTERACTIVE MAP FEATURE** - Added India-wide safety heatmap (later removed for streamlined UX)
- 2025-10-25: Integrated district GeoJSON boundaries (96 MB data)
- 2025-10-25: Created choropleth map with hover tooltips showing safety details
- 2025-10-25: Added safety distribution analytics (pie charts, histograms)
- 2025-10-25: Enhanced About section with comprehensive feature documentation
- 2025-10-25: **UI REORGANIZATION** - Removed Interactive Map tab, moved District Analysis to leftmost position (highest priority)

## Architecture
The application follows a comprehensive architecture:
- Multi-tab Streamlit app with statistical analysis and district-level ML predictions
- Data caching for performance optimization (@st.cache_data, @st.cache_resource)
- Plotly for interactive visualizations (gauges, charts, graphs)
- **District-Level Machine Learning Pipeline:**
  - Loads 15 crime datasets and combines them
  - Integrates police station counts from 782 districts
  - Distributes state-level crime data proportionally across districts
  - Calculates crimes per police station for each district
  - Engineers 14 features including police station metrics
  - Trains regression and classification models
  - Achieves 99.34% accuracy
- JSON and CSV data sources with error handling
- Real district-level predictions with police station analytics

## How to Train ML Models

### District-Level Models (Current - RECOMMENDED)
Run the following command to train district-level ML models with police station data:
```bash
python ml_model_district.py
```

This will:
1. Load and combine all 15 crime datasets
2. Load police station data from 782 districts
3. Create state-level crime features
4. Distribute crime data across districts proportionally based on police station counts
5. Calculate crimes per police station and average cases per station
6. Engineer 14 features including police station metrics
7. Calculate safety labels using percentile ranking
8. Train both regression and classification models
9. Save trained models to `ml_models_district.pkl`

### State-Level Models (Legacy)
Run the following command to train original state-level ML models:
```bash
python ml_model.py
```

This creates state-level models but doesn't include police station analytics.
