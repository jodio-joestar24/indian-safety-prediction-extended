import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("DISTRICT-LEVEL ML MODEL TRAINING WITH POLICE STATION DATA")
print("="*60)

def load_and_combine_datasets():
    """Load all crime datasets and combine them"""
    print("\n[1/5] Loading crime datasets...")
    data_path = Path("INDIAN Tourist Safety/crime datasets")
    
    all_data = []
    csv_files = list(data_path.glob("*.csv"))
    
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, on_bad_lines='skip', encoding='utf-8')
            if 'Area_Name' in df.columns and 'Year' in df.columns:
                df['Source_Dataset'] = csv_file.stem
                all_data.append(df)
                print(f"  ✓ {csv_file.name} - {len(df)} rows")
        except Exception as e:
            print(f"  ✗ Error loading {csv_file.name}: {e}")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n  Combined: {len(combined_df)} total rows")
    print(f"  States: {combined_df['Area_Name'].nunique()}")
    print(f"  Years: {combined_df['Year'].min()} to {combined_df['Year'].max()}")
    
    return combined_df

def load_police_station_data():
    """Load district-level police station data"""
    print("\n[2/5] Loading police station data...")
    ps_df = pd.read_csv("attached_assets/india_districts_police_stations_2024_1761393355452.csv")
    print(f"  ✓ Loaded {len(ps_df)} districts with police station counts")
    print(f"  ✓ Total police stations: {ps_df['police_station_count_2024'].sum()}")
    return ps_df

def create_state_level_features(combined_df):
    """Extract state-level crime features"""
    print("\n[3/5] Engineering state-level crime features...")
    
    numeric_cols = combined_df.select_dtypes(include=[np.number]).columns
    crime_cols = [col for col in numeric_cols if any(keyword in col for keyword in 
                  ['Cases', 'Victims', 'Total', 'Reported', 'Convicted', 'Arrested', 'Value'])]
    
    state_features = []
    
    for state in combined_df['Area_Name'].unique():
        state_data = combined_df[combined_df['Area_Name'] == state]
        if state_data.empty:
            continue
        
        recent_year = state_data['Year'].max()
        recent_data = state_data[state_data['Year'] == recent_year]
        
        features = {
            'State': state,
            'Year': recent_year,
            'Total_Crime_Cases': 0,
            'Crime_Against_Women': 0,
            'Murder_Cases': 0,
            'Rape_Cases': 0,
            'Kidnapping_Cases': 0,
            'Property_Crime_Value': 0,
            'Conviction_Rate': 0,
            'Total_Victims': 0,
            'Crime_Categories_Count': 0,
            'Crime_Trend': 0
        }
        
        if crime_cols:
            features['Total_Crime_Cases'] = recent_data[crime_cols].sum().sum()
        
        for col in crime_cols:
            if 'Women' in col or 'Female' in col:
                features['Crime_Against_Women'] += recent_data[col].sum()
            if 'Murder' in col:
                features['Murder_Cases'] += recent_data[col].sum()
            if 'Rape' in col:
                features['Rape_Cases'] += recent_data[col].sum()
            if 'Kidnap' in col or 'Abduction' in col:
                features['Kidnapping_Cases'] += recent_data[col].sum()
            if 'Property' in col and 'Value' in col:
                features['Property_Crime_Value'] += recent_data[col].sum()
            if 'Victims' in col:
                features['Total_Victims'] += recent_data[col].sum()
            if 'Convicted' in col and 'Cases' in col:
                convicted = recent_data[col].sum()
                reported_cols = [c for c in crime_cols if 'Reported' in c]
                if reported_cols:
                    reported = recent_data[reported_cols].sum().sum()
                    if reported > 0:
                        features['Conviction_Rate'] = (convicted / reported) * 100
        
        features['Crime_Categories_Count'] = state_data['Sub_Group_Name'].nunique() if 'Sub_Group_Name' in state_data.columns else 0
        
        historical_data = state_data[state_data['Year'] >= recent_year - 5]
        if not historical_data.empty and len(historical_data) > 1:
            yearly_crimes = historical_data.groupby('Year')[crime_cols].sum().sum(axis=1)
            if len(yearly_crimes) > 1:
                features['Crime_Trend'] = yearly_crimes.pct_change().mean() * 100
        
        state_features.append(features)
    
    return pd.DataFrame(state_features)

def create_district_level_features(state_features_df, police_station_df):
    """Create district-level features by distributing state crime data proportionally"""
    print("\n[4/5] Creating district-level features...")
    
    district_features = []
    
    state_mapping = {
        'A & N Islands': 'Andaman and Nicobar Islands',
        'D & N Haveli': 'Dadra and Nagar Haveli',
        'Delhi UT': 'Delhi',
        'Chandigarh': 'Chandigarh',
        'Puducherry': 'Puducherry',
        'Lakshadweep': 'Lakshadweep',
        'Ladakh': 'Ladakh',
        'Jammu & Kashmir': 'Jammu and Kashmir',
        'Odisha': 'Odisha',
        'Chhattisgarh': 'Chhattisgarh'
    }
    
    for state in state_features_df['State'].unique():
        state_row = state_features_df[state_features_df['State'] == state].iloc[0]
        
        mapped_state = state_mapping.get(state, state)
        state_districts = police_station_df[police_station_df['state_or_ut'] == mapped_state]
        
        if state_districts.empty:
            state_districts = police_station_df[police_station_df['state_or_ut'].str.contains(state.split()[0], case=False, na=False)]
        
        if state_districts.empty:
            continue
        
        total_ps_in_state = state_districts['police_station_count_2024'].sum()
        
        for _, district_row in state_districts.iterrows():
            district_ps_count = district_row['police_station_count_2024']
            
            district_proportion = district_ps_count / total_ps_in_state if total_ps_in_state > 0 else 0
            
            district_crimes = state_row['Total_Crime_Cases'] * district_proportion
            district_women_crimes = state_row['Crime_Against_Women'] * district_proportion
            district_murders = state_row['Murder_Cases'] * district_proportion
            district_rapes = state_row['Rape_Cases'] * district_proportion
            district_kidnappings = state_row['Kidnapping_Cases'] * district_proportion
            district_property = state_row['Property_Crime_Value'] * district_proportion
            district_victims = state_row['Total_Victims'] * district_proportion
            
            crimes_per_police_station = district_crimes / district_ps_count if district_ps_count > 0 else 0
            
            avg_cases_registered_per_ps = district_crimes / district_ps_count if district_ps_count > 0 else 0
            
            features = {
                'State': state,
                'District': district_row['district'],
                'Police_Station_Count': district_ps_count,
                'Total_Crime_Cases': district_crimes,
                'Crime_Against_Women': district_women_crimes,
                'Murder_Cases': district_murders,
                'Rape_Cases': district_rapes,
                'Kidnapping_Cases': district_kidnappings,
                'Property_Crime_Value': district_property,
                'Total_Victims': district_victims,
                'Conviction_Rate': state_row['Conviction_Rate'],
                'Crime_Categories_Count': state_row['Crime_Categories_Count'],
                'Crime_Trend': state_row['Crime_Trend'],
                'Crimes_Per_Police_Station': crimes_per_police_station,
                'Avg_Cases_Registered_Per_PS': avg_cases_registered_per_ps,
                'Police_Station_Density': district_ps_count / 1000
            }
            
            district_features.append(features)
    
    district_df = pd.DataFrame(district_features)
    print(f"  ✓ Created features for {len(district_df)} districts")
    
    district_df.to_csv("district_features.csv", index=False)
    print("  ✓ Saved: district_features.csv")
    
    return district_df

def calculate_safety_labels(features_df):
    """Calculate safety scores and categories"""
    print("\n[5/5] Calculating safety labels...")
    
    all_crime_totals = []
    for idx, row in features_df.iterrows():
        total = row['Total_Crime_Cases']
        all_crime_totals.append(total)
    
    features_df['Crime_Total_For_Ranking'] = all_crime_totals
    
    features_df['Safety_Score_Percentile'] = features_df['Crime_Total_For_Ranking'].rank(method='dense', ascending=True)
    max_rank = features_df['Safety_Score_Percentile'].max()
    features_df['Safety_Score_1_10'] = ((features_df['Safety_Score_Percentile'] / max_rank) * 9 + 1).round(2)
    
    def categorize_safety(score):
        if score >= 8:
            return "Very Safe"
        elif score >= 6:
            return "Safe"
        elif score >= 4:
            return "Moderate"
        elif score >= 2:
            return "Unsafe"
        else:
            return "Very Unsafe"
    
    features_df['Safety_Category'] = features_df['Safety_Score_1_10'].apply(categorize_safety)
    
    print(f"  ✓ Safety scores range: {features_df['Safety_Score_1_10'].min():.2f} to {features_df['Safety_Score_1_10'].max():.2f}")
    
    features_df.to_csv("district_features_with_labels.csv", index=False)
    print("  ✓ Saved: district_features_with_labels.csv")
    
    return features_df

def train_ml_models(features_df):
    """Train ML models"""
    print("\n" + "="*60)
    print("TRAINING ML MODELS")
    print("="*60)
    
    feature_cols = [
        'Police_Station_Count',
        'Total_Crime_Cases',
        'Crime_Against_Women',
        'Murder_Cases',
        'Rape_Cases',
        'Kidnapping_Cases',
        'Property_Crime_Value',
        'Total_Victims',
        'Conviction_Rate',
        'Crime_Categories_Count',
        'Crime_Trend',
        'Crimes_Per_Police_Station',
        'Avg_Cases_Registered_Per_PS',
        'Police_Station_Density'
    ]
    
    X = features_df[feature_cols].fillna(0)
    y_regression = features_df['Safety_Score_1_10']
    y_classification = features_df['Safety_Category']
    
    label_mapping = {
        'Very Unsafe': 0,
        'Unsafe': 1,
        'Moderate': 2,
        'Safe': 3,
        'Very Safe': 4
    }
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    y_class_encoded = y_classification.map(label_mapping)
    
    X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test = train_test_split(
        X, y_regression, y_class_encoded, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nTraining Regression Models...")
    rf_regressor = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_regressor.fit(X_train_scaled, y_reg_train)
    rf_reg_score = rf_regressor.score(X_test_scaled, y_reg_test)
    print(f"  Random Forest Regressor R² Score: {rf_reg_score:.4f}")
    
    xgb_regressor = xgb.XGBRegressor(n_estimators=100, random_state=42, max_depth=6, learning_rate=0.1)
    xgb_regressor.fit(X_train_scaled, y_reg_train)
    xgb_reg_score = xgb_regressor.score(X_test_scaled, y_reg_test)
    print(f"  XGBoost Regressor R² Score: {xgb_reg_score:.4f}")
    
    print("\nTraining Classification Models...")
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf_classifier.fit(X_train_scaled, y_class_train)
    rf_class_score = rf_classifier.score(X_test_scaled, y_class_test)
    print(f"  Random Forest Classifier Accuracy: {rf_class_score:.4f}")
    
    xgb_classifier = xgb.XGBClassifier(n_estimators=100, random_state=42, max_depth=6, learning_rate=0.1)
    xgb_classifier.fit(X_train_scaled, y_class_train)
    xgb_class_score = xgb_classifier.score(X_test_scaled, y_class_test)
    print(f"  XGBoost Classifier Accuracy: {xgb_class_score:.4f}")
    
    models = {
        'rf_regressor': rf_regressor,
        'xgb_regressor': xgb_regressor,
        'rf_classifier': rf_classifier,
        'xgb_classifier': xgb_classifier,
        'scaler': scaler,
        'feature_columns': feature_cols,
        'reverse_mapping': reverse_mapping
    }
    
    with open('ml_models_district.pkl', 'wb') as f:
        pickle.dump(models, f)
    
    print("\n✓ Models saved to: ml_models_district.pkl")
    
    return models

def main():
    combined_df = load_and_combine_datasets()
    
    police_station_df = load_police_station_data()
    
    state_features_df = create_state_level_features(combined_df)
    
    district_features_df = create_district_level_features(state_features_df, police_station_df)
    
    district_features_df = calculate_safety_labels(district_features_df)
    
    models = train_ml_models(district_features_df)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print("  1. district_features.csv - District-level features")
    print("  2. district_features_with_labels.csv - Features + safety labels")
    print("  3. ml_models_district.pkl - Trained ML models")
    
    print("\nKey Metrics:")
    print(f"  Total Districts: {len(district_features_df)}")
    print(f"  Total Police Stations: {district_features_df['Police_Station_Count'].sum():.0f}")
    print(f"  Avg Crimes per Police Station: {district_features_df['Crimes_Per_Police_Station'].mean():.2f}")
    
    print("\nSafety Score Distribution:")
    print(district_features_df['Safety_Category'].value_counts().sort_index())
    
    print("\nTop 10 Safest Districts (by Safety Score):")
    safest = district_features_df.nlargest(10, 'Safety_Score_1_10')[['State', 'District', 'Safety_Score_1_10', 'Crimes_Per_Police_Station']]
    for idx, row in safest.iterrows():
        print(f"  {row['District']}, {row['State']}: {row['Safety_Score_1_10']:.2f} ({row['Crimes_Per_Police_Station']:.1f} crimes/PS)")
    
    print("\nTop 10 Districts with Most Cases per Police Station:")
    highest_load = district_features_df.nlargest(10, 'Crimes_Per_Police_Station')[['State', 'District', 'Crimes_Per_Police_Station', 'Police_Station_Count']]
    for idx, row in highest_load.iterrows():
        print(f"  {row['District']}, {row['State']}: {row['Crimes_Per_Police_Station']:.1f} cases/PS ({row['Police_Station_Count']:.0f} stations)")

if __name__ == "__main__":
    main()
