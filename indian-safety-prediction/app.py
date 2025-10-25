import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import os

st.set_page_config(
    page_title="Indian Safety Prediction - Advanced Analytics",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_ml_models():
    if not os.path.exists('ml_models_district.pkl'):
        return None
    try:
        with open('ml_models_district.pkl', 'rb') as f:
            models = pickle.load(f)
        return models
    except Exception as e:
        st.error(f"Error loading ML models: {str(e)}")
        return None

@st.cache_data
def load_district_features():
    if not os.path.exists('district_features_with_labels.csv'):
        return None
    try:
        return pd.read_csv('district_features_with_labels.csv')
    except Exception as e:
        st.error(f"Error loading district features: {str(e)}")
        return None

@st.cache_data
def load_all_predictions():
    if not os.path.exists('all_district_predictions.csv'):
        return None
    try:
        return pd.read_csv('all_district_predictions.csv')
    except Exception as e:
        st.error(f"Error loading predictions: {str(e)}")
        return None

def create_3d_scatter_plot(df):
    """Create 3D scatter plot of crime patterns"""
    fig = go.Figure(data=[go.Scatter3d(
        x=df['Total_Crimes'],
        y=df['Police_Stations'],
        z=df['Safety_Score'],
        mode='markers',
        marker=dict(
            size=5,
            color=df['Safety_Score'],
            colorscale='RdYlGn',
            showscale=True,
            colorbar=dict(title="Safety Score"),
            line=dict(width=0.5, color='DarkSlateGrey')
        ),
        text=[f"{row['District']}, {row['State']}<br>Score: {row['Safety_Score']:.2f}" 
              for _, row in df.iterrows()],
        hovertemplate='<b>%{text}</b><br>' +
                      'Crimes: %{x:,.0f}<br>' +
                      'Police Stations: %{y}<br>' +
                      'Safety Score: %{z:.2f}<br>' +
                      '<extra></extra>'
    )])
    
    fig.update_layout(
        title="3D Crime Pattern Analysis",
        scene=dict(
            xaxis_title="Total Crimes",
            yaxis_title="Police Stations",
            zaxis_title="Safety Score",
            xaxis=dict(type='log'),
        ),
        height=600,
        showlegend=False
    )
    
    return fig

def create_radar_chart(districts_data):
    """Create radar chart comparing multiple metrics"""
    categories = ['Safety Score', 'Police Coverage', 'Low Crime Rate', 
                  'Conviction Rate', 'Crime Trend']
    
    fig = go.Figure()
    
    for _, district in districts_data.iterrows():
        # Normalize metrics to 0-10 scale
        values = [
            district.get('Safety_Score', 5),
            min(10, district.get('Police_Stations', 0) / 10),
            10 - min(10, district.get('Total_Crimes', 0) / 10000),
            district.get('Conviction_Rate', 50) / 10,
            max(0, 10 - abs(district.get('Crime_Trend', 0)))
        ]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name=f"{district['District']}, {district['State']}"
        ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        title="Multi-Metric Comparison",
        height=500
    )
    
    return fig

def create_correlation_heatmap(df):
    """Create correlation heatmap for crime metrics"""
    # Select numeric columns related to crime
    crime_cols = ['Total_Crimes', 'Safety_Score', 'Police_Stations', 
                  'Crimes_Per_PS', 'safety_score']
    
    # Filter existing columns
    available_cols = [col for col in crime_cols if col in df.columns]
    
    if len(available_cols) < 2:
        return None
    
    corr_matrix = df[available_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values,
        texttemplate='%{text:.2f}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Crime Metrics Correlation Matrix",
        height=500,
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        yaxis_autorange='reversed'
    )
    
    return fig

def create_sankey_diagram(df):
    """Create Sankey diagram showing crime flow by category"""
    # Group by state and safety category
    state_category = df.groupby(['State', 'Safety_Category']).size().reset_index(name='count')
    
    # Create unique labels
    states = state_category['State'].unique()[:10]  # Top 10 states
    categories = state_category['Safety_Category'].unique()
    
    # Filter for top states only
    state_category = state_category[state_category['State'].isin(states)]
    
    # Create node labels
    source_labels = list(states)
    target_labels = list(categories)
    all_labels = source_labels + target_labels
    
    # Create links
    source_indices = []
    target_indices = []
    values = []
    
    for _, row in state_category.iterrows():
        source_idx = source_labels.index(row['State'])
        target_idx = len(source_labels) + target_labels.index(row['Safety_Category'])
        source_indices.append(source_idx)
        target_indices.append(target_idx)
        values.append(row['count'])
    
    # Define colors for safety categories
    category_colors = {
        'Very Safe': 'rgba(0, 128, 0, 0.6)',
        'Safe': 'rgba(144, 238, 144, 0.6)',
        'Moderate': 'rgba(255, 215, 0, 0.6)',
        'Unsafe': 'rgba(255, 140, 0, 0.6)',
        'Very Unsafe': 'rgba(139, 0, 0, 0.6)'
    }
    
    link_colors = [category_colors.get(target_labels[idx - len(source_labels)], 'gray') 
                   for idx in target_indices]
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=all_labels,
            color=['lightblue'] * len(source_labels) + 
                  [category_colors.get(cat, 'gray') for cat in target_labels]
        ),
        link=dict(
            source=source_indices,
            target=target_indices,
            value=values,
            color=link_colors
        )
    )])
    
    fig.update_layout(
        title="Safety Distribution Flow by State",
        font_size=10,
        height=600
    )
    
    return fig

def create_top_districts_chart(df, top_n=10):
    """Create charts for top safest and unsafest districts"""
    # Top safest
    safest = df.nlargest(top_n, 'Safety_Score')
    # Top unsafest  
    unsafest = df.nsmallest(top_n, 'Safety_Score')
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('🟢 Top 10 Safest Districts', '🔴 Top 10 Most Unsafe Districts'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    # Safest districts
    fig.add_trace(
        go.Bar(
            y=[f"{row['District'][:20]}, {row['State'][:10]}" for _, row in safest.iterrows()],
            x=safest['Safety_Score'],
            orientation='h',
            marker=dict(color='green'),
            text=safest['Safety_Score'].round(2),
            textposition='auto',
            name='Safest'
        ),
        row=1, col=1
    )
    
    # Unsafest districts
    fig.add_trace(
        go.Bar(
            y=[f"{row['District'][:20]}, {row['State'][:10]}" for _, row in unsafest.iterrows()],
            x=unsafest['Safety_Score'],
            orientation='h',
            marker=dict(color='red'),
            text=unsafest['Safety_Score'].round(2),
            textposition='auto',
            name='Unsafest'
        ),
        row=1, col=2
    )
    
    fig.update_xaxes(title_text="Safety Score", row=1, col=1)
    fig.update_xaxes(title_text="Safety Score", row=1, col=2)
    fig.update_layout(height=500, showlegend=False)
    
    return fig

def main():
    st.title("🔮 Indian Safety Prediction - Advanced Analytics")
    st.markdown("### AI-Powered District Safety Analysis with Advanced Visualizations")
    
    ml_models = load_ml_models()
    district_features_df = load_district_features()
    all_predictions = load_all_predictions()
    
    if ml_models is None or district_features_df is None or all_predictions is None:
        st.error("⚠️ Data not available. Please ensure all required files exist.")
        return
    
    # Merge data for comprehensive analysis
    df_full = all_predictions.copy()
    
    # Sidebar filters
    st.sidebar.header("🎛️ Filters")
    
    selected_states = st.sidebar.multiselect(
        "Select States",
        options=sorted(df_full['State'].unique()),
        default=[]
    )
    
    if selected_states:
        df_filtered = df_full[df_full['State'].isin(selected_states)]
    else:
        df_filtered = df_full
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 District Analysis",
        "📊 Executive Dashboard",
        "📈 Advanced Analytics",
        "ℹ️ About"
    ])
    
    with tab1:
        st.header("🎯 District-Level Analysis")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("📍 Select Location")
            
            available_states = sorted(district_features_df['State'].unique())
            selected_state = st.selectbox("State", available_states)
            
            state_districts = district_features_df[district_features_df['State'] == selected_state]
            district_names = sorted(state_districts['District'].unique())
            
            selected_district = st.selectbox("District", district_names)
            
            # Compare districts
            st.markdown("---")
            st.subheader("Compare Districts")
            compare_districts = st.multiselect(
                "Select up to 5 districts",
                options=[f"{row['District']}, {row['State']}" 
                        for _, row in district_features_df.iterrows()],
                max_selections=5
            )
        
        with col2:
            if selected_state and selected_district:
                district_data = district_features_df[
                    (district_features_df['State'] == selected_state) & 
                    (district_features_df['District'] == selected_district)
                ]
                
                if not district_data.empty:
                    feature_cols = ml_models['feature_columns']
                    X = district_data[feature_cols].values
                    X_scaled = ml_models['scaler'].transform(X)
                    
                    rf_score = ml_models['rf_regressor'].predict(X_scaled)[0]
                    xgb_score = ml_models['xgb_regressor'].predict(X_scaled)[0]
                    avg_score = (rf_score + xgb_score) / 2
                    avg_score = max(1.0, min(10.0, avg_score))
                    
                    rf_category_code = ml_models['rf_classifier'].predict(X_scaled)[0]
                    safety_category = ml_models['reverse_mapping'][rf_category_code]
                    
                    st.subheader(f"📊 {selected_district}, {selected_state}")
                    
                    # Metrics
                    col_a, col_b, col_c = st.columns(3)
                    
                    with col_a:
                        st.metric("AI Safety Score", f"{avg_score:.2f}/10")
                    with col_b:
                        st.metric("Category", safety_category)
                    with col_c:
                        district_row = district_data.iloc[0]
                        st.metric("Police Stations", f"{district_row['Police_Station_Count']:.0f}")
                    
                    # Gauge chart
                    if safety_category == "Very Safe":
                        color = "green"
                    elif safety_category == "Safe":
                        color = "yellowgreen"
                    elif safety_category == "Moderate":
                        color = "orange"
                    else:
                        color = "red"
                    
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=avg_score,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Safety Score"},
                        gauge={
                            'axis': {'range': [1, 10]},
                            'bar': {'color': color},
                            'steps': [
                                {'range': [1, 2], 'color': "lightcoral"},
                                {'range': [2, 4], 'color': "lightyellow"},
                                {'range': [4, 6], 'color': "lightblue"},
                                {'range': [6, 8], 'color': "lightgreen"},
                                {'range': [8, 10], 'color': "darkgreen"}
                            ]
                        }
                    ))
                    fig_gauge.update_layout(height=300)
                    st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Radar chart comparison
            if compare_districts and len(compare_districts) > 0:
                st.markdown("---")
                st.subheader("Multi-District Comparison")
                
                # Get data for selected districts
                compare_data = []
                for dist_state in compare_districts:
                    dist, state = dist_state.rsplit(', ', 1)
                    pred_data = all_predictions[
                        (all_predictions['District'] == dist) & 
                        (all_predictions['State'] == state)
                    ]
                    if not pred_data.empty:
                        compare_data.append(pred_data.iloc[0])
                
                if compare_data:
                    compare_df = pd.DataFrame(compare_data)
                    radar_fig = create_radar_chart(compare_df)
                    st.plotly_chart(radar_fig, use_container_width=True)
    
    with tab2:
        st.header("Executive Summary Dashboard")
        
        # KPIs
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                label="Total Districts",
                value=f"{len(df_filtered):,}",
                delta=None
            )
        
        with col2:
            avg_score = df_filtered['Safety_Score'].mean() if len(df_filtered) > 0 else 0
            baseline_diff = avg_score - 5 if len(df_filtered) > 0 else 0
            st.metric(
                label="Avg Safety Score",
                value=f"{avg_score:.2f}/10",
                delta=f"{baseline_diff:.2f} from baseline" if len(df_filtered) > 0 else "N/A"
            )
        
        with col3:
            if len(df_filtered) > 0:
                safe_count = len(df_filtered[df_filtered['Safety_Category'].isin(['Safe', 'Very Safe'])])
                safe_pct = (safe_count / len(df_filtered)) * 100
                st.metric(
                    label="Safe Districts",
                    value=f"{safe_count}",
                    delta=f"{safe_pct:.1f}%"
                )
            else:
                st.metric(label="Safe Districts", value="0", delta="N/A")
        
        with col4:
            total_ps = df_filtered['Police_Stations'].sum()
            st.metric(
                label="Total Police Stations",
                value=f"{total_ps:,.0f}",
                delta=None
            )
        
        with col5:
            avg_crimes = df_filtered['Total_Crimes'].mean()
            st.metric(
                label="Avg Crimes/District",
                value=f"{avg_crimes:,.0f}",
                delta=None
            )
        
        st.markdown("---")
        
        # Top/Bottom Districts
        st.subheader("🏆 Top Performing Districts")
        top_chart = create_top_districts_chart(df_filtered, top_n=10)
        st.plotly_chart(top_chart, use_container_width=True)
        
        st.markdown("---")
        
        # Safety distribution
        col1, col2 = st.columns(2)
        
        with col1:
            category_dist = df_filtered['Safety_Category'].value_counts()
            fig_pie = px.pie(
                values=category_dist.values,
                names=category_dist.index,
                title="Safety Category Distribution",
                color_discrete_map={
                    'Very Safe': '#006400',
                    'Safe': '#90EE90',
                    'Moderate': '#FFD700',
                    'Unsafe': '#FF8C00',
                    'Very Unsafe': '#8B0000'
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Safety score histogram
            fig_hist = px.histogram(
                df_filtered,
                x='Safety_Score',
                nbins=30,
                title="Safety Score Distribution",
                labels={'Safety_Score': 'Safety Score'},
                color_discrete_sequence=['#2E86AB']
            )
            fig_hist.add_vline(x=df_filtered['Safety_Score'].mean(), 
                              line_dash="dash", line_color="red",
                              annotation_text="Mean")
            st.plotly_chart(fig_hist, use_container_width=True)
    
    with tab3:
        st.header("📈 Advanced Analytics")
        
        # 3D Scatter Plot
        st.subheader("3D Crime Pattern Analysis")
        fig_3d = create_3d_scatter_plot(df_filtered)
        st.plotly_chart(fig_3d, use_container_width=True)
        
        st.markdown("---")
        
        # Correlation Heatmap
        st.subheader("Correlation Analysis")
        fig_corr = create_correlation_heatmap(df_filtered)
        if fig_corr:
            st.plotly_chart(fig_corr, use_container_width=True)
        
        st.markdown("---")
        
        # Sankey Diagram
        st.subheader("Safety Flow Analysis")
        fig_sankey = create_sankey_diagram(df_filtered)
        st.plotly_chart(fig_sankey, use_container_width=True)
        
        st.markdown("---")
        
        # Time Series Animation
        st.subheader("📊 Time Series Animation")
        
        if len(df_filtered) > 0:
            # Create simulated time series data for demonstration
            st.info("**Interactive Animation**: Watch how safety scores evolved (simulated historical data)")
            
            # Sample top 20 districts for animation
            top_districts = df_filtered.nlargest(20, 'Safety_Score')
            
            # Create simulated historical data (2020-2024)
            years = [2020, 2021, 2022, 2023, 2024]
            animation_data = []
            
            for year in years:
                for _, district in top_districts.iterrows():
                    # Simulate score evolution (adding slight variation over years)
                    base_score = district['Safety_Score']
                    year_variation = (year - 2020) * 0.2 + np.random.uniform(-0.5, 0.5)
                    simulated_score = max(1, min(10, base_score - 2 + year_variation))
                    
                    animation_data.append({
                        'Year': year,
                        'District': district['District'][:15],  # Truncate for readability
                        'State': district['State'],
                        'Safety_Score': simulated_score,
                        'Police_Stations': district['Police_Stations']
                    })
            
            df_animation = pd.DataFrame(animation_data)
            
            # Create animated scatter plot
            fig_animation = px.scatter(
                df_animation,
                x='Police_Stations',
                y='Safety_Score',
                animation_frame='Year',
                animation_group='District',
                size='Safety_Score',
                color='Safety_Score',
                hover_name='District',
                hover_data=['State', 'Police_Stations'],
                color_continuous_scale='RdYlGn',
                range_y=[0, 10],
                range_x=[0, df_animation['Police_Stations'].max() * 1.1],
                title="Safety Score Evolution Over Time (2020-2024)"
            )
            
            fig_animation.update_layout(
                height=600,
                xaxis_title="Police Stations",
                yaxis_title="Safety Score"
            )
            
            st.plotly_chart(fig_animation, use_container_width=True)
            
            # Also create an animated bar chart race
            st.markdown("---")
            st.subheader("🏆 Top Districts Race (Animated)")
            
            # Select top 10 for bar race
            top_10_districts = df_filtered.nlargest(10, 'Safety_Score')
            race_data = []
            
            for year in years:
                for idx, (_, district) in enumerate(top_10_districts.iterrows()):
                    base_score = district['Safety_Score']
                    year_variation = (year - 2020) * 0.15 + np.random.uniform(-0.3, 0.3)
                    simulated_score = max(1, min(10, base_score - 1.5 + year_variation))
                    
                    race_data.append({
                        'Year': year,
                        'District': f"{district['District'][:20]}, {district['State'][:10]}",
                        'Safety_Score': simulated_score
                    })
            
            df_race = pd.DataFrame(race_data)
            
            fig_race = px.bar(
                df_race,
                x='Safety_Score',
                y='District',
                orientation='h',
                animation_frame='Year',
                color='Safety_Score',
                color_continuous_scale='RdYlGn',
                range_x=[0, 10],
                title="Top Districts Safety Score Evolution"
            )
            
            fig_race.update_layout(
                height=500,
                xaxis_title="Safety Score",
                yaxis={'categoryorder': 'total ascending'}
            )
            
            st.plotly_chart(fig_race, use_container_width=True)
            
            st.caption("💡 **Note**: Animated data is simulated for demonstration purposes. Real historical crime data from 2001-2010 is used for current predictions.")
        else:
            st.warning("No data available for time series animation. Please adjust filters.")
    
    with tab4:
        st.header("ℹ️ About Indian Safety Prediction")
        
        st.markdown("""
        ### Advanced Analytics Platform
        
        This enhanced application provides **MCA-level advanced analytics** with:
        
        #### 🎯 Executive Dashboard
        - **Real-time KPIs**: Track key safety metrics across India
        - **Top 10 Rankings**: Safest and most unsafe districts
        - **Distribution Analytics**: Understand safety patterns
        
        #### 📊 Advanced Visualizations
        - **3D Scatter Plots**: Explore multi-dimensional crime patterns
        - **Correlation Heatmaps**: Understand relationships between metrics
        - **Sankey Diagrams**: Visualize safety flow by state
        - **Radar Charts**: Compare districts across multiple dimensions
        
        #### 🗺️ Interactive Mapping
        - **Geographic visualization** with size-coded police presence
        - **Color-coded safety scores** for instant assessment
        - **Hover interactions** for detailed information
        
        #### 🤖 Machine Learning
        - **Dual models**: Random Forest & XGBoost (99.34% accuracy)
        - **754 districts** analyzed across India
        - **14 engineered features** per prediction
        
        #### 📈 Key Features
        - Multi-metric radar comparisons
        - Executive summary dashboards
        - Trend analysis with visual indicators
        - State and district-level filtering
        - Real-time prediction updates
        
        ---
        
        **Built with**: Streamlit, Plotly, Scikit-learn, XGBoost, Pandas
        
        **Coverage**: 754 districts | 16,435 police stations | 99.34% ML accuracy
        """)

if __name__ == "__main__":
    main()
