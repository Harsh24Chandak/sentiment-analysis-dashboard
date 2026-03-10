import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import sys
import os

# Add src to path - works whether app is in root or app/ subfolder
_base_dir = os.path.dirname(os.path.abspath(__file__))
# If running from app/ subfolder, go up one level; if root, stay
if os.path.basename(_base_dir) == 'app':
    _base_dir = os.path.dirname(_base_dir)
sys.path.insert(0, _base_dir)
from src.sentiment_model import SentimentAnalyzer

# Page config
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .positive { color: #4CAF50; font-weight: bold; }
    .negative { color: #F44336; font-weight: bold; }
    .neutral { color: #FFC107; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Initialize analyzer (cached to avoid reloading)
@st.cache_resource
def load_analyzer():
    return SentimentAnalyzer()

analyzer = load_analyzer()

# Header
st.markdown('<h1 class="main-header">😊 Real-Time Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #666; margin-bottom: 2rem;">
    Powered by Hugging Face Transformers (DistilBERT) | Built for Atlas Copco Placement
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Settings")
analysis_mode = st.sidebar.radio(
    "Choose Analysis Mode",
    ["Single Text", "Batch Analysis (CSV)", "Live Demo"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**About this model:**
- Uses DistilBERT (lightweight BERT)
- Fine-tuned on SST-2 dataset
- 97% accuracy on standard benchmarks
- Supports English text only
""")

# Main content based on mode
if analysis_mode == "Single Text":
    st.subheader("📝 Analyze Single Text")
    
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Example: The new compressor works excellently! Very satisfied with the performance..."
    )
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        analyze_btn = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
        
        if analyze_btn and text_input:
            with st.spinner("Analyzing..."):
                result = analyzer.analyze(text_input)
            
            # Display result
            sentiment = result['sentiment']
            confidence = result['confidence']
            
            # Color coding
            color = "#4CAF50" if sentiment == "Positive" else "#F44336" if sentiment == "Negative" else "#FFC107"
            emoji = "😊" if sentiment == "Positive" else "😠" if sentiment == "Negative" else "😐"
            
            st.markdown(f"""
            <div style="background-color: {color}20; border-left: 5px solid {color}; padding: 20px; border-radius: 10px; margin-top: 20px;">
                <h3 style="margin: 0; color: {color};">{emoji} {sentiment}</h3>
                <p style="font-size: 2rem; margin: 10px 0; font-weight: bold; color: {color};">{confidence}%</p>
                <p style="margin: 0; color: #666;">Confidence Score</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = confidence,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Confidence"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': color},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 75], 'color': "gray"},
                        {'range': [75, 100], 'color': "lightblue"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if analyze_btn and text_input:
            st.markdown("### 📊 Detailed Analysis")
            
            # Create metrics
            metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
            
            with metrics_col1:
                st.metric("Sentiment Score", f"{result['score']:.2f}")
            with metrics_col2:
                st.metric("Text Length", len(text_input))
            with metrics_col3:
                st.metric("Word Count", len(text_input.split()))
            
            # Explanation
            st.markdown("""
            #### 🧠 How to interpret:
            - **Score > 0**: Positive sentiment (higher = more positive)
            - **Score < 0**: Negative sentiment (lower = more negative)
            - **Score ≈ 0**: Neutral or mixed sentiment
            - **Confidence > 90%**: Model is very sure
            - **Confidence < 60%**: Model is uncertain (might be sarcasm or mixed feelings)
            """)

elif analysis_mode == "Batch Analysis (CSV)":
    st.subheader("📁 Batch Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file with a 'text' column", type=['csv'])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        # Detect text column
        text_col = None
        for col in df.columns:
            if df[col].dtype == 'object' and df[col].str.len().mean() > 20:
                text_col = col
                break
        
        if text_col is None:
            text_col = st.selectbox("Select text column:", df.columns)
        else:
            st.success(f"Auto-detected text column: '{text_col}'")
        
        if st.button("🚀 Analyze All Texts", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Process in batches for progress updates
            results = []
            batch_size = max(1, len(df) // 10)
            
            for i in range(0, len(df), batch_size):
                batch = df[text_col].iloc[i:i+batch_size].fillna("").tolist()
                batch_results = analyzer.analyze_batch(batch)
                results.extend(batch_results)
                
                progress = min((i + batch_size) / len(df), 1.0)
                progress_bar.progress(int(progress * 100))
                status_text.text(f"Processed {min(i+batch_size, len(df))}/{len(df)} texts...")
            
            # Add to DataFrame
            df['sentiment'] = [r['sentiment'] for r in results]
            df['confidence'] = [r['confidence'] for r in results]
            df['score'] = [r['score'] for r in results]
            
            # Display results
            st.success("Analysis complete!")
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                positive_pct = (df['sentiment'] == 'Positive').mean() * 100
                st.metric("😊 Positive", f"{positive_pct:.1f}%")
            
            with col2:
                negative_pct = (df['sentiment'] == 'Negative').mean() * 100
                st.metric("😠 Negative", f"{negative_pct:.1f}%")
            
            with col3:
                neutral_pct = (df['sentiment'] == 'Neutral').mean() * 100
                st.metric("😐 Neutral", f"{neutral_pct:.1f}%")
            
            with col4:
                avg_conf = df['confidence'].mean()
                st.metric("🎯 Avg Confidence", f"{avg_conf:.1f}%")
            
            # Charts
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                # Pie chart
                fig = px.pie(
                    df, 
                    names='sentiment', 
                    title='Sentiment Distribution',
                    color='sentiment',
                    color_discrete_map={
                        'Positive': '#4CAF50',
                        'Negative': '#F44336',
                        'Neutral': '#FFC107'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with chart_col2:
                # Confidence histogram
                fig = px.histogram(
                    df, 
                    x='confidence', 
                    color='sentiment',
                    nbins=20,
                    title='Confidence Distribution',
                    color_discrete_map={
                        'Positive': '#4CAF50',
                        'Negative': '#F44336',
                        'Neutral': '#FFC107'
                    }
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Data table
            st.subheader("📋 Detailed Results")
            st.dataframe(df[[text_col, 'sentiment', 'confidence', 'score']].head(100))
            
            # Download button
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Results (CSV)",
                data=csv,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )

else:  # Live Demo
    st.subheader("🎮 Live Demo: Product Reviews")
    
    demo_reviews = {
        "Atlas Copco Compressor": [
            "Excellent performance! Reduced our energy costs by 20%.",
            "Maintenance is expensive and frequent. Not satisfied.",
            "Good machine but customer support could be better.",
            "Best industrial compressor we've ever used. Highly recommend!",
            "Broke down after 3 months. Very disappointed with reliability.",
            "Works as expected. Standard quality for the price.",
            "Outstanding durability! Running 24/7 for 2 years no issues.",
            "Difficult to operate. Training manual is confusing."
        ],
        "iPhone 15": [
            "Amazing camera! Photos look professional.",
            "Battery life is terrible compared to my old phone.",
            "Too expensive for what you get. Not worth it.",
            "Best phone I've ever owned. Love the dynamic island!",
            "Overheated during charging. Worried about safety."
        ],
        "Amazon Delivery": [
            "Package arrived early and in perfect condition!",
            "Delivery was late and box was damaged. Frustrating.",
            "Fast shipping as always. Prime is worth it.",
            "Driver left package in rain. Items were wet inside."
        ]
    }
    
    selected_product = st.selectbox("Select product reviews:", list(demo_reviews.keys()))
    
    if st.button("🔍 Analyze Reviews", type="primary"):
        reviews = demo_reviews[selected_product]
        
        with st.spinner(f"Analyzing {len(reviews)} reviews..."):
            results = analyzer.analyze_batch(reviews)
        
        # Create DataFrame
        df_demo = pd.DataFrame({
            'Review': reviews,
            'Sentiment': [r['sentiment'] for r in results],
            'Confidence': [r['confidence'] for r in results]
        })
        
        # Display with color coding
        st.subheader("📊 Analysis Results")
        
        for i, row in df_demo.iterrows():
            color = "green" if row['Sentiment'] == "Positive" else "red" if row['Sentiment'] == "Negative" else "orange"
            emoji = "😊" if row['Sentiment'] == "Positive" else "😠" if row['Sentiment'] == "Negative" else "😐"
            
            st.markdown(f"""
            <div style="border-left: 5px solid {color}; padding: 10px; margin: 10px 0; background-color: {color}10; border-radius: 5px;">
                <b>{emoji} {row['Sentiment']}</b> ({row['Confidence']}% confidence)<br>
                <small>{row['Review']}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Summary stats
        stats = analyzer.get_sentiment_distribution(reviews)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Overall Rating", stats['dominant_sentiment'])
        with col2:
            st.metric("Avg Confidence", f"{stats['average_confidence']}%")
        with col3:
            positive_ratio = stats['sentiment_distribution']['Positive']
            st.metric("Positive Ratio", f"{positive_ratio:.1f}%")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.8rem;">
    Built by Harsh Chandak | KIT Kolhapur | For Atlas Copco Placement 2024<br>
    Using Hugging Face Transformers | Streamlit | Plotly
</div>
""", unsafe_allow_html=True)
