from transformers import pipeline
import pandas as pd
import numpy as np
from typing import Dict, List

class SentimentAnalyzer:
    def __init__(self, model_name="distilbert-base-uncased-finetuned-sst-2-english"):
        print(f"Loading model: {model_name}")
        self.classifier = pipeline("sentiment-analysis", model=model_name)
        self.model_name = model_name
        self.label_map = {
            'POSITIVE': 'Positive',
            'NEGATIVE': 'Negative',
            'NEUTRAL': 'Neutral',
            'LABEL_0': 'Negative',
            'LABEL_1': 'Positive',
            'LABEL_2': 'Neutral'
        }

    def analyze(self, text: str) -> Dict:
        if not text or not isinstance(text, str):
            return {'text': text, 'sentiment': 'Error', 'confidence': 0.0, 'score': 0.0}
        text = text[:1000]
        try:
            result = self.classifier(text)[0]
            raw_label = result['label'].upper()
            sentiment = self.label_map.get(raw_label, raw_label.title())
            confidence = result['score']
            score = confidence if sentiment == 'Positive' else -confidence if sentiment == 'Negative' else 0
            return {
                'text': text[:100] + "..." if len(text) > 100 else text,
                'sentiment': sentiment,
                'confidence': round(confidence * 100, 2),
                'score': round(score, 3),
                'raw_result': result
            }
        except Exception as e:
            return {'text': text[:100], 'sentiment': 'Error', 'confidence': 0.0, 'score': 0.0, 'error': str(e)}

    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        results = []
        for i, text in enumerate(texts):
            result = self.analyze(text)
            result['id'] = i
            results.append(result)
        return results

    def get_sentiment_distribution(self, texts: List[str]) -> Dict:
        results = self.analyze_batch(texts)
        sentiments = [r['sentiment'] for r in results if r['sentiment'] != 'Error']
        total = len(sentiments)
        if total == 0:
            return {'error': 'No valid sentiments analyzed'}
        distribution = {
            'Positive': sentiments.count('Positive') / total * 100,
            'Negative': sentiments.count('Negative') / total * 100,
            'Neutral': sentiments.count('Neutral') / total * 100
        }
        avg_confidence = np.mean([r['confidence'] for r in results if r['sentiment'] != 'Error'])
        return {
            'total_analyzed': total,
            'sentiment_distribution': {k: round(v, 2) for k, v in distribution.items()},
            'average_confidence': round(float(avg_confidence), 2),
            'dominant_sentiment': max(distribution, key=distribution.get)
        }


import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size: 3rem; font-weight: bold; color: #1E88E5; text-align: center; margin-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_analyzer():
    return SentimentAnalyzer()

analyzer = load_analyzer()

st.markdown('<h1 class="main-header">😊 Real-Time Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown('<div style="text-align:center;color:#666;margin-bottom:2rem;">Powered by Hugging Face Transformers (DistilBERT) | Built for Atlas Copco Placement</div>', unsafe_allow_html=True)

st.sidebar.header("⚙️ Settings")
analysis_mode = st.sidebar.radio("Choose Analysis Mode", ["Single Text", "Batch Analysis (CSV)", "Live Demo"])
st.sidebar.markdown("---")
st.sidebar.info("""
**About this model:**
- Uses DistilBERT (lightweight BERT)
- Fine-tuned on SST-2 dataset
- 97% accuracy on standard benchmarks
- Supports English text only
""")

if analysis_mode == "Single Text":
    st.subheader("📝 Analyze Single Text")
    text_input = st.text_area("Enter text to analyze:", height=150,
        placeholder="Example: The new compressor works excellently! Very satisfied with the performance...")
    col1, col2 = st.columns([1, 2])
    with col1:
        analyze_btn = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
        if analyze_btn and text_input:
            with st.spinner("Analyzing..."):
                result = analyzer.analyze(text_input)
            sentiment = result['sentiment']
            confidence = result['confidence']
            color = "#4CAF50" if sentiment == "Positive" else "#F44336" if sentiment == "Negative" else "#FFC107"
            emoji = "😊" if sentiment == "Positive" else "😠" if sentiment == "Negative" else "😐"
            st.markdown(f"""
            <div style="background-color:{color}20;border-left:5px solid {color};padding:20px;border-radius:10px;margin-top:20px;">
                <h3 style="margin:0;color:{color};">{emoji} {sentiment}</h3>
                <p style="font-size:2rem;margin:10px 0;font-weight:bold;color:{color};">{confidence}%</p>
                <p style="margin:0;color:#666;">Confidence Score</p>
            </div>""", unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=confidence,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Confidence"},
                gauge={'axis': {'range': [0, 100]}, 'bar': {'color': color},
                       'steps': [{'range': [0, 50], 'color': "lightgray"}, {'range': [50, 75], 'color': "gray"}, {'range': [75, 100], 'color': "lightblue"}],
                       'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 90}}))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        if analyze_btn and text_input:
            st.markdown("### 📊 Detailed Analysis")
            m1, m2, m3 = st.columns(3)
            with m1: st.metric("Sentiment Score", f"{result['score']:.2f}")
            with m2: st.metric("Text Length", len(text_input))
            with m3: st.metric("Word Count", len(text_input.split()))
            st.markdown("""
            #### 🧠 How to interpret:
            - **Score > 0**: Positive sentiment (higher = more positive)
            - **Score < 0**: Negative sentiment (lower = more negative)
            - **Score ≈ 0**: Neutral or mixed sentiment
            - **Confidence > 90%**: Model is very sure
            - **Confidence < 60%**: Model is uncertain
            """)

elif analysis_mode == "Batch Analysis (CSV)":
    st.subheader("📁 Batch Analysis")
    uploaded_file = st.file_uploader("Upload CSV file with a text column", type=['csv'])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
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
            results = []
            batch_size = max(1, len(df) // 10)
            for i in range(0, len(df), batch_size):
                batch = df[text_col].iloc[i:i+batch_size].fillna("").tolist()
                results.extend(analyzer.analyze_batch(batch))
                progress = min((i + batch_size) / len(df), 1.0)
                progress_bar.progress(int(progress * 100))
                status_text.text(f"Processed {min(i+batch_size, len(df))}/{len(df)} texts...")
            df['sentiment'] = [r['sentiment'] for r in results]
            df['confidence'] = [r['confidence'] for r in results]
            df['score'] = [r['score'] for r in results]
            st.success("Analysis complete!")
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("😊 Positive", f"{(df['sentiment']=='Positive').mean()*100:.1f}%")
            with c2: st.metric("😠 Negative", f"{(df['sentiment']=='Negative').mean()*100:.1f}%")
            with c3: st.metric("😐 Neutral", f"{(df['sentiment']=='Neutral').mean()*100:.1f}%")
            with c4: st.metric("🎯 Avg Confidence", f"{df['confidence'].mean():.1f}%")
            cc1, cc2 = st.columns(2)
            with cc1:
                fig = px.pie(df, names='sentiment', title='Sentiment Distribution',
                    color='sentiment', color_discrete_map={'Positive':'#4CAF50','Negative':'#F44336','Neutral':'#FFC107'})
                st.plotly_chart(fig, use_container_width=True)
            with cc2:
                fig = px.histogram(df, x='confidence', color='sentiment', nbins=20,
                    title='Confidence Distribution',
                    color_discrete_map={'Positive':'#4CAF50','Negative':'#F44336','Neutral':'#FFC107'})
                st.plotly_chart(fig, use_container_width=True)
            st.subheader("📋 Detailed Results")
            st.dataframe(df[[text_col,'sentiment','confidence','score']].head(100))
            st.download_button("📥 Download Results (CSV)", df.to_csv(index=False),
                "sentiment_results.csv", "text/csv")

else:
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
        df_demo = pd.DataFrame({
            'Review': reviews,
            'Sentiment': [r['sentiment'] for r in results],
            'Confidence': [r['confidence'] for r in results]
        })
        st.subheader("📊 Analysis Results")
        for _, row in df_demo.iterrows():
            color = "green" if row['Sentiment'] == "Positive" else "red" if row['Sentiment'] == "Negative" else "orange"
            emoji = "😊" if row['Sentiment'] == "Positive" else "😠" if row['Sentiment'] == "Negative" else "😐"
            st.markdown(f"""
            <div style="border-left:5px solid {color};padding:10px;margin:10px 0;background-color:{color}10;border-radius:5px;">
                <b>{emoji} {row['Sentiment']}</b> ({row['Confidence']}% confidence)<br>
                <small>{row['Review']}</small>
            </div>""", unsafe_allow_html=True)
        stats = analyzer.get_sentiment_distribution(reviews)
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Overall Rating", stats['dominant_sentiment'])
        with c2: st.metric("Avg Confidence", f"{stats['average_confidence']}%")
        with c3: st.metric("Positive Ratio", f"{stats['sentiment_distribution']['Positive']:.1f}%")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#888;font-size:0.8rem;">Built by Harsh Chandak | KIT Kolhapur | For Atlas Copco Placement 2025<br>Using Hugging Face Transformers | Streamlit | Plotly</div>', unsafe_allow_html=True)
