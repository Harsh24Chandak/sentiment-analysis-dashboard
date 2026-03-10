---
title: Sentiment Analysis Dashboard
emoji: 😊
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# 😊 Real-Time Sentiment Analysis Dashboard

**By Harsh Chandak | KIT Kolhapur**

This application uses Hugging Face's DistilBERT model to analyze sentiment in real-time.

## Features
- Single text analysis with confidence scores
- Batch CSV processing with visualizations
- Live demo with product reviews (including Atlas Copco compressor feedback)

## Use Cases
- Customer feedback analysis
- Social media monitoring
- Product review aggregation
- Brand sentiment tracking (perfect for Atlas Copco)

## Model
- **Architecture:** DistilBERT (distilled BERT)
- **Parameters:** 66M (40% smaller, 60% faster than BERT)
- **Accuracy:** 97% on SST-2 benchmark
- **Speed:** ~100ms per text on CPU

## Quick Start (Local)
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/sentiment-analysis-dashboard
cd sentiment-analysis-dashboard
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
