import streamlit as st
from transformers import pipeline
import pandas as pd

# Load models
@st.cache_resource
def load_models():
    sentiment = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    emotion = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base"
    )
    return sentiment, emotion

print("Loading models...")
sentiment_pipeline, emotion_pipeline = load_models()

# Emotion emojis
emotion_emojis = {
    'joy': '😊',
    'sadness': '😢',
    'anger': '😠',
    'fear': '😨',
    'surprise': '😲',
    'disgust': '🤢',
    'neutral': '😐'
}

# App UI
st.title("😊 Sentiment Analysis App")
st.write("Analyze the sentiment and emotion of any text!")

# Tabs
tab1, tab2 = st.tabs(["Single Text", "Paragraph Analysis"])

# ---- Tab 1: Single Text ----
with tab1:
    st.subheader("Analyze Single Text")
    text_input = st.text_area(
        "Enter text here:",
        placeholder="Type something...",
        height=150
    )

    if st.button("Analyze", key="single"):
        if text_input.strip() == "":
            st.warning("Please enter some text!")
        else:
            # Sentiment
            sentiment_result = sentiment_pipeline(text_input)[0]
            sentiment_label = sentiment_result['label']
            sentiment_score = sentiment_result['score'] * 100

            # Emotion
            emotion_result = emotion_pipeline(text_input)[0]
            emotion_label = emotion_result['label']
            emotion_score = emotion_result['score'] * 100

            st.markdown("---")

            # Show sentiment
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Sentiment:")
                if sentiment_label == "POSITIVE":
                    st.success(f"😊 POSITIVE ({sentiment_score:.1f}%)")
                else:
                    st.error(f"😞 NEGATIVE ({sentiment_score:.1f}%)")

            with col2:
                st.subheader("Emotion:")
                emoji = emotion_emojis.get(emotion_label, '😐')
                st.info(f"{emoji} {emotion_label.upper()} ({emotion_score:.1f}%)")

            # Sentiment bar
            st.subheader("Confidence:")
            st.progress(int(sentiment_score),
                text=f"Sentiment confidence: {sentiment_score:.1f}%")
            st.progress(int(emotion_score),
                text=f"Emotion confidence: {emotion_score:.1f}%")

# ---- Tab 2: Paragraph Analysis ----
with tab2:
    st.subheader("Analyze Full Paragraph")
    paragraph_input = st.text_area(
        "Enter paragraph here:",
        placeholder="Enter multiple sentences...",
        height=200
    )

    if st.button("Analyze Paragraph", key="paragraph"):
        if paragraph_input.strip() == "":
            st.warning("Please enter some text!")
        else:
            sentences = [s.strip() for s in
                        paragraph_input.split('.') if s.strip()]

            results = []
            for sentence in sentences:
                sentiment = sentiment_pipeline(sentence)[0]
                emotion = emotion_pipeline(sentence)[0]
                results.append({
                    'Sentence': sentence[:50] + '...' if
                                len(sentence) > 50 else sentence,
                    'Sentiment': sentiment['label'],
                    'Sentiment Score': f"{sentiment['score']*100:.1f}%",
                    'Emotion': emotion['label'],
                    'Emotion Score': f"{emotion['score']*100:.1f}%"
                })

            df = pd.DataFrame(results)
            st.markdown("---")
            st.subheader("Results:")
            st.dataframe(df)

            # Overall sentiment
            positive_count = sum(
                1 for r in results if r['Sentiment'] == 'POSITIVE')
            total = len(results)
            overall = "POSITIVE" if positive_count > total/2 else "NEGATIVE"

            st.subheader("Overall Sentiment:")
            if overall == "POSITIVE":
                st.success(f"😊 Overall: POSITIVE "
                          f"({positive_count}/{total} sentences positive)")
            else:
                st.error(f"😞 Overall: NEGATIVE "
                        f"({total-positive_count}/{total} sentences negative)")