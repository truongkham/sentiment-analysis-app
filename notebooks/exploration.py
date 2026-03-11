from transformers import pipeline
import pandas as pd

# Load models
print("Loading models...")

# Sentiment model
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Emotion model
emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)

print("Models loaded!")

# Test sentiment
texts = [
    "I love this product! It's amazing!",
    "This is the worst experience I've ever had.",
    "The movie was okay, nothing special.",
    "I'm so happy with my purchase!",
    "I hate waiting in long lines.",
]

print("\nSentiment Analysis:")
for text in texts:
    result = sentiment_pipeline(text)[0]
    label = result['label']
    score = result['score'] * 100
    emoji = "😊" if label == "POSITIVE" else "😞"
    print(f"{emoji} {label} ({score:.1f}%): {text}")

print("\nEmotion Detection:")
for text in texts:
    result = emotion_pipeline(text)[0]
    label = result['label']
    score = result['score'] * 100
    print(f"🎭 {label} ({score:.1f}%): {text}")

# Test with multiple sentences
print("\nAnalyzing paragraph:")
paragraph = """
I recently bought this laptop and I absolutely love it!
The battery life is amazing and the screen is beautiful.
However, the keyboard feels a bit stiff.
Overall, I would recommend it to anyone.
"""

sentences = [s.strip() for s in paragraph.split('\n') if s.strip()]
results = []
for sentence in sentences:
    sentiment = sentiment_pipeline(sentence)[0]
    emotion = emotion_pipeline(sentence)[0]
    results.append({
        'sentence': sentence,
        'sentiment': sentiment['label'],
        'sentiment_score': round(sentiment['score'] * 100, 1),
        'emotion': emotion['label'],
        'emotion_score': round(emotion['score'] * 100, 1)
    })

df = pd.DataFrame(results)
print(df)