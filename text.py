import streamlit as st
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import text2emotion as te
import flair
import fitz  # PyMuPDF

# Set up Flair sentiment tagger
flair_sentiment = flair.models.TextClassifier.load('en-sentiment')

# Page config
st.set_page_config(page_title="Sentiment Analysis from PDF & Text 📄✍️", layout="wide")
st.title("💌 Multi-Mode Sentiment Analyzer 😊😐😔😡")
st.markdown("Upload a PDF *or* type some text below, and let’s unveil the emotions wrapped inside!")

# Tabs: PDF vs Text
tab1, tab2 = st.tabs(["📄 Analyze from PDF", "✍️ Analyze from Text"])

text_content = ""

# --- 📄 PDF Tab ---
with tab1:
    uploaded_file = st.file_uploader("📥 Upload your PDF file", type=["pdf"])
    if uploaded_file:
        try:
            with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
                for page in doc:
                    text_content += page.get_text()
            st.success("✅ PDF uploaded and text extracted successfully!")
            st.text_area("📜 Extracted Text Preview:", value=text_content, height=200)
        except Exception as e:
            st.error(f"⚠ Error reading PDF: {e}")

# --- ✍️ Text Tab ---
with tab2:
    user_input = st.text_area("💬 Enter your text here:", height=200)
    if user_input:
        text_content = user_input
        st.success("✅ Text ready for analysis!")

# --- Analyze Sentiment ---
if text_content:
    if st.button("🔍 Analyze Sentiment"):
        st.subheader("🧠 Sentiment Analysis Results")

        # TextBlob
        blob = TextBlob(text_content)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        tb_sentiment = "🙂 Positive" if polarity > 0 else "☹ Negative" if polarity < 0 else "😐 Neutral"
        st.markdown(f"🧠 **TextBlob Sentiment:** {tb_sentiment}")
        st.markdown(f"- Polarity: `{polarity}`")
        st.markdown(f"- Subjectivity: `{subjectivity}`")

        # Vader
        analyzer = SentimentIntensityAnalyzer()
        vs = analyzer.polarity_scores(text_content)
        vader_sentiment = "🙂 Positive" if vs['compound'] >= 0.05 else "☹ Negative" if vs['compound'] <= -0.05 else "😐 Neutral"
        st.markdown(f"📊 **Vader Sentiment:** {vader_sentiment}")
        st.json(vs)

        # Flair
        sentence = flair.data.Sentence(text_content)
        flair_sentiment.predict(sentence)
        flair_value = sentence.labels[0]
        st.markdown(f"💫 **Flair Sentiment:** {flair_value.value} ({flair_value.score:.2f})")

        # Text2Emotion
        emotion = te.get_emotion(text_content)
        st.markdown("🎭 **Text2Emotion Emotions:**")
        st.json(emotion)
else:
    st.info("👆 Upload a PDF or type your thoughts above to begin the sentiment magic.")

# Footer
st.markdown("---")
st.markdown("Made with ❤ using Streamlit, NLP, and a sprinkle of emotional sparkle ✨")
