import streamlit as st
import joblib
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from streamlit_lottie import st_lottie

# Load model and vectorizer
model = joblib.load('fake_news_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Trusted news domains
trusted_sources = [
    # ✅ ENGLISH NEWS
    'bbc.com',
    'cnn.com',
    'reuters.com',
    'theguardian.com',
    'nytimes.com',
    'nbcnews.com',
    'washingtonpost.com',
    'aljazeera.com',
    'abcnews.go.com',
    'apnews.com',
    'bloomberg.com',
    'forbes.com',
    'cbsnews.com',
    'theatlantic.com',
    'npr.org',
    'economist.com',
    'time.com',
    'skynews.com',
    'indiatoday.in',
    'ndtv.com',
    'hindustantimes.com',
    'thehindu.com',
    'timesofindia.indiatimes.com',
    'deccanherald.com',
    'livemint.com',
    'news18.com',
    'firstpost.com',
    'moneycontrol.com',
    'theprint.in',
    'scroll.in',
    'newindianexpress.com',

    # ✅ TAMIL NEWS
    'dinamalar.com',
    'dinamani.com',
    'vikatan.com',
    'dailythanthi.com',
    'puthiyathalaimurai.com',
    'oneindia.com/tamil',
    'bbc.com/tamil',
    'maalaimalar.com',
    'polimernews.com',
    'news18.com/tamil',
    'thanthitv.com',

    # ✅ HINDI NEWS
    'aajtak.in',
    'ndtv.com/hindi',
    'bbc.com/hindi',
    'news18.com/hindi',
    'livehindustan.com',
    'amarujala.com',
    'bhaskar.com',
    'jagran.com',
    'zeenews.india.com/hindi',

    # ✅ TELUGU NEWS
    'eenadu.net',
    'sakshi.com',
    'andhrajyothy.com',
    'ntnews.com',
    'bbc.com/telugu',
    'telugu.samayam.com',

    # ✅ MALAYALAM NEWS
    'manoramaonline.com',
    'mathrubhumi.com',
    'asianetnews.com',
    'bbc.com/malayalam',
    'malayalam.samayam.com',

    # ✅ KANNADA NEWS
    'vijaykarnataka.com',
    'prajavani.net',
    'kannada.asianetnews.com',
    'publictv.in',
    'suvarnanews.com',

    # ✅ MARATHI NEWS
    'esakal.com',
    'loksatta.com',
    'maharashtratimes.com',
    'bbc.com/marathi',
    'abpmajha.abplive.in',

    # ✅ URDU NEWS
    'bbc.com/urdu',
    'jang.com.pk',
    'express.pk',
    'urdu.dawn.com',

    # ✅ INTERNATIONAL & MULTILINGUAL
    'dw.com',
    'rfi.fr',
    'cbc.ca',
    'abc.net.au',
    'sbs.com.au',
]


st.set_page_config(page_title="Fake News Detection", layout="centered")

st.title("📰 Fake News Detection Web App")
st.markdown("Enter a news headline or content below to verify its authenticity.")

# User input
news_text = st.text_area("Enter news content or headline here")

if st.button("Check Authenticity"):
    if news_text.strip() == "":
        st.warning("Please enter some content.")
    else:
        # Check if content matches known trusted URLs (basic online check)
        search_query = "+".join(news_text.strip().split()[:10])  # limit search
        url = f"https://www.google.com/search?q={search_query}"

        headers = {"User-Agent": "Mozilla/5.0"}
        page = requests.get(url, headers=headers)
        soup = BeautifulSoup(page.content, "html.parser")

        found_trusted = False
        for link in soup.find_all('a'):
            href = link.get('href')
            if href:
                for domain in trusted_sources:
                    if domain in href:
                        st.success(f"✅ Found similar content on trusted source: {domain}")
                        found_trusted = True
                        break
            if found_trusted:
                break

        # ML Prediction
        vectorized_input = vectorizer.transform([news_text])
        prediction = model.predict(vectorized_input)

        if prediction[0] == 1:
            st.success("✅ This appears to be REAL news.")
        else:
            st.error("⚠️ This appears to be FAKE news.")

        if not found_trusted:
            st.warning("❗ No match found on trusted sources. Be cautious.")
