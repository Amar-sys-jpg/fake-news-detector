import streamlit as st
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

nltk.download('stopwords', quiet=True)

@st.cache_resource
def load_model():
    news_df = pd.read_csv('train.csv')
    news_df = news_df.fillna(' ')
    news_df['content'] = news_df['title']

    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    def stemming(content):
        content = re.sub('[^a-zA-Z]', ' ', content).lower().split()
        return ' '.join(ps.stem(w) for w in content if w not in stop_words)

    news_df['content'] = news_df['content'].apply(stemming)

    X = news_df['content'].values
    y = news_df['target'].values

    vector = TfidfVectorizer(max_features=50000)
    X = vector.fit_transform(X)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=2
    )

    model = LogisticRegression(max_iter=1000, solver='saga', n_jobs=-1)
    model.fit(X_train, Y_train)

    train_acc = accuracy_score(Y_train, model.predict(X_train))
    test_acc  = accuracy_score(Y_test,  model.predict(X_test))

    print(f"Train Accuracy: {train_acc * 100:.2f}%")
    print(f"Test  Accuracy: {test_acc  * 100:.2f}%")

    return model, vector, train_acc, test_acc


st.title('📰 Fake News Detector')

with st.spinner('Loading model, please wait first time only...'):
    model, vector, train_acc, test_acc = load_model()

st.sidebar.header("Model Performance")
st.sidebar.metric("Train Accuracy", f"{train_acc * 100:.2f}%")
st.sidebar.metric("Test Accuracy",  f"{test_acc  * 100:.2f}%")

input_text = st.text_area('Enter News Title', height=150)

def predict(text):
    input_data = vector.transform([text])
    result = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]
    confidence = round(max(proba) * 100, 2)
    return result, confidence

if input_text.strip():
    if st.button("Check News"):
        pred, confidence = predict(input_text)
        if pred == 1:
            st.error('🚨 This News is FAKE')
            st.warning(f'Confidence: {confidence}%')
        else:
            st.success('✅ This News is REAL')
            st.info(f'Confidence: {confidence}%')