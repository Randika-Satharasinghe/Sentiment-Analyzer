import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend before importing pyplot

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import mlflow
import numpy as np
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from mlflow.tracking import MlflowClient
import matplotlib.dates as mdates
import pickle


app = Flask(__name__)
CORS(app)  # Enable CORS for all routes


def preprocess_comment(comment):
    """Apply preprocessing transformations to a comment."""
    try:
        # Convert to lowercase
        comment = comment.lower()

        # Remove trailing and leading whitespaces
        comment = comment.strip()

        # Remove newline characters
        comment = re.sub(r'\n', ' ', comment)

        # Remove non-alphanumeric characters, except punctuation
        comment = re.sub(r'[^A-Za-z0-9\s!?.,]', '', comment)

        # Remove stopwords but retain important ones for sentiment analysis
        stop_words = set(stopwords.words('english')) - {'not', 'but', 'however', 'no', 'yet'}
        comment = ' '.join([word for word in comment.split() if word not in stop_words])

        # Lemmatize the words
        lemmatizer = WordNetLemmatizer()
        comment = ' '.join([lemmatizer.lemmatize(word) for word in comment.split()])

        return comment
    except Exception as e:
        print(f"Error in preprocessing comment: {e}")
        return comment
    



#Load the model and vectorizer from the model registry and local storage
def load_model_and_vectorizer(model_name, model_version, vectorizer_path):
     # Set MLflow tracking URI to your server
     mlflow.set_tracking_uri("http://ec2-18-234-215-137.compute-1.amazonaws.com:5000/")  # Replace with your MLflow tracking URI
     client = MlflowClient()
     model_uri = f"models:/sentiment_analysis_model/1"
     model = mlflow.pyfunc.load_model(model_uri)
     with open(vectorizer_path, 'rb') as file:
         vectorizer = pickle.load(file)
   
     return model, vectorizer



# ## Initialize the model and vectorizer
model, vectorizer = load_model_and_vectorizer("sentiment_analysis_model", "1", "./tfidf_vectorizer.pkl")  # Update paths and versions as needed



# Initialize the model and vectorizer
#model, vectorizer = load_model("./lgbm_model.pkl", "./tfidf_vectorizer.pkl")  


@app.route('/')
def home():
    return "Welcome to our flask api"




@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    comments = data.get('comments')
    # Handle both string and list input
    if isinstance(comments, str):
        comments = [comments]
    if not comments:
        return jsonify({"error": "No comments provided"}), 400

    try:
        # 1) Preprocess
        preprocessed = [preprocess_comment(c) for c in comments]

        # 2) Vectorize
        X_sparse = vectorizer.transform(preprocessed)

        # 3) Get feature names safely for any sklearn version
        if hasattr(vectorizer, "get_feature_names_out"):
            vocab_cols = vectorizer.get_feature_names_out()
        else:
            vocab_cols = vectorizer.get_feature_names()

        # 4) Convert to DataFrame with correct column names
        X_df = pd.DataFrame.sparse.from_spmatrix(X_sparse, columns=vocab_cols)

        # 5) Align columns with model schema if available
        try:
            input_schema = model.metadata.get_input_schema()
            expected_cols = [f.name for f in input_schema.inputs]
            X_df = X_df.reindex(columns=expected_cols, fill_value=0.0)
            X_df = X_df.astype('float64')
        except Exception:
            # If model has no schema metadata, just use vectorizer columns
            X_df = X_df.astype('float64')

        # 6) Predict using DataFrame
        preds = model.predict(X_df)

        # 7) Convert to list
        preds = preds.tolist() if hasattr(preds, "tolist") else [float(p) for p in preds]

        return jsonify([
            {"comment": c, "sentiment": p} for c, p in zip(comments, preds)
        ])

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500




if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)