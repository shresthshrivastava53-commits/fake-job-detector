# =============================================
# Fake Job Detector - All Required Files for GitHub Repo
# Copy each section to separate files as named
# =============================================

# -------------------------
# 1. requirements.txt
# -------------------------
flask
scikit-learn
pandas
numpy
joblib
gunicorn


# -------------------------
# 2. Procfile
# -------------------------
web: gunicorn app:app


# -------------------------
# 3. train_model.py
# -------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
data = pd.read_csv('fake_job_postings.csv')
data.fillna('', inplace=True)
data['text'] = data['title'] + ' ' + data['company_profile'] + ' ' + data['description'] + ' ' + data['requirements'] + ' ' + data['benefits']

X = data['text']
y = data['fraudulent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
    ('clf', LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)
print('Accuracy:', accuracy_score(y_test, pred))

# Save trained model
joblib.dump(model, 'fake_job_model.pkl')
print('Model saved as fake_job_model.pkl')


# -------------------------
# 4. app.py
# -------------------------
from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)
model = joblib.load('fake_job_model.pkl')

HTML = '''
<!DOCTYPE html>
<html>
<head>
<title>Fake Job Detection</title>
<style>
body { font-family: Arial; background:#f4f4f4; padding:40px }
textarea { width:100%; height:200px }
button { padding:10px 20px; margin-top:10px }
.result { font-size:22px; margin-top:20px }
</style>
</head>
<body>
<h1>Fake Job Post Detection System</h1>
<form method="post">
<textarea name="job" placeholder="Paste job description here..."></textarea><br>
<button type="submit">Check Job</button>
</form>
{% if result %}
<div class="result"><b>Result:</b> {{ result }}</div>
{% endif %}
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    if request.method == 'POST':
        text = request.form['job']
        prediction = model.predict([text])[0]
        result = '🚨 Fake Job Posting' if prediction == 1 else '✅ Genuine Job Posting'
    return render_template_string(HTML, result=result)

if __name__ == '__main__':
    app.run(debug=True)


# -------------------------
# 5. fake_job_postings.csv
# -------------------------
# Download this dataset from Kaggle:
# https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
# Place it in the repo folder before running train_model.py
