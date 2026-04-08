from flask import Flask, request, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

job_description = """
Looking for a Python developer with knowledge in AI, machine learning,
data analysis, and problem-solving skills.
"""

@app.route("/", methods=["GET", "POST"])
def index():
    score = None

    if request.method == "POST":
        file = request.files["resume"]
        resume_text = file.read().decode("utf-8")

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([job_description, resume_text])
        similarity = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

        score = round(similarity[0] * 100, 2)

    return render_template("index.html", score=score)

if __name__ == "__main__":
    app.run(debug=True)
