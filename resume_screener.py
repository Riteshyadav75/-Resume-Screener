"""
Resume Screener - single file Flask app.

Ranks PDF resumes against a job description using TF-IDF + cosine similarity
and shows matched / missing skills for every resume.

Run:
    pip install Flask scikit-learn pypdf
    python resume_screener.py
Then open http://127.0.0.1:5000
"""
import re
import threading
import webbrowser
from typing import Dict, List, Set

from flask import Flask, flash, redirect, render_template_string, request, url_for
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Matching logic
# ----------------------------------------------------------------------------
SKILLS = [
    # languages
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "go", "rust", "php", "ruby", "kotlin", "swift", "r", "sql",
    # web
    "html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi",
    "spring boot", "spring", "bootstrap", "tailwind", "rest api", "graphql",
    # data / ml
    "machine learning", "deep learning", "nlp", "computer vision", "tensorflow", "keras", "pytorch",
    "scikit-learn", "xgboost", "pandas", "numpy", "matplotlib", "seaborn", "opencv", "data analysis",
    "data visualization", "power bi", "tableau", "excel", "statistics",
    # databases
    "mysql", "postgresql", "mongodb", "sqlite", "redis", "oracle", "firebase",
    # tools / devops
    "git", "github", "docker", "kubernetes", "aws", "azure", "gcp", "linux", "jenkins", "ci/cd", "maven", "postman",
    # concepts
    "data structures", "algorithms", "oop", "agile", "microservices", "jwt", "unit testing", "pytest",
]


def _pattern(skill: str) -> re.Pattern:
    # boundaries that also work for "c++", "c#", "node.js"
    return re.compile(r"(?<![\w+#])" + re.escape(skill) + r"(?![\w+#])", re.IGNORECASE)


_PATTERNS = {s: _pattern(s) for s in SKILLS}


def extract_text_from_pdf(file) -> str:
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_skills(text: str) -> Set[str]:
    return {s for s, p in _PATTERNS.items() if p.search(text)}


def rank_resumes(job_description: str, resumes: Dict[str, str]) -> List[dict]:
    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty")
    if not resumes:
        return []

    names = list(resumes.keys())
    docs = [clean_text(job_description)] + [clean_text(resumes[n]) for n in names]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
        scores = cosine_similarity(matrix[0:1], matrix[1:])[0]
    except ValueError:
        scores = [0.0] * len(names)

    jd_skills = extract_skills(job_description)
    results = []
    for name, score in zip(names, scores):
        have = extract_skills(resumes[name])
        results.append({
            "name": name,
            "score": round(float(score) * 100, 2),
            "matched": sorted(jd_skills & have),
            "missing": sorted(jd_skills - have),
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


# ----------------------------------------------------------------------------
# HTML templates (inline)
# ----------------------------------------------------------------------------
BASE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Resume Screener</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-light">
<nav class="navbar navbar-dark bg-dark mb-4">
  <div class="container"><a class="navbar-brand" href="{{ url_for('index') }}">Resume Screener</a></div>
</nav>
<div class="container pb-5">
  {% with messages = get_flashed_messages(with_categories=true) %}
    {% for category, message in messages %}
      <div class="alert alert-{{ category }}">{{ message }}</div>
    {% endfor %}
  {% endwith %}
  CONTENT
</div>
</body>
</html>
"""

INDEX = BASE.replace("CONTENT", """
  <div class="card shadow-sm"><div class="card-body">
    <h4 class="mb-3">Rank resumes against a job description</h4>
    <form method="post" action="{{ url_for('screen') }}" enctype="multipart/form-data">
      <div class="mb-3">
        <label class="form-label fw-semibold">Job Description</label>
        <textarea name="job_description" rows="8" class="form-control"
                  placeholder="Paste the job description here..." required></textarea>
      </div>
      <div class="mb-3">
        <label class="form-label fw-semibold">Resumes (PDF, you can select multiple)</label>
        <input type="file" name="resumes" class="form-control" accept=".pdf" multiple required>
      </div>
      <button class="btn btn-primary" type="submit">Screen Resumes</button>
    </form>
  </div></div>
""")

RESULTS = BASE.replace("CONTENT", """
  <div class="d-flex justify-content-between align-items-center mb-3">
    <h4 class="mb-0">Results</h4>
    <a href="{{ url_for('index') }}" class="btn btn-outline-secondary btn-sm">New screening</a>
  </div>
  <div class="card mb-4"><div class="card-body">
    <strong>Skills required in job description:</strong>
    {% for s in jd_skills %}<span class="badge text-bg-secondary me-1">{{ s }}</span>
    {% else %}<span class="text-muted">No known skills detected in the job description.</span>{% endfor %}
  </div></div>
  {% for r in results %}
  <div class="card shadow-sm mb-3"><div class="card-body">
    <div class="d-flex justify-content-between">
      <h5>#{{ loop.index }} &nbsp;{{ r.name }}</h5>
      <h5 class="text-primary">{{ r.score }}%</h5>
    </div>
    <div class="progress mb-3" style="height: 10px;"><div class="progress-bar" style="width: {{ r.score }}%"></div></div>
    <div class="mb-1"><strong class="text-success">Matched skills:</strong>
      {% for s in r.matched %}<span class="badge text-bg-success me-1">{{ s }}</span>
      {% else %}<span class="text-muted">none</span>{% endfor %}</div>
    <div><strong class="text-danger">Missing skills:</strong>
      {% for s in r.missing %}<span class="badge text-bg-danger me-1">{{ s }}</span>
      {% else %}<span class="text-muted">none</span>{% endfor %}</div>
  </div></div>
  {% endfor %}
""")

# ----------------------------------------------------------------------------
# Flask app
# ----------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "dev-secret-key"
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


@app.route("/")
def index():
    return render_template_string(INDEX)


@app.route("/screen", methods=["POST"])
def screen():
    jd = request.form.get("job_description", "").strip()
    files = [f for f in request.files.getlist("resumes") if f and f.filename]

    if not jd:
        flash("Please enter a job description.", "danger")
        return redirect(url_for("index"))
    if not files:
        flash("Please upload at least one PDF resume.", "danger")
        return redirect(url_for("index"))

    resumes = {}
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            flash(f"Skipped '{f.filename}': only PDF files are supported.", "warning")
            continue
        try:
            text = extract_text_from_pdf(f)
        except Exception:
            flash(f"Could not read '{f.filename}'. Is it a valid PDF?", "warning")
            continue
        if not text.strip():
            flash(f"No text found in '{f.filename}' (scanned/image PDFs are not supported).", "warning")
            continue
        resumes[f.filename] = text

    if not resumes:
        return redirect(url_for("index"))

    return render_template_string(
        RESULTS, results=rank_resumes(jd, resumes), jd_skills=sorted(extract_skills(jd))
    )


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print(f"\nResume Screener running at {url}  (press Ctrl+C to stop)\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
