# Resume Screener

A Flask web app that ranks multiple PDF resumes against a job description and shows which skills each resume matches or misses.

## Features
- Upload multiple PDF resumes and paste a job description
- Ranks resumes by match score using **TF-IDF vectorization** and **cosine similarity**
- **Skill extraction** with a skill dictionary and regex, showing matched and missing skills for every resume
- PDF text extraction using `pypdf`
- Clean, responsive interface built with Bootstrap

## Tech Stack
Python, Flask, scikit-learn, pypdf, HTML, Bootstrap

## How It Works
1. Text is extracted from each uploaded PDF using `pypdf`.
2. The job description and resumes are cleaned and converted into TF-IDF vectors (unigrams and bigrams, English stop words removed).
3. Cosine similarity between the job description vector and each resume vector gives the match score.
4. A skill dictionary with regex word-boundary matching finds skills in the job description and in each resume, and reports which are matched and which are missing.

## Getting Started

### Prerequisites
- Python 3.9 or higher

### Installation
```bash
git clone https://github.com/Riteshyadav75/-Resume-Screener.git
cd -Resume-Screener
pip install -r requirements.txt
```

### Run
```bash
python resume_screener.py
```
Open http://127.0.0.1:5000 in your browser.

On Windows you can also double-click `run.bat`.

## Usage
1. Paste the job description.
2. Select one or more PDF resumes.
3. Click **Screen Resumes** to see the ranked results with match percentage, matched skills and missing skills.

## Limitations
- Only text-based PDFs are supported (scanned/image PDFs are not read).
- Skill detection uses a fixed dictionary, which can be extended in the `SKILLS` list.

## Future Improvements
- Support for DOCX resumes
- Export results as CSV
- Larger, customizable skill dictionary
