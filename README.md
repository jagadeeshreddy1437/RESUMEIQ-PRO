# ResumeIQ Pro — Modern Resume Intelligence Platform

NLP + Machine Learning Streamlit academic project.

## Features
- 15 career-domain classification
- 6-model dashboard
- 350+ skill taxonomy
- PDF/DOCX/TXT parsing
- Experience, education and quality analysis
- Bias-pattern flagging
- Job Description Generator
- Resume-to-JD matching and skill gaps
- Candidate ranking
- Batch processing
- JSON/TXT/HTML reports
- Salary estimation demo
- Modern dark responsive UI

## Run on Windows PowerShell
```powershell
cd C:\ResumeIQ_Pro_Modern
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
The first run creates `models/resumeiq.joblib`.

## Important
The bundled model is trained on a synthetic demonstration corpus. For a real academic benchmark, train it with a labeled resume dataset.
