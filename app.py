import pandas as pd
import streamlit as st
from classifiers import ResumeClassifier
from resume_parser import parse_uploaded
from nlp_engine import analyze_resume
from job_matcher import match_resume_to_jd, rank_candidates
from jd_generator import generate_job_description
from report_generator import make_json_report, make_txt_report, make_html_report
from salary_predictor import predict_salary

st.set_page_config(page_title='ResumeIQ Pro', page_icon='🧠', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Inter,sans-serif} body{background:#080b14}
[data-testid="stAppViewContainer"]{background:radial-gradient(circle at 10% 0%,rgba(99,102,241,.13),transparent 30%),radial-gradient(circle at 90% 10%,rgba(14,165,233,.10),transparent 30%),#080b14}
[data-testid="stSidebar"]{background:#0d1120;border-right:1px solid #252c43}.block-container{max-width:1450px;padding-top:2rem}
.hero{padding:30px;border:1px solid #252c43;border-radius:24px;background:linear-gradient(135deg,rgba(99,102,241,.18),rgba(14,165,233,.08));box-shadow:0 18px 60px rgba(0,0,0,.2)}
.hero h1{font-size:44px;margin:0;font-weight:800}.hero p{color:#aab3c8;font-size:16px}.kpi{padding:18px;border:1px solid #252c43;border-radius:18px;background:#101524}.kpi .n{font-size:28px;font-weight:800}.kpi .l{color:#8f99b2;font-size:12px;text-transform:uppercase;letter-spacing:.08em}
.card{padding:20px;border:1px solid #252c43;border-radius:18px;background:#0f1422}.small{color:#929bb0;font-size:13px}.tag{display:inline-block;padding:5px 10px;margin:3px;border-radius:999px;background:#18223a;color:#cbd5ff;border:1px solid #2b395e;font-size:12px}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def get_classifier(): return ResumeClassifier().load_or_train()
clf=get_classifier()

def kpi(label,value): st.markdown(f'<div class="kpi"><div class="n">{value}</div><div class="l">{label}</div></div>',unsafe_allow_html=True)
def tags(items): st.markdown(''.join(f'<span class="tag">{x}</span>' for x in items) or '<span class="small">None detected</span>',unsafe_allow_html=True)
def resume_input(key='resume'):
    f=st.file_uploader('Upload resume',type=['pdf','docx','txt'],key=key)
    pasted=st.text_area('Or paste resume text',height=220,placeholder='Paste the candidate resume here...',key=key+'text')
    if f:
        try:return parse_uploaded(f),f.name
        except Exception as e:st.error(str(e))
    return pasted,'pasted_resume.txt'

with st.sidebar:
    st.markdown('## 🧠 ResumeIQ Pro'); st.caption('AI-powered resume intelligence')
    page=st.radio('Navigation',['🏠 Overview','📄 Resume Analyzer','🎯 Job Match','🧩 JD Generator','🏆 Candidate Ranking','📦 Batch Processing','📊 Model Dashboard','ℹ️ About'])
    st.divider(); st.caption('v2.0 • NLP + Machine Learning'); st.caption('Runs locally')

if page=='🏠 Overview':
    st.markdown('<div class="hero"><div class="small">NLP SUBJECT PROJECT</div><h1>ResumeIQ Pro</h1><p>Analyze resumes, classify career domains, generate job descriptions, match candidates to jobs, find skill gaps and rank applicants.</p></div>',unsafe_allow_html=True)
    st.write(''); cols=st.columns(4)
    for c,l,v in zip(cols,['Career categories','Skill taxonomy','ML models','Input formats'],['15','350+','6','PDF / DOCX / TXT']):
        with c:kpi(l,v)
    st.write(''); st.markdown('### What you can do')
    cards=[('📄 Resume Analyzer','Classify resumes, extract skills, education, experience, quality and bias signals.'),('🎯 Job Match','Compare a resume against a job description and identify missing skills.'),('🧩 JD Generator','Generate a structured job description for 15 professional categories.'),('🏆 Candidate Ranking','Score and rank multiple resumes against a target role.'),('📦 Batch Processing','Analyze many candidates and export a comparison table.'),('📊 Model Dashboard','Inspect model accuracy, precision, recall and F1 metrics.')]
    for row in [cards[:3],cards[3:]]:
        cols=st.columns(3)
        for c,(t,d) in zip(cols,row):
            with c:st.markdown(f'<div class="card"><h4>{t}</h4><p class="small">{d}</p></div>',unsafe_allow_html=True)

elif page=='📄 Resume Analyzer':
    st.markdown('## 📄 Resume Analyzer'); text,name=resume_input()
    if text.strip():
        r=analyze_resume(text,clf); cols=st.columns(4)
        for c,l,v in zip(cols,['Predicted role','Resume quality','Experience','Education'],[r['category'],f"{r['quality_score']}/100",r['experience_level'],r['education_level']]):
            with c:kpi(l,v)
        a,b=st.columns(2)
        with a: st.markdown('### 🛠️ Skills'); tags(r['skills']); st.markdown('### 💼 Profile'); st.write(r['profile_summary'])
        with b: st.markdown('### 💰 Estimated salary'); s=predict_salary(r['category'],r['experience_years']); st.success(f"₹{s['min_lakh']:.1f}L – ₹{s['max_lakh']:.1f}L / year (indicative)"); st.progress(r['quality_score']/100)
        t1,t2,t3,t4=st.tabs(['Quality','Bias Signals','Entities','Export'])
        with t1: st.write(r['quality_feedback'])
        with t2:
            if r['bias_flags']:
                for x in r['bias_flags']:st.warning(x)
            else:st.success('No obvious bias-pattern phrases detected.')
        with t3:st.json(r['entities'])
        with t4:
            st.download_button('Download JSON',make_json_report(r),'resumeiq_report.json','application/json'); st.download_button('Download TXT',make_txt_report(r),'resumeiq_report.txt','text/plain'); st.download_button('Download HTML',make_html_report(r),'resumeiq_report.html','text/html')
    else:st.info('Upload a resume or paste resume text to begin.')

elif page=='🎯 Job Match':
    st.markdown('## 🎯 Job Match & Skills Gap'); a,b=st.columns(2)
    with a:resume=st.text_area('Resume text',height=350)
    with b:jd=st.text_area('Job description',height=350)
    if st.button('Analyze Match',type='primary',use_container_width=True):
        if resume.strip() and jd.strip():
            r=match_resume_to_jd(resume,jd); c=st.columns(3)
            for col,l,v in zip(c,['Match score','Matched skills','Missing skills'],[f"{r['score']}%",len(r['matched_skills']),len(r['missing_skills'])]):
                with col:kpi(l,v)
            st.markdown('### Verdict'); st.success(r['verdict']) if r['score']>=70 else st.warning(r['verdict']); x,y=st.columns(2)
            with x:st.markdown('### ✅ Matched');tags(r['matched_skills'])
            with y:st.markdown('### ⚠️ Skill gaps');tags(r['missing_skills'])
            st.markdown('### Job insights');st.write(r['insights'])
        else:st.warning('Enter both resume and job description.')

elif page=='🧩 JD Generator':
    st.markdown('## 🧩 Job Description Generator'); a,b,c=st.columns(3)
    with a:cat=st.selectbox('Job category',clf.categories)
    with b:exp=st.selectbox('Experience',['Fresher / 0 years','1–2 years','3–5 years','5+ years'])
    with c:style=st.selectbox('Style',['Modern','Concise','Detailed'])
    custom=st.text_input('Additional skills',placeholder='Python, SQL, AWS')
    if st.button('Generate JD',type='primary'): 
        out=generate_job_description(cat,exp,custom,style);st.code(out,language='text');st.download_button('Download JD',out,'generated_job_description.txt')

elif page=='🏆 Candidate Ranking':
    st.markdown('## 🏆 Candidate Ranking');jd=st.text_area('Target job description',height=180);up=st.file_uploader('Upload multiple resumes',type=['pdf','docx','txt'],accept_multiple_files=True)
    if st.button('Rank Candidates',type='primary'):
        if jd.strip() and up:
            arr=[]
            for f in up:
                try:arr.append({'name':f.name,'text':parse_uploaded(f)})
                except Exception as e:st.warning(f'{f.name}: {e}')
            df=rank_candidates(arr,jd,clf);st.dataframe(df.drop(columns=['text'],errors='ignore'),use_container_width=True);st.download_button('Download ranking CSV',df.drop(columns=['text'],errors='ignore').to_csv(index=False),'candidate_ranking.csv','text/csv')
        else:st.warning('Provide a job description and at least one resume.')

elif page=='📦 Batch Processing':
    st.markdown('## 📦 Batch Processing');up=st.file_uploader('Upload resumes',type=['pdf','docx','txt'],accept_multiple_files=True)
    if up:
        rows=[];p=st.progress(0)
        for i,f in enumerate(up,1):
            try:r=analyze_resume(parse_uploaded(f),clf);rows.append({'File':f.name,'Category':r['category'],'Quality':r['quality_score'],'Experience':r['experience_level'],'Education':r['education_level'],'Skills':len(r['skills'])})
            except:rows.append({'File':f.name,'Category':'Error','Quality':0,'Experience':'-','Education':'-','Skills':0})
            p.progress(i/len(up))
        df=pd.DataFrame(rows);st.dataframe(df,use_container_width=True);st.download_button('Download batch CSV',df.to_csv(index=False),'resumeiq_batch.csv','text/csv')
    else:st.info('Upload two or more resumes to compare candidates.')

elif page=='📊 Model Dashboard':
    st.markdown('## 📊 Model Dashboard');df=pd.DataFrame(clf.metrics).T.reset_index().rename(columns={'index':'Model'});st.dataframe(df,use_container_width=True);st.bar_chart(df.set_index('Model')[['accuracy','precision','recall','f1']]);st.caption('Default metrics come from the bundled demonstration corpus. Use a real labeled dataset for production benchmarking.')

else:
    st.markdown('## ℹ️ About ResumeIQ Pro');st.markdown('''**ResumeIQ Pro** is an NLP and machine-learning project that converts unstructured resumes into structured hiring insights.

**Pipeline:** Resume → Parsing → Cleaning → Tokenization → TF-IDF → ML Ensemble → Skill/Experience/Education extraction → Matching → Reports.

**Technologies:** Python, Streamlit, scikit-learn, Pandas, NumPy, NLTK, Plotly, PyMuPDF, python-docx and Joblib.

The default classifier uses a generated demonstration corpus. It is suitable for academic demonstration, not automated real-world hiring decisions.''')
