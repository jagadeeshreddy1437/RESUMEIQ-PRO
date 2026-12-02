import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nlp_engine import extract_skills
def match_resume_to_jd(resume,jd):
 m=TfidfVectorizer(stop_words='english').fit_transform([resume,jd]);score=round(float(cosine_similarity(m[0:1],m[1:2])[0][0])*100,1);rs=set(extract_skills(resume));js=set(extract_skills(jd));matched=sorted(rs&js);missing=sorted(js-rs);verdict='Strong match' if score>=70 else 'Moderate match' if score>=45 else 'Needs improvement';return {'score':score,'matched_skills':matched,'missing_skills':missing,'verdict':verdict,'insights':f'The resume covers {len(matched)} detected JD skills and misses {len(missing)} detected skills.'}
def rank_candidates(candidates,jd,clf):
 rows=[]
 for c in candidates:
  r=match_resume_to_jd(c['text'],jd);rows.append({'Candidate':c['name'],'Category':clf.predict([c['text']])[0],'Match Score':r['score'],'Matched Skills':len(r['matched_skills']),'Missing Skills':len(r['missing_skills']),'text':c['text']})
 return pd.DataFrame(rows).sort_values('Match Score',ascending=False).reset_index(drop=True)
