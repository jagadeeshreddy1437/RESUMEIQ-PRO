import re,config
STOP={'the','and','for','with','this','that','from','have','has','are','was','were','will','you','your','our','their','into','about','using','also','than','then'}
def clean_text(text):return re.sub(r'\s+',' ',re.sub(r'[^a-z0-9+#./ -]',' ',str(text).lower())).strip()
def tokenize(text):return [x for x in re.findall(r'[a-zA-Z0-9+#.]+',clean_text(text)) if x not in STOP]
def extract_skills(text):
 low=clean_text(text);out=[]
 for group in config.CATEGORY_SKILLS.values():
  for s in group:
   if re.search(r'(?<!\w)'+re.escape(s.lower())+r'(?!\w)',low):out.append(s)
 return sorted(set(out))
def detect_experience(text):
 nums=[int(x) for x in re.findall(r'(\d+)\s*\+?\s*(?:years?|yrs?)',clean_text(text))];y=max(nums) if nums else 0
 return ('Senior' if y>=5 else 'Mid-Level' if y>=2 else 'Junior' if y>0 else 'Fresher'),y
def detect_education(text):
 t=clean_text(text)
 if any(x in t for x in ['phd','doctorate']):return 'PhD / Doctorate'
 if any(x in t for x in ['master','m.tech','mca','mba','msc','m.sc']):return 'Postgraduate'
 if any(x in t for x in ['b.tech','b.e.','bca','bsc','b.sc','bba','bachelor']):return 'Graduate'
 if any(x in t for x in ['diploma','polytechnic']):return 'Diploma'
 return 'Not detected'
def quality_score(text,skills):
 s=30;w=len(text.split());s+=15 if w>=150 else 0;s+=10 if w>=300 else 0;s+=min(20,len(skills)*2)
 s+=sum(5 for x in ['education','experience','skills','projects','summary'] if x in text.lower());return min(100,s)
def bias_flags(text):
 out=[]
 for p in config.BIAS_PATTERNS:
  h=re.findall(p,text.lower())
  if h:out.append('Potential bias-sensitive phrase detected: '+', '.join(sorted(set(h))))
 return out
def analyze_resume(text,clf):
 skills=extract_skills(text);level,years=detect_experience(text);edu=detect_education(text);cat=clf.predict([text])[0];q=quality_score(text,skills)
 return {'category':cat,'skills':skills,'experience_level':level,'experience_years':years,'education_level':edu,'quality_score':q,'quality_feedback':'Strong structure and relevant skill coverage.' if q>=75 else 'Consider adding measurable achievements, projects, skills and clearer section headings.','bias_flags':bias_flags(text),'entities':{'skills':skills[:20],'years':years},'profile_summary':f'Likely {level.lower()} profile in {cat} with {len(skills)} detected relevant skills.'}
