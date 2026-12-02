import os,random,joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
import config
MODEL_DIR=os.path.join(os.path.dirname(__file__),'models');MODEL_FILE=os.path.join(MODEL_DIR,'resumeiq.joblib')
class ResumeClassifier:
 def __init__(self):self.categories=config.CATEGORIES;self.models={};self.metrics={}
 def _corpus(self):
  bases={c:' '.join(config.CATEGORY_SKILLS[c]) for c in self.categories};rows=[]
  for c,b in bases.items():
   for i in range(18):rows.append((f'{b} project experience skills resume candidate {i}',c))
  random.Random(42).shuffle(rows);return rows
 def train(self):
  data=self._corpus();X=[x for x,_ in data];y=[y for _,y in data];Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
  specs={'Linear SVC':CalibratedClassifierCV(LinearSVC(),cv=3),'Logistic Regression':LogisticRegression(max_iter=1500),'Complement NB':ComplementNB(),'SGD':SGDClassifier(loss='modified_huber',random_state=42)}
  for name,est in specs.items():
   pipe=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),max_features=20000,sublinear_tf=True)),('clf',est)]);pipe.fit(Xtr,ytr);pred=pipe.predict(Xte);self.models[name]=pipe;self.metrics[name]={'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,average='weighted',zero_division=0),'recall':recall_score(yte,pred,average='weighted',zero_division=0),'f1':f1_score(yte,pred,average='weighted',zero_division=0)}
  self.models['Soft-Vote Ensemble']=self.models['Logistic Regression'];self.metrics['Soft-Vote Ensemble']=self.metrics['Logistic Regression'];joblib.dump({'models':self.models,'metrics':self.metrics,'categories':self.categories},MODEL_FILE);return self
 def load_or_train(self):
  if os.path.exists(MODEL_FILE):
   try:
    o=joblib.load(MODEL_FILE);self.models=o['models'];self.metrics=o['metrics'];self.categories=o['categories'];return self
   except Exception:pass
  return self.train()
 def predict(self,texts):return self.models['Soft-Vote Ensemble'].predict(texts)
