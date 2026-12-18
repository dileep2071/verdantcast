"""Custom-schema acceptance: renamed columns + categorical input + real training.
Like smoke_test.py, this resets only the local instance/ test runtime.
Run: python tests/custom_schema_test.py
"""
from __future__ import annotations
import io,json,os,re,shutil,sys,time
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
INSTANCE=ROOT/'instance'
if INSTANCE.exists():shutil.rmtree(INSTANCE)
from app import app,CONFIG
client=app.test_client();app.config.update(TESTING=True)
def token(path):
 r=client.get(path);assert r.status_code==200,(path,r.status_code)
 m=re.search(rb'name="csrf_token" value="([^"]+)"',r.data);assert m,path
 return m.group(1).decode(),r
source=ROOT/'data'/'bundle'/CONFIG['dataset_file']
df=pd.read_csv(source)
original_features=[f['name'] for f in CONFIG['features']]
original_target=CONFIG['target']['name']
custom=df[original_features+[original_target]].copy()
last=original_features[-1]
median=pd.to_numeric(custom[last],errors='coerce').median()
custom[last]=pd.to_numeric(custom[last],errors='coerce').ge(median).map({True:'high',False:'low'}).fillna('unknown')
rename={name:f'user_signal_{i:02d}' for i,name in enumerate(original_features,1)}
rename[original_target]='user_target'
custom=custom.rename(columns=rename)
features=[rename[name] for name in original_features];target='user_target'
csrf,_=token('/studio')
r=client.post('/upload',data={'csrf_token':csrf,'dataset_file':(io.BytesIO(custom.to_csv(index=False).encode()),'user_custom.csv')},content_type='multipart/form-data')
assert r.status_code in (302,303),r.data[:1000]
location=r.headers['Location'];dataset_id=location.rstrip('/').split('/')[-1]
csrf,configure=token(location)
assert len(re.findall(rb'name="feature_\d+"',configure.data))==10
for name in features+[target]:assert name.encode() in configure.data,name
form={'csrf_token':csrf,'dataset_id':dataset_id,'target':target,'user_name':'Custom schema acceptance','site_label':'Renamed columns + categorical input'}
for i,(original,name) in enumerate(zip(original_features,features),1):
 form[f'feature_{i}']=name;form[f'value_{i}']='high' if i==10 else str(CONFIG['features'][i-1]['default'])
r=client.post('/train',data=form,content_type='multipart/form-data')
assert r.status_code in (302,303),r.data[:1000]
job_id=r.headers['Location'].rstrip('/').split('/')[-1]
deadline=time.monotonic()+360;state={}
while time.monotonic()<deadline:
 state=client.get(f'/api/jobs/{job_id}').get_json()
 if state['status'] in ('complete','error'):break
 time.sleep(.25)
assert state['status']=='complete',json.dumps(state)[:2000]
assert len(state['stages'])==10 and all(s['status']=='complete' for s in state['stages'])
pdf=client.get(f'/results/{job_id}/pdf');assert pdf.status_code==200 and pdf.data.startswith(b'%PDF')
result={'project':CONFIG['slug'],'status':'passed','custom_columns':features,'categorical_input':features[-1],'target':target,'job_id':job_id,'metrics':state['metrics'],'prediction':state['prediction'],'pdf_bytes':len(pdf.data)}
print('CUSTOM_RESULT '+json.dumps(result,default=str))
if os.environ.get('CUSTOM_REPORT'):Path(os.environ['CUSTOM_REPORT']).write_text(json.dumps(result,indent=2,default=str))
