import json,hashlib,sys
from pathlib import Path
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def allow(req,revoked):
 return (type(revoked) is set and not revoked and type(req) is dict and type(req.get("years")) is list and all(type(y) is int for y in req["years"]) and req==dict(study='060',policy='private-v1',use='local-retrospective',metrics=['B01','B02'],years=list(range(2015,2027)),modes=['raw','matched'],external=False,certified=False,authority='project-owner-current-session') and type(req['external'])==type(req['certified'])==bool)
def unique(pairs):
 if len(dict(pairs))!=len(pairs):raise ValueError('duplicate JSON keys')
 return dict(pairs)
def verify():
 import datetime
 def need(v):
  if not v:raise ValueError('Outside local scope or stale plan')
 current=json.loads(Path('current.json').read_text(),object_pairs_hook=unique)
 need(json.dumps(current,sort_keys=True)=='{"authority": "local owner in this session", "expires": "2026-12-31", "export": false, "purpose": "existing private basketball research only", "records": ["bi01a-v1/links", "bi01a-v1/lineups", "bi01c-v3/ledger", "bi01c-v3/revised", "databall/season_rosters", "databall/players"], "revocations_known": [], "scope": "060"}')
 need(datetime.date.today()<datetime.date.fromisoformat(current['expires']))
 need(current['scope']=='060' and current['export'] is False and current['revocations_known']==[])
 r=json.loads(Path('request.json').read_text(),object_pairs_hook=unique)
 need(allow(r,set(current['revocations_known'])))
 for k in r:need(not allow(dict(r,**{k:'changed'}),set()))
 need(not allow(r,None) and not allow(r,{'source'}) and not allow(dict(r,deploy=True),set()))
 lines=Path('plan.sha256').read_text().splitlines()
 expected=['policy.json', 'protocol.md', 'decision.md', 'eligibility.py', 'request.json', '../bi16/SHA256SUMS', '../../var/databall.duckdb', '../../var/basketball_intelligence/bi01c-v3/ledger.parquet', '../../var/basketball_intelligence/bi01c-v3/revised.parquet', '../../var/basketball_intelligence/bi01a-v1/links.parquet', '../../var/basketball_intelligence/bi01a-v1/lineups.parquet', 'current.json', 'study.py', 'sample.sql', 'contrast.sql','rights.md','../../datasets/README.md','analyze.py']
 need([k.split('  ')[1] for k in lines]==expected)
 for line in lines:
  h,k=line.split('  ',1)
  need(sha(k)==h)
 print('Local study 060 only. No promotion or export.')
if __name__=='__main__':verify()
