import datetime,subprocess,sys,time,resource,csv
from pathlib import Path
name=sys.argv[1]
start=time.monotonic()
with open('evidence/'+name+'.log','x') as f:
 p=subprocess.run(sys.argv[2:],stdout=f,stderr=subprocess.STDOUT)
u=resource.getrusage(resource.RUSAGE_CHILDREN)
with open('usage.csv','a') as f:
 w=csv.writer(f)
 if f.tell()==0:w.writerow('date run_id task owner wall_seconds cpu_seconds accelerator_hours spend_USD evidence exit'.split())
 w.writerow([datetime.date.today(),name,('BI17-B' if name.startswith('audit') else 'BI17-C' if name.startswith("pairs") else 'BI17-A'),'Codex · BI17',round(time.monotonic()-start,4),round(u.ru_utime+u.ru_stime,4),0,0,'evidence/'+name+'.log',p.returncode])
sys.exit(p.returncode)
