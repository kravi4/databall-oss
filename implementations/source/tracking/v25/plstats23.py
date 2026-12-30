from getpl23 import *
from collections import Counter
import csv
events=Counter();bad=[];games=set();seen=set();n=0;examples=[]
for key in keys:
 try:
  d=json.loads(z.read(key));g=d['video_id'];q=(g,d['possession_id']);e=[a['event_label'] for a in d['events']]
 except Exception as ex:bad.append((key,type(ex).__name__));continue
 if q in seen:bad.append((key,'duplicate'));continue
 games.add(g);seen.add(q);events.update(e)
 examples.append([g,q[1],len(e)])
print(len(games),len(seen),sum(events.values()),len(bad),events.most_common(12))
for name,head,rows in [('pl_actions',['action','n'],events.most_common()),('pl_index',['game','possession','actions'],examples),('pl_exclusions',['file','reason'],bad)]:
 with open('results/'+name+'.csv','w') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
