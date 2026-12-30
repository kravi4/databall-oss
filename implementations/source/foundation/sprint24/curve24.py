from PIL import Image,ImageDraw,ImageFont
import json
a=json.load(open('evidence/results.json'))
b=json.load(open('evidence/analysis.json'))
im=Image.new('RGB',(1500,900),'#f7fafc');d=ImageDraw.Draw(im)
ink='#112d42'
def text(x,y,msg,size=27,color=ink,anchor='la'):
 d.text((x,y),msg,font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',size),fill=color,anchor=anchor)
X=lambda m:130+83*(m-1)
Y=lambda v:720-510*v
text(62,42,'How many sightings keep both players on track?',47)
text(65,114,'Simulator L    /    1,200 possessions    /    known starting positions    /    eight seconds',26,'#496076')
for i in range(6):
 y=Y(i/5);d.line((115,y,1400,y),fill='#cedae0',width=2);text(100,y,str(i*20)+'%',23,anchor='rm')
d.rectangle((X(8)-21,Y(1)-10,X(8)+21,Y(0)),fill='#d3e7e7')
for i in range(1,17):text(X(i),743,str(i),24,anchor='ma')
for j,(k,key,label,col) in enumerate([('u',0,'Whole possession','#00766a'),('u',3,'Rotation plays','#b45309'),('swap',0,'10% identity swaps','#74349c')]):
 points=[(X(m),Y(a[k+str(m)]['hidden'][key])) for m in range(1,17)]
 d.line(points,fill=col,width=6)
 for x,y in points:d.ellipse((x-7,y-7,x+7,y+7),fill=col)
 text(135+425*j,167,label,26,col)
text(760,807,'Additional paired sightings, including the final frame',30,anchor='ma')
im.save('evidence/coverage.png')
