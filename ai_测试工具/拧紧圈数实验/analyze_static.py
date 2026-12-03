# -*- coding: utf-8 -*-
"""静态检查：在 d_static 里找“手拿开、画面静止”的片段，量每段细端头位置（模板=a 段拧紧后基准帧）。"""
import sys; sys.path.insert(0, r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验')
import cv2,numpy as np,json
from mjpg_io import Mjpg
ref=Mjpg(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\a_normal').frame(1209); tx,ty,h=398,523,18
tpl=ref[ty-h:ty+h,tx-h:tx+h]
m=Mjpg(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static'); n=len(m); print('frames',n)
host=np.array([float(r['host_s']) for r in m.rows])
x0,y0,x1,y1=300,400,520,620
rows=[]; prev=None
for i in range(n):
    f=m.frame(i)
    hsv=cv2.cvtColor(f[300:700,200:620],cv2.COLOR_BGR2HSV)
    glove=((hsv[...,0]>=85)&(hsv[...,0]<=125)&(hsv[...,1]>=60)).mean()
    sub=f[y0:y1,x0:x1]
    r=cv2.matchTemplate(sub,tpl,cv2.TM_CCOEFF_NORMED); _,mx,_,loc=cv2.minMaxLoc(r)
    g=cv2.cvtColor(f[380:640,280:540],cv2.COLOR_BGR2GRAY).astype(np.float32)
    mot=0 if prev is None else float(np.abs(g-prev).mean()); prev=g
    rows.append((i,host[i],glove,mx,loc[0]+x0+h,loc[1]+y0+h,mot))
R=np.array(rows); np.save(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_track.npy',R)
ok=(R[:,2]<0.01)&(R[:,3]>0.75)&(R[:,6]<2.0)
# 连续段
segs=[];s=None
for i,v in enumerate(ok):
    if v and s is None: s=i
    if (not v) and s is not None:
        if i-s>=45: segs.append((s,i-1))
        s=None
if s is not None and len(ok)-s>=45: segs.append((s,len(ok)-1))
print('静止片段数',len(segs))
out=[]
for a,b in segs:
    mid=R[a+10:b-5] if b-a>30 else R[a:b]
    px,py=np.median(mid[:,4]),np.median(mid[:,5])
    out.append(dict(start=float(R[a,1]),end=float(R[b,1]),dur=float(R[b,1]-R[a,1]),x=float(px),y=float(py),score=float(np.median(mid[:,3]))))
    print('%6.1f-%6.1fs 时长%4.1f  细端(%.1f,%.1f) 得分%.2f'%(R[a,1],R[b,1],R[b,1]-R[a,1],px,py,np.median(mid[:,3])))
json.dump(out,open(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static_segments.json','w'),ensure_ascii=False,indent=1)
