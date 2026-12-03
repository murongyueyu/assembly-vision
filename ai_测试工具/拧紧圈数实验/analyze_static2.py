# -*- coding: utf-8 -*-
"""静态角度：圆顶(立柱粗杆，绿色)中心 → 细端头(亮环)中心 的方向角。图像坐标，y 向下；角度 = atan2(dy, dx)，0°=向右，90°=向下。"""
import sys; sys.path.insert(0, r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验')
import cv2,numpy as np,json
from mjpg_io import Mjpg
m=Mjpg(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static'); n=len(m)
host=np.array([float(r['host_s']) for r in m.rows])
R=np.load(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_track.npy')
# 圆顶（绿色）中心：用拧紧基准帧(t=100)的橄榄绿掩膜
def dome(f):
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
    mk=((hsv[...,0]>=28)&(hsv[...,0]<=75)&(hsv[...,1]>=40)&(hsv[...,2]>=45)).astype(np.uint8)
    yy_,xx_=np.mgrid[0:mk.shape[0],0:mk.shape[1]]; sub=(mk*(np.hypot(xx_-410,yy_-495)<=28)).astype(np.uint8)   # 底座中心附近 半径28内
    sub=cv2.morphologyEx(sub,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n_,lab,st,cen=cv2.connectedComponentsWithStats(sub)
    if n_<2: return None
    k=1+int(np.argmax(st[1:,cv2.CC_STAT_AREA])); return cen[k],st[k,cv2.CC_STAT_AREA]
i0=int(np.argmin(abs(host-100))); d0=dome(m.frame(i0)); print('基准圆顶',d0)
c0=d0[0] if d0 else (410,500)
res=[]
for i in range(n):
    f=m.frame(i); g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32)
    dog=cv2.GaussianBlur(g,(0,0),3)-cv2.GaussianBlur(g,(0,0),6)
    # 搜索：圆顶中心周围 半径 14..46 的环带 + 圆顶内（上方重叠）
    yy,xx=np.mgrid[0:g.shape[0],0:g.shape[1]]
    rr=np.hypot(xx-c0[0],yy-c0[1]); win=(rr<=46)
    sc=np.where(win,dog,-1e9); y,x=np.unravel_index(np.argmax(sc),sc.shape)
    res.append((i,host[i],R[i,2],x,y,float(dog[y,x]),c0[0],c0[1]))
res=np.array(res); np.save(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_angle.npy',res)
ang=np.degrees(np.arctan2(res[:,4]-c0[1],res[:,3]-c0[0]))%360
print('完成', len(res))
# 稳定段：手套=0，且角度在 1.2 秒窗口内变化<6°，DoG峰值足够
ok=(res[:,2]<0.01)&(res[:,5]>8)
segs=[];s=None
for i in range(n):
    if ok[i] and (s is None or abs(((ang[i]-ang[s]+180)%360)-180)<7): 
        if s is None: s=i
    else:
        if s is not None and i-s>=40: segs.append((s,i-1))
        s=i if ok[i] else None
if s is not None and n-s>=40: segs.append((s,n-1))
print('稳定段',len(segs))
out=[]
for a,b in segs:
    A=np.radians(ang[a+5:b-2]); mean=np.degrees(np.arctan2(np.sin(A).mean(),np.cos(A).mean()))%360
    out.append(dict(start=float(host[a]),end=float(host[b]),angle=float(mean),r=float(np.hypot(res[a:b,3]-c0[0],res[a:b,4]-c0[1]).mean())))
    print('%6.1f-%6.1fs (%4.1fs) 角度 %6.1f°  离圆顶半径 %.1fpx'%(host[a],host[b],host[b]-host[a],mean,out[-1]['r']))
json.dump(out,open(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static_angles.json','w'),ensure_ascii=False,indent=1)

