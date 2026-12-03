# -*- coding: utf-8 -*-
"""细端方向 vs 刻字方向：刻字方向 = 底座圆盘内刻字笔画(暗)的重心相对转动中心的方向；细端方向用静态实验得到的角度。"""
import sys; sys.path.insert(0, r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验')
import cv2,numpy as np,json
from mjpg_io import Mjpg
CX,CY,RR=419.7,510.1,15.8              # 静态实验拟合的转动圆
m=Mjpg(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static'); seg=json.load(open(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static_angles.json',encoding='utf-8'))
res=np.load(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_angle.npy'); host=res[:,1]
def find_disc(f):
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
    mk=((hsv[...,0]>=10)&(hsv[...,0]<=45)&(hsv[...,1]>=30)&(hsv[...,1]<=180)&(hsv[...,2]>=90)).astype(np.uint8)
    mk=cv2.morphologyEx(mk,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    cs,_=cv2.findContours(mk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cs=[c for c in cs if 8000<cv2.contourArea(c)<40000]
    c=max(cs,key=cv2.contourArea); (x,y),r=cv2.minEnclosingCircle(c); return x,y,r
def logo_dir(f):
    x,y,r=find_disc(f)
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY).astype(np.float32); bl=cv2.GaussianBlur(g,(0,0),9)
    dark=(bl-g)                          # 局部变暗 = 刻字笔画
    yy,xx=np.mgrid[0:g.shape[0],0:g.shape[1]]
    inside=np.hypot(xx-x,yy-y)<r*0.82                       # 圆盘内，避开边缘
    away=np.hypot(xx-CX,yy-CY)>RR+22                         # 避开立柱杆/细端
    mk=(dark>10)&inside&away
    ys,xs=np.nonzero(mk)
    if len(xs)<30: return None
    cx_,cy_=xs.mean(),ys.mean()
    return float(np.degrees(np.arctan2(cy_-CY,cx_-CX))%360),len(xs),(x,y,r)
# 用拧紧最后一段(最稳)定刻字方向
last=seg[-1]; i=int(np.argmin(abs(host-(last['start']+last['end'])/2)))
L=logo_dir(m.frame(i)); print('刻字方向(绕转动中心) %.1f°  笔画像素%d  圆盘(%.0f,%.0f,r=%.0f)'%(L[0],L[1],*L[2]))
# 其他片段刻字方向应基本不变（底座没动）
for k in (0,2,5,8):
    j=int(np.argmin(abs(host-(seg[k]['start']+seg[k]['end'])/2))); d=logo_dir(m.frame(j)); print('  片段%d 刻字方向 %.1f°'%(k,d[0]))
logo=L[0]
x=[];y=[]
names=['拧紧(开头)','(短)¼?','½','¾','松1圈','拧紧(第2次)','¼','½','¾','松1圈','拧紧(最后)']
pts=[]
for k,s in enumerate(seg):
    mm=(host>=s['start']+0.3)&(host<=s['end']-0.1)&(res[:,2]<0.01)
    px,py=np.median(res[mm,3]),np.median(res[mm,4]); a=np.degrees(np.arctan2(py-CY,px-CX))%360
    diff=(a-logo+180)%360-180
    pts.append(diff); print('%-10s 细端 %6.1f°  刻字 %5.1f°  夹角(细端-刻字) %+6.1f°'%(names[k],a,logo,diff))
t=np.array([pts[i] for i in (0,5,10)]); print('拧紧 3 次 夹角:',t.round(0),' 均值 %.0f°  最大|夹角| %.0f°'%(t.mean(),abs(t).max()))
o=np.array([pts[i] for i in (4,9)]); print('松1圈 2 次 夹角:',o.round(0))
for nm,idx in [('¼',[6]),('½',[2,7]),('¾',[3,8])]:
    print('松',nm,'夹角',[round(pts[i]) for i in idx])
