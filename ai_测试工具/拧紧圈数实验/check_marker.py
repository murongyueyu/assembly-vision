import sys; sys.path.insert(0, r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验')
import cv2,numpy as np
from mjpg_io import Mjpg
m=Mjpg(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\mk01'); n=len(m); print('frames',n)
def analyze(f):
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
    mk=((hsv[...,0]>=10)&(hsv[...,0]<=45)&(hsv[...,1]>=30)&(hsv[...,1]<=180)&(hsv[...,2]>=90)).astype(np.uint8)
    mk=cv2.morphologyEx(mk,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    cs,_=cv2.findContours(mk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); cs=[c for c in cs if 8000<cv2.contourArea(c)<60000]
    if not cs: return None
    c=max(cs,key=cv2.contourArea); (cx,cy),r=cv2.minEnclosingCircle(c)
    yy,xx=np.mgrid[0:f.shape[0],0:f.shape[1]]
    inside=np.hypot(xx-cx,yy-cy)<r*0.95
    dark=((hsv[...,2]<60)&inside).astype(np.uint8)
    dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    nn,lab,st,cen=cv2.connectedComponentsWithStats(dark)
    best=None
    for i in range(1,nn):
        if st[i,cv2.CC_STAT_AREA]>=300 and (best is None or st[i,cv2.CC_STAT_AREA]>st[best,cv2.CC_STAT_AREA]): best=i
    if best is None: return (cx,cy,r,None,None,0)
    ang=np.degrees(np.arctan2(cen[best][1]-cy,cen[best][0]-cx))%360
    return (cx,cy,r,cen[best][0],cen[best][1],ang,st[best,cv2.CC_STAT_AREA])
R=[analyze(m.frame(i)) for i in range(n)]
ok=[r for r in R if r is not None and len(r)==7]
print('圆盘识别帧 %d/%d；标记识别帧 %d/%d'%(sum(1 for r in R if r is not None),n,len(ok),n))
a=np.array([r[5] for r in ok]); ar=np.array([r[6] for r in ok])
print('标记方向(圆盘中心→标记重心): 均值 %.1f° 标准差 %.2f° 极差 %.1f°   面积 均值%.0f 范围%d-%d'%(a.mean(),a.std(),np.ptp(a),ar.mean(),ar.min(),ar.max()))
