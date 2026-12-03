import numpy as np,json
D=r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验'
S=json.load(open(D+r'\数据\e_segments.json',encoding='utf-8'))
td=np.array([[s['tx']-s['dx'],s['ty']-s['dy']] for s in S]); bd=np.array([[s['bx']-s['dx'],s['by']-s['dy']] for s in S])
def kasa(P):
    x,y=P[:,0],P[:,1]; A=np.c_[2*x,2*y,np.ones(len(x))]; sol=np.linalg.lstsq(A,x**2+y**2,rcond=None)[0]
    cx,cy=sol[0],sol[1]; return cx,cy,np.sqrt(max(sol[2]+cx**2+cy**2,0))
# 稳健拟合：迭代剔除残差大的点
idx=np.arange(len(td))
for _ in range(4):
    cx,cy,r=kasa(td[idx]); res=np.abs(np.hypot(td[:,0]-cx,td[:,1]-cy)-r)
    idx=np.where(res<max(2.5,np.percentile(res,80)))[0]
cx,cy,r=kasa(td[idx]); res=np.hypot(td[:,0]-cx,td[:,1]-cy)-r
print('转动圆(圆盘坐标系)：圆心(%.1f,%.1f) 半径 %.1f px(%.1f mm) 内点 %d/%d 残差RMS %.1f px'%(cx,cy,r,r*0.3239,len(idx),len(td),np.sqrt((res[idx]**2).mean())))
ang_tip=np.degrees(np.arctan2(td[:,1]-cy,td[:,0]-cx))%360
ang_bar=np.degrees(np.arctan2(bd[:,1]-cy,bd[:,0]-cx))%360
diff=(ang_tip-ang_bar+180)%360-180
print('标记方向(绕转动中心) 均值 %.1f° 标准差 %.1f°'%(np.degrees(np.arctan2(np.sin(np.radians(ang_bar)).mean(),np.cos(np.radians(ang_bar)).mean()))%360,ang_bar.std()))
for k,s in enumerate(S):
    flag='  <外点' if k not in idx else ''
    print('%2d t=%6.1f-%6.1f  细端 %6.1f°  标记 %6.1f°  夹角 %+7.1f°%s'%(k,s['t0'],s['t1'],ang_tip[k],ang_bar[k],diff[k],flag))
np.save(D+r'\数据\e_diff.npy',np.c_[[s['t0'] for s in S],[s['t1'] for s in S],diff])
