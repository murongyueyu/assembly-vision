import sys; sys.path.insert(0, r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验')
import numpy as np,json
res=np.load(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_angle.npy'); seg=json.load(open(r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验\数据\d_static_angles.json',encoding='utf-8'))
host=res[:,1]
pts=[];lab=[]
for k,s in enumerate(seg):
    m=(host>=s['start']+0.3)&(host<=s['end']-0.1)&(res[:,2]<0.01)
    pts.append((np.median(res[m,3]),np.median(res[m,4]))); lab.append(k)
P=np.array(pts)
x,y=P[:,0],P[:,1]; A=np.c_[2*x,2*y,np.ones(len(x))]; sol=np.linalg.lstsq(A,x**2+y**2,rcond=None)[0]
cx,cy=sol[0],sol[1]; r=np.sqrt(sol[2]+cx**2+cy**2)
print('拟合转动圆：圆心(%.1f,%.1f) 半径 %.1f px = %.1f mm(0.324mm/px)'%(cx,cy,r,r*0.3239))
d=np.hypot(x-cx,y-cy)-r; print('点到圆的残差(px):',d.round(1),' RMS %.1f px'%np.sqrt((d**2).mean()))
ang=np.degrees(np.arctan2(y-cy,x-cx))%360
names=['拧紧(开头)','(短，¼?)','½','¾','松1圈','拧紧(第2次)','¼','½','¾','松1圈','拧紧(最后)']
for k in range(len(seg)):
    print('%-12s t=%5.1f-%5.1f  细端位置(%.0f,%.0f)  绕拟合圆心角度 %6.1f°'%(names[k],seg[k]['start'],seg[k]['end'],x[k],y[k],ang[k]))
# 拧紧状态重复性：0、5、10 号；松1圈：4、9 号
tight=ang[[0,5,10]]; one=ang[[4,9]]
def circ_range(a):
    a=np.sort(a); gaps=np.diff(np.r_[a,a[0]+360]); return 360-gaps.max()
print('拧紧 3 次角度', tight.round(0), '圆周极差 %.0f°'%circ_range(tight))
print('松1圈 2 次角度', one.round(0), '圆周极差 %.0f°'%circ_range(one))
t=np.radians(tight); one_r=np.radians(one)
print('拧紧均值 %.0f°  松1圈均值 %.0f°  两者差 %.0f°'%(np.degrees(np.arctan2(np.sin(t).mean(),np.cos(t).mean()))%360,np.degrees(np.arctan2(np.sin(one_r).mean(),np.cos(one_r).mean()))%360,
  abs(((np.degrees(np.arctan2(np.sin(t).mean(),np.cos(t).mean()))-np.degrees(np.arctan2(np.sin(one_r).mean(),np.cos(one_r).mean()))+180)%360)-180)))
