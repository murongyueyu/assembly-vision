import numpy as np,json
D=r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验'
F=np.load(D+r'\数据\e_marker_feat.npy'); n=len(F)
host=F[:,1]; glove=F[:,2]; disc=F[:,3:6]; bar=F[:,6:9]; tip=F[:,9:12]
print('帧',n,'时长%.0fs'%host[-1])
ok=(glove<0.01)&~np.isnan(tip[:,0])&~np.isnan(bar[:,0])&(tip[:,2]>8)
print('手拿开且检测到圆盘/标记/细端的帧 %d (%.0f%%)'%(ok.sum(),100*ok.mean()))
# 稳定段：连续 ok，且细端位置相对段内中位数偏差<3px
segs=[];i=0
while i<n:
    if not ok[i]: i+=1; continue
    j=i
    while j+1<n and ok[j+1]: j+=1
    # 在 [i,j] 内再按位置稳定性切分
    s=i
    while s<=j:
        e=s
        med=tip[s,:2].copy()
        while e+1<=j and np.hypot(*(tip[e+1,:2]-med))<3.5:
            e+=1; med=np.median(tip[s:e+1,:2],axis=0)
        if e-s+1>=30: segs.append((s,e))
        s=e+1
    i=j+1
print('稳定片段',len(segs),'(预期：4轮×8状态=32 个，手停 2 秒 ≈ 60 帧)')
out=[]
for a,b in segs:
    m=slice(a+8,b-3) if b-a>20 else slice(a,b+1)
    out.append(dict(i0=int(a),i1=int(b),t0=float(host[a]),t1=float(host[b]),dur=float(host[b]-host[a]),
        tx=float(np.median(tip[m,0])),ty=float(np.median(tip[m,1])),bx=float(np.median(bar[m,0])),by=float(np.median(bar[m,1])),
        dx=float(np.median(disc[m,0])),dy=float(np.median(disc[m,1]))))
json.dump(out,open(D+r'\数据\e_segments.json','w'),ensure_ascii=False,indent=1)
for k,s in enumerate(out): print('%2d t=%6.1f-%6.1f (%.1fs) 细端(%.0f,%.0f) 标记(%.0f,%.0f) 圆盘(%.0f,%.0f)'%(k,s['t0'],s['t1'],s['dur'],s['tx'],s['ty'],s['bx'],s['by'],s['dx'],s['dy']))
