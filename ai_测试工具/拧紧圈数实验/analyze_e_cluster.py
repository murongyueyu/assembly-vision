import numpy as np
D=r'D:\04_Study\2026_2027_大三上\视觉\ai_测试工具\拧紧圈数实验'
A=np.load(D+r'\数据\e_diff.npy'); t0=A[:,0]; d=A[:,2]
d2=d.copy()
# 簇划分（按夹角）
cl={'拧紧或整圈(≈0)':(-38,22),'松¼圈':(-125,-60),'松½圈':(-170,-125),'松¾圈':(30,95)}
lab=np.full(len(d),'其他',dtype=object)
for k,(a,b) in cl.items(): lab[(d>=a)&(d<b)]=k
print('片段总数',len(d))
for k,(a,b) in cl.items():
    v=d[lab==k]; print('%-14s n=%2d  均值%+7.1f°  标准差%5.1f°  范围[%+.1f, %+.1f]'%(k,len(v),v.mean(),v.std(),v.min(),v.max()))
print('未归入任何簇:',[(round(float(x),1)) for x in d[lab=='其他']])
T=d[lab=='拧紧或整圈(≈0)']
others=d[(lab!='拧紧或整圈(≈0)')]
# 判据：|夹角-(-8)|<=30° 判“细端在标记同侧”
c=-8.0; thr=30.0
ok=np.abs(d-c)<=thr
print('判据 |夹角+8°|<=30°：簇内通过 %d/%d；其余状态被误判为通过 %d/%d'%(ok[lab=='拧紧或整圈(≈0)'].sum(),len(T),ok[lab!='拧紧或整圈(≈0)'].sum(),len(others)))
print('拧紧簇到最近的非拧紧簇的间隔: %.0f° (上侧) / %.0f° (下侧)'%(d[(lab=='松¾圈')].min()-T.max() if (lab=='松¾圈').any() else np.nan, T.min()-d[(lab=='松¼圈')].max()))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
    fig,ax=plt.subplots(figsize=(11,4.6))
    colors={'拧紧或整圈(≈0)':'#2a9d8f','松¼圈':'#e9c46a','松½圈':'#f4a261','松¾圈':'#e76f51','其他':'#888'}
    for k in colors:
        m=lab==k
        if m.any(): ax.scatter(t0[m],d[m],s=46,c=colors[k],label='%s (n=%d)'%(k,m.sum()),edgecolor='k',linewidth=0.4)
    ax.axhspan(c-thr,c+thr,color='#2a9d8f',alpha=0.12,label='判据范围 -8°±30°')
    ax.set_xlabel('录像时间 (s)'); ax.set_ylabel('细端头 − 标记 夹角 (°)'); ax.set_title('e 段：各静止片段的 细端-标记 夹角（4 轮，约 39 个片段）')
    ax.axhline(0,color='k',lw=0.5); ax.legend(loc='center right',fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(D+r'\数据\e_angle_clusters.png',dpi=130); print('图已保存')
except Exception as e: print('作图失败',e)
