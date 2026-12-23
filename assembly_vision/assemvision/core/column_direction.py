"""Fixed-station visual alignment against a user-confirmed assembled reference.

The disk and directional black rectangle register each observation. Only the
central column appearance is compared; background, paper and disk text cannot
by themselves produce a pass. This is a visual fastening criterion, not torque.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np


def canonical(image, settings):
    if image is None or image.shape != (480, 640, 3) or image.dtype != np.uint8:
        return None, dict(ok=False, reason='需要640×480原始相机画面')
    x,y,w,h = settings['zone']
    crop = image[y:y+h,x:x+w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # A complete brass disk, with its internal black paper hole filled by the
    # external contour. Never use the paper/tray itself as the disk boundary.
    gold = cv2.inRange(hsv, (0,25,65), (40,255,255))
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(gold,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    disks=[]
    for c in contours:
        area=cv2.contourArea(c)
        if len(c)<15 or not 1800 < area < 6000:
            continue
        (cx,cy),(a,b),angle=cv2.fitEllipse(c)
        radius=(a+b)/4
        if min(a,b)/max(a,b)<.85 or 4*np.pi*area/max(cv2.arcLength(c,True)**2,1)<.72:
            continue
        if min(cx-radius,cy-radius,w-cx-radius,h-cy-radius)<4:
            continue
        disks.append((cx,cy,radius))
    if len(disks)!=1:
        return None,dict(ok=False,reason='请只放底座与立柱组件，完整放入框内')
    cx,cy,r=disks[0]
    center=np.array([cx,cy])
    output=dict(ok=False,center_px=[cx+x,cy+y],radius_px=r)
    aim=np.array(settings['optical_center'])
    if np.linalg.norm(center+[x,y]-aim)>settings['max_center_offset_px']:
        return None,dict(output,reason='请将底座中心移到白色十字附近')
    yy,xx=np.indices((h,w))
    inner=(xx-cx)**2+(yy-cy)**2<(.9*r)**2
    # Gloves within the disk conceal the evidence; do not continue an old vote.
    glove=cv2.inRange(hsv,(91,60,0),(140,255,255))
    if np.count_nonzero((glove>0)&((xx-cx)**2+(yy-cy)**2<(1.2*r)**2))>5:
        return None,dict(output,reason='请将手移出检测区')
    dark=((hsv[:,:,2]<settings['black_max_value'])&inner).astype(np.uint8)*255
    cs,_=cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    markers=[]
    for c in cs:
        area=cv2.contourArea(c)
        (_, _),(a,b),_=cv2.minAreaRect(c)
        if area<45 or min(a,b)<2 or not 2.0<max(a,b)/min(a,b)<8:
            continue
        m=cv2.moments(c)
        p=np.array([m['m10']/m['m00'],m['m01']/m['m00']])
        if not .2*r<np.linalg.norm(p-center)<.85*r or area/max(a*b,1)<.65:
            continue
        markers.append((c,p))
    if len(markers)!=1:
        return None,dict(output,reason='黑色长方形纸片不清晰或被遮挡')
    c,p=markers[0]
    # Directed center->paper vector: opposite directions are never equivalent.
    phi=np.arctan2(*(p-center)[::-1])
    theta=phi-np.pi
    co,si=np.cos(theta),np.sin(theta)
    rotation=np.array([[co,si],[-si,co]])
    scale=40/r
    M=np.column_stack((rotation*scale,np.array([48,48])-rotation@center*scale))
    patch=cv2.warpAffine(crop,M,(96,96),flags=cv2.INTER_LINEAR)
    output.update(ok=True,reason='ok',marker_angle_deg=float(np.degrees(phi)),
                  marker_center_px=(p+[x,y]).tolist())
    return patch,output


def feature(patch):
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Central raised column only. Do not score the black paper or handwriting.
    yy,xx=np.indices(gray.shape)
    mask=(xx-48)**2+(yy-48)**2<17**2
    mask &= ~((xx<42)&(abs(yy-48)<9))
    high=gray-cv2.GaussianBlur(gray,(0,0),3)
    f=high[mask]
    f-=f.mean()
    norm=np.linalg.norm(f)
    return f/max(norm,1e-9),float(norm/np.sqrt(len(f)))


def registered_score(patch, meta, reference, reference_meta, settings):
    """Compensate elevated column parallax before allowing small residual jitter.

    A disk-plane registration alone leaves its elevated top displaced as the
    whole component moves. Height here is a registration assumption, never a
    length or height acceptance test. The same search is applied to both the
    positive and negative reference; a negative match cannot be ignored.
    """
    cfg = settings.get('registration') or {}
    if not cfg:
        return float(feature(patch)[0] @ reference)
    height = float(cfg['column_height_mm'])
    distance = float(cfg['working_distance_mm'])
    radius = int(cfg['residual_shift_px'])
    if not 0 < height < distance or not 0 <= radius <= 3:
        raise ValueError('方向透视补偿参数无效')
    theta = np.radians(meta['marker_angle_deg']) - np.pi
    co,si = np.cos(theta),np.sin(theta)
    rotation = np.array([[co,si],[-si,co]])
    delta = (rotation @ (np.array(reference_meta['center_px']) - meta['center_px'])
             * height / (distance-height) * 40 / meta['radius_px'])
    best = -1.0
    for y in range(-radius, radius+1):
        for x in range(-radius, radius+1):
            dx,dy = delta + (x,y)
            aligned = cv2.warpAffine(patch,np.float32([[1,0,dx],[0,1,dy]]),(96,96))
            best = max(best,float(feature(aligned)[0] @ reference))
    return best


class ColumnDirectionDetector:
    def __init__(self,settings,base):
        self.settings=settings
        self.references={}
        self.reference_meta={}
        for name in ('aligned','misaligned'):
            path=Path(base)/settings[name+'_image']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=settings[name+'_sha256']:
                raise ValueError('方向参考图hash不匹配：'+str(path))
            im=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            patch,meta=canonical(im,settings)
            if patch is None:
                raise ValueError('方向参考图不可用：'+meta['reason'])
            self.references[name]=feature(patch)[0]
            self.reference_meta[name]=meta

    def observe(self,image):
        patch,out=canonical(image,self.settings)
        if patch is None:
            return out
        f,contrast=feature(patch)
        scores={name:registered_score(patch,out,ref,self.reference_meta[name],self.settings)
                for name,ref in self.references.items()}
        out.update(scores=scores,contrast=contrast,mode='direction',
                   assessment_scope='固定工位黑纸片与弯曲端参考方向比对')
        if contrast<self.settings['min_column_contrast']:
            return dict(out,ok=False,reason='立柱上部特征不清晰，请移开遮挡')
        agrees=(scores['aligned']>=self.settings['min_aligned_score'] and
                scores['aligned']-scores['misaligned']>=self.settings['min_score_margin'])
        return dict(out,ok=True,direction_conforms=bool(agrees),
                    reason='方向一致，符合紧固判据' if agrees else '方向未确认一致，请旋紧立柱或调整摆放')
