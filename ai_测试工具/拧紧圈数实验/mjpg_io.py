# -*- coding: utf-8 -*-
import csv, cv2, numpy as np
def load_index(base):
    rows=list(csv.DictReader(open(base+'.frames.csv',encoding='utf-8')))
    return rows
class Mjpg:
    def __init__(self, base):
        self.rows=load_index(base); self.f=open(base+'.mjpg','rb')
    def frame(self,i):
        r=self.rows[i]; self.f.seek(int(r['offset'])); b=self.f.read(int(r['length']))
        return cv2.imdecode(np.frombuffer(b,np.uint8),1)
    def __len__(self): return len(self.rows)
