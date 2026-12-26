"""Run with the original horizontal and vertical frames, in that order."""
import sys, csv, itertools
import cv2 as cv
import numpy as np
from lock_tracker import Tracker

def cases(f):
    for a,s,(dx,dy) in itertools.product([-12,-5,0,7,12],[.85,1.,1.15],[(-72,36),(60,-40),(0,0)]):
        m=cv.getRotationMatrix2D((320,180),a,s)
        m[:,2]+=(dx,dy)
        yield f'rotate={a} scale={s} shift={dx}/{dy}',cv.warpAffine(f,m,(640,360)),False
    for v in (0,110,255):
        b=f.copy()
        b[166:196,293:323]=v
        yield f'covered={v}',b,True
    yield 'offscreen',cv.warpAffine(f,np.float32([[1,0,350],[0,1,0]]),(640,360)),True
    yield 'blank',np.zeros_like(f),True

if __name__=='__main__':
    if len(sys.argv)!=3: sys.exit('python3 verify.py horizontal_original.png vertical_original.png')
    t=Tracker()
    w=csv.writer(sys.stdout)
    w.writerow(['source','case','expected','result','scene','lock','horizontal','vertical'])
    for label,path in zip(('horizontal','vertical'),sys.argv[1:]):
        f=cv.imread(path)
        if f is None or f.shape[:2]!=(360,640): sys.exit('Expected 640x360 PNG')
        for name,img,hidden in cases(f):
            r=t.detect(img)
            w.writerow([label,name,'unknown' if hidden else label,r['orientation'],*[r.get(k,'') for k in ('scene','lock','horizontal','vertical')]])
