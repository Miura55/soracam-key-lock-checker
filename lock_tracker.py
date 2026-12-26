"""Fixed-view experiment. Returns the visible thumbturn orientation only."""
import argparse
import json
import cv2 as cv
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
NCC = cv.TM_CCOEFF_NORMED

def gray(frame):
    # Ignore the green motion detection overlay.
    b,g,r = cv.split(frame.astype(np.int16))
    mask = ((g-np.maximum(r,b))>30).astype('uint8')
    return cv.inpaint(cv.cvtColor(frame,cv.COLOR_BGR2GRAY),mask,2,cv.INPAINT_TELEA)

def best(img, template):
    m = cv.matchTemplate(img,template,NCC)
    _,s,_,p = cv.minMaxLoc(m)
    return s,p

class Tracker:
    def __init__(self):
        self.refs = [cv.imread(str(BASE/(name+'.png')),0) for name in ('horizontal','vertical')]
        if any(x is None or x.shape!=(128,144) for x in self.refs):
            raise ValueError('Missing 144x128 calibration images')
        # Lock center (32,32), lever below it. Average to reduce pose bias.
        ref = cv.addWeighted(self.refs[0],.5,self.refs[1],.5,0)
        self.bank=[]
        for angle in range(-15,16,5):
            for scale in (.8,.9,1.,1.1,1.2):
                M=cv.getRotationMatrix2D((32,32),angle,scale/3)
                M[:,2]+=np.array([22,22])-32
                t=cv.warpAffine(cv.GaussianBlur(ref,(5,5),1),M,(80,80),borderMode=cv.BORDER_REPLICATE)
                # Keep only transformed patch bounds; avoid padded background.
                corners=cv.transform(np.float32([[[4,4],[140,4],[140,124],[4,124]]]),M)
                x,y,w,h=cv.boundingRect(corners)
                self.bank.append((t[y:y+h,x:x+w],angle,scale,np.array([22-x,22-y])))
    def detect(self,frame):
        out={'orientation':'unknown'}
        if frame is None or min(frame.shape[:2])<100:
            return out
        img=gray(cv.resize(frame,(640,360),interpolation=cv.INTER_AREA))
        small=cv.GaussianBlur(img,(5,5),1)[::3,::3].copy()
        score,p,i=max((*best(small,t),i) for i,(t,*_) in enumerate(self.bank))
        out['scene']=round(score,3)
        if score<.63: return out
        _,a,s,offset=self.bank[i]
        center=(p+offset)*3
        M=cv.getRotationMatrix2D(tuple(map(float,center)),-a,1/s)
        M[:,2]+=48-center
        patch=cv.warpAffine(img,M,(96,96))
        # Refine the lock location independently of the handle.
        fit,(x,y)=max(best(patch[12:84,12:84],r[6:58,6:58]) for r in self.refs)
        x+=38;y+=38
        pos=cv.invertAffineTransform(M)@np.array([x,y,1])
        out.update(center=pos.round(1).tolist(),angle=a,scale=s,lock=round(fit,3))
        if fit<.8 or np.hypot(x-48,y-48)>9: return out
        roi=patch[y-14:y+14,x-14:x+14]
        scores=[best(roi,r[20:44,20:44])[0] for r in self.refs]
        out['horizontal'],out['vertical']=map(lambda q:round(q,3),scores)
        if max(scores)>=.78 and abs(scores[0]-scores[1])>=.22:
            out['orientation']=('horizontal','vertical')[np.argmax(scores)]
        return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',nargs='+')
    args=parser.parse_args()
    tracker=Tracker()
    for path in args.files:
        print(json.dumps(dict(file=path,**tracker.detect(cv.imread(path))),ensure_ascii=False))
