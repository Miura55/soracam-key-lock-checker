"""自宅のソラカメ専用。基準画像を含むため公開時は差し替えてください。"""
import argparse, base64, getpass, json, sys
from urllib.parse import urlsplit
import cv2 as cv
import numpy as np
import requests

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

def edge_orientation(frame, center, angle, scale):
    """Check for opposing parallel edges across the center of a round lock."""
    ratio = frame.shape[1] / 640
    if ratio < 2:
        return 'unknown'
    origin = (center + .5) * ratio - .5
    matrix = cv.getRotationMatrix2D(tuple(origin), -angle, 3 / (ratio * scale))
    matrix[:, 2] += 80 - origin
    patch = gray(cv.warpAffine(frame, matrix, (160, 160)))
    circles = cv.HoughCircles(cv.GaussianBlur(patch, (5, 5), 1),
                               cv.HOUGH_GRADIENT, 1, 80, param1=80, param2=35,
                               minRadius=49, maxRadius=63)
    if circles is None or len(circles[0]) != 1:
        return 'unknown'
    cx, cy, radius = circles[0, 0]
    if np.hypot(cx - 80, cy - 80) > 15:
        return 'unknown'
    matches = []
    # Sample the central half of the diameter at small residual tilts.
    x = np.arange(-15, 16, dtype=np.float32)
    y = np.arange(-14, 15, dtype=np.float32)[:, None]
    for name, img, u, v in [('horizontal', patch, cx, cy),
                            ('vertical', patch.T, cy, cx)]:
        grad = cv.Sobel(img, cv.CV_32F, 0, 1, ksize=3, scale=1/8)
        for slope in (-.15, -.075, 0., .075, .15):
            samples = cv.remap(grad, np.broadcast_to(u + x, (len(y), len(x))),
                               v + y + slope * x, cv.INTER_LINEAR)
            # Require two parallel edges with opposite contrast polarity.
            positive = np.flatnonzero((samples > 10).mean(axis=1) >= .75)
            negative = np.flatnonzero((samples < -10).mean(axis=1) >= .75)
            if any(4 <= abs(i - j) <= 22 for i in positive for j in negative):
                matches.append(name)
                break
    return matches[0] if len(matches) == 1 else 'unknown'


class Tracker:
    def __init__(self):
        self.refs = [cv.imdecode(np.frombuffer(base64.b64decode(REFS[name]), np.uint8),0) for name in ('horizontal','vertical')]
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
        if np.hypot(x-48,y-48)>9: return out
        if fit < .8:
            if score >= .75 and fit >= .6:
                out['orientation'] = edge_orientation(frame, pos, a, s)
                out['method'] = 'edges'
            return out
        roi=patch[y-14:y+14,x-14:x+14]
        scores=[best(roi,r[20:44,20:44])[0] for r in self.refs]
        out['horizontal'],out['vertical']=map(lambda q:round(q,3),scores)
        if max(scores)>=.78 and abs(scores[0]-scores[1])>=.22:
            out['orientation']=('horizontal','vertical')[np.argmax(scores)]
        return out

def check_image(data):
    if not data:
        raise ValueError("空の画像です")
    frame=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
    if frame is None:
        raise ValueError("画像を読み込めません")
    h,w=frame.shape[:2]
    if w<640 or abs(w/h-16/9)>.03:
        raise ValueError("640×360以上の16:9の画像を指定してください")
    result=Tracker().detect(frame)
    status,label={
        "horizontal":("locked","施錠方向"),
        "vertical":("unlocked","解錠方向"),
        "unknown":("unknown","判定不能")
    }[result["orientation"]]
    return dict(status=status,label=label,**result)

def download_image(url, *, timeout=(5,20)):
    # 署名付きURLは記録しない。Markdown由来のエスケープを除去。
    url=url.strip().replace(r'\&','&').replace(r'\~','~').replace(r'\_','_')
    try:
        parsed=urlsplit(url)
        if parsed.scheme!='https' or not parsed.hostname or parsed.username is not None:
            raise ValueError()
    except ValueError:
        raise ValueError("HTTPSの画像URLを指定してください") from None
    with requests.get(url,stream=True,timeout=timeout,allow_redirects=False) as r:
        if r.status_code!=200:
            hint=" 署名の有効期限とURLを確認してください" if r.status_code==403 else ""
            raise ValueError(f"HTTP {r.status_code}"+hint)
        data=bytearray()
        for chunk in r.iter_content(65536):
            data.extend(chunk)
            if len(data)>12*1024*1024:
                raise ValueError("画像が12MiBを超えています")
    return data

def check_url(url):
    return check_image(download_image(url))

def main():
    parser=argparse.ArgumentParser(description="ソラカメの撮影時点のサムターン方向をJSONで表示")
    parser.add_argument("--file",help="保存済みの画像を使う場合のパス")
    args=parser.parse_args()
    try:
        if args.file:
            with open(args.file,"rb") as f:
                result=check_image(f.read())
        else:
            url=getpass.getpass("画像URL（非表示）: ") if sys.stdin.isatty() else sys.stdin.readline()
            result=check_url(url)
    except (requests.RequestException,cv.error,OSError,EOFError):
        result=dict(status="unknown",orientation="unknown",error="通信または画像の読み込みに失敗しました")
    except ValueError as e:
        result=dict(status="unknown",orientation="unknown",error=str(e))
    print(json.dumps(result,ensure_ascii=False))
    return 2 if 'error' in result else int(result['status']=='unknown')

# 非公開の基準画像（グレースケールPNG）
REFS = {
    'horizontal': (
        'iVBORw0KGgoAAAANSUhEUgAAAJAAAACACAAAAADB+7//AAAekElEQVR4AX3B6a9u933e58/9Xc+0pzMPnESRFE2K1C'
        'EpkpItyiJFUpIrDqIM2VacWLGdFg2KFikaIHGBFrDTougf0XdFHKDNiyZvgrRwBxhoXTu2ZceyRUqiRHESD88+wz57'
        'eoa1ft+7a61n77PPplVdl/7B85UtQGBER4CA4EDwUUnL3E4kPdMzHyUwYDqGpGM6BgTot14Y2AgQBtERIIzoqeKjEj'
        'CYn8b0zEcIMGA6hqRjOgYB+s0XK9MSICN6AiktkOUI0ZLFkiHBYH4ac8AcEUsG0zM2HdOxkNFvPj/AAtEyQmBAMgYh'
        'UEi0xJLpJclPZw6ZlriNAdMzyREjsL71/FC0BBgEGIMoAUJCoEqAWDK9JPnpzM9gzAFjOqZngX7ji8OKjsAsOW0wQo'
        'ggQkSAWDJLaW4jkkPmZ7A5YDAdc0h/74ujEEsyJom0E5xACEnDkCsJLG6T5jYiOWR+BpsDBtMxS0a//sKEjgAjpzF2'
        'sZ1pEULDYVXJqsRxaW4jklvMz5AcMpiOEcagX39xUiBAgEkbl3QWO4uFCFXj0SDCCtGyxFKa24jkFvMz2BwyGBAGY9'
        'C3nltpgACBE9tlUZwlXWwkQtV4NKoGQigABweS2wiTHDL/v4y5xRgQBmPQt744qSVl0EpsU0/TpWQxFhIMhqPRcFgp'
        'DBVCHEhuJ9u0zM9mMLfYHDAG/d0XJ7WASIJ0upS9dF1MswgvdnOwNmawtsZgMgnbAxBiKemZJWMOGXFIHDEdm54xBw'
        'wG9M0vr9RVApZxScrNDDf1fDG9sbOzoMR4tHHu5PjExmQ0jMwBBAeSJdNTYjqmIw6JI6Zj0zOmZXoG9M0vr9QCyyhL'
        'MVtN0uztv/vBbJCuYkjdDIbjk2fvPH9qEgpwxYFkySwZ0zI9cUjcxrSM6dl0TMeAvvnllVooAWfJ3GvqZrr14U+mdV'
        'WNBhcfOqnd3cWNLWaTBz55rhpWBYml5IBZMqZleuKQuJ0Bg+klPdMyoG9+adKEsYyzyfku9e6P39qbZ0w2HvjEvXee'
        'Ku9/OBuP5m+9MTv3/B0agsRScsAsGdMyPXFI3M6AwfSSnmkZ0K99abIYWAayNM2M+ftvv9VINB9/7d69HyxWVM/rM6'
        'dHo/e+86MTzz+gIcGB5IBZMqZleuKQOMZgwPSSngED+rUvjesKLKtkvdiff/DmT8hFs/box+4qTOP8YGurOrHmqzfK'
        '6h9Wr1yqQywlh8ySMS3TE4fEcca0TMemZzCgX3txUle0bJf5fPrWdzdj2gyG952frd1/puzfM9q6lmfW8+rlq/vN5v'
        'y37g0OJIfMkjEt0xOHxHHGtEzHpmcwoG98ZdwEwtj13uzyty8PptFMzo7XNfn4x7h5cbK9Gec2dt+/tjVb1Ffrf3zW'
        'iE5yyCwZ0zI9cUh8hE3HtIzpGQP65f9gBAg7vdjdev316XCvyvULgwnjCw+u3Ti9sntFd65tvr87W1yrfeP+3x7WdJ'
        'JbzJIxLdOSxSHxUUnPgMH0bEBf/+owsLDTO80b374+3G+GqxurMYjh+oPnd0+t7n2oi6P3rsyaxe7NSj/6Dz9NL7nF'
        'LBnTMi1ZHBIflfQMGEzPBvTaS8PKFnb65rU//15V9mN0agNVUY3v+hgn1vYvD0/w9ubc+7loBovhfzweAMkRs2RMy7'
        'TEEfFRNj2DAdMxBr320jCUwk5ffePbV9dms8GJlUhCsbr2qbXRZHF9srrz3jbTLPOawc0XnzeQHDFLNh3TEkfERxnT'
        'M6ZlOgbrtZeGoRR2+kf/7w8GmpXx6UEWDCdXL965unrjPZ/Pd3OfLHXDZF//eAQkR8ySTce0hMwB8VHG9IxpmY4Bvf'
        'bSMJTCTv/p/31txXPfWakptFZ0+p74hbuvvH75+o1BkybNuPz4P30IktuYnjEd0xIyB8RHGUzPpmNaBvTaS8NQCjvz'
        'D/54tubZ+r3TsiiilXrov/wc73z3vR9+Z6duHKhyfeUXv2GSQ6ZnWqZjWkKYJfFRBkwv6RkwoFdfGYZSmHrxr769Np'
        'jN7zilulmAczA98y8eroe//6M9zf96a1SMoq637vovRNIxPdMzx8kcEgQkhwyYXtIzYECvvDoMpbDmu//zD04wb+6e'
        'RC7qAU3j2bc++3PDs//8xgc3ubZXwlWaelb+q7WkY5ZMy3yUzCFBAMkB0zK9pGcwoJe/NgylcExv/v4HJ+b4roqEIX'
        'X9weOf+8tn/s69//pPbt643tSLUaZFya3/Zi3pmJ5ZMsfJHBIEkBwwLdNLegYDeum1YSiFY3r9f7yxPgvdQ81wOKRu'
        '3v7KjR9e+Cef+9/+5IN3t2enxtTFRcV7v3OWnumZA+YYmUOCoJUsmY7pJT1jQC98fX3cpHBMr//zrdVpcL+nm5vzlY'
        'fO7V1dGTb+udN/Mat3qmqyOqHYs2i2fuduNQLMklkyx8gcEgSdpGd6ppf0DFhf+MaJcZPCMb3+Lz9cWTR6pJntbzc7'
        '+9WJwWgwXueOhxdXrt0ooaRVynzxTy9EEWCWzJI5RuaQIOgkPdMzvaRnWvrCr2xUtnBMr//bNye5r8eaae2sd5vQaj'
        'S5etdz19+e7Uz3msw602uj3f/6dI4KYHrmgDlG5pAg6CUds2R6Sc+Anv2VdVkiY7r1f313mPt6rKkXJSdq5vtPPbi5'
        '/dTOlR/N95IybzLMfDj0745zdYGi0DFL5iNkDgmCpaRlDphe0jGgZ79xwkhkzvf+9K9msVh8kuJihfXeY7/10OrV1/'
        '/XzbuG+c7V2RAp3Ezv/08qZAkMpmf+NplDgmApaZkDppd0DOjZ187aEpn14nv/7sMhN+89XWcxkm7u/3ffovzBH6wM'
        'ufbtncV8UIXQe197JUqigKRnfiqZQ4LgQALmkOklLQN69mvnbURmWfzkT98c19snH6hLlhDk/oX/4YHL/8t8fbr5l+'
        '9n7isi5oPr/+iTmUYCA6ZjWuIYmUOC4FCCucX0EjCgL758wUYkTV554ztlujf8hG06w8XuPf/9/R988P7737lcdmex'
        'SLFfX/ynw6RnlsySOEbmkCA4lGBuMb0EDOiZXz5vSyQlb/74uzf2pvngcF5PMFGJ83duTFT2dzc3p3uxaCA/+M3PBw'
        'JMx/QMCHE7mUOC4JbEHDG9BAP67K+ewxJ28fTym2/t7c9X75/XY0mMJqNzH6tmo7qurr453XPdFG2f+UfrQsK2WDI9'
        'IW4nc0gQHElzG9NLDOipb56TJez0Yuud713b39fHB3ZUFcP1Uxcv3qw3hvtx8/tbuywWjTb/wZMgCduIlukl4YrbyR'
        'wSBEfS3MYspQE9+c3zIGFnTOcfvnnlyn5z8o7Yr2Ko0Yk77h5uNecn13P24VszT+t699JvBFYACQEGnBiQKnoWHRkQ'
        'LVd0ZA4Ubmd6aUBP/codBmGgmc8vv/ve9e04ecb1cDQenb3rQrme52On8da7NxaL7d0L/3AdLAIbseS0kcJBS2AskB'
        'E9AcFt0rREy3RMKwH9/CsfSw6UnM3evL55bS/XzpfxSCfP33t676rOMp1FffXd2Y0ra//wIhbIwoglp40UDnqyRU/0'
        'BAS3SwOiZTqmlYCe+cr9hQMlm9nWlZ0rV7Y5tT6Z6PzFu1Z3N6sz1WJLg2tvbV3W378PSzItIw44jUIcSIKWDKInWs'
        'GRNCBapmNaCejzX3qgsJQuJRf7V25+sDmNjZVTq2fuPFPtXa/ODMsVqptvvaNvXcAKbGTsoCdwEkKml0gcER1BcCQN'
        'omU6ppWAnvrqI3OWkjSLenZ1Z2tzs4zOXTh79xl2t9k4Nb26rR/++Iln17AyhGnZQU/gJIRMx7TEESNaQXBLGkTLdE'
        'wrAT328qVp0EsSss75zes3tq/PqvEnP3dic2tabWRe/sGN08/dE1gZBmMQMp2ANAowvTAgMLcRouKWNIiW6ZhWAnry'
        'qw/NI+gkCSUzm/ne9s7+dLH90CMbH8736w8vD+946t5BY6sqlg0YJNOJxEYtehZLMmBaoiVVHEkjWqZjWgnos19+sA'
        '4ggDSuLVfU8+1FNppOd5qVteHwwl0bdcwXq4ScYFrmUGSkUVgcJwNGLEkDjqQRLdMxrQT0mS8+6gxIWoY0JQoCop4P'
        'JzkcVpAyEKJlSHoWGHEgaGVAEnSSICEgA1BEcCSxANMxrQT01POXXAKSjknTcoagEhVLoiWOGDBL4m8zIJZkBCFFxZ'
        'HEAkzHdBL05Bcft+lkJCYxhzRifzgIgTlkjpglccQcET0Z0apUKbglsQDTMZ0EPfH845ilNLa55fr6iYbbBMeZn00g'
        'IyxkRFWp4kjSMR3TS/T4809glhJjm6W9P2s+fTEF4kBwnPnbzBGBLFoyQhqEgluSjumYXqJLL3xaxrQSG5tDm2dW5w'
        'TiUHCcWUp+ukBY9ISIKiI4YgOmY5ZSn3rx0zIYSIyNuZ2EBBYmwNzGLJkjZsmAhCxAFpERMVBwGwOmY5ZSj77wNAZM'
        'q+AWHQEGhBAgTCTHmJawSZZMRyyFaMkCBMSgqiQwBwyYTtIKQI9+4Zm0wJDYJiENBomgJQSyzE9jkpbpmJYQnQA5LQ'
        'tCgmo4CHHE5pA5oIef+8VigSGxSacxHbEUlkIYs2SWRCvpmVtE0JEhMR0RaDAaVLTMklkyPWPQw89+oVhgSGxnGnOM'
        'AgKE6BhjeuaQuY1YChJMRxCqxsOgZZZMz046gYweevYLaYEhcboYm5a4JVxJwiwZh7klI0HOqlSlKlWp7BAdC0qksj'
        'JBqBoMQ5hIZWRkpKsiy6ZngX7uuS8UBIa008XGgEAcCkJWQAaJjDlkZEeCMmxZMmFEK9IoHZiwIqpRVCKcSBkZJcgw'
        'aRlMKLEefPa5gsCQLjRuAQJxKBwZgaEqRBoi5chIOZxVIZxEShlJlVRkYAs5w3aVVCgG1bAScthE4qoQicNpCFsO6x'
        'PPPpcIDOnixpm0AsSRSDUhJFKA6QgEpmVuI4GSAEyrKAARw9GwUtAxPdNSOlIpBynd/9wXE4EhM0tmsRGC4BZlFFlB'
        'z2BAIFqmY26RxC1mSaDRZBQhkOmZXoLpGND9z7xIBiQ43WSWBIQAmY4gjEMSpmU6gqCVgOmIpQASglaCEQTEYDKMEG'
        'B6yQFziz7+mV+qMiDBzqaUTCMkwCBaQpCVOEYgwJCAAbEU9CQwJgmEiPFkEBLI9EzPJB2D0b1PfnWYAQl21tkUJ4QA'
        'iZ4cGXYEx4gDScuAWAp6IbAxICSq0XgQEsj0TM8kPQP6+OMvjTIgwc66NFkMIgCB6HiQykpgOsGSWEqWgiWBACFj05'
        'FQjMdVJWSzZHqJ6RnQ/ZdeGmVAAllK05RiCwkIegKkrAJMJ1gSB0RPLAlES2BMR4gYjwcSslkyvQTTMgm6/9JLowxI'
        'ILNp6iYNQoDoBa7AlcC0RNATIBCIjlgSQUvCtIxoScNxJSGbJdNLMB0DeuBTL40yIIHMpqmbYhDiiFDIVYBpiaAjEA'
        'ghRIBYEj2JYyLGlYRslkwvwbRMgj7xyMsjCxJwaZq6KbZEJ0zPQSgrVaQAhWgJBEJQgQCxJJZkIQ45qnFIyGbJ9BJM'
        'xwl6+MGXJhYk4NI0i6YYBEKUeSgIUBVZKcIgIkRHMkIEiJbEcQIFJC2jiHFIyGbJLCWYlgE9es+rqxYk4NI0i7rGCg'
        'EuXgTglVmMRilFVQkhsRQWIUsWRogDomOBAtJ0FDEOCdkcML0EDBjQpTte2bAgAZemWSxqLMV8UZf3p/uL8WgYZ8up'
        'tRNIA2kYBGl6ASFLdGQEomOWBMK0BESMQ0I2B8xSggEDevzcqycsSMClaeZ1bQd65/3NvZkGzXg0DM5ePHGxkoahKg'
        'aQhU4AgURHgMDcRtwiCFXDkJDNIdNLwGBAT5z8+kkLEshS1/Om8bz+ybU3Yr0ZnL/zZCiY70yGG4M7SkUVEZIbekFk'
        'CAECI44TYBAiQAwGISGbQ6aXtIwBPbH2jVMWJNh1M6/rssObfz0fcebBR1Zu7MwXTZOjytOr9z0pVAmE6QkUCBAdcY'
        'yEMQQBAg2qkJDNLaaTtIwBPTH51TMpSHCp63nT3Nz5wY9G5cSl+3Rtn3FdlzIqsBjsTh6+UAUYiZ4sEQjREwcEgkiM'
        'ESJAMBiEhGxuMb2kZQP69OjXzqQgwc2inm8123+2VY/ue3y0H6cHe/vTWV2GDWI01+LsYyNKUgUdGRGA6AiQWBI9Gy'
        'SClhgMQkI2R0wnaRmDPj3+xrkUJDCfTbfnl/+4ztWf/1iMTp/L/fd2r9T7pWIIzcBl+tCj0XhYiY5lAhAgQLRER/Rs'
        'kAjIQKoGIVm2uMV0kpbB6InVr19sBAnsTy978//U/plP333mwaoeX/3h3nbuLUqpBnIZmtn0sU+NS1TigACxJHqiJX'
        'rGlgQYhQaDEFah4hbTSToG9PjaaxeLIIHdD/b3/vDaSZ4Z3dRTn1yv3/iLajEr83pRDeUyytnAPHNvSKInYcSSOCCw'
        'AAO2CMCoClVVCJNU3GI6SceAHtv42sUiSODd/St/8ZORf3GyPS2Dez5xYXLj9fcos8W8qoIyzjpGs+rljcWK6AiBwL'
        'REzyAsDALSQtgQGmgwCFGiqOIW00k6BnRp9ZWPFUGhLD7c/Ys3F+Mn7rjSMLfG6w98fPjdt2fTaTOoFBkYee+hL+RI'
        'dIQQpmXRMmDEoWJjwAWqQcRoEqJEGUY2QQ6SKiBzVg1VDAZ0afTKA42g0Xz/8jt/nPW9L7672VSLAI2rO0/t/GhaFQ'
        'vkoDVvvn5nip4QYLAAk0Qi2TK42M60VZxQDYdaW1NQlFCJ0TSnu7vTxejkxrkShZYBPRYvP9QIGmY33/rLH2yMv6oP'
        'dqYJVoy3rntYxWkVSTQD0dp6/DmLJQGGDEgwtmxsikk70+kkXWA4HOnkKQVFK2W6s//B7OrNvdpqGFT33/eEs4ABPZ'
        'EvPVIHFPav/dW3d8pnP715vdycV1i+PN9dHQyH4zVHVakeKhGl+fU1bmMjAyazJG4VnDidthOcJoaj4eDkqdD+zuaH'
        'ezu7M0Y0wjlfLMqN/b//ggEDeqK89EhdQcbNN/+f96p4dfLhcPvavppqdnXXHg0n4+F6GQyGUcaZBl/70qMshUlj07'
        'JLJsXgbNLOTIuSJpQaDqvIRTPbne7u146Bc76w5plOo2r37n8iwIAu+aVPNgOQrvzJH+2P7nlxvuMb13ab8dbOTjNQ'
        'DAfDwVpOhivyBLuJuHrfV1iyybRNq7g0dhawEwtMJSNl7WZ/Nt2dzZMErMUeI1AkQgLPmv92BTCgS/7qI80A5Pf/4G'
        '9y8NzHF/Xuzeu702rzZmpAxLCqhqyN18iVkNxUe5NXWXKazGJapTY4EyKtqAJoZrPZoq7nO/PMxqqcbkFVoWooO8GY'
        'elr/7knAgC6Vlx/OAeAf/5t3Wf/VxazMbtzY3bu53aw0oIhBuFqfrJMroUoLl/IyS07cZDFLAQLZ9aKpF3VTz2fzeV'
        'NnJaddxSAUoYGVkUaATTHyNf7ZOmBAl+pXPtVUUPLNf3VtePdXy3xWbly7fmU6SylAUSm0Ol5TjoYKiWbxZZZsMAbB'
        'fFEyS71oFnWzqEvJbEpjUjEcDQe2WiZMKpQ2Rhg7UbOd/2wdMKBLi5efqAOa/P7/tDt55AtZ5tPt65ff2StVVFiqKi'
        'omo7VkWCmqUKkfNrfUTZNZkvm8TpPGzsSApaoaVoMhdilZpAggEodJg8AYL/bK720ABnRp/vKTi4Di7/2L2ejpz5Ys'
        's5tX3/3BnGogUBVVhEeDCQwqRcjG5m/JLFnTkiKqahBVQLoxoqGKEJYFQrbTtgSJYbqof28DMKBL85eeWgCO7/3+dP'
        'D5JzOb5sbm2683VANEDKoB8jBG0jBQNK4GNh3Rapp0cVKFohpUVVQhqzgLMjZSiAqXAkKWQVAMAtt4MSu/tw4Y0OPT'
        'L32uycjU2//yevXlT5nZztb8yp/tMGrCrEyC1oDIwWgoqRDDkk2apNSNq0EMJuPBoBooE6dJkBHYSYCN6RnMAduAsJ'
        '313srvDgEDemr/mS84ozRx5d++XX7pCTy9fsM7//4tDZrAa5PKJqwsMZ7UUm2pTjQaDavxyigiJMiSJUuCjUEIAcZA'
        'wfTMkTQYsNPNjY/9Di0Denr2xAuCptbNP/qb/c+/MNX82s3F4vKfzxxhVlcCY7lRXe3naLUaTUYbq5NhVJWzTmcWcJ'
        'Z0oSWDDEnLxjbGdAKDAQMJJkUaz3Ye+c8MGNBnZpdeGOC6yflf/fn1S7+8m2Vra8/+ow9yEGZlpUpMLjTaL9N7nqqt'
        '0XAjZtOSWbIpNpYtGxAinch2koFA4DQYZCBBDigyaTD27v7T/5EBA3p6/uiLI5rihd/64w/u/Ht7sTO/vufykzdqZe'
        'PVlcpuotRlXvOZ32i+e3U7xrlI0ulI5wBcUpaxhGxLYIfAkOA0PZmO3MpiIiSXkvnhb39pARjQk83DX5pkY811+Tvf'
        'K78+XJlfv7GXOfv+dp1zr6xUMI9Su9G5b1x/ez8JCcImKOkBlLToBCE7AWNLgGml6QkMuIWdQYKzsZr//IEaMKAnm5'
        '/7yjhrjaa+9t733/zKJ0a6vnmz2Nevzva3WFkNaxalZrpxcbgYjgaURBBVQKYDI0ggE0USEnZDTwiXFJ0EcyBL2mTO'
        'mog7fvGZKgADerL5xC9NvIjRrOxsv/OHj36lUN7fbLKubuSVd1lZDZhVTeu+EQybCCEFBHJaJJ0EPJCcxRAkBDYdl5'
        'RpmSPzeakZnzxx6sIdJ+9ZjbogMOhJ3/vVMelBU8relbf/5hsnnNubu4v0opnc/P61i2vea6q6nl+4a96oypAgIAQ2'
        'YDrGpiDJYBlbBqPIrAnZjYdu0ll5txqNV9fPnrtw4eR4jAppBz3rad/18pjExjd3bv716Ovbnm9t7zdNacrF8ofbd7'
        'PnmNfT+ydZBhCS6BlxwOBUYmGnFZJAtuQsmS5p5Nqoqk6cOXvu3JnT62qmo0q42BlCYLA+4wtfG0Mae3d3Ov8/vn7n'
        'TrPYvzZtmpI+7z/bXqdhvpg+aHKQlYT4CGOceK5h4AYrcNrhUgjbZT5vvH7y9Okz586fXx0JySUJpVsghOlYn/W51y'
        'aYNJ7PZnuv3/i7ZRGz97YXpXHm2voPP6RUEeuj2M5BM5AQH2GMkyAxA4k6G0OW4lzMYy02Tp65cPHMxonAkE5KVtUw'
        'mrQtWWCWrF/g/NdGxolVZvPZ/hvD166FPrgyzZnA1cb25o3JdL75wv7WQo4QsrhdUkKpUGogucnM0kx364j1jVOnz5'
        '3euL+SNZAjBUklC5MmkZDNIaPPxvmvTdI4MTmdLfZfP/v5hZs39kvJYpHrsRnvbW2+OvxuWhFIHJdkREUmdi6mNdPh'
        'eGXj9Lmzd0xWxyM5EVhmMMCQCQGZKBDYHDCgz3DutRWwSZzeqxf7b5x7dnf4weW6cUmny9p4/v0rVz7z9L/brQcSgc'
        'ztXNcRmaXc1GA8WT91/tzJkxuTUUlhERHIsmWQZBuMIkgwYA4Y0NOcfXVDGOPMLLNRvfemf76Ka5fntktp0qv55ntX'
        'T//2979XQoHCHOO9vdTw5Mb6udNnT66tUioXo4pCCBySHQiQMCCDANMxhwx62qdfO2WMcTqV6br68Ob4E9q8Xie5qI'
        'kSb71zZfbs4+/f2Nkbh5KQBdmUksT6qZOtEydHxhDYigQqA0JIgAVCgEXHyPRMRxiDfqGcevWUMMbgTLtE1NvzU5Pd'
        '3d1Z8WJWj068+b3NrB95YDQr+w2xnU7n5MTq+sbJU2c2qiqtNIowkRYySAZEIIFoieNMz4AAY9DnyqmXTwfG2ICLnV'
        'FVVb2fmbM9VZPh2e3X3xo+9r+/GSfWXVcrk40TGydOnBhxQjJpWwgIh0SC6MhAhZBYEseZnkXPGPS5curl04ExBgMu'
        'WXkxFJUaXMm5Uq7Up0/Mrv9kN3Xq9MZ4ZGHZKVWkERhQKMAgDKITCIklcZzpyCwZg37BG6+eqUiMDRhwWhByogAGrq'
        'ugWazIThljDEkVoUxQCBkCDOJIICSWxHEGAWbJYPTZwcprZ4LEGAwYcBIIkyFC4KAQScpgOkkoKtKyjEECoaCTQQKB'
        'kFgSx1j0zJLB6DPDydfPCZPYgGmZJYOkwOHQokqnDJieCCKxJYSwUqISYFoJBEJiSRwn0zEHDNZT4/EvnxMmwZFgg8'
        'ySUaAMRwz2ZWNaoiMsWrLoRAJSCCxaBoQQB0RPLJklc8CAHhuvvnanMCaFAdOTaQlEU8miQMq0AgPCRgixJFsiANET'
        'PYljxAFjbmdAnxyvvnqfMAbLYIMAccgZIKdIWiZoWZiWWBItQQACAaInjhNLBnM7A3p0PPqlTwpjsAzGCFkcclaOVJ'
        'Fs0xJLBsSSaAkIECBA9MRx4oA5xmB0aRwvPiGMwTLYIEAYEGAMwhibllgyiCXREhAgQLRETxwnDpjjDOixleqFx4Qx'
        'GLDBAsQhIyUyJmk5MEtiSRwIECA6oieOEwfMcQb+P2Emwu2evETRAAAAAElFTkSuQmCC'
    ),
    'vertical': (
        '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'
    ),
}
if __name__ == "__main__":
    sys.exit(main())
