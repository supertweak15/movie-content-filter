from __future__ import annotations
import argparse, json, time
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

SPATIAL={"NIPPLE_EXPOSED","MALE_GENITALIA_EXPOSED","FEMALE_GENITALIA_EXPOSED","ANUS_EXPOSED","BUTTOCKS_EXPOSED"}
MAP={"nipple":"NIPPLE_EXPOSED","breast":"NIPPLE_EXPOSED","penis":"MALE_GENITALIA_EXPOSED","vagina":"FEMALE_GENITALIA_EXPOSED","anus":"ANUS_EXPOSED","buttocks":"BUTTOCKS_EXPOSED","butt":"BUTTOCKS_EXPOSED"}

def enhance(im):
    den=cv2.fastNlMeansDenoisingColored(im,None,3,3,7,15)
    sharp=cv2.addWeighted(den,1.5,cv2.GaussianBlur(den,(0,0),1.0),-0.5,0)
    lab=cv2.cvtColor(sharp,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
    l=cv2.createCLAHE(2.0,(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge((l,a,b)),cv2.COLOR_LAB2BGR)

def expand(box,w,h,factor=2.0,min_size=256):
    x1,y1,x2,y2=map(float,box); cx=(x1+x2)/2; cy=(y1+y2)/2
    bw=max(x2-x1,min_size/factor)*factor; bh=max(y2-y1,min_size/factor)*factor
    size=max(bw,bh,min_size); x1=max(0,int(cx-size/2)); y1=max(0,int(cy-size/2)); x2=min(w,int(cx+size/2)); y2=min(h,int(cy+size/2))
    return [x1,y1,x2,y2]

def norm(name):
    n=name.lower()
    for k,v in MAP.items():
        if k in n:return v
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('video',type=Path); ap.add_argument('--baseline',type=Path,required=True); ap.add_argument('--model',type=Path,default=Path('models/erax_nsfw_yolo11m.pt'))
    ap.add_argument('--movie-offset',type=float,default=0); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--frame-step',type=int,default=8); ap.add_argument('--resolution',type=int,default=640); ap.add_argument('--confidence',type=float,default=.12)
    ap.add_argument('--track-seconds',type=float,default=3.0); ap.add_argument('--expand',type=float,default=2.0)
    a=ap.parse_args(); base=json.loads(a.baseline.read_text())
    cap=cv2.VideoCapture(str(a.video)); fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    model=YOLO(str(a.model)); names=model.names
    anchors=[]
    for d in base.get('detections',[]):
        if d.get('spatial_candidate') is True and d.get('normalized_class') in SPATIAL:
            anchors.append(d)
    by_frame={}
    for d in anchors: by_frame.setdefault(int(d['frame_number']),[]).append(d)
    active=[]; out=[]; passes=0; started=time.time(); frame=0; ttl=round(a.track_seconds*fps)
    while True:
        ok,img=cap.read()
        if not ok:break
        for d in by_frame.get(frame,[]):
            active.append({'box':d['box'],'last':frame,'class':d['normalized_class']})
        active=[x for x in active if frame-x['last']<=ttl]
        if frame%a.frame_step==0 and active and not by_frame.get(frame):
            # Deduplicate overlapping active ROIs, then infer only local crops.
            rois=[]
            for x in active:
                roi=expand(x['box'],w,h,a.expand)
                if not any(abs((r[0]+r[2])-(roi[0]+roi[2]))<80 and abs((r[1]+r[3])-(roi[1]+roi[3]))<80 for r in rois): rois.append(roi)
            for x1,y1,x2,y2 in rois:
                crop=enhance(img[y1:y2,x1:x2]); res=model.predict(crop,imgsz=a.resolution,conf=a.confidence,device=0,verbose=False,save=False); passes+=1
                for rr in res:
                    if rr.boxes is None:continue
                    for box,conf,cls in zip(rr.boxes.xyxy.cpu().tolist(),rr.boxes.conf.cpu().tolist(),rr.boxes.cls.cpu().tolist()):
                        label=norm(str(names[int(cls)]))
                        if label not in SPATIAL:continue
                        bx1,by1,bx2,by2=box; full=[round(bx1+x1),round(by1+y1),round(bx2+x1),round(by2+y1)]
                        out.append({'frame_number':frame,'clip_seconds':round(frame/fps,3),'movie_seconds':round(a.movie_offset+frame/fps,3),'normalized_class':label,'confidence':round(float(conf),4),'box':full,'variant':'roi_degraded_recovery','spatial_candidate':True})
                        active.append({'box':full,'last':frame,'class':label})
        frame+=1
        if frame%250==0: print(f'Frames {frame}/{total}; ROI passes={passes}; recovered={len(out)}',flush=True)
    cap.release(); payload={'video':str(a.video),'fps':fps,'frame_step':a.frame_step,'resolution':a.resolution,'track_seconds':a.track_seconds,'roi_passes':passes,'recovered_detection_count':len(out),'detections':out,'elapsed_seconds':round(time.time()-started,2)}
    a.output.write_text(json.dumps(payload,indent=2)); print(json.dumps({k:v for k,v in payload.items() if k!='detections'},indent=2))
if __name__=='__main__':main()
