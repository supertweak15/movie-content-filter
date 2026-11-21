from __future__ import annotations
import argparse, json, time
from pathlib import Path
import cv2, torch
from ultralytics import YOLO

TARGETS={13:'FEMALE_BREAST_EXPOSED',17:'MALE_BREAST_EXPOSED'}

def main():
    ap=argparse.ArgumentParser(description='YOLO26 breast recall benchmark')
    ap.add_argument('video',type=Path); ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--movie-offset',type=float,default=0.0); ap.add_argument('--confidence',type=float,default=0.10)
    ap.add_argument('--resolution',type=int,default=640); ap.add_argument('--frame-step',type=int,default=2)
    ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    cap=cv2.VideoCapture(str(a.video)); fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    model=YOLO(str(a.model)); detections=[]; scanned=0; started=time.time(); frame=0
    while True:
        ok,img=cap.read()
        if not ok: break
        if frame % a.frame_step == 0:
            results=model.predict(img,imgsz=a.resolution,conf=a.confidence,device=0,verbose=False,save=False,classes=list(TARGETS))
            scanned += 1
            for r in results:
                if r.boxes is None: continue
                for box,conf,cls in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()):
                    cid=int(cls); label=TARGETS.get(cid)
                    if not label: continue
                    detections.append({'frame_number':frame,'clip_seconds':round(frame/fps,3),'movie_seconds':round(a.movie_offset+frame/fps,3),'class_id':cid,'normalized_class':label,'confidence':round(float(conf),4),'box':[round(v) for v in box],'spatial_candidate':True,'detector':'yolo26_nsfw_v2'})
        frame += 1
        if frame % 250 == 0: print(f'Frames {frame}/{total}; inference frames={scanned}; female breast hits={sum(d["class_id"]==13 for d in detections)}',flush=True)
    cap.release(); elapsed=time.time()-started
    payload={'video':str(a.video),'model':str(a.model),'fps':fps,'frame_step':a.frame_step,'resolution':a.resolution,'confidence_floor':a.confidence,'frames_total':frame,'inference_frames':scanned,'female_breast_exposed_count':sum(d['class_id']==13 for d in detections),'male_breast_exposed_count':sum(d['class_id']==17 for d in detections),'elapsed_seconds':round(elapsed,3),'effective_source_fps':round(frame/elapsed,2) if elapsed else 0,'detections':detections}
    a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in payload.items() if k!='detections'},indent=2)); print(f'Output: {a.output}')
if __name__=='__main__': main()
