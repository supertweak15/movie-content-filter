from __future__ import annotations
import argparse,json,time
from pathlib import Path
import cv2,torch
from ultralytics import YOLO

def main():
 p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('--model',type=Path,required=True);p.add_argument('--movie-offset',type=float,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--confidence',type=float,default=.10);p.add_argument('--frame-step',type=int,default=2);a=p.parse_args()
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 cap=cv2.VideoCapture(str(a.video));fps=cap.get(cv2.CAP_PROP_FPS);m=YOLO(str(a.model));d=[];f=0;t=time.time()
 while True:
  ok,img=cap.read()
  if not ok: break
  if f%a.frame_step==0:
   for r in m.predict(img,imgsz=640,conf=a.confidence,device=0,verbose=False,save=False,classes=[13]):
    if r.boxes is None: continue
    for box,conf in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.conf.cpu().tolist()):
     d.append({'frame_number':f,'clip_seconds':round(f/fps,3),'movie_seconds':round(a.movie_offset+f/fps,3),'source_class':'FEMALE_BREAST_EXPOSED','normalized_class':'NIPPLE_EXPOSED','confidence':round(float(conf),4),'box':[round(x) for x in box],'variants':['yolo26_fullframe'],'variant_count':1,'spatial_candidate':True,'detection_source':'yolo26_female_breast_exposed'})
  f+=1
 cap.release();payload={'fps':fps,'source_fps':fps,'detector':'yolo26_nsfw_v2','detections':d,'spatial_detection_count':len(d),'elapsed_seconds':round(time.time()-t,3)};a.output.write_text(json.dumps(payload,indent=2));print(f'YOLO26 breast detections: {len(d)}');print(f'Output: {a.output}')
if __name__=='__main__':main()
