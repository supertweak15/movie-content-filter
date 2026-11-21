from __future__ import annotations
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--erax',type=Path,required=True);p.add_argument('--yolo26',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args(); er=json.loads(a.erax.read_text()); y=json.loads(a.yolo26.read_text()); out=dict(er); det=[]
 for d in er.get('detections',[]):
  x=dict(d);x.setdefault('detection_source','erax');det.append(x)
 added=0
 for d in y.get('detections',[]):
  if d.get('normalized_class')!='FEMALE_BREAST_EXPOSED':continue
  # Renderer already supports NIPPLE_EXPOSED spatial tracks; use the full breast box as the SAM prompt.
  det.append({'frame_number':d['frame_number'],'clip_seconds':d['clip_seconds'],'movie_seconds':d['movie_seconds'],'source_class':'female_breast_exposed_yolo26','normalized_class':'NIPPLE_EXPOSED','confidence':d['confidence'],'box':d['box'],'variants':['yolo26_fullframe'],'variant_count':1,'spatial_candidate':True,'detection_source':'yolo26_female_breast_exposed'})
  added+=1
 det.sort(key=lambda x:(x.get('movie_seconds',0),x.get('normalized_class',''),-x.get('confidence',0)))
 out['detections']=det;out['merged_detection_count']=len(det);out['spatial_detection_count']=sum(d.get('spatial_candidate') is True for d in det);out['nipple_detection_count']=sum(d.get('normalized_class')=='NIPPLE_EXPOSED' and d.get('spatial_candidate') is True for d in det)
 out['supplemental_detector']={'name':'yolo26_nsfw_v2','female_breast_exposed_added':added,'source':str(a.yolo26)}
 a.output.write_text(json.dumps(out,indent=2))
 print(f'YOLO26 female-breast detections added: {added}');print(f'Merged detections: {len(det)}');print(f'Output: {a.output}')
if __name__=='__main__':main()
