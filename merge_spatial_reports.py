from __future__ import annotations
import argparse,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--erax',type=Path,required=True);p.add_argument('--yolo26',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();e=json.loads(a.erax.read_text());y=json.loads(a.yolo26.read_text());x=dict(e);d=[]
 for z in e.get('detections',[]):q=dict(z);q.setdefault('detection_source','erax');d.append(q)
 d.extend(y.get('detections',[]));d.sort(key=lambda z:(float(z.get('movie_seconds',0)),str(z.get('normalized_class','')),-float(z.get('confidence',0))))
 x['detections']=d;x['spatial_detection_count']=sum(z.get('spatial_candidate') is True for z in d);x['supplemental_detectors']={'yolo26_female_breast_exposed':len(y.get('detections',[]))};a.output.write_text(json.dumps(x,indent=2));print(f'Merged spatial detections: {x["spatial_detection_count"]}')
if __name__=='__main__':main()
