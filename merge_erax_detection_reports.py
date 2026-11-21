from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Merge full-frame and cropped-screen EraX reports')
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--screen',type=Path,required=True)
    p.add_argument('--x-offset',type=int,required=True)
    p.add_argument('--y-offset',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    base=json.loads(a.baseline.read_text(encoding='utf-8'))
    screen=json.loads(a.screen.read_text(encoding='utf-8'))
    merged=[]
    for d in base.get('detections',[]):
        item=dict(d); item['detection_source']='full_frame'; merged.append(item)
    added=0
    for d in screen.get('detections',[]):
        item=dict(d)
        box=item.get('box')
        if isinstance(box,list) and len(box)==4:
            item['box']=[box[0]+a.x_offset,box[1]+a.y_offset,box[2]+a.x_offset,box[3]+a.y_offset]
        item['detection_source']='embedded_screen_roi'
        item['roi_offset']=[a.x_offset,a.y_offset]
        merged.append(item); added+=1
    merged.sort(key=lambda d:(float(d.get('movie_seconds',0)),str(d.get('normalized_class','')),-float(d.get('confidence',0))))
    payload=dict(base)
    payload['merge_sources']={
        'baseline':str(a.baseline),'screen_roi':str(a.screen),
        'screen_translation':[a.x_offset,a.y_offset],
        'baseline_detection_count':len(base.get('detections',[])),
        'screen_detection_count':added,
        'merged_detection_count':len(merged),
    }
    payload['detections']=merged
    payload['merged_detection_count']=len(merged)
    payload['spatial_detection_count']=sum(1 for d in merged if d.get('spatial_candidate') is True)
    payload['nipple_detection_count']=sum(1 for d in merged if d.get('normalized_class')=='NIPPLE_EXPOSED' and d.get('spatial_candidate') is True)
    a.output.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload['merge_sources'],indent=2))
    print(f"Spatial detections: {payload['spatial_detection_count']}")
    print(f"Nipple detections: {payload['nipple_detection_count']}")
    print(f"Output: {a.output}")
if __name__=='__main__': main()
