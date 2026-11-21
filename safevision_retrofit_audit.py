from __future__ import annotations
import argparse, csv, json, shutil, subprocess
from pathlib import Path

SPATIAL={"NIPPLE_EXPOSED","MALE_GENITALIA_EXPOSED","FEMALE_GENITALIA_EXPOSED","ANUS_EXPOSED","BUTTOCKS_EXPOSED"}

def ts(sec: float)->str:
    ms=round(sec*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def run(cmd): subprocess.run(cmd,check=True)

def main():
    ap=argparse.ArgumentParser(description="Retrofit SafeVision audit artifacts from retained dense reports")
    ap.add_argument("--workdir",type=Path,required=True); ap.add_argument("--movie",type=Path,required=True)
    ap.add_argument("--movie-folder",type=Path,required=True); ap.add_argument("--report",type=Path)
    ap.add_argument("--gap",type=float,default=1.0); a=ap.parse_args()
    ffmpeg=shutil.which("ffmpeg");
    if not ffmpeg: raise RuntimeError("ffmpeg must be on PATH")
    hits=[]
    for f in sorted(a.workdir.glob("dense-*.json")):
        d=json.loads(f.read_text(encoding="utf-8"))
        for x in d.get("detections",[]):
            if x.get("spatial_candidate") is not True: continue
            label=str(x.get("normalized_class") or "")
            if label not in SPATIAL: continue
            stamp=x.get("movie_seconds"); conf=x.get("confidence")
            if not isinstance(stamp,(int,float)): continue
            hits.append((float(stamp),label,float(conf) if isinstance(conf,(int,float)) else None))
    hits.sort()
    groups=[]
    for stamp,label,conf in hits:
        if not groups or stamp-groups[-1]["end"]>a.gap:
            groups.append({"start":stamp,"end":stamp,"classes":{label},"conf":[] if conf is None else [conf]})
        else:
            g=groups[-1]; g["end"]=stamp; g["classes"].add(label)
            if conf is not None:g["conf"].append(conf)
    audit=a.movie_folder/"SafeVision Audit"; shots=a.movie_folder/"SafeVision Screenshots"
    audit.mkdir(parents=True,exist_ok=True); shots.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,g in enumerate(groups,1):
        midpoint=(g["start"]+g["end"])/2; stamp=ts(midpoint); name=stamp.replace(":","-")+".jpg"; out=shots/name
        # Screenshot from censored output; timestamp is represented by filename and CSV to avoid drawtext/font variability.
        run([ffmpeg,"-hide_banner","-loglevel","error","-y","-ss",f"{midpoint:.3f}","-i",str(a.movie),"-frames:v","1","-q:v","2",str(out)])
        c=g["conf"]; mn=min(c) if c else None; av=sum(c)/len(c) if c else None; mx=max(c) if c else None
        priority="UNKNOWN" if mx is None else ("HIGH" if mx<.25 else "MEDIUM" if mx<.50 else "LOW")
        rows.append({"Event":i,"Start":ts(g["start"]),"End":ts(g["end"]),"DurationSeconds":round(g["end"]-g["start"],3),"Classes":"; ".join(sorted(g["classes"])),"DetectionCount":len(c),"MinConfidence":"" if mn is None else round(mn,4),"AvgConfidence":"" if av is None else round(av,4),"MaxConfidence":"" if mx is None else round(mx,4),"ReviewPriority":priority,"Screenshot":name})
    fields=list(rows[0].keys()) if rows else ["Event","Start","End","DurationSeconds","Classes","DetectionCount","MinConfidence","AvgConfidence","MaxConfidence","ReviewPriority","Screenshot"]
    with (audit/"blur-audit.csv").open("w",newline="",encoding="utf-8-sig") as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); w.writerows(rows)
    if a.report and a.report.is_file(): shutil.copy2(a.report,audit/"processing-report.json")
    (audit/"audit-summary.json").write_text(json.dumps({"movie":str(a.movie),"blur_event_count":len(rows),"group_gap_seconds":a.gap,"source":"retained dense EraX reports; spatial_candidate=true"},indent=2),encoding="utf-8")
    print(f"Audit events: {len(rows)}"); print(f"Audit: {audit}"); print(f"Screenshots: {shots}")
if __name__=="__main__": main()
