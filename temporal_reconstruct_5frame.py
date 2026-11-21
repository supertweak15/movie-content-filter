from __future__ import annotations
import argparse, collections, subprocess, tempfile
from pathlib import Path
import cv2, numpy as np

def flow_to_center(neighbor, center):
    ng=cv2.cvtColor(neighbor,cv2.COLOR_BGR2GRAY); cg=cv2.cvtColor(center,cv2.COLOR_BGR2GRAY)
    f=cv2.calcOpticalFlowFarneback(ng,cg,None,0.5,3,15,3,5,1.2,0)
    h,w=cg.shape; gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    return cv2.remap(neighbor,gx+f[...,0],gy+f[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('video',type=Path); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    cap=cv2.VideoCapture(str(a.video)); fps=cap.get(cv2.CAP_PROP_FPS); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames=[]
    while True:
        ok,f=cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    with tempfile.TemporaryDirectory(prefix='temporal5-') as td:
        avi=Path(td)/'recon.avi'; writer=cv2.VideoWriter(str(avi),cv2.VideoWriter_fourcc(*'MJPG'),fps,(w,h))
        for i,center in enumerate(frames):
            aligned=[center]
            for j in (i-2,i-1,i+1,i+2):
                if 0<=j<len(frames): aligned.append(flow_to_center(frames[j],center))
            # Median is robust to screen/compression noise and minor misalignment.
            stack=np.stack(aligned,axis=0)
            recon=np.median(stack,axis=0).astype(np.uint8)
            writer.write(recon)
            if (i+1)%25==0 or i+1==len(frames): print(f'Reconstructed {i+1}/{len(frames)}',flush=True)
        writer.release()
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(avi),'-c:v','hevc_nvenc','-preset','p6','-cq','18','-pix_fmt','yuv420p',str(a.output)],check=True)
    print(f'Output: {a.output}')
if __name__=='__main__': main()
