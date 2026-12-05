import json, subprocess
from pathlib import Path
from common import VIDEO_DIR, FRAME_DIR, RESULT_DIR, find_videos, write_json

try:
    import cv2
except ImportError:
    cv2 = None

def main():
    files=find_videos(); frame_count=0; readable=0; no_frames=[]; errors=[]
    if cv2 is None:
        raise SystemExit("OpenCV missing. Run: pip install opencv-python")
    for idx, video in enumerate(files, 1):
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened():
            errors.append({"file":video.name,"error":"OpenCV could not open video"}); cap.release(); continue
        readable += 1
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out_dir=FRAME_DIR / video.stem; out_dir.mkdir(parents=True, exist_ok=True)
        saved=0
        if total > 0:
            for label, frac in (("25",0.25),("50",0.50),("75",0.75)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(total-1, int(total*frac)))
                ok, frame=cap.read()
                if ok:
                    out=out_dir / f"{video.stem}_{label}.jpg"
                    if cv2.imwrite(str(out), frame): saved += 1
        cap.release(); frame_count += saved
        if saved == 0: no_frames.append(video.name)
        if idx % 50 == 0 or idx == len(files): print(f"Processed {idx}/{len(files)} videos")
    summary={"video_folder":str(VIDEO_DIR),"videos_found":len(files),"videos_opened":readable,
             "frames_saved":frame_count,"videos_without_saved_frames":no_frames,"errors":errors,
             "frame_output_folder":str(FRAME_DIR)}
    write_json(RESULT_DIR/"media_preparation_summary.json",summary)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
