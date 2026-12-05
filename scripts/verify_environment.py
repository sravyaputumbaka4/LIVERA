import sys, shutil, json
from pathlib import Path
from common import PROJECT_ROOT, VIDEO_DIR, AUDIO_DIR, FRAME_DIR, RESULT_DIR
checks={"python_version":sys.version.split()[0],"ffmpeg":shutil.which("ffmpeg"),"ffprobe":shutil.which("ffprobe"),
        "project_root":str(PROJECT_ROOT),"video_folder_exists":VIDEO_DIR.exists(),
        "video_files":sum(1 for p in VIDEO_DIR.rglob('*') if p.is_file() and p.suffix.lower() in {'.mp4','.mov','.mkv','.avi','.webm'}) if VIDEO_DIR.exists() else 0,
        "audio_folder":str(AUDIO_DIR),"audio_wav_files":len(list(AUDIO_DIR.glob('*.wav'))),
        "frame_folder":str(FRAME_DIR),"frame_files":len(list(FRAME_DIR.rglob('*.jpg')))}
try:
 import cv2; checks["opencv_version"]=cv2.__version__
except Exception as e: checks["opencv_error"]=str(e)
print(json.dumps(checks,indent=2))
