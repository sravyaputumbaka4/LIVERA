import json, subprocess
from common import AUDIO_DIR, RESULT_DIR, find_videos, write_json

def has_audio(path):
    cmd=["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=codec_type","-of","csv=p=0",str(path)]
    p=subprocess.run(cmd,capture_output=True,text=True)
    return p.returncode==0 and bool(p.stdout.strip())

def main():
    files=find_videos(); extracted=[]; skipped=[]; failures=[]
    print("Audio output folder:",AUDIO_DIR)
    for i,video in enumerate(files,1):
        out=AUDIO_DIR/f"{video.stem}.wav"
        try:
            if not has_audio(video):
                skipped.append(video.name); continue
            cmd=["ffmpeg","-y","-v","error","-i",str(video),"-vn","-ac","1","-ar","16000","-c:a","pcm_s16le",str(out)]
            subprocess.run(cmd,capture_output=True,text=True,check=True)
            if out.exists() and out.stat().st_size>44: extracted.append(out.name)
            else: failures.append({"file":video.name,"error":"Output WAV missing or empty"})
        except Exception as e:
            failures.append({"file":video.name,"error":str(e)})
        if i%50==0 or i==len(files): print(f"Processed {i}/{len(files)}")
    summary={"videos_found":len(files),"audio_extracted":len(extracted),"without_audio":len(skipped),
             "failures":failures,"audio_output_folder":str(AUDIO_DIR)}
    write_json(RESULT_DIR/"audio_extraction_summary.json",summary)
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
