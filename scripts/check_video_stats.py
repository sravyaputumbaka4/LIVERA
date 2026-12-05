import json, statistics
from common import VIDEO_DIR, RESULT_DIR, find_videos, write_json
from inspect_dehate import probe

def main():
    files = find_videos(); durations=[]; unreadable=[]
    for p in files:
        ok, d, _, err = probe(p)
        if ok and d is not None and d > 0: durations.append(d)
        else: unreadable.append({"file": p.name, "error": err})
    buckets = {"under_30_seconds": sum(x < 30 for x in durations),
               "30_seconds_to_2_minutes": sum(30 <= x < 120 for x in durations),
               "2_to_5_minutes": sum(120 <= x <= 300 for x in durations),
               "over_5_minutes": sum(x > 300 for x in durations)}
    summary = {"video_folder": str(VIDEO_DIR), "files_found": len(files), "valid_durations": len(durations),
               "unreadable_or_missing_duration": len(unreadable),
               "shortest_seconds": min(durations) if durations else None,
               "longest_seconds": max(durations) if durations else None,
               "average_seconds": round(statistics.mean(durations), 2) if durations else None,
               "median_seconds": round(statistics.median(durations), 2) if durations else None,
               "duration_buckets": buckets, "errors": unreadable}
    write_json(RESULT_DIR / "video_duration_statistics.json", summary)
    print(json.dumps(summary, indent=2))
if __name__ == "__main__": main()
