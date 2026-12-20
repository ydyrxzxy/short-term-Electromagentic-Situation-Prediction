from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,json
ROOT=Path('/Volumes/T7 Shield/随州电磁态势实验数据')
OUT=Path(__file__).resolve().parent
(OUT/'视频帧').mkdir(exist_ok=True)

def scan(pair):
    index,path=pair
    cap=cv2.VideoCapture(str(path))
    total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    selected=[]
    # 每30秒和末帧检查录屏界面。记录采样范围，避免声称逐帧阅读。
    for number,frame in enumerate(list(range(0,total,max(1,int(30*fps))))+[total-1]):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
        ok,image=cap.read()
        if not ok:continue
        target=OUT/'视频帧'/f'{index:02}_{number:04}.jpg'
        cv2.imwrite(str(target),image,[cv2.IMWRITE_JPEG_QUALITY,90])
        selected.append({'file':str(target),'source':str(path),'seconds':frame/fps})
    cap.release()
    print(path.name,len(selected),flush=True)
    return {'path':str(path),'duration_seconds':total/fps,'frames':selected}
with ThreadPoolExecutor(max_workers=2) as pool:
    result=list(pool.map(scan,enumerate(sorted(ROOT.rglob('*.mp4')))))
(OUT/'video_frames.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
(OUT/'video_ocr_list.txt').write_text('\n'.join(f['file'] for r in result for f in r['frames']))
