"""Conservative screen-space tracking. Track IDs are anonymous and local to shots."""
import gzip
import hashlib
import json
import math
import zlib
import time

import av
import cv2
import numpy as np
import onnxruntime as ort

MODEL = "5f2f05c6890f513a06e6c94154363b351c1eefde0c57b2c9b16c2d48557d5c77"
WIDE = "d8dfd6da078fb7d5e451bc0725e5bfeafc19059282c8d7662623470fd96cb24e"
HZ = 4


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Detector:
    def __init__(self, path):
        self.hash = digest(path)
        if self.hash not in (MODEL,WIDE):
            raise ValueError("model hash")
        cv2.setNumThreads(1)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.height = 384 if self.hash==WIDE else 640
        self.name = self.net.get_inputs()[0].name

    def __call__(self, frame):
        scale = min(640 / frame.width, self.height / frame.height)
        w,h = int(scale*frame.width), int(scale*frame.height)
        img = frame.reformat(width=w, height=h, format="bgr24").to_ndarray()
        data = np.full((self.height,640,3),114,np.float32)
        data[:h,:w] = img
        y = self.net.run(None,{self.name:data.transpose(2,0,1)[None]})[0][0]
        found = []
        for cls,threshold in ((0,.35),(32,.18)):
            # ortizeg basketball YOLOX-M: ball (0/1), player (3..7).
            # Exclude numbers, referees and rims. Network emits decoded xywh.
            scores = y[:,4]*(y[:,8:13] if cls==0 else y[:,5:7]).max(axis=1)
            keep = scores > threshold
            if not keep.any():
                continue
            centers = y[keep,:2]
            wh = y[keep,2:4]
            boxes = np.column_stack((centers-wh/2,wh))
            scores = scores[keep]
            for i in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, .45):
                x,b,bw,bh = boxes[int(i)]/[w,h,w,h]
                x1,y1,x2,y2 = max(0.,x),max(0.,b),min(1.,x+bw),min(1.,b+bh)
                if x1>=x2 or y1>=y2:
                    continue
                # Suppress tiny spectators, close-ups and implausible ball sizes.
                if cls==0 and not (.06<bh<.68 and bw<.36 and y2>.25):
                    continue
                if cls==32 and (bw>.12 or bh>.18):
                    continue
                found.append([cls,*[round(float(v),5) for v in (x1,y1,x2,y2,scores[int(i)])]])
        return found,cv2.resize(img,(32,18)).astype(np.float32)


class Linker:
    def __init__(self):
        self.prev = []
        self.thumb = None
        self.next_id = 0

    def link(self, detections, thumb):
        if self.thumb is not None and np.abs(self.thumb-thumb).mean()>40:
            self.prev = []
        self.thumb = thumb
        pairs = []
        for i,(cls,x,y,r,b,score) in enumerate(detections):
            for tid,c,u,v,a,d,_ in self.prev:
                if c != cls:
                    continue
                dist = math.hypot((x+r-u-a)/2,(y+b-v-d)/2)
                if dist < (.14 if cls else .09) and .5<(b-y)/(d-v)<2:
                    pairs.append((dist,i,tid))
        used,ids = set(),{}
        for _,i,tid in sorted(pairs):
            if i not in ids and tid not in used:
                ids[i]=tid
                used.add(tid)
        for i in range(len(detections)):
            if i not in ids:
                self.next_id += 1
                ids[i]=self.next_id
        self.prev = [[ids[i],*box] for i,box in enumerate(detections)]
        return self.prev


def recover(path, gid, sha):
    """Read only complete records from an interrupted, possibly unclosed gzip stream."""
    if not path.exists() or not path.stat().st_size:
        return []
    decoder=zlib.decompressobj(31)
    lines=decoder.decompress(path.read_bytes()).split(b'\n')[:-1]
    if not lines:
        return []
    h=json.loads(lines[0])
    if (h['game_id'],h['sha256'],h['model'],h['hz'])!=(gid,sha,MODEL,HZ):
        raise ValueError("unexpected checkpoint")
    rows=[]
    last=-.25
    for line in lines[1:]:
        t,boxes=json.loads(line)
        if not (0<=t and last<t<=last+1.1):
            raise ValueError("invalid checkpoint time")
        rows.append((t,boxes))
        last=t
    return rows


def extract(video, out, detector, gid, sha):
    linker = Linker()
    started = logged = time.monotonic()
    prior=recover(out,gid,sha)
    samples=len(prior)
    last=prior[-1][0] if prior else -1
    if prior:
        linker.next_id=max((box[0] for _,boxes in prior for box in boxes),default=0)
    print(gid,'resuming',samples,'samples through',last,flush=True)
    with av.open(str(video)) as container:
        stream=container.streams.video[0]
        stream.thread_count=1
        temp=out.with_suffix('.rebuilding')
        with gzip.open(temp,"wt",compresslevel=3) as dst:
            dst.write(json.dumps(dict(game_id=gid,sha256=sha,model=MODEL,hz=HZ,
                                      engine=detector.hash,resumed_samples=samples,
                                      schema="screen-v1",width=stream.width,height=stream.height))+"\n")
            for record in prior:
                dst.write(json.dumps(record,separators=(",",":"))+"\n")
            dst.flush()
            temp.replace(out)
            start=None
            due=0 if not prior else round(last*HZ+1)/HZ
            if last>3:
                start=next(container.decode(stream)).time
                container.seek(int((start+last-2)*av.time_base))
            for frame in container.decode(stream):
                if frame.is_corrupt or frame.time is None:
                    raise ValueError("corrupt or untimed frame")
                if start is None:
                    start=frame.time
                t=frame.time-start
                if t<due-1e-7:
                    continue
                due=(int((t+1e-7)*HZ)+1)/HZ
                record=[round(t,4),linker.link(*detector(frame))]
                dst.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
                samples += 1
                if samples%12==0:
                    dst.flush()
                now=time.monotonic()
                if samples-len(prior) in (1,12,48) or now-logged>600:
                    print(gid, "samples", samples, "video_seconds", round(t,2),
                          "elapsed", round(now-started), flush=True)
                    logged=now


def inspect(path,gid,sha,duration):
    last=-1
    frames=wide=people=balls=links=ball_links=0
    windows=set()
    ball_windows=set()
    prev=set()
    with gzip.open(path,"rt") as f:
        header=json.loads(next(f))
        if (header["game_id"],header["sha256"],header["model"],header["hz"])!=(gid,sha,MODEL,HZ):
            raise ValueError("provenance")
        for line in f:
            t,tracks=json.loads(line)
            if not (0<=t<=duration+2 and last<t and t-last<=1.1):
                raise ValueError("timestamp gap")
            last=t
            frames+=1
            ids=set()
            n=0
            for tid,c,x,y,r,b,p in tracks:
                if not (tid>0 and tid not in ids and c in (0,32) and
                        0<=x<r<=1 and 0<=y<b<=1 and 0<p<=1):
                    raise ValueError("invalid track")
                ids.add(tid)
                n+=c==0
                balls+=c==32
                if tid in prev:
                    links+=c==0
                    ball_links+=c==32
                    if c==32:
                        ball_windows.add(min(3,int(4*t/duration)))
            people+=n
            prev=ids
            if 6<=n<=15:
                wide+=1
                windows.add(min(3,int(4*t/duration)))
    if abs(duration-last)>2 or frames<duration*HZ*.97:
        raise ValueError("incomplete timeline")
    return dict(frames=frames,people=people,balls=balls,links=links,ball_links=ball_links,
                wide=wide,windows=len(windows),ball_windows=len(ball_windows),seconds=last)
