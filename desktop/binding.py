"""Split multi-part image questions and locate the pictures from their pixels."""
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image


SIDE_WORD = r"(?:左(?:侧|边|方)?|右(?:侧|边|方)?|上(?:侧|方|边)?|下(?:侧|方|边)?)"
PHOTO_WORD = r"(?:照片|面板|子图|图片|图像|图)"
SIDE_PHOTO = re.compile(rf"(?:{SIDE_WORD}的?{PHOTO_WORD}|{PHOTO_WORD}的?[左右上下](?:侧|边|方)|[左右上下](?:侧|边|方)的?(?:标本|标签|实物|植物))")
PART_MARK = re.compile(r"(?:^|(?<=[\n。！？?!；;]))\s*(?:[-*]\s*)?(?:子题|任务|问题|字段|题)?\s*[（(【\[]?([A-Da-d1-4一二三四])\s*[）)】\].．、:：]\s*",re.M)
OUTPUT = re.compile(r"(?:只(?:需)?输出|仅(?:需)?输出|请以\s*JSON|输出格式|作答格式|答案格式|字段类型示意|(?:请)?(?:以|用)\s*JSON.{0,8}(?:回答|作答|输出))",re.I)
CLAUSE_CUT = re.compile(r"[，,、；;。！？?!\n]+|(?:并且|同时|另外|然后|以及|并|再|也|还|和)(?=(?:请|辨认|识别|判断|找出|标出|转录|抄录|框出|画框|定位|检测|写出|读出|记录|说明|描述))")
SAME = re.compile(r"同(?:一|1)(?:张|幅|个)?(?:实物)?(?:照片|图片|图像|图|标本)|(?:都|均)(?:指|针对|对应|基于|在)(?:这|该)?(?:一张|同一张|整张|全幅|整幅)")
NAMES = ((r"转录|抄录|药名.{0,4}剂量|剂量|标签","ocr"),(r"穴位|头模","point"),
         (r"舌象|舌体|舌面|舌头|齿痕","tongue"),(r"画框|框出|标框|包围框|定位每|检测|逐枚.{0,4}(位置|定位|标注)","boxes"),
         (r"植物|原植物|植株|物种","plant"),(r"果实|种子","fruit"),(r"药材|药名|饮片","herb"))


def _domain_words(text):
    return {name for pattern,name in NAMES if re.search(pattern,text)}


def _listed_fields(mark,remaining):
    # "A、B 两个字段" is a reference to a list. "A、标注叶片" opens a question.
    if not mark.rstrip().endswith("、"):
        return False
    return bool(re.match(r"\s*[A-Da-d1-4一二三四](?:\s*[,，、/和与及]|\s*(?:[均都各两三四项栏组题部分指为是由]|共同|分别|同属|对应|代表))",remaining))


def _output_intent(clause):
    # An object name in a localisation request does not make localisation a naming task.
    # The first matched output contract is more informative than its object vocabulary.
    return next((name for pattern,name in NAMES if re.search(pattern,clause)), None)


def _side(text):
    match=SIDE_PHOTO.search(text)
    if match:
        for word,direction in zip("左右上下",("left","right","top","bottom")):
            if word in match.group():
                return direction


def _key(mark):
    if mark in "一二三四":
        return "ABCD"["一二三四".index(mark)]
    return "ABCD"[int(mark)-1] if mark.isdigit() else mark.upper()


def _tasks(question):
    # Preserve the actual question strings. Normalisation is used for locating numbered clauses.
    text=unicodedata.normalize("NFKC",question).replace("\r\n","\n")
    # Formatting instructions may come before, after or between the actual tasks.
    spans=re.split(r"(?<=[。！？?!])|\n",text)
    content="\n".join(s[:m.start()] if (m:=OUTPUT.search(s)) else s for s in spans).strip()
    content=re.sub(r"\n+", "\n",content)
    marks=[m for m in PART_MARK.finditer(content) if not _listed_fields(m.group(),content[m.end():])]
    if 2<=len(marks)<=4 and len({_key(m[1]) for m in marks})==len(marks):
        tasks=[(_key(m[1]),content[m.end():marks[i+1].start() if i+1<len(marks) else len(content)].strip())
               for i,m in enumerate(marks)]
        if all(t for _,t in tasks):
            return tasks,content[:marks[0].start()]
    # Two explicit directional clauses need no special task vocabulary.
    sides=list(SIDE_PHOTO.finditer(content))
    if len(sides)==2 and _side(sides[0].group())!=_side(sides[1].group()):
        # A direction is an anchor *inside* a clause, not necessarily its beginning:
        # "识别左图的花，并抄录右图的标签" binds 抄录 to the second picture.
        cuts=list(CLAUSE_CUT.finditer(content,sides[0].end(),sides[1].start()))
        if cuts:
            cut=cuts[-1]
            intro=list(re.finditer(r"[。！？?!\n]+",content[:sides[0].start()]))
            start=intro[-1].end() if intro else 0
            chunks=[content[start:cut.start()].strip(),content[cut.end():].strip()]
            if all(_domain_words(c) or re.search("什么|哪个|哪种|为何|怎样|标出|辨认",c) for c in chunks):
                return list(zip("AB",chunks)),content[:start]
    # A request to identify a photo and explain that same identification is not two visual tasks.
    clauses=re.split(r"(?:[，,；;。？?！!\n]\s*(?:并(?:且)?|同时|另外|然后|再|也请)\s*|[；;？?！!。]\s*(?=请|再|还|辨认|识别|标出|转录|抄录|定位|检测)|(?:并且|同时|然后|另外|并)(?=请|辨认|识别|标出|转录|抄录|框出|画框|定位|检测))",content)
    clauses=[c.strip(" ，,；;") for c in clauses if c.strip(" ，,；;")]
    leading=""
    if len(clauses)>2 and not _domain_words(clauses[0]) and re.search(r"照片|图片|图像|图中|下图|标本",clauses[0]):
        leading=clauses.pop(0)
    if 2<=len(clauses)<=4:
        intents=[_output_intent(c) for c in clauses]
        if all(intents) and len(set(intents))==len(intents):
            return list(zip("ABCD",clauses)),leading
    return None,""


def _runs(mask):
    boundaries=np.flatnonzero(np.diff(np.pad(mask.astype(np.int8),(1,1))))
    return zip(boundaries[::2],boundaries[1::2])


def _divide(pixels):
    """Find the strongest interior gutter or picture-to-picture discontinuity along x."""
    h,w=pixels.shape[:2]
    if min(w,h)<32:
        return None
    # Sample full-height scan lines. An empty gutter is consistent over nearly every sampled pixel.
    scan=pixels[::max(h//180,1)].astype(np.int16)
    median=np.median(scan,axis=0)
    deviation=np.max(abs(scan-median),axis=2)
    flat=(deviation<7).mean(axis=0)>.955
    choices=[]
    for start,end in _runs(flat):
        mid=(start+end)/2
        if not (.18*w<mid<.82*w and start>0 and end<w and end-start<=.27*w):
            continue
        # Randomly uniform single scan lines are weak evidence for a physical gutter.
        balance=1-1.4*abs(mid/w-.5)
        score=balance*(.74+min((end-start)/max(w*.012,1),1)*.24)
        choices.append((score,int(mid),"gutter"))
    delta=np.max(abs(np.diff(scan,axis=1)),axis=2)
    step=np.quantile(delta,.25,axis=0)
    lo,hi=round(w*.18),round(w*.82)
    for x in np.argsort(step[lo:hi])[-4:]+lo:
        val=step[x]
        window=step[max(x-16,0):min(x+17,len(step))]
        if val>=18 and val>3*np.median(window)+9:
            balance=1-1.4*abs((x+1)/w-.5)
            score=balance*(.76+.18*min(val/80,1))
            choices.append((score,int(x+1),"seam"))
    return max(choices) if choices else None


def _contours(pixels):
    """Propose content rectangles and decor such as title bars, without consulting labels."""
    arr=pixels.astype(np.int16)
    dx=np.max(abs(np.diff(arr,axis=1)),axis=2)
    dy=np.max(abs(np.diff(arr,axis=0)),axis=2)
    edges=np.zeros(arr.shape[:2],np.uint8)
    edges[:,1:]|=(dx>8).astype(np.uint8)
    edges[1:,:]|=(dy>8).astype(np.uint8)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    h,w=edges.shape
    boxes=set()
    for contour in contours:
        x,y,ww,hh=cv2.boundingRect(contour)
        if ww>=w*.20 and hh>=max(3,h*.012):
            boxes.add((x,y,x+ww,y+hh))
    return boxes,edges


def _title_bottom(tile,boxes):
    h,w=tile.shape[:2]
    bars=[]
    for x,y,r,b in boxes:
        ww,hh=r-x,b-y
        if not(ww>=.63*w and max(4,.019*h)<=hh<=.14*h and y<.20*h):
            continue
        sample=tile[y+max(1,hh//5):b-max(1,hh//5),x+ww//12:r-ww//12:3].astype(np.int16)
        if sample.size==0:
            continue
        color=np.median(sample.reshape(-1,3),axis=0)
        if (np.max(abs(sample-color),axis=2)<9).mean()>.87:
            bars.append(b)
    return min(max(bars),int(h*.34)) if bars else 0


def _long_side(edges,coord,begin,end,vertical):
    arr=edges.T if vertical else edges
    begin,end=round(begin+.04*(end-begin)),round(end-.04*(end-begin))
    band=arr[max(0,coord-2):min(len(arr),coord+3),begin:end]
    return float(band.max(axis=0).mean()) if band.size else 0.


def _rectangles_on_backing(tile):
    """Find an entire photograph when some edges vary too gradually for contours."""
    h,w=tile.shape[:2]
    if min(h,w)<32:
        return set()
    perimeter=np.concatenate((tile[0],tile[-1],tile[:,0],tile[:,-1])).astype(np.int16)
    backing=np.median(perimeter,axis=0).astype(np.int16)
    perimeter_error=np.max(abs(perimeter-backing),axis=1)
    noise=float(np.quantile(perimeter_error,.80))
    if noise>5:
        return set()
    difference=np.max(abs(tile.astype(np.int16)-backing),axis=2)
    mask=(difference>noise+2).astype(np.uint8)
    count,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    rectangles=set()
    for x,y,width,height,pixels in stats[1:count]:
        if width<.25*w or height<.21*h or pixels<.12*w*h:
            continue
        if x<=0 or y<=0 or x+width>=w or y+height>=h:
            continue
        if pixels/(int(width)*height)<.92:
            continue
        rectangles.add(tuple(map(int,(x,y,x+width,y+height))))
    return rectangles


def _picture(tile, peer):
    """Prefer a closed rectangular photograph below a shared caption over internal object boxes."""
    h,w=tile.shape[:2]
    boxes,edges=_contours(tile)
    top=_title_bottom(tile,boxes)
    # Prefer the edge-derived convention if it already describes the full perimeter.
    backing_boxes={r for r in _rectangles_on_backing(tile) if not any(
        max(abs(a-b) for a,b in zip(r,c))<=2 for c in boxes)}
    candidates=[]
    for x,y,r,b in boxes|backing_boxes:
        ww,hh=r-x,b-y
        if y+2<top or ww<.25*w or hh<.21*h or ww*hh<.12*w*h:
            continue
        coverage=[_long_side(edges,x,y,b,True),_long_side(edges,r-1,y,b,True),
                  _long_side(edges,y,x,r,False),_long_side(edges,b-1,x,r,False)]
        if min(coverage)<.68 and (x,y,r,b) not in backing_boxes:
            continue
        # Panels may have a thin outline and an inner photo. Look for common margin colour
        # immediately outside the four corners to avoid extracting an object inside a photo.
        corners=[tile[min(max(cy,0),h-1),min(max(cx,0),w-1)] for cy,cx in ((y-3,x-3),(y-3,r+2),(b+2,x-3),(b+2,r+2))]
        cs=np.asarray(corners,float)
        if (np.max(abs(cs-np.median(cs,axis=0)),axis=1)<21).sum()<3:
            continue
        center_distance=abs((x+r)/w/2-.5)+abs((y+b)/2/(h-top)-(.5+top/(h-top)))
        score=ww*hh/(w*h)*(.87+.13*np.mean(coverage))/(1+.16*center_distance)
        candidates.append((score,(x,y,r,b)))
    if candidates:
        # Ignore an enclosing cardstock frame when it merely surrounds a photograph
        # with an essentially uniform mat. Compare all four actual surrounding strips.
        material=[]
        # A specimen on a clean studio background can look exactly like a framed
        # photograph viewed in isolation. A shared mounting colour in the other
        # tile is independent evidence that the surrounding border is a real mat.
        peer_sample=peer[::max(peer.shape[0]//64,1),::max(peer.shape[1]//64,1)].astype(np.int16)
        peer_colours={}
        for score,(x,y,r,b) in candidates:
            framed=False
            for _,(xx,yy,rr,bb) in candidates:
                if not (xx>=x-1 and yy>=y-1 and rr<=r+1 and bb<=b+1):
                    continue
                area_ratio=(rr-xx)*(bb-yy)/((r-x)*(b-y))
                if not .24<area_ratio<.95:
                    continue
                band=[]
                for side in (tile[y+2:max(y+2,yy-2):3,x+3:r-3:3],
                             tile[bb+2:b-2:3,x+3:r-3:3],
                             tile[yy+2:bb-2:3,x+2:max(x+2,xx-2):3],
                             tile[yy+2:bb-2:3,rr+2:r-2:3]):
                    if side.size:
                        band.append(side.reshape(-1,3))
                if not band:
                    continue
                samples=np.concatenate(band).astype(np.int16)
                colour=np.median(samples,axis=0).astype(np.int16)
                if (np.max(abs(samples-colour),axis=1)<9).mean()<=.94:
                    continue
                key=tuple(colour)
                if key not in peer_colours:
                    peer_colours[key]=(np.max(abs(peer_sample-colour),axis=2)<9).mean()>=.015
                if peer_colours[key]:
                    framed=True
                    break
            if not framed:
                material.append((score,(x,y,r,b)))
        return max(material or candidates)[1],True
    return (0,top,w,h),False


def _layout(image,n=2,axis=None):
    if n!=2:
        return [],None
    raw=np.asarray(image.convert("RGB"))
    H,W=raw.shape[:2]
    scale=min(1.,1600/max(H,W))
    arr=cv2.resize(raw,(max(1,round(W*scale)),max(1,round(H*scale))),interpolation=cv2.INTER_AREA) if scale<1 else raw
    h,w=arr.shape[:2]
    possibilities=[]
    for direction in ((axis,) if axis else ("horizontal","vertical")):
        horizontal=direction=="horizontal"
        candidate=_divide(arr if horizontal else arr.transpose(1,0,2))
        if candidate is None:
            continue
        quality,cut,_=candidate
        cells=[(0,0,cut,h),(cut,0,w,h)] if horizontal else [(0,0,w,cut),(0,cut,w,h)]
        boxes=[]
        found=0
        tiles=[arr[y:b,x:r] for x,y,r,b in cells]
        for i,(x,y,r,b) in enumerate(cells):
            rect,confirmed=_picture(tiles[i],tiles[1-i])
            a,t,c,d=rect
            boxes.append((round((x+a)*W/w),round((y+t)*H/h),round((x+c)*W/w),round((y+d)*H/h)))
            found+=confirmed
        aspect=min(1.,(w/h if horizontal else h/w)/1.5)
        quality+=.21*found+.11*aspect
        possibilities.append((quality,boxes,direction))
    if not possibilities:
        return [],None
    possibilities.sort(reverse=True)
    if len(possibilities)>1 and possibilities[0][0]-possibilities[1][0]<.055:
        return [],None
    _,boxes,direction=possibilities[0]
    return boxes,direction


def find_regions(image,n=2,axis=None):
    """Return image content xyxy boxes in reading order, empty when no reliable layout is found."""
    if axis not in (None,"horizontal","vertical"):
        raise ValueError("axis should be horizontal or vertical")
    return _layout(image,n,axis)[0]


def _directions(tasks,preamble):
    directions={}
    for key,task in tasks:
        own=_side(task)
        if own:
            directions[key]=own
            continue
        # Match binding statements within a single phrase; never cross a comma to the other panel.
        for clause in re.split(r"[。，,；;\n]",preamble):
            side=_side(clause)
            if side and re.search(rf"(?<![A-Z0-9]){key}(?![A-Z0-9])",clause,re.I):
                directions[key]=side
    return directions


def plan(image:Image.Image,question:str):
    """Build an input-only multi-question plan, or None for the ordinary single-question path."""
    tasks,preamble=_tasks(question)
    if not tasks:
        return None
    whole=(0,0,*image.size)
    directions=_directions(tasks,preamble)
    sides=set(directions.values())
    axis="horizontal" if sides and sides<={"left","right"} else "vertical" if sides and sides<={"top","bottom"} else None
    same=bool(SAME.search(question))
    regions,_=([],None) if same and not sides else _layout(image,len(tasks),axis)
    result=[]
    for key,question_text in tasks:
        side=directions.get(key)
        part=dict(key=key,question=question_text,crop=None,panel="unresolved",geometry_method="unresolved",candidates=regions)
        if (same and not sides) or (not regions and not sides and not re.search(r"两(?:张|幅|图)|多图|拼图|面板|子图",preamble)):
            part.update(crop=whole,panel="full",geometry_method="same_image" if same else "no_panel_layout")
        elif regions and side:
            index=0 if side in {"top","left"} else 1
            part.update(crop=regions[index],panel=side,geometry_method="visual_layout_and_spatial_text")
        elif regions:
            part.update(geometry_method="visual_candidates_for_semantic_assignment")
        result.append(part)
    return result
