"""Neutral-background region proposals and the project-trained recognition head."""
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from PIL import Image


def unit(vector):
    return vector / max(float(np.linalg.norm(vector)),1e-8)


def split_component(blob):
    from scipy import ndimage as ndi
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    # Distance peaks separated by a pronounced saddle represent touching convex objects.
    padded=np.pad(blob,1).astype(np.uint8)
    dist=cv2.distanceTransform(padded,cv2.DIST_L2,5)
    smooth=ndi.gaussian_filter(dist,sigma=1.0)
    top=float(smooth.max())
    singles=[(0,0,blob.shape[1],blob.shape[0])]
    if top<5:
        return singles
    maxima=h_maxima(smooth,max(2.,top*.20)) & (smooth>=top*.35)
    seeds,n=ndi.label(maxima)
    if not 2<=n<=18:
        return singles
    grouped=watershed(-smooth,seeds,mask=padded>0)[1:-1,1:-1]
    areas=np.bincount(grouped.ravel(),minlength=n+1)[1:]
    if areas.min()<areas.max()*.13:
        return singles
    return [cv2.boundingRect(np.uint8(grouped==i)) for i in range(1,n+1)]


def proposals(image,training=False):
    """Estimate an illumination plane from a neutral photographic background and find foreground components."""
    img=image.convert("RGB")
    img.thumbnail((480,480),Image.Resampling.LANCZOS)
    rgb=np.asarray(img)
    h,w=rgb.shape[:2]
    if min(h,w)<18:
        return None
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype("float32")
    yy,xx=np.mgrid[0:h,0:w].astype("float32")
    border=np.minimum.reduce([xx/(w-1),1-xx/(w-1),yy/(h-1),1-yy/(h-1)])<.045
    rim=lab[border]
    neutral=np.linalg.norm(rim[:,1:]-128,axis=1)<14
    if np.mean(neutral)<(.25 if training else .82) or np.median(rim[:,0])<90:
        return None
    base=np.stack((xx/w,yy/h,np.ones_like(xx)),axis=-1)
    rim_base=base[border][neutral][::3]
    rim_values=rim[neutral][::3]
    fit=np.linalg.lstsq(rim_base,rim_values,rcond=None)[0]
    difference=lab-base@fit
    rim_error=np.quantile(abs(difference[border][:,0]),.85)
    if rim_error>32 and not training:
        return None
    chroma=np.linalg.norm(difference[:,:,1:],axis=2)
    mask=np.uint8((chroma>13)|(difference[:,:,0]<-max(37.,rim_error*2.2)))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    boxes=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:n],1):
        if area<h*w*.0018 or min(bw,bh)<5:
            continue
        if not training and (x<1 or y<1 or x+bw>=w-1 or y+bh>=h-1):
            return None
        components=split_component(labels[y:y+bh,x:x+bw]==i)
        for bx,by,sw,sh in components:
            boxes.append((((x+bx)/w,(y+by)/h,(x+bx+sw)/w,(y+by+sh)/h),area/len(components)))
    if not boxes or (not training and (len(boxes)>18 or not .01<sum(v for _,v in boxes)/(w*h)<.70)):
        return None
    return sorted((b for b,_ in boxes),key=lambda b:(b[1],b[0]))


def region_view(image,box):
    w,h=image.size
    x1,y1,x2,y2=np.asarray(box)*[w,h,w,h]
    side=max(x2-x1,y2-y1)
    pad=max(1,side*.08)
    return image.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(w,int(x2+pad+1)),min(h,int(y2+pad+1)))).convert("RGB")


def color_texture(image):
    """Hellinger-normalized regional Lab histograms and rotation-invariant local texture."""
    rgb=np.asarray(image.resize((96,96),Image.Resampling.BILINEAR))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    mid=gray[1:-1,1:-1]
    neighbors=[(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]
    bits=np.stack([gray[y:y+94,x:x+94]>=mid for y,x in neighbors])
    lbp=np.where(np.sum(bits!=np.roll(bits,1,axis=0),axis=0)<=2,bits.sum(0),9)
    out=[]
    for lo,hi in [(0,94),(15,79),(30,64)]:
        for layer,bins,upper in [(lab[:,:,i],24,256) for i in range(3)]+[(lbp,10,10)]:
            freq=np.histogram(layer[lo:hi,lo:hi],bins,range=(0,upper))[0]
            out.extend(np.sqrt(freq/freq.sum()))
    return unit(np.array(out,dtype="float32"))


class RegionEncoder:
    def __init__(self,weights):
        self.net=cv2.dnn.readNetFromONNX(np.fromfile(weights,dtype=np.uint8))
        self.guard=RLock()
        self.layer="onnx_node!p2o.GlobalAveragePool.0"
        if self.net.getLayerId(self.layer)<0:
            raise ValueError("Herb163 embedding layer unavailable")

    def __call__(self,image):
        rgb=np.asarray(image.resize((160,160),Image.Resampling.BILINEAR),dtype=np.float32)/255.
        rgb=(rgb-np.array([.485,.456,.406],dtype="f"))/np.array([.229,.224,.225],dtype="f")
        blob=np.ascontiguousarray(rgb.transpose(2,0,1)[None])
        with self.guard:
            self.net.setInput(blob)
            feature=self.net.forward(self.layer).ravel().copy()
        return np.concatenate([unit(feature),color_texture(image)])


def load_regions(path, device="cpu"):
    root = Path(path)
    encoder = RegionEncoder(root.parent / "herb163" / "model.onnx")
    with np.load(root / "region_head.npz", allow_pickle=False) as head:
        names = head["names"].tolist()
        coef, bias, floor = head["coef"], head["bias"], float(head["floor"])

    def detect(image):
        boxes = proposals(image)
        if not boxes:
            return []
        features = np.stack([encoder(region_view(image, box)) for box in boxes])
        logits = features @ coef.T + bias
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores /= scores.sum(axis=1, keepdims=True)
        if scores.max(axis=1).min() < floor:
            return []
        return [(names[index], float(confidence), tuple(float(x) for x in box))
                for index, confidence, box in zip(scores.argmax(axis=1), scores.max(axis=1), boxes)]
    return detect
