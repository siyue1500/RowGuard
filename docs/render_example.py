"""Render README figure from the deterministic test, no camera images."""
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2 as cv
import numpy as np
from rowguard import run
from rowguard.demo import fixture
from rowguard.io_utils import read,write

def render(folder):
    file=fixture(folder/'fixture')
    run(file,folder/'repair')
    rgb=read(file.parent/'base.png')
    mask=read(file.parent/'mm.png')<=1200
    before=rgb.copy();before[~mask]=0
    after=read(folder/'repair/strict.png')
    changes=read(folder/'repair/events.png')
    example=after//2
    example[changes==2]=(94,188,255)
    panel=np.full((294,840,3),(30,33,24),np.uint8)
    for j,(title,img) in enumerate([('Input mask',before),('Projected depth',example),('Repaired mask',after)]):
        x=12+278*j
        cv.putText(panel,title,(x+6,33),cv.FONT_HERSHEY_SIMPLEX,.64,(204,244,221),1,cv.LINE_AA)
        panel[50:282,x:x+256]=cv.resize(img[53:111,183:247],(256,232),interpolation=cv.INTER_NEAREST)
    write(Path(__file__).with_name('synthetic.png'),panel)

if __name__=='__main__':
    with TemporaryDirectory() as tmp:render(Path(tmp))
