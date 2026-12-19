import numpy as np, sys
from PIL import Image, ImageDraw, ImageFont
rng=np.random.default_rng(3)
W,H=1210,845
y,x=np.mgrid[0:H,0:W]
base=np.stack([200-60*y/H, 210-40*x/W, 235-30*(x+y)/(W+H)],-1)+rng.normal(0,4,(H,W,3))
im=Image.fromarray(base.clip(0,255).astype(np.uint8)); d=ImageDraw.Draw(im)
import glob
d.rectangle((60,90,420,420),fill=(200,40,40)); d.ellipse((500,120,800,420),fill=(40,90,200)); d.polygon([(1000,110),(860,420),(1140,420)],fill=(40,150,60))
f=ImageFont.load_default(64)
d.text((60,510),"INVOICE 48213",fill=(10,10,10),font=f); d.text((60,610),"Total due: 1,947.50 EUR",fill=(10,10,10),font=f); d.text((60,710),"Pay before 14 March",fill=(90,20,120),font=f)
im.save(sys.argv[1])
