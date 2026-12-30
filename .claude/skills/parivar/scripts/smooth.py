# smooth.py <name>...: how many pictures each change took, how long the screen stood empty, and when it was done.
# One picture and 0 ms blank is right. Run an app alone: two at once spoil the times.
import sys,glob,re,collections
from PIL import Image,ImageChops
for app in sys.argv[1:]:
    G=collections.defaultdict(list)
    for f in glob.glob(f'film/{app}/*.jpg'):
        m=re.match(r'(.*)-(\d+)-(-?\d+)\.jpg',f.split('/')[-1]); G[m[1]].append((int(m[2]),int(m[3]),f))
    for k in sorted(G):
        K=[];last=None
        for i,t,f in sorted(G[k]):
            c=Image.open(f).convert('L').crop((130,45,597,417))
            d=999 if last is None else sum(ImageChops.difference(c,last).resize((117,93)).point(lambda v:1 if v>10 else 0).histogram()[1:2])
            if d>40:
                ink=sum(c.resize((117,93)).point(lambda v:1 if abs(v-236)>14 else 0).histogram()[1:2])/108.8; K.append((t,round(ink))); last=c
        blank=sum(K[i+1][0]-K[i][0] for i in range(1,len(K)-1) if K[i][1]<3)
        print(f'{app} {k}: pictures {len(K)-1} blank {blank}ms  first {K[1][0] if len(K)>1 else "-"} last {K[-1][0]}  {K[:7]}')
