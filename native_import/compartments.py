"""Original low-poly compartment inserts in vehicle coordinates, mm."""
import numpy as np
from collections import defaultdict

def compartments(model):
    layers=defaultdict(list)
    def box(mat,x,y,z,w,l,h):
        a,b,c=np.array([w,l,h])/2
        v=np.array([[-a,-b,-c],[a,-b,-c],[a,b,-c],[-a,b,-c],
                    [-a,-b,c],[a,-b,c],[a,b,c],[-a,b,c]])+[x,y,z]
        for i,j,k,m in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            layers[mat].extend([v[[i,j,k]],v[[i,k,m]]])
    def tube(mat,start,end,r):
        a,b=np.array(start),np.array(end)
        u=b-a;u=u/np.linalg.norm(u)
        v=np.cross(u,[1,0,0] if abs(u[0])<.8 else [0,1,0]);v/=np.linalg.norm(v)
        w=np.cross(u,v)
        ring=[r*(v*np.cos(t)+w*np.sin(t)) for t in np.linspace(0,2*np.pi,17)]
        for i,j in zip(ring,ring[1:]):
            layers[mat].extend([[a+i,a+j,b+j],[a+i,b+j,b+i],[a,a+j,a+i],[b,b+i,b+j]])
    toy=model=='gr86'
    if toy:
        # Shallow trim around a deeper fixed well. Keep clear of the moving deck.
        box('rubber',-8,-1645,36,1000,645,28)
        box('plastic',-8,-1335,212,1020,35,352)
        box('plastic',-8,-1955,111,1000,24,140)
        for s in [-1,1]:
            box('rubber',-8+s*479,-1645,148,50,610,216)
            box('plastic',-8+s*412,-1530,115,90,290,140)
            box('plastic',-8+s*459,-1645,260,92,598,12)
            tube('metal',(s*385,-1870,49),(s*385,-1870,65),15)
        for j in range(-5,6):box('rubber',-8+64*j,-1645,52,13,533,5)
        box('plastic',-8,-1948,182,805,38,10)
        box('metal',-8,-1948,189,70,20,7)
    y=1310 if toy else 1490
    front=y+475
    box('rubber',0,y,-148,1130,1010,34)
    box('plastic',0,y-479,78,1160,38,430)
    box('plastic',0,front,0,1040,38,290)
    for s in [-1,1]:
        box('plastic',s*541,y,22,60,915,320)
        box('plastic',s*470,y-205,198,162,465,54)
        tube('metal',(s*464,y-240,220),(s*464,y-240,249),68)
        tube('rubber',(s*464,y-240,248),(s*464,y-240,259),39)
        for t in np.arange(3)*2*np.pi/3:
            x=s*464+51*np.cos(t);b=y-240+51*np.sin(t)
            tube('metal',(x,b,249),(x,b,258),7)
        box('metal',s*177,y,70,188,490,202)
        box('plastic',s*184,y,183,175,488,42)
        for k in range(5):box('metal',s*(138+k*23),y,206,7,412,4)
        for j in range(2 if toy else 3):
            b=y+(j-(.5 if toy else 1))*128
            tube('metal',(s*60,b,228),(s*153,b,163),29)
        box('plastic',s*403,y+205,84,174,240,138)
        for t in range(7):box('rubber',s*403,y+120+t*27,156,145,9,6)
        tube('rubber',(s*363,y+266,129),(s*87,y+301,186),37)
        tube('metal',(s*258,y+277,151),(s*237,y+279,155),40)
    box('metal',0,y,1,330,554,239)
    box('plastic',0,y,192,166,539,112)
    box('metal',0,y,251,100,350,7)
    for j in range(8):box('rubber',0,y-128+j*36,256,76,14,5)
    tube('rubber',(0,y+239,192),(0,y+322,170),55)
    for j in range(12):box('metal',0,front-22,-98+j*19,803,6,5)
    for mat,tris in layers.items():
        v=(np.asarray(tris)[:,:,[0,2,1]]*[.001,.001,-.001]).astype('<f4')
        norm=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        norm/=np.linalg.norm(norm,axis=1)[:,None]
        yield mat,{'POSITION':v.reshape(-1,3),'NORMAL':norm.repeat(3,axis=0)},np.arange(v.shape[0]*3,dtype='<u4').reshape(-1,3)

