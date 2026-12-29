"""Native-size vehicle fitting. Edit loose add-on copies only. All external measurements in mm."""
from pathlib import Path
import json,struct,re,math,shutil
import numpy as np

def require(test,msg):
    if not test: raise ValueError(msg)

class Rig:
    def __init__(self,data):
        self.d=data
        require(data[-16:-8]==b'VCSVIRT\0','expected decoded VCS fragment')
        limit=struct.unpack_from('<Q',data,len(data)-8)[0]
        require(0<limit<=len(data)-16,'bad virtual length')
        ptr=lambda pos:struct.unpack_from('<Q',data,pos)[0]-0x50000000
        matrices=[]
        hit=data.find(b'chassis\0',0,limit)
        while hit>=0:
            a=data.find(struct.pack('<Q',0x50000000+hit),0,limit)
            while a>=0:
                start=a-48
                pos=data.find(struct.pack('<Q',0x50000000+start),0,limit)
                while pos>=0:
                    s=pos-40
                    if 0<=s<limit-112 and s%8==0:
                        count=struct.unpack_from('<H',data,s+108)[0]
                        inv,local=ptr(s+48),ptr(s+56)
                        if 32<=count<=2048 and start>0 and start+80*count<=limit and min(inv,local)>0 and max(inv,local)+64*count<=limit:
                            matrices.append((start,count,inv,local))
                    pos=data.find(struct.pack('<Q',0x50000000+start),pos+1,limit)
                a=data.find(struct.pack('<Q',0x50000000+hit),a+1,limit)
            hit=data.find(b'chassis\0',hit+1,limit)
        require(len(set(matrices))==1,'expected a single supported chassis skeleton')
        self.base,n,inv,loc=matrices[0]
        self.inv=np.frombuffer(data,'<f4',16*n,inv).reshape(n,4,4)
        self.loc=np.frombuffer(data,'<f4',16*n,loc).reshape(n,4,4)
        self.names=[];self.parents=[]
        for i in range(n):
            b=self.base+80*i
            h=ptr(b+48)
            self.names.append(bytes(data[h:h+96]).split(b'\0')[0].decode('ascii','replace') if 0<h<limit else '')
            parent=struct.unpack_from('<h',data,b+70)[0]
            require(-1<=parent<i,'invalid joint order')
            self.parents.append(parent)
        self.world=[]
        for i,par in enumerate(self.parents):
            m=np.eye(4);m[:,:3]=self.loc[i,:,:3]
            self.world.append(m if par<0 else m@self.world[par])
        self.world=np.array(self.world)
    def index(self,name):
        require(self.names.count(name)==1,'missing or ambiguous '+name)
        return self.names.index(name)
    def position(self,name):
        return self.world[self.index(name),3,:3]*1000
    def move(self,name,delta,kind):
        delta=np.asarray(delta,dtype=float)
        if kind=='direct_forward':
            require(name in ('seat_dside_f','seat_pside_f') and delta.shape==(3,)
                    and np.isfinite(delta).all() and 450<delta[1]<=550
                    and max(abs(delta[0]),abs(delta[2]))<=450
                    and self.names[self.parents[self.index(name)]].endswith('_mover'),
                    'invalid long travel seat anchor')
            self.validate_offset(name,delta,'seat_forward')
            return self._move(name,delta,'anchor')
        if kind=='popup_aux':
            # Only unparented-to-pod optical anchors, never the pod mesh.
            require(name in ('headlight_m','headlight_m1','foglight_lf','foglight_rf','foglight_m','foglight_m1')
                    and delta.shape==(3,) and np.isfinite(delta).all() and np.all(abs(delta)<=[240,750,430])
                    and all(self.names[i]==name+'_glass' for i,p in enumerate(self.parents) if p==self.index(name)),'invalid popup auxiliary lamp travel')
            kind='anchor'
        elif kind=='paired_popup':
            require(name in ('headlightcase_lf','headlightcase_rf','headlight_l','headlight_r')
                    and delta.shape==(3,) and np.isfinite(delta).all() and np.all(abs(delta)<=[220,620,240]),
                    'invalid paired lamp travel')
            kind='anchor'
        elif kind=='cross_cabin':
            require(name in ('seat_dside_f','seat_pside_f','steeringwheel') and delta.shape==(3,) and
                    200<abs(delta[0])<=1200 and max(abs(delta[1:]))==0,'invalid cabin side change')
        else:
            self.validate_offset(name,delta,kind)
        return self._move(name,delta,'anchor' if kind=='cross_cabin' else kind)

    @staticmethod
    def validate_offset(name,delta,kind):
        if kind=="anchor" and name in ("headlightcase_lf","headlightcase_rf"):
            require(delta.shape==(3,) and np.all(np.isfinite(delta)) and max(abs(delta))<=500,"invalid popup travel")
            return
        require(delta.shape==(3,) and np.all(np.isfinite(delta)) and max(abs(delta))<=(1350 if kind=="panel" and name in ("boot","bonnet") else (550 if kind=="seat_forward" else 450)),'invalid or excessive offset')
    def _move(self,name,delta,kind):
        i=self.index(name)
        while kind not in ('anchor','panel') and self.parents[i]>0:
            par=self.parents[i]
            if self.names[par] in ('chassis','interior','bodyshell'):break
            if kind in ('seat','seat_forward') and (not self.names[par].startswith('seat_') or sum(q==par and self.names[k].startswith(('seat_dside','seat_pside')) for k,q in enumerate(self.parents))>1):break
            if kind=='steer' and not self.names[par].startswith('steer'):break
            i=par
        require(i>0,'would move chassis')
        if kind=='wheel' and self.names[i]=='sus_classic_r':
            i=self.index('spacer_sus_'+name[-2:])
        if kind=='wheel':require(self.names[i].endswith(name[-3:]),'unrecognized suspension hierarchy '+self.names[i])
        par=self.parents[i]
        shift=delta/1000
        local=shift@np.linalg.inv(self.world[par,:3,:3])
        field=np.frombuffer(self.d,'<f4',3,self.base+i*80+16)
        require(np.allclose(field,self.loc[i,3,:3],atol=1e-4),'inconsistent local transform')
        field+=local
        self.loc[i,3,:3]=field
        changed={i}
        for j,parent in enumerate(self.parents):
            if parent in changed:changed.add(j)
            if j in changed:
                self.inv[j,3,:3]-=shift@self.inv[j,:3,:3]
                self.world[j,3,:3]+=shift
        if kind=='panel':
            # Re-pivot only. Leave the closed mesh, struts, latch, storage
            # attachments and plate in world space at rest, still parented.
            for j,parent in enumerate(self.parents):
                if parent!=i:continue
                before=self.position(self.names[j])-delta
                self._move(self.names[j],-delta,'anchor')
                require(np.linalg.norm(self.position(self.names[j])-before)<.1,'panel child drift')
        return self.names[i]

def seat_height_on_base(rig,joint,delta):
    """Transfer the vertical correction to a dedicated seat mover in vehicle space."""
    parent=rig.names[rig.parents[rig.index(joint)]]
    expected={'seat_dside_f':'seat_base_lf_mover','seat_pside_f':'seat_base_rf_mover'}
    require(parent==expected[joint],'unexpected seat animation hierarchy')
    require(abs(delta)<=350,'seat height correction outside range')
    rig.move(parent,[0,0,float(delta)],'anchor')
    rig.move(joint,[0,0,-float(delta)],'anchor')
    return parent

def targets(split,cfg):
    require(split['fit']['scale']==[1,1,1] and split['fit']['mode']=='none','source must be unscaled')
    model=np.array([x['centre'] for x in split['modelWheels']])*1000
    donor=np.array([x['centre'] for x in split['donorWheels']])*1000
    wb=cfg.get('wheelbase_mm',float(model[:2,1].mean()-model[2:,1].mean()))
    require(1200<wb<6000,'check wheelbase or source units')
    points=donor.copy()
    points[:,1]=donor[:,1].mean()+np.array([1,1,-1,-1])*wb/2
    for i,axle in [(0,'front'),(2,'rear')]:
        track=cfg.get(axle+'_track_mm',donor[i+1,0]-donor[i,0])
        require(800<track<3000,'check track')
        half=track/2+cfg.get(axle+'_outward_mm',0)
        points[i:i+2,0]=donor[i:i+2,0].mean()+np.array([-half,half])
    rise=split.get('ride_height',{}).get('raise_axles_mm',[0,0])
    require(len(rise)==2 and all(0<=v<=120 for v in rise),'unsafe axle correction')
    drop=np.asarray(cfg.get('drop_axles_mm',[0,0]),float)
    require(drop.shape==(2,) and np.all((drop>=0)&(drop<=50)),'invalid axle drop')
    points[:,2]+=np.repeat(np.asarray(rise)-drop,2)
    return dict(zip(('wheel_lf','wheel_rf','wheel_lr','wheel_rr'),points))

def fit_package(src,dest,split,cfg):
    src,dest=Path(src),Path(dest)
    require(not dest.exists(),'output already exists')
    name=json.loads((src/'vicerpf-mod.json').read_text())['name']
    points=targets(split,cfg)
    files={}
    for suffix in ('','_mid','_hi'):
        f,=src.rglob(name+suffix+'.zft')
        data=bytearray(f.read_bytes());rig=Rig(data)
        report={}
        require(cfg.get('allow_spare_wheel') or not any(x.startswith('spare_wheel_match') for x in rig.names),'unexpected donor spare wheel mount, select another donor')
        if 'sus_classic_r' in rig.names:
            dy=np.mean([points[k][1]-rig.position(k)[1] for k in ('wheel_lr','wheel_rr')])
            rig.move('sus_classic_r',[0,dy,0],'axle')
        for joint,want in points.items():
            before=rig.position(joint)
            root=rig.move(joint,want-before,'wheel')
            report[joint]=[root,before.tolist(),want.tolist()]
        for joint in ('seat_dside_f','seat_pside_f','seat_dside_r','seat_pside_r','steeringwheel'):
            if joint not in rig.names and joint not in cfg.get('offset_mm',{}):continue
            before=rig.position(joint)
            source=np.array(split.get('source_anchors',{}).get(joint,before))
            original=before.copy()
            if split.get('right_hand_drive') and joint in ('seat_dside_f','seat_pside_f','steeringwheel'):
                sign=-1 if joint=='seat_pside_f' else 1
                require(100<sign*source[0]<650,'wrong RHD source side')
                if sign*before[0]<0:
                    rig.move(joint,[source[0]-before[0],0,0],'cross_cabin')
                    before=rig.position(joint)
            if cfg.get('bounded_seats') and 450<np.max(abs(source-before))<=550:
                source=before+np.clip(source-before,-445,445)
                split.setdefault('issues',[]).append(joint+' travel limited to 445 mm')
            if (joint in ('seat_dside_f','seat_pside_f','steeringwheel') and cfg.get('auto_cabin',True)
                    and 450<np.max(np.abs(source-before))<=700):
                # A long cockpit must not discard the lateral and vertical correction.
                source=before+np.clip(source-before,-445,445)
                split.setdefault('issues',[]).append(joint+' cockpit travel limited')
            if np.max(np.abs(source-before))>450:
                split.setdefault('issues',[]).append(joint+' displacement >450 mm; donor anchor retained')
                source=before
            offset=source-before+cfg.get('offset_mm',{}).get(joint,[0,0,0])
            if cfg.get('auto_cabin',True) and not cfg.get('direct_seat') and not cfg.get('seat_forward_mm'):
                offset=np.clip(offset,-449,449)
            kind='steer' if joint=='steeringwheel' else 'seat'
            if (joint in ('seat_dside_f','seat_pside_f') and cfg.get('auto_cabin',True)
                and not cfg.get('direct_seat') and not cfg.get('bounded_seats') and not cfg.get('seat_forward_mm')
                and joint in split.get('source_anchors',{}) and 'steeringwheel' in split['source_anchors']
                and offset[1]>=444 and split['source_anchors']['steeringwheel'][1]-before[1]-offset[1]>520):
                # Use the existing long-travel seat path only when the donor
                # clamp leaves the driver beyond reach of the source wheel.
                target_y=min(before[1]+540,split['source_anchors'][joint][1],split['source_anchors']['steeringwheel'][1]-420)
                if target_y>before[1]+offset[1]:
                    offset[1]=target_y-before[1]
                    kind='seat_forward'
            if joint in ('seat_dside_f','seat_pside_f') and cfg.get('seat_forward_mm'):
                forward=cfg['seat_forward_mm']
                require(0<forward<=95 and joint in split['source_anchors'] and max(abs(offset))<=450,'unsafe seat correction')
                offset[1]+=forward
                kind='seat_forward'
            if joint in ('seat_dside_f','seat_pside_f') and (cfg.get('direct_seat') or (rig.names[rig.parents[rig.index(joint)]].endswith('_mover') and max(abs(offset))<=450 and cfg.get('auto_direct',True))):
                require(rig.names[rig.parents[rig.index(joint)]].endswith('_mover'),'expected animated seat parent')
                kind='anchor'
            # Animation resets a seat mover to donor space. Extend the
            # direct anchor treatment to verified long forward corrections.
            if (kind=='seat_forward' and offset[1]>450 and cfg.get('auto_direct',True)
                    and rig.names[rig.parents[rig.index(joint)]].endswith('_mover')):
                kind='direct_forward'
            root=rig.move(joint,offset,kind) if any(offset) else joint
            if joint in ('seat_dside_f','seat_pside_f') and cfg.get('seat_height_on_base'):
                require(kind=='anchor','seat height requires direct anchor placement')
                root=seat_height_on_base(rig,joint,offset[2])
                if joint=='seat_dside_f' and cfg.get('driver_drop_mm'):
                    drop=float(cfg['driver_drop_mm'])
                    require(0<drop<=180,'unsafe driver height')
                    rig.move(joint,[0,0,-drop],'anchor')
                    offset[2]-=drop
            if joint=='steeringwheel' and split.get('animated_steering'):
                spindle=np.array(split['source_anchors'][joint])
                extra=spindle-rig.position(joint)
                if max(abs(extra))>.01:
                    rig.move(joint,extra,'anchor')
                offset=spindle-before
            report[joint]=[root,original.tolist(),(before+offset).tolist()]
        from details import anchors
        for joint,(kind,before,goal) in anchors(rig,split,cfg).items():
            if split.get('source_plate') and name!='supra_gr' and joint in ('plate_r','platelight','platelight1'):continue
            if kind=='review':
                split.setdefault('issues',[]).append(joint+' exceeds anchor travel limit, kept donor position')
                continue
            root=rig.move(joint,np.array(goal)-rig.position(joint),'panel' if joint in split.get('lid_targets',{}) else ('paired_popup' if kind=='paired_popup' else 'anchor'))
            report[joint]=[root,before,goal]
        if split.get('source_plate') and name!='supra_gr' and 'plate_r' in rig.names:
            from source_plate import fit_plate
            saved={k:rig.position(k).tolist() for k in ('plate_r','platelight','platelight1') if k in rig.names}
            fit_plate(rig,split['source_plate'])
            for k,previous in saved.items():report[k]=[k,previous,rig.position(k).tolist()]
        use_source=False
        if 'plate_r' in report and split.get('source_plate'):
            j=rig.index('plate_r')
            use_source=j not in rig.parents and np.allclose(rig.world[rig.parents[j],:3,:3],np.eye(3),atol=1e-4) and rig.loc[j,0,0]<-.95
        if 'plate_r' in report and (name in ('gr86','gtr_r35') or use_source):
            # Row-vector rest pose, with identity parent. Preserve packed 4th columns.
            i=rig.index('plate_r')
            require(i not in rig.parents and np.allclose(rig.world[rig.parents[i],:3,:3],np.eye(3),atol=1e-4),'unexpected plate hierarchy')
            angle=math.radians(split['source_plate']['angle'] if use_source else (9 if name=='gr86' else 12.4))
            c,s=math.cos(angle),math.sin(angle)
            rot=np.array([[-1.,0,0],[0,-c,s],[0,s,c]])
            q=np.frombuffer(data,'<f4',4,rig.base+80*i)
            q[:]=[0,math.sin(angle/2),math.cos(angle/2),0]
            rig.loc[i,:3,:3]=rot
            rig.inv[i,:3,:3]=rot.T
            rig.inv[i,3,:3]=-rig.world[i,3,:3]@rot.T
        if name=='gtr_r35' and cfg['donor']=='drafter':
            from mounts import fix_mount
            fix_mount(data)
        verify=Rig(data)
        if 'plate_r' in report and (name in ('gr86','gtr_r35') or use_source):
            require(np.allclose(verify.world[i,:3,:3],rot,atol=1e-5),'plate rotation mismatch')
        for joint,(_,_,target) in report.items():
            require(np.max(np.abs(verify.position(joint)-target))<0.1,'failed round trip '+joint)
        files[f.relative_to(src)]=(data,report)
    shutil.copytree(src,dest)
    for rel,(data,_) in files.items():(dest/rel).write_bytes(data)
    return {str(rel):r for rel,(_,r) in files.items()}




