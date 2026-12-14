"""
Road / surface repair of the rendered controls ("combined_road_grow"), the step between the mesh renders and the video
model in the paper's runs. CPU only. Generated meshes have small holes and mislabelled patches on the road; this fills
and relabels them so the video model sees a clean road:
  1. robust world plane z = ax + by + c through the road pixels (RANSAC) and its observed footprint;
  2. coplanar nearby "other" (<= 6 m) and ground / vegetation (<= 0.75 m) pixels become road;
  3. road islands on the plane are relabelled and holes are filled by intersecting the camera rays with the plane
     (<= 90 m);
  4. per-frame class votes, small-island removal, small-hole filling and bilateral inverse-depth smoothing;
  5. a camera-compensated class vote / depth median over the frames t-2 .. t+2.
Original hits are never dropped and the sky silhouette is never moved.

From the video model's inference code (local_postprocess/filters.py and run.py), unchanged except for this docstring and
repair() at the end.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage


PROTECTED=(5,6,7,8,9,10,11,12,14)
REPLACEABLE=(0,1,2,3,4,13,255)


@dataclass
class Clip:
    ids: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    cameras: dict

    def copy(self):return Clip(self.ids.copy(),self.depth.copy(),self.valid.copy(),self.cameras)


def rays(cameras):
    k=cameras['intrinsics'];v,u=np.indices((k['height'],k['width']),dtype=np.float32)
    return np.stack([(u+.5-k['cx'])/k['fx'],(v+.5-k['cy'])/k['fy'],np.ones_like(u)],-1)


def camera_matrices(cameras):
    return np.asarray([f['c2w_opencv'] for f in cameras['frames']],dtype=np.float64)


def world_points(depth,ray,camera):
    return (ray*depth[...,None])@camera[:3,:3].astype(np.float32).T+camera[:3,3].astype(np.float32)


def normal_z(points,depth,valid):
    dx=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1)
    dy=np.roll(points,-1,axis=0)-np.roll(points,1,axis=0)
    n=np.cross(dx,dy);length=np.linalg.norm(n,axis=-1)
    safe=ndimage.binary_erosion(valid,iterations=1)
    tolerance=np.maximum(.3,.06*depth)
    for axis in [0,1]:
        for shift in [-1,1]:safe &= np.abs(np.roll(depth,shift,axis)-depth)<tolerance
    safe &= length>1e-8
    return np.divide(np.abs(n[...,2]),length,out=np.zeros_like(length),where=length>1e-8),safe


def discrete_mode(ids,depth,valid,*,kernel=5,guided=True,protect=True,minimum_support=.45):
    """Class votes; never interpolate/blend palette RGB values."""
    h,w=ids.shape;best=np.full((h,w),-1.,np.float32);winner=ids.copy()
    inv=np.divide(1.,depth,out=np.zeros_like(depth),where=valid)
    for label in np.unique(ids):
        if label in [0,255]:continue
        mask=(ids==label).astype(np.float32)
        mass=cv2.boxFilter(mask,-1,(kernel,kernel),normalize=True,borderType=cv2.BORDER_REPLICATE)
        score=mass
        if guided:
            support=cv2.boxFilter(mask*valid,-1,(kernel,kernel),normalize=True,borderType=cv2.BORDER_REPLICATE)
            mean=cv2.boxFilter(mask*inv,-1,(kernel,kernel),normalize=True,borderType=cv2.BORDER_REPLICATE)
            mean=np.divide(mean,support,out=np.zeros_like(mean),where=support>1e-6)
            sigma=np.maximum(2e-4,.05*inv)
            distance=np.abs(mean-inv)/sigma
            score=mass*np.exp(-np.minimum(distance,40))
            score=np.where(valid,np.where(support>1e-4,score,0),mass)
        replace=score>best;winner[replace]=label;best[replace]=score[replace]
    change=best>=minimum_support
    # Do not move the open sky silhouette with a local label filter.
    change &= (ids!=15)&(winner!=15)
    if protect:change &= ~np.isin(ids,PROTECTED)
    output=ids.copy();output[change]=winner[change]
    return output


def remove_islands(ids,depth,valid,max_area=48):
    """Only small components with a confident surrounding class are replaced."""
    output=ids.copy()
    mode=discrete_mode(ids,depth,valid,kernel=7,guided=True,minimum_support=.55)
    for label in np.unique(ids):
        if label in [0,15,255] or label in PROTECTED:continue
        n,components,stats,_=cv2.connectedComponentsWithStats((ids==label).astype(np.uint8),connectivity=8)
        small=np.flatnonzero((stats[:,cv2.CC_STAT_AREA]<=max_area)&(np.arange(n)>0))
        if len(small):
            mask=np.isin(components,small);output[mask]=mode[mask]
    return output


def fill_local_holes(ids,depth,valid,*,kernel=11,max_area=384,allow_sky=False):
    """Close small enclosed invalid or far-through pockets, in inverse depth.

    Sky connected to the frame boundary, image edges, thin classes and large
    exterior voids are protected. Strong mode may repair enclosed sky pockets.
    """
    output=ids.copy();d=depth.copy();v=valid.copy();changed=np.zeros(ids.shape,bool)
    inv=np.divide(1.,depth,out=np.zeros_like(depth),where=valid)
    structure=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel,kernel))
    closed_inv=cv2.morphologyEx(inv,cv2.MORPH_CLOSE,structure)
    far=valid&(closed_inv>inv*1.20)&((closed_inv-inv)>1e-4)
    eligible=(~valid)|far
    eligible &= ~np.isin(ids,PROTECTED)
    if not allow_sky:eligible &= ids!=15
    else:
        n,sky_regions,stats,_=cv2.connectedComponentsWithStats((ids==15).astype(np.uint8),connectivity=8)
        border=np.unique(np.concatenate([sky_regions[0],sky_regions[-1],sky_regions[:,0],sky_regions[:,-1]]))
        eligible &= ~((ids==15)&np.isin(sky_regions,border))
    eligible[:2]=False;eligible[-2:]=False;eligible[:,:2]=False;eligible[:,-2:]=False
    for label in [1,2,3,4,13]:
        surface=(ids==label)&valid
        if not surface.any():continue
        closed=cv2.morphologyEx(surface.astype(np.uint8),cv2.MORPH_CLOSE,structure).astype(bool)
        candidates=closed&eligible&~changed
        count,components,stats,_=cv2.connectedComponentsWithStats(candidates.astype(np.uint8),connectivity=8)
        for index in range(1,count):
            x,y,w,h,area=stats[index]
            if area>max_area:continue
            lo_y=max(0,y-kernel);hi_y=min(ids.shape[0],y+h+kernel)
            lo_x=max(0,x-kernel);hi_x=min(ids.shape[1],x+w+kernel)
            region=components[lo_y:hi_y,lo_x:hi_x]==index
            if not region.any():continue
            ring=ndimage.binary_dilation(region,iterations=3)&~region
            local_surface=surface[lo_y:hi_y,lo_x:hi_x]
            supporting=ring&local_surface
            if supporting.sum()<8 or supporting.sum()<.55*ring.sum():continue
            # Interpolating inverse Z reproduces a planar wall/road in image space.
            patch=inv[lo_y:hi_y,lo_x:hi_x].copy()
            fill=region.astype(np.uint8)
            estimate=cv2.inpaint(patch,fill,3.,cv2.INPAINT_NS)
            # Bound estimates by the observed supporting surface, not arbitrary metres.
            near,far_inv=np.percentile(patch[supporting],[95,5])
            estimate=np.clip(estimate,max(1e-6,far_inv*.85),near*1.15)
            target=d[lo_y:hi_y,lo_x:hi_x]
            target[region]=1./estimate[region]
            output[lo_y:hi_y,lo_x:hi_x][region]=label
            v[lo_y:hi_y,lo_x:hi_x][region]=True
            changed[lo_y:hi_y,lo_x:hi_x][region]=True
    return output,d,v,changed


def smooth_depth(depth,valid,*,strength=.015):
    """Bilateral inverse-depth smoothing only inside valid smooth surfaces."""
    inv=np.divide(1.,depth,out=np.zeros_like(depth),where=valid)
    sample=inv[valid][::16]
    if not len(sample):return depth.copy()
    low,high=np.percentile(sample,[.5,99.5]);sigma=max(1e-5,float(high-low)*strength)
    filtered=cv2.bilateralFilter(inv,5,sigmaColor=sigma,sigmaSpace=2.)
    safe=ndimage.binary_erosion(valid,iterations=2)
    for axis in [0,1]:
        for shift in [-1,1]:safe &= np.abs(depth-np.roll(depth,shift,axis))<np.maximum(.25,.035*depth)
    output=depth.copy();output[safe]=1./np.maximum(filtered[safe],1e-8)
    return output


def robust_road_plane(clip,*,cell=.25,closing_metres=.5,max_hole_metres2=12.,seed=711):
    """Fit world z=ax+by+c and a bounded observed road footprint."""
    ray=rays(clip.cameras);cams=camera_matrices(clip.cameras);points=[]
    for t in range(0,len(clip.ids),5):
        valid=clip.valid[t];mask=(clip.ids[t]==1)&valid&(clip.depth[t]<120)
        v,u=np.nonzero(mask);u=u[::4];v=v[::4]
        if not len(u):continue
        p=ray[v,u]*clip.depth[t,v,u,None]
        p=p@cams[t,:3,:3].T+cams[t,:3,3];points.append(p)
    if not points:return None
    points=np.concatenate(points)
    if len(points)<100:return None
    rng=np.random.default_rng(seed);sample=points[rng.choice(len(points),min(len(points),20000),replace=False)]
    design=np.column_stack([sample[:,:2],np.ones(len(sample))]);best=None;score=-1
    for _ in range(160):
        chosen=rng.choice(len(sample),3,replace=False)
        try:coef=np.linalg.solve(design[chosen],sample[chosen,2])
        except np.linalg.LinAlgError:continue
        if np.linalg.norm(coef[:2])>.25:continue
        error=np.abs(design@coef-sample[:,2]);inliers=error<.13;n=int(inliers.sum())
        if n>score:score=n;best=(coef,inliers)
    if best is None or score<100:return None
    coef,inliers=best
    for _ in range(3):
        coef=np.linalg.lstsq(design[inliers],sample[inliers,2],rcond=None)[0]
        inliers=np.abs(design@coef-sample[:,2])<.15
    residual=np.abs(points[:,2]-(points[:,:2]@coef[:2]+coef[2]));support=points[residual<.16]
    if len(support)<100:return None
    lower=np.quantile(support[:,:2],.002,axis=0)-1.0;upper=np.quantile(support[:,:2],.998,axis=0)+1.0
    size=np.ceil((upper-lower)/cell).astype(int)+1
    if (size>1200).any():return None
    ij=np.floor((support[:,:2]-lower)/cell).astype(int)
    keep=(ij>=0).all(1)&(ij<size).all(1);ij=ij[keep]
    count=np.zeros((int(size[1]),int(size[0])),np.int32);np.add.at(count,(ij[:,1],ij[:,0]),1)
    footprint=count>0
    # Sampling gaps are sealed before only bounded interior islands are filled.
    radius=max(1,int(round(closing_metres/cell)));kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
    footprint=cv2.morphologyEx(footprint.astype(np.uint8),cv2.MORPH_CLOSE,kernel).astype(bool)
    interior=ndimage.binary_fill_holes(footprint)&~footprint
    n,components,stats,_=cv2.connectedComponentsWithStats(interior.astype(np.uint8),connectivity=8)
    small=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]*cell*cell<=max_hole_metres2]
    if small:footprint|=np.isin(components,small)
    return dict(coeff=coef,lower=lower,cell=cell,footprint=footprint,
                inlier_fraction=float(inliers.mean()),residual_p95=float(np.percentile(np.abs(design[inliers]@coef-sample[inliers,2]),95)),
                samples=len(points))


def footprint_lookup(points,plane):
    ij=np.floor((points[...,:2]-plane['lower'])/plane['cell']).astype(np.int32)
    h,w=plane['footprint'].shape;inside=(ij[...,0]>=0)&(ij[...,0]<w)&(ij[...,1]>=0)&(ij[...,1]<h)
    result=np.zeros(inside.shape,bool)
    result[inside]=plane['footprint'][ij[...,1][inside],ij[...,0][inside]]
    return result


def expand_road_labels(clip,plane,*,other_radius=6.,minor_radius=.75,height_tolerance=.10):
    """Extrapolate road semantics to observed coplanar nearby surfaces only.

    A broad other=13 region can be open to the edge of the sampled road
    footprint; closing bounded holes cannot repair it. This optional heuristic
    grows into same-plane `other` by <=6m, ground/vegetation by <=0.75m. It never
    invents depth or converts raised sidewalks, vertical objects or sky.
    """
    if plane is None:return clip.copy()
    output=clip.copy();a,b,c=plane['coeff'];ray=rays(clip.cameras);cams=camera_matrices(clip.cameras)
    distance=ndimage.distance_transform_edt(~plane['footprint'])*plane['cell']
    broad=dict(plane,footprint=distance<=other_radius)
    narrow=dict(plane,footprint=distance<=minor_radius)
    for t in range(len(clip.ids)):
        d=clip.depth[t];valid=clip.valid[t];ids=clip.ids[t]
        points=world_points(d,ray,cams[t]);nz,normal_ok=normal_z(points,d,valid)
        height_error=np.abs(points[...,2]-(a*points[...,0]+b*points[...,1]+c))
        flat=valid&normal_ok&(nz>.90)&(height_error<height_tolerance)
        other=(ids==13)&footprint_lookup(points,broad)
        minor=np.isin(ids,[2,4])&footprint_lookup(points,narrow)
        output.ids[t,flat&(other|minor)]=1
    return output


def repair_surfaces(clip,plane,*,height_tolerance=.16,fill_distance_limit=90.):
    """Correct observed road islands and fill road holes using a real 3D patch.

    The distance limit bounds *newly synthesized* geometry only. Existing valid
    depth beyond this distance is retained, never clipped.
    """
    output=clip.copy();ray=rays(clip.cameras);cams=camera_matrices(clip.cameras)
    label_changes=np.zeros(clip.ids.shape,bool);depth_fills=np.zeros(clip.ids.shape,bool)
    if plane is None:return output,label_changes,depth_fills
    a,b,c=plane['coeff']
    for t in range(len(clip.ids)):
        d=clip.depth[t];valid=clip.valid[t];ids=clip.ids[t];cam=cams[t]
        points=world_points(d,ray,cam);nz,normal_ok=normal_z(points,d,valid)
        height_error=np.abs(points[...,2]-(a*points[...,0]+b*points[...,1]+c))
        footprint=footprint_lookup(points,plane)
        floor=valid&footprint&(height_error<height_tolerance)&(nz>.82)&normal_ok
        replace=floor&np.isin(ids,REPLACEABLE)&(ids!=1)
        output.ids[t,replace]=1;label_changes[t]=replace
        direction=ray@cam[:3,:3].astype(np.float32).T
        numerator=a*cam[0,3]+b*cam[1,3]+c-cam[2,3]
        denominator=direction[...,2]-a*direction[...,0]-b*direction[...,1]
        plane_d=np.divide(numerator,denominator,out=np.zeros_like(d),where=np.abs(denominator)>1e-5)
        plane_points=direction*plane_d[...,None]+cam[:3,3].astype(np.float32)
        supported=footprint_lookup(plane_points,plane)
        holes=supported&(plane_d>.3)&(plane_d<fill_distance_limit)&(direction[...,2]<-.005)
        holes &= (~valid)|(d>plane_d+np.maximum(.5,.07*plane_d))
        holes &= np.isin(ids,REPLACEABLE)
        output.depth[t,holes]=plane_d[holes];output.valid[t,holes]=True;output.ids[t,holes]=1;depth_fills[t]=holes
        # A small vertical ground/road island on a facade adopts only a nearby
        # wall/facade/fence class at the same depth. No global wall->building rule.
        vertical=valid&normal_ok&(nz<.25)&(points[...,2]>a*points[...,0]+b*points[...,1]+c+.35)&np.isin(ids,[1,2])
        if vertical.any():
            proposal=discrete_mode(ids,d,valid,kernel=13,guided=True,minimum_support=.35)
            change=vertical&np.isin(proposal,[3,11,13])
            output.ids[t,change]=proposal[change];label_changes[t]|=change
    return output,label_changes,depth_fills


def reproject_consensus(clip,*,offsets=(-2,-1,1,2),minimum_votes=2):
    """Camera-compensated gather/vote, with metric depth occlusion checks.

    Known 3D geometry is required; no unwarped temporal median or missing
    geometry invention occurs here. Joint spatial repairs supply hole geometry.
    """
    output=clip.copy();ray=rays(clip.cameras);cams=camera_matrices(clip.cameras)
    k=clip.cameras['intrinsics'];h,w=clip.ids.shape[1:]
    for t in range(len(clip.ids)):
        points=world_points(clip.depth[t],ray,cams[t]);valid=clip.valid[t]
        votes=[clip.ids[t]];depth_candidates=[clip.depth[t]];accepted=[valid]
        for delta in offsets:
            s=t+delta
            if not 0<=s<len(clip.ids):continue
            source=(points-cams[s,:3,3].astype(np.float32))@cams[s,:3,:3].astype(np.float32)
            z=source[...,2];good=valid&(z>1e-4)
            u=np.rint(np.divide(source[...,0],z,out=np.zeros_like(z),where=z>1e-4)*k['fx']+k['cx']-.5).astype(np.int32)
            v=np.rint(np.divide(source[...,1],z,out=np.zeros_like(z),where=z>1e-4)*k['fy']+k['cy']-.5).astype(np.int32)
            good &= (u>=0)&(u<w)&(v>=0)&(v<h);u=np.clip(u,0,w-1);v=np.clip(v,0,h-1)
            sampled=clip.depth[s,v,u]
            good &= clip.valid[s,v,u]&(np.abs(sampled-z)<np.maximum(.20,.025*z))
            # Reproject sampled source surface to target camera-Z before median.
            source_point=ray[v,u]*sampled[...,None]
            world=source_point@cams[s,:3,:3].astype(np.float32).T+cams[s,:3,3].astype(np.float32)
            target=(world-cams[t,:3,3].astype(np.float32))@cams[t,:3,:3].astype(np.float32)
            # Near the camera, the absolute occlusion tolerance can accept a
            # source hit that lies behind the target camera. Such a surface
            # cannot vote on target labels or enter its positive-Z median.
            good &= np.isfinite(target[...,2])&(target[...,2]>0)
            labels=np.where(good,clip.ids[s,v,u],255).astype(np.uint8)
            votes.append(labels);accepted.append(good);depth_candidates.append(np.where(good,target[...,2],np.nan))
        stacked=np.stack(votes)
        # Retain the target on ties; raster-edge ties must not favour a low ID.
        best=(stacked==clip.ids[t][None]).sum(0);winner=clip.ids[t].copy()
        for label in np.unique(stacked):
            if label in [0,255]:continue
            count=(stacked==label).sum(0);replace=count>best;winner[replace]=label;best[replace]=count[replace]
        change=(best>=minimum_votes)&valid&~np.isin(clip.ids[t],PROTECTED)&(clip.ids[t]!=15)
        output.ids[t,change]=winner[change]
        # Median uses perspective-aligned surfaces, retaining silhouette pixels
        # without sufficient neighbours and all originally invalid pixels.
        depth_stack=np.stack(depth_candidates);median=np.nanmedian(depth_stack,axis=0)
        safe=(np.stack(accepted).sum(0)>=minimum_votes)&valid
        output.depth[t,safe]=median[safe]
    return output


def spatial(clip,*,strong=False,labels_only=False):
    output=clip.copy()
    for t in range(len(clip.ids)):
        ids=discrete_mode(clip.ids[t],clip.depth[t],clip.valid[t],kernel=7 if strong else 5,
                          guided=not labels_only,minimum_support=.40 if strong else .48)
        ids=remove_islands(ids,clip.depth[t],clip.valid[t],max_area=128 if strong else 48)
        if labels_only:output.ids[t]=ids;continue
        ids,d,v,_=fill_local_holes(ids,clip.depth[t],clip.valid[t],kernel=21 if strong else 11,
                                   max_area=1536 if strong else 384,allow_sky=strong)
        output.ids[t]=ids;output.depth[t]=smooth_depth(d,v,strength=.025 if strong else .015);output.valid[t]=v
    return output


def validate(original,clip):
    if clip.ids.shape!=(81,432,768) or clip.depth.shape!=clip.ids.shape:raise ValueError('Unexpected shape')
    if not np.isin(clip.ids,list(range(1,16))+[255]).all():raise ValueError('Noncanonical semantic ID')
    if clip.depth.dtype!=np.float32 or not (np.isfinite(clip.depth)&(clip.depth>=0)).all():raise ValueError('Bad metric depth')
    if not (clip.depth[clip.valid]>0).all():raise ValueError('Valid depth must be positive')
    # Reprojection may adjust valid depth slightly, but local methods may never
    # discard an original hit, and no existing far values are truncated.
    if (original.valid&~clip.valid).any():raise ValueError('Repair discarded valid hit')


def repair(clip):
    """Clip (ids with empty 0 already turned into 255, camera-Z depth, validity, cameras) -> repaired Clip, stats."""
    plane=robust_road_plane(clip,closing_metres=.5,max_hole_metres2=12.)
    out=expand_road_labels(clip,plane,other_radius=6.,minor_radius=.75,height_tolerance=.10)
    out,_,_=repair_surfaces(out,plane,height_tolerance=.13,fill_distance_limit=90.)
    out=reproject_consensus(spatial(out))
    validate(clip,out)
    return out,dict(road_plane=plane is not None,seg_changed_fraction=float((out.ids!=clip.ids).mean()),
                    new_valid_fraction=float((out.valid&~clip.valid).mean()))
