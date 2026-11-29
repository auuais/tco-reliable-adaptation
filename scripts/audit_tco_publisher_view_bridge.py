"""Find track-supported bridge views without depth references, learned features or model scores."""
import argparse
from itertools import combinations
from pathlib import Path

from audit_tco_reference_camera_consistency import catalog
import numpy as np
from PIL import Image
from tco_final_ln_protocol import ROOT,read,seal,sha


DESIGN=ROOT/"manifests/tco_publisher_view_bridge_v1.json"
PUBLIC=ROOT/"results/tco_frontier_v1/publisher_view_bridge"
ORIGINAL=(0,5,10,15,20)


def prepare_tracks(xy,extrinsic,meta):
    width,height,K=meta
    keys=np.array(sorted(xy),dtype=np.int64)
    pts=np.array([xy[i] for i in keys],dtype=np.float64).reshape(-1,3)
    screen=pts[:,:2]/[width,height]
    valid=np.all((screen>=0)&(screen<1),axis=1)
    keys,pts,screen=keys[valid],pts[valid],screen[valid]
    grid=(screen*4).astype(np.int64)
    cells=grid[:,1]*4+grid[:,0]
    rays=pts@np.linalg.inv(K).T@extrinsic[:,:3]
    rays/=np.linalg.norm(rays,axis=1,keepdims=True)
    return keys,cells,rays


def footprint(cells):
    return [int(len(np.unique(k))) for k in (cells,cells//4,cells%4)]


def edge_info(a,b):
    ka,ca,ra=a;kb,cb,rb=b
    shared,ia,ib=np.intersect1d(ka,kb,assume_unique=True,return_indices=True)
    med=None
    if len(shared):
        x,y=ra[ia],rb[ib]
        med=float(np.median(np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y),axis=1),(x*y).sum(axis=1)))))
    return dict(count=len(shared),a_grid=footprint(ca[ia]),b_grid=footprint(cb[ib]),median_parallax_deg=med)


def graph(edges,k):
    return {(a,b):v["count"] for (a,b),v in edges.items() if v["count"]>=k and v["median_parallax_deg"]>=1 and
            all(grid[0]>=4 and grid[1]>=2 and grid[2]>=2 for grid in (v["a_grid"],v["b_grid"]))}


def components(nodes,edges):
    remaining=set(nodes);groups=[]
    while remaining:
        group={min(remaining)};todo=list(group)
        remaining-=group
        while todo:
            a=todo.pop()
            nexts={b for b in remaining if (min(a,b),max(a,b)) in edges}
            remaining-=nexts;group|=nexts;todo.extend(nexts)
        groups.append(sorted(group))
    return groups


def best_tree(nodes,edges):
    """Maximum-weight tree by Kruskal; its weakest link attains maximal bottleneck."""
    possible=sorted(((edges[a,b],a,b) for a,b in combinations(sorted(nodes),2) if (a,b) in edges),
                    key=lambda e:(-e[0],e[1],e[2]))
    if len(possible)<len(nodes)-1:
        return None
    parent={a:a for a in nodes}
    def leader(a):
        while a!=parent[a]:
            a=parent[a]
        return a
    chosen=[]
    for count,a,b in possible:
        u,v=leader(a),leader(b)
        if u!=v:
            parent[u]=v;chosen.append([a,b,count])
            if len(chosen)==len(nodes)-1:
                return chosen
    return None


def rank_tree(tree):
    return (-min(e[2] for e in tree),-sum(e[2] for e in tree))


def additions(n,edges,original=ORIGINAL):
    extra=sorted(set(range(n))-set(original))
    tested={}
    for count in range(5):
        best=None;win=None;total=0;connected=0
        for add in combinations(extra,count):
            total+=1
            nodes=tuple(sorted(original+add))
            tree=best_tree(nodes,edges)
            if tree is None:
                continue
            connected+=1
            rank=(not all(original[0]<=a<=original[-1] for a in add),*rank_tree(tree),add)
            if best is None or rank<best:
                best=rank;win=dict(added=list(add),frames=list(nodes),tree=tree)
        tested[str(count)]=dict(examined=total,connected=connected)
        if win is not None:
            return dict(minimum=count,selected=win,candidates_by_count=tested)
    return dict(minimum=None,selected=None,candidates_by_count=tested)


def same_size(n,edges,original=ORIGINAL):
    groups=components(original,edges)
    a,b=original[0],original[-1]
    searched={}
    for name,pool in (("within_original_span",range(a,b+1)),("whole_sequence",range(n))):
        best=None;win=None; total=0;connected=0
        for inner in combinations(sorted(set(pool)-{a,b}),len(original)-2):
            v=tuple(sorted((a,b,*inner)))
            if not all(set(v).intersection(g) for g in groups):
                continue
            total+=1
            tr=best_tree(v,edges)
            if tr is None:
                continue
            connected+=1; retained=len(set(v)&set(original))
            rank=(-retained,*rank_tree(tr),sum(abs(x-y) for x,y in zip(v,original)),v)
            if best is None or rank<best:
                best=rank;win=dict(frames=list(v),tree=tr,shared_original_frames=sorted(set(v)&set(original)),
                    removed=sorted(set(original)-set(v)),added=sorted(set(v)-set(original)))
        searched[name]=dict(eligible_subsets=total,connected=connected)
        if win is not None:
            return dict(selected=win,search_domain=name,searched=searched)
    return dict(selected=None,search_domain=None,searched=searched)


def scene(root,room):
    raw=root/"preparation/tco_one_percent_eth3d/raw"/room/room
    directory=raw/"dslr_calibration_undistorted"
    rgb=root/"data/eth3d"/room/"images/custom_undistorted"
    files=sorted(rgb.glob("*.JPG"))
    names=[p.name for p in files]
    poses,cameras,tracks=catalog(directory,set(names))
    if set(names)!=set(poses) or set(names)!=set(tracks) or len(names)<=20:
        raise ValueError("Different RGB inventory and publisher cameras/tracks for "+room)
    local=[]
    for name in names:
        camera,pose=poses[name]
        local.append(prepare_tracks(tracks[name],pose,cameras[camera]))
    edges={(a,b):edge_info(local[a],local[b]) for a,b in combinations(range(len(names)),2)}
    primary=graph(edges,30)
    min_added=additions(len(names),primary); alternative=same_size(len(names),primary)
    choices={"original":list(ORIGINAL)}
    if min_added["selected"]:
        choices["all_original_plus_bridge"]=min_added["selected"]["frames"]
    if alternative["selected"]:
        choices["five_view_control"]=alternative["selected"]["frames"]
    sensitivity={}
    for threshold in (15,30,60,100):
        g=graph(edges,threshold)
        sensitivity[str(threshold)]={k:dict(components=components(f,g),tree=best_tree(f,g),
                    supported_edges=sum((a,b) in g for a,b in combinations(f,2))) for k,f in choices.items()}
    selection={}
    for i in sorted({v for f in choices.values() for v in f}):
        name=names[i];camera_id,pose=poses[name];w,h,K=cameras[camera_id]
        source=raw/"images/dslr_images_undistorted"/name
        with Image.open(files[i]) as image:
            if image.size!=(w,h) or image.format!="JPEG":
                raise ValueError("Local RGB raster and publisher camera disagree")
        digest=sha(files[i])
        if not source.is_file() or (not files[i].samefile(source) and sha(source)!=digest):
            raise ValueError("Prepared RGB differs from publisher RGB")
        # No reference content is opened. These booleans are stage-readiness information only.
        selection[str(i)]=dict(filename=name,rgb_sha256=digest,bytes=files[i].stat().st_size,raw_wh=[w,h],
            prepared_rgb_rel=(Path("data/eth3d")/room/"images/custom_undistorted"/name).as_posix(),
            publisher_camera_id=camera_id,undistorted_K=K.tolist(),world_to_camera=pose.tolist(),
            prepared_camera_exists=(root/"data/eth3d"/room/"custom_undistorted_cam"/(Path(name).stem+".npz")).is_file(),
            prepared_depth_exists=(root/"data/eth3d"/room/"ground_truth_depth/custom_undistorted"/name).is_file(),
            publisher_depth_file_present=(raw/"ground_truth_depth/dslr_images"/name).is_file())
    return dict(scene=room,frame_count=len(files),frame_index_to_filename=names,
        original_components=components(ORIGINAL,primary),all_frame_components=components(range(len(names)),primary),
        consecutive_registered_counts=[dict(a=a,b=b,**edges[a,b]) for a,b in zip(ORIGINAL,ORIGINAL[1:])],
        minimum_additions=min_added,equal_five_control=alternative,sensitivity=sensitivity,
        selected_inputs=selection,publisher_text_hashes={n:sha(directory/n) for n in ("images.txt","cameras.txt")},
        edge_table=dict(columns=["frame_a","frame_b","distinct_tracks","cells_a","rows_a","cols_a","cells_b","rows_b","cols_b","median_parallax_degrees"],
            rows=[[a,b,v["count"],*v["a_grid"],*v["b_grid"],v["median_parallax_deg"]] for (a,b),v in edges.items()]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("E:/ResearchData/TCO"));p.add_argument("--publish",action="store_true")
    args=p.parse_args()
    design=read(DESIGN)
    if tuple(design["original_frames"])!=ORIGINAL:
        raise ValueError("Registered source set changed")
    r=dict(selection_policy_sha256=sha(DESIGN),code_sha256=sha(Path(__file__)),
           publisher_catalog_parser_sha256=sha(ROOT/"scripts/audit_tco_reference_camera_consistency.py"),
           scenes={room:scene(args.data,room) for room in design["scenes"]},
           cloud_cost_usd=0,model_predictions_read=0,ground_truth_depth_files_read=0)
    if args.publish:
        seal(PUBLIC/"input_only.json",r)
    for k,v in r["scenes"].items():
        print(k,v["original_components"],v["minimum_additions"],v["equal_five_control"],flush=True)
