import sys,os
sys.path.insert(0,'/private/tmp/biocell-analysis-deps');os.environ['MPLCONFIGDIR']='/private/tmp/biocell-mpl'
from pathlib import Path
import numpy as np,json,zarr,collections,hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];p=root/'biohub-cell-tracking-during-development';out=root/'analysis'
rows=[];motion=[];errors=collections.Counter();dts=collections.Counter();frames=[]
for f in sorted((p/'train').glob('*.geff')):
 g=zarr.open_group(str(f),mode='r');ids=np.array(g['nodes/ids']);coords=np.column_stack([np.array(g[f'nodes/props/{k}/values']) for k in ['t','z','y','x']]);edges=np.array(g['edges/ids']);lookup={int(v):i for i,v in enumerate(ids)}
 errors['duplicate_node_ids']+=len(ids)-len(lookup);errors['invalid_coordinates']+=int(np.sum(np.any((coords<0)|(coords>=np.array([100,64,256,256])),axis=1)))
 valid=np.array([int(a) in lookup and int(b) in lookup for a,b in edges]);errors['dangling_edges']+=int((~valid).sum());ix=np.array([[lookup[int(a)],lookup[int(b)]] for a,b in edges[valid]])
 delta=coords[ix[:,1]]-coords[ix[:,0]];dts.update(delta[:,0].tolist());dist=np.linalg.norm(delta[:,1:]*[1.625,.40625,.40625],axis=1);motion.extend(dist[delta[:,0]==1].tolist())
 oc=collections.Counter(edges[:,0].tolist());ic=collections.Counter(edges[:,1].tolist());div=sum(v==2 for v in oc.values());errors['outdegree_gt2']+=sum(v>2 for v in oc.values());errors['indegree_gt1']+=sum(v>1 for v in ic.values())
 count=np.bincount(coords[:,0],minlength=100);frames.extend(count.tolist());est=g.attrs['geff']['extra']['estimated_number_of_nodes'];rows.append(dict(dataset=f.stem,embryo=f.stem.split('_')[0],nodes=len(ids),edges=len(edges),divisions=div,estimated_nodes=est,frames_labeled=int((count>0).sum()),median_motion_um=float(np.median(dist))))
summary={'errors':dict(errors),'edge_time_gaps':dict(dts),'motion_um_percentiles':dict(zip(['0','25','50','75','90','95','99','100'],np.percentile(motion,[0,25,50,75,90,95,99,100]).tolist())),'labeled_nodes_per_frame_percentiles':np.percentile(frames,[0,25,50,75,100]).tolist(),'divisions_total':sum(r['divisions'] for r in rows),'videos_without_divisions':sum(r['divisions']==0 for r in rows),'frames_labeled_range':[min(r['frames_labeled'] for r in rows),max(r['frames_labeled'] for r in rows)]}
for emb in ['44b6','6bba']:summary[emb]={'divisions':sum(r['divisions'] for r in rows if r['embryo']==emb)}
# Three videos spanning low/median/high estimated density for each embryo, one middle frame each.
selected=[]
for emb in ['44b6','6bba']:
 subset=sorted([r for r in rows if r['embryo']==emb],key=lambda r:r['estimated_nodes']);selected += [subset[i] for i in [0,len(subset)//2,-1]]
fig,axs=plt.subplots(2,3,figsize=(13,9));ims=[]
for ax,r in zip(axs.flat,selected):
 a=zarr.open_array(str(p/'train'/f"{r['dataset']}.zarr"/'0'),mode='r');vol=np.array(a[50]);mip=vol.max(axis=0);lo,hi=np.percentile(mip,[1,99.7]);ax.imshow(mip,cmap='gray',vmin=lo,vmax=hi)
 g=zarr.open_group(str(p/'train'/f"{r['dataset']}.geff"),mode='r');t=np.array(g['nodes/props/t/values']);y=np.array(g['nodes/props/y/values']);x=np.array(g['nodes/props/x/values']);ax.scatter(x[t==50],y[t==50],s=38,facecolors='none',edgecolors='#ff8247',linewidths=.8);ax.set_title(f"{r['dataset']} | frame 50\n{(t==50).sum()} labels; ~{r['estimated_nodes']/100:.0f} cells/frame*",fontsize=10);ax.axis('off');ims.append({'dataset':r['dataset'],'percentiles':np.percentile(vol,[0,1,50,95,99,99.9,100]).tolist(),'zero_fraction':float((vol==0).mean())})
fig.suptitle('Z-axis maximum projections — circles mark sparse ground-truth centroids',fontsize=14);fig.text(.5,.02,'Each panel uses its own contrast scale. *Metadata total divided by 100; not a measured frame count.',ha='center',fontsize=10);fig.tight_layout(rect=[0,.04,1,.96],h_pad=2.5);fig.savefig(out/'sample_frames.png',dpi=160);plt.close(fig)
summary['image_samples']=ims
# Verify visible test copies byte-for-byte, all chunks and metadata.
summary['test_identical_to_train']={}
for f in (p/'test').glob('*.zarr'):
 train=p/'train'/f.name; same=True
 for q in f.rglob('*'):
  if q.is_file():
   other=train/q.relative_to(f)
   if not other.exists() or hashlib.sha256(q.read_bytes()).digest()!=hashlib.sha256(other.read_bytes()).digest():same=False;break
 summary['test_identical_to_train'][f.stem]=same
(out/'dataset_statistics.json').write_text(json.dumps(summary,indent=2));(out/'per_video_statistics.json').write_text(json.dumps(rows,indent=2));print(json.dumps(summary,indent=2))
