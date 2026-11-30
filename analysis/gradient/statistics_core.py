"""Exact-tie, bounded-memory CPU statistics for normalized unified-grid records."""
from __future__ import annotations
from fractions import Fraction
import math
import numpy as np

N_CFG=16; N_VICTIM=2; N_SOURCE=50; N_IMAGE=100; N_CELL=256
FORMAL_ROWS=25_088*N_IMAGE
SEEDS={"image":20260923,"source_config":20260924,"same_method":20260925}


def _weights(weights, n):
    w=np.ones(n,dtype=np.float64) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(n,) or not np.isfinite(w).all() or (w<0).any():
        raise ValueError("weights must be finite, nonnegative, and match observations")
    return w

def _rank_key_array(x):
    a=np.asarray(x)
    if a.ndim!=1: raise ValueError("rank keys must be 1-D")
    # Object/int/Fraction keys retain their comparison semantics. Float keys stay
    # float64 with exact equality only (no tolerance or rounding).
    if a.dtype.kind=='f' and not np.isfinite(a).all(): raise ValueError("rank keys must be finite")
    return a

def weighted_midrank(x, weights=None):
    """Weighted empirical mid-CDF ranks in O(n log n), preserving exact ties."""
    a=_rank_key_array(x); w=_weights(weights,len(a)); total=float(w.sum())
    out=np.full(len(a),np.nan,dtype=np.float64)
    if total==0: return out
    order=np.argsort(a,kind='stable'); s=a[order]; sw=w[order]
    starts=np.r_[0,1+np.flatnonzero(s[1:]!=s[:-1])]; ends=np.r_[starts[1:],len(s)]
    masses=np.add.reduceat(sw, starts)
    before=np.r_[0., np.cumsum(masses[:-1])]
    out[order]=np.repeat((before+.5*masses)/total, ends-starts)
    return out

def weighted_pearson(x,y,weights=None):
    x=np.asarray(x,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    if x.ndim!=1 or y.shape!=x.shape: raise ValueError("x,y must be matching 1-D arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError("Pearson values must be finite")
    w=_weights(weights,len(x)); positive=w>0
    if positive.sum()<2:return np.nan
    w=w[positive]; w/=w.sum(); x=x[positive]; y=y[positive]
    dx=x-np.dot(w,x); dy=y-np.dot(w,y)
    vx=np.dot(w,dx*dx); vy=np.dot(w,dy*dy)
    if np.all(x==x[0]) or np.all(y==y[0]) or vx==0 or vy==0:return np.nan
    return float(np.dot(w,dx*dy)/np.sqrt(vx*vy))

def weighted_spearman(x,y,weights=None):
    x=_rank_key_array(x); y=_rank_key_array(y)
    if x.shape!=y.shape:raise ValueError("x,y must match")
    w=_weights(weights,len(x))
    if not np.any(w>0): return np.nan
    return weighted_pearson(weighted_midrank(x,w),weighted_midrank(y,w),w)

def outcomes(bit_errors,bits):
    e,b=np.asarray(bit_errors),np.asarray(bits)
    if not np.issubdtype(e.dtype,np.integer) or np.any((e<0)|(e>b)):raise ValueError("invalid integer bit_errors")
    if np.any(~np.isin(b,(20,30))):raise ValueError("only 20/30 bits supported")
    lo=np.where(b==20,2,5); hi=np.where(b==20,18,25); ev=(e>=lo)&(e<=hi); m=np.minimum(e-lo,hi-e)
    return {"evasion":ev.astype(float),"er":ev.astype(float),"margin_bits":m,"lower_tail_bits2":(m<=2).astype(float)}

def normalize_source_weights(weights, cfg_method, *, n_victims=2):
    """[cfg,50] multiplicities -> [victim,cfg,eligible-source], normalized; zero is NA."""
    w=np.asarray(weights,dtype=np.float64); methods=np.asarray(cfg_method)
    if w.ndim!=2 or w.shape[1]!=50 or methods.shape!=(w.shape[0],):raise ValueError("expected [cfg,50] and cfg method labels")
    if not np.isfinite(w).all() or (w<0).any():raise ValueError("invalid source multiplicities")
    if n_victims != 2: raise ValueError("the design has exactly two victim indices")
    result=np.zeros((n_victims,w.shape[0],50),dtype=float)
    for vi in range(n_victims):
        keep=np.arange(50)!=vi
        z=w[:,keep]; sums=z.sum(axis=1,keepdims=True)
        result[vi][:,keep]=np.divide(z,sums,out=np.full_like(z,np.nan),where=sums>0)
    return result

def same_method_source_weights(weights, cfg_method, victim_index):
    """Map two independent method pools [method,50] into [cfg,eligible source]."""
    w=np.asarray(weights,dtype=float); m=np.asarray(cfg_method); vi=int(victim_index)-1
    if w.shape!=(2,50) or m.ndim!=1 or vi not in (0,1):raise ValueError("invalid same-method inputs")
    if not np.isfinite(w).all() or (w<0).any():raise ValueError("invalid weights")
    out=np.empty((len(m),49))
    for c,method in enumerate(m):
        if method not in (0,1):raise ValueError("method labels must map to 0/1")
        z=w[int(method),np.arange(50)!=vi]; s=z.sum(); out[c]=z/s if s else np.nan
    return out

def _finite_cell_arrays(x,y,w, *, require_complete=True):
    finite=np.isfinite(x)&np.isfinite(y)
    positive=w>0
    if require_complete and np.any(positive&~finite):raise ValueError("invalid outcome in positively weighted cell")
    valid=positive&finite
    if not valid.any():return None
    return valid

def _within_one(x,y,w):
    # Normalize source multiplicities within each cell; each of 256 cells gets 1/256.
    cov=xx=yy=0.
    for c in range(x.shape[0]):
        valid=_finite_cell_arrays(x[c],y[c],w[c])
        if valid is None:raise ValueError("empty/zero-weight cell makes within association undefined")
        a=x[c,valid]; b=y[c,valid]; wc=w[c,valid].astype(float); wc/=wc.sum()
        ra=weighted_midrank(a,wc); rb=weighted_midrank(b,wc)
        ra-=np.dot(wc,ra); rb-=np.dot(wc,rb)
        cov+=np.dot(wc,ra*rb)/x.shape[0]; xx+=np.dot(wc,ra*ra)/x.shape[0]; yy+=np.dot(wc,rb*rb)/x.shape[0]
    return float(cov/np.sqrt(xx*yy)) if xx>0 and yy>0 else np.nan

def _config_means(x,y,w):
    xx=[]; yy=[]
    for c in range(x.shape[0]):
        valid=_finite_cell_arrays(x[c],y[c],w[c])
        if valid is None:raise ValueError("empty/zero-weight config cell")
        wc=w[c,valid].astype(float); wc/=wc.sum()
        xx.append(float(np.dot(wc,x[c,valid]))); yy.append(float(np.dot(wc,y[c,valid])))
    return np.asarray(xx),np.asarray(yy)

def _association_set(x,y,w, *, pooled_victims=False, exact_y_cells=None):
    # cell arrays [256,run], equal cell mass; within-run weights normalized per cell
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("association inputs must be complete and finite")
    if np.any(w.sum(axis=1)==0):
        return {"run":np.nan,"config":np.nan,"within":np.nan}
    runw=w/w.sum(axis=1,keepdims=True)
    run=weighted_spearman(x.ravel(),y.ravel(),runw.ravel())
    cx,cy=_config_means(x,y,w)
    if pooled_victims:
        # Victim-major cells: average the two victim estimates before ranking.
        cx=cx.reshape(2,-1).mean(axis=0)
        cy=cy.reshape(2,-1).mean(axis=0)
    if exact_y_cells is not None:
        cy=np.asarray(exact_y_cells)
        if cy.shape != cx.shape: raise ValueError("exact outcome cell keys have wrong shape")
    config=weighted_spearman(cx,cy)
    within=_within_one(x,y,w)
    return {"run":run,"config":config,"within":within}

def rank_associations(x,y,weights=None, *, datasets=None,bits=None,outcome="er", exact=None):
    """Run/config/within associations overall and by dataset x bits; returns combined/v1/v2.

    x/y shape [2,256,runs]. Source weights broadcastable to this shape. Margins
    and lower-tail associations are only exposed in their four strata.
    """
    x=np.asarray(x); y=np.asarray(y)
    if x.shape!=y.shape or x.ndim!=3 or x.shape[:2]!=(2,256):raise ValueError("expected [2,256,runs]")
    if outcome not in ("er","evasion","margin_bits","lower_tail_bits2","cosine","rinf"):raise ValueError("unknown outcome")
    if outcome in ("margin_bits","lower_tail_bits2") and (datasets is None or bits is None):raise ValueError("margin/tail require dataset x bits strata")
    w=np.ones(x.shape,dtype=float) if weights is None else np.broadcast_to(weights,x.shape).astype(float)
    if not np.isfinite(w).all() or (w<0).any():raise ValueError("invalid weights")
    ds=np.zeros(256,dtype=object) if datasets is None else np.asarray(datasets)
    bt=np.zeros(256,dtype=object) if bits is None else np.asarray(bits)
    if ds.shape!=(256,) or bt.shape!=(256,):raise ValueError("stratum labels must be [256]")
    selections={}
    if outcome not in ("margin_bits","lower_tail_bits2"):
        selections["overall"]=np.ones(256,dtype=bool)
    if datasets is not None and bits is not None:
        for d in np.unique(ds):
            for b in np.unique(bt):
                select=(ds==d)&(bt==b)
                if select.any():selections[f"{d}:{b}"]=select
    exact_cells=None
    if exact is not None:
        # Exact run means supplied as integral numerator/common denominator.
        # Source weights here MUST be integral multiplicities (not normalized floats).
        numerator=np.asarray(exact["numerator"])
        denominator=exact["denominator"]
        if numerator.shape!=y.shape or not np.issubdtype(numerator.dtype,np.integer):
            raise ValueError("exact numerator must be an integer array matching runs")
        if not isinstance(denominator,(int,np.integer)) or denominator<=0 or np.any(w!=np.floor(w)):
            raise ValueError("exact keys require positive integer denominator and integer multiplicities")
        if not np.allclose(y,numerator/denominator,rtol=0,atol=1e-14):
            raise ValueError("exact keys do not represent the supplied outcomes")
        exact_cells=np.empty((2,256),dtype=object)
        for v in range(2):
            for c in range(256):
                ints=[int(z) for z in w[v,c]]; total=sum(ints)
                exact_cells[v,c]=Fraction(sum(a*int(b) for a,b in zip(ints,numerator[v,c])),total*int(denominator)) if total else None
    per=[{},{}]; combined={}
    for name,select in selections.items():
        for v in range(2):
            keys=None if exact_cells is None else exact_cells[v,select]
            per[v][name]=_association_set(x[v,select],y[v,select],w[v,select],exact_y_cells=keys)
        xx=x[:,select].reshape(-1,x.shape[-1]); yy=y[:,select].reshape(xx.shape); ww=w[:,select].reshape(xx.shape)
        keys=None
        if exact_cells is not None and all(z is not None for z in exact_cells[:,select].flat):
            keys=np.array([(a+b)/2 for a,b in zip(exact_cells[0,select],exact_cells[1,select])],dtype=object)
        combined[name]=_association_set(xx,yy,ww,pooled_victims=True,exact_y_cells=keys)
    return {"combined":combined,"victim1":per[0],"victim2":per[1]}

def configuration_coefficients(metadata):
    """Create matrix/shell/pure/balanced/matched-vs-15 coefficient maps from cfg metadata."""
    if len(metadata)!=16:raise ValueError("need 16 configuration metadata records")
    fields=("method","arch","bits","dataset")
    vals=[[m[f] for f in fields] for m in metadata]
    if len({tuple(v) for v in vals}) != 16 or any(len({v[i] for v in vals}) != 2 for i in range(4)):
        raise ValueError("metadata must enumerate the complete four-binary-factor grid")
    c=np.zeros((14,16,16),dtype=float); # estimands x victim cfg x source cfg
    masks=np.zeros((16,16),dtype=np.int8)
    for v in range(16):
        for s in range(16): masks[v,s]=sum((1<<(3-i)) for i,f in enumerate(fields) if vals[v][i]!=vals[s][i])
    # shell equal configuration-pair weight within each mismatch-count shell
    for k in range(5):
        sel=np.array([int(m).bit_count()==k for m in masks.flat]).reshape(16,16)
        if sel.any():c[k,sel]=1/sel.sum()
    # one-factor directed pure contrasts: M0 - M1, signed by whether differing factor
    for f in range(4):
        bit=1<<(3-f); c[5+f]=((masks==0).astype(float)-(masks==bit).astype(float))/16
        c[9+f]=np.where((masks&bit)==0,1.,-1.)/(16*8)
    # matched versus equal-weight average of all 15 mismatch shells, not pairs pooled
    c[13]=c[0]-(4*c[1]+6*c[2]+4*c[3]+c[4])/15
    return {"estimand_names":("shell0","shell1","shell2","shell3","shell4","pure_method","pure_arch","pure_bits","pure_dataset","balanced_method","balanced_arch","balanced_bits","balanced_dataset","matched_vs15"),"coefficients":c,"mismatch_masks":masks}

def summarize_hierarchy(cells, metadata):
    """Cells [victim=2,victim_cfg=16,source_cfg=16,metric...] -> explicit estimates."""
    a=np.asarray(cells,dtype=float)
    if a.shape[:3]!=(2,16,16):raise ValueError("cells must begin [2,16,16]")
    maps=configuration_coefficients(metadata); coeff=maps["coefficients"]
    # equal two-victim mean, retaining undefined required cells
    per={"victim1":a[0],"victim2":a[1],"combined":np.mean(a,axis=0)}
    out={}
    for vk,arr in per.items():
        metric_shape=arr.shape[2:]
        estimates=[]
        for q,c in enumerate(coeff):
            used=c!=0
            if not np.isfinite(arr[used]).all(): estimates.append(np.full(metric_shape,np.nan)); continue
            estimates.append(np.tensordot(c,arr,axes=((0,1),(0,1))))
        out[vk]={"matrix":arr.copy(),"shell_pure_balanced_matched":np.asarray(estimates)}
        # dataset subsets preserve only victim configurations in each dataset
        out[vk]["dataset"]={}
        for d in dict.fromkeys(m["dataset"] for m in metadata):
            ids=[i for i,m in enumerate(metadata) if m["dataset"]==d]
            # Stratify by victim domain; keep all sixteen source configurations.
            out[vk]["dataset"][d]=arr[ids].copy()
    return out

def draw_weights(replicates=10000):
    if replicates<1:raise ValueError("replicates must be positive")
    rng=lambda seed:np.random.Generator(np.random.PCG64(seed))
    return {"image":rng(SEEDS["image"]).multinomial(100,np.full(100,.01),(replicates,2)).astype(np.int16),"source_config":rng(SEEDS["source_config"]).multinomial(50,np.full(50,.02),(replicates,16)).astype(np.int16),"same_method":rng(SEEDS["same_method"]).multinomial(50,np.full(50,.02),(replicates,2)).astype(np.int16)}

def interval(samples):
    a=np.asarray(samples,dtype=float)
    if not np.isfinite(a).all():return {"available":False,"invalid_replicates":int((~np.isfinite(a)).sum())}
    lo,hi=np.quantile(a,[.025,.975],method="linear");return {"available":True,"lower":float(lo),"upper":float(hi)}

def validate_rows(rows, *, formal=True, manifest=None):
    """Diagnostic row checks only; use the columnar adapter for formal authorization."""
    if formal:
        raise ValueError("formal analysis requires verified columnar adapter output; row dictionaries cannot authorize it")
    required=("victim_cfg","victim_ckpt_sha256","victim_index","source_cfg","source_ckpt_sha256","dataset","bits","image_id","source_index","message_sha256","input_sha256","bit_errors","cosine","rinf","canonical_binding","receipt_id")
    seen=set(); image_ids={}; pair_counts={}; source_hashes={}; row_count=0
    for i,row in enumerate(rows):
        if not isinstance(row,dict) or set(required)-row.keys():raise ValueError(f"row {i} missing normalized fields")
        vc,vi,sc,si=(row[k] for k in ("victim_cfg","victim_index","source_cfg","source_index"))
        if not (isinstance(vc,int) and 0<=vc<16 and isinstance(sc,int) and 0<=sc<16 and vi in (1,2) and 1<=si<=50):raise ValueError(f"invalid cfg/index at row {i}")
        if vi==si:raise ValueError(f"self source at row {i}")
        pair=(vc,vi,sc,si)
        if row["dataset"] not in ("DB","MJ") or row["bits"] not in (20,30):raise ValueError(f"invalid metadata at row {i}")
        if not row["canonical_binding"] or not row["receipt_id"]:raise ValueError(f"missing verified canonical binding/receipt at row {i}")
        shkey=(sc,si); old=source_hashes.setdefault(shkey,row["source_ckpt_sha256"])
        if old!=row["source_ckpt_sha256"]:raise ValueError(f"source hash mapping conflict at row {i}")
        # dataset-qualified image key: identical labels across DB/MJ remain distinct.
        imkey=(row["dataset"],vc,vi,row["image_id"])
        ih=(row["message_sha256"],row["input_sha256"],row["canonical_binding"])
        old=image_ids.setdefault(imkey,ih)
        if old!=ih:raise ValueError(f"message/input canonical hash conflict at row {i}")
        key=pair+(row["dataset"],row["image_id"])
        if key in seen:raise ValueError(f"duplicate run/image row {i}")
        seen.add(key); pair_counts[pair]=pair_counts.get(pair,0)+1
        outcomes(np.asarray([row["bit_errors"]]),np.asarray([row["bits"]]))
        if not np.isfinite(row["cosine"]) or not np.isfinite(row["rinf"]):raise ValueError(f"invalid similarity at row {i}")
        row_count+=1
    return {"mode":"partial","rows":row_count,"coverage_pairs":len(pair_counts)/25088,"effects_available":False}
