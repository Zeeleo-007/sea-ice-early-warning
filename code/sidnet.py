
"""Cross-modal TCN forecaster for sea ice deformation (reduced study).
Streams: wind (W), strain (S), ice temperature (T). Variants: 'W', 'WS' (reference), 'WST' (full)."""
import sys,os,math,time,json,numpy as np,torch,torch.nn as nn
torch.set_num_threads(1)
HZ=[1,2,4,8]            # forecast horizons in 3-h steps: 3, 6, 12, 24 h
L=24                    # 72-h history in 3-h tokens
def load(C):
    d=np.load(C+'/dataset.npz'); return {k:d[k] for k in d.files}
def splits(gt):
    t=gt.astype('datetime64[s]')
    tr=t<np.datetime64('2020-02-01'); va=(t>=np.datetime64('2020-02-02'))&(t<np.datetime64('2020-03-01')); te=(t>=np.datetime64('2020-03-02'))&(t<np.datetime64('2020-05-16'))
    return tr,va,te
class Data:
    def __init__(s,C):
        d=load(C); s.d=d; ST=d['ST'].copy(); NT=ST.shape[1]; s.NT=NT; s.tr,s.va,s.te=splits(d['gt'])
        v=ST[:,:,4]>0
        # standardise with training months only
        def z(x,m): 
            mu=x[m].mean(0); sd=x[m].std(0)+1e-6; return (x-mu)/sd
        trm=v&s.tr[None,:]
        ST[:,:,:4]=np.where(v[:,:,None],z(ST[:,:,:4],trm),0); s.ST=torch.tensor(ST)
        s.WF=torch.tensor(z(d['WF'],s.tr))
        F=d['THF']; ok=np.isfinite(F).all(2); m=ok&s.tr[None,:]; mu=F[m].mean(0); sd=F[m].std(0)+1e-6
        s.THF=torch.tensor(np.where(ok[:,:,None],(F-mu)/sd,0).astype(np.float32)); s.THA=torch.tensor(np.where(ok,d['THA'],0).astype(np.float32)); s.THok=torch.tensor(ok)
        s.near=torch.tensor(d['near']); s.dist=torch.tensor(d['dist'])
        TG=d['TG']; s.tmu=np.nanmean(TG[:,s.tr]); s.tsd=np.nanstd(TG[:,s.tr]); s.TG=torch.tensor((TG-s.tmu)/s.tsd)
        cnt=np.zeros_like(v,dtype=int); cs=np.cumsum(v,1); cnt[:,L-1:]=cs[:,L-1:]-np.concatenate([np.zeros((v.shape[0],1),int),cs[:,:-L]],1)
        ok_w=v&(cnt>=18); ok_w[:,:L-1]=False; s.okw=ok_w
        ev=d['ev']; quiet=np.ones(NT,bool)
        for e in ev: quiet[max(e-8,0):e+9]=False
        s.quiet=quiet; s.ev=ev
    def index(s,mask_t,need_target=False):
        a,t=np.where(s.okw&mask_t[None,:]); return torch.tensor(a),torch.tensor(t)
    def batch(s,a,t):
        idx=t[:,None]+torch.arange(-L+1,1)[None,:]                       # B,24
        S=s.ST[a[:,None],idx]                                            # B,24,5
        Wd=s.WF[idx]                                                     # B,24,6
        ch=s.near[a,t]; ti=t[:,None]+torch.arange(-22,1,2)[None,:]       # B,12
        ok=s.THok[ch[:,None],ti]&(s.dist[a,t]<=40)[:,None]
        Tf=s.THF[ch[:,None],ti]*ok[:,:,None]; age=(t[:,None]-ti)*3.0+s.THA[ch[:,None],ti]
        Tt=torch.cat([Tf,(s.dist[a,t]/40)[:,None,None].expand(-1,12,1)*ok[:,:,None],ok[:,:,None].float()],2)  # B,12,8
        ys=[]
        for h in HZ:
            tt=torch.clamp(t+h,max=s.NT-1); y=s.TG[a,tt]; y=torch.where((t+h)<s.NT,y,torch.full_like(y,float('nan'))); ys.append(y)
        return S,Wd,Tt,age,torch.stack(ys,1)
def age_emb(age,dim):
    i=torch.arange(dim//2,dtype=torch.float32); f=torch.exp(-math.log(200.0)*i/(dim//2)); x=age[...,None]*f
    return torch.cat([torch.sin(x),torch.cos(x)],-1)
class TCN(nn.Module):
    def __init__(s,din,w=48,p=0.2):
        super().__init__(); s.inp=nn.Linear(din,w); s.mask=nn.Parameter(torch.zeros(w)); s.w=w
        s.convs=nn.ModuleList([nn.Conv1d(w,w,3,dilation=d) for d in (1,2,4)]); s.pads=[2,4,8]; s.drop=nn.Dropout(p)
    def forward(s,x,age,m=None):
        h=s.inp(x)
        if m is not None: h=torch.where(m[:,:,None],s.mask.expand_as(h),h)
        h=h+age_emb(age,s.w); h=h.transpose(1,2)
        for c,pd in zip(s.convs,s.pads):
            h=h+s.drop(torch.relu(c(nn.functional.pad(h,(pd,0)))))
        return h.transpose(1,2)
class Net(nn.Module):
    def __init__(s,variant,w=48,p=0.2):
        super().__init__(); s.v=variant; s.w=w
        s.enc=nn.ModuleDict({'W':TCN(6,w,p)}); 
        if 'S' in variant: s.enc['S']=TCN(5,w,p)
        if 'T' in variant: s.enc['T']=TCN(8,w,p)
        s.temb=nn.ParameterDict({k:nn.Parameter(torch.randn(w)*0.02) for k in s.enc}); s.q=nn.Parameter(torch.randn(1,1,w)*0.02)
        s.att=nn.MultiheadAttention(w,4,dropout=p,batch_first=True)
        s.head=nn.Sequential(nn.Linear(w,w),nn.ReLU(),nn.Dropout(p),nn.Linear(w,2*len(HZ)))
        s.rec=nn.ModuleDict({k:nn.Sequential(nn.Linear(2*w,w),nn.ReLU(),nn.Linear(w,{'W':6,'S':5,'T':8}[k])) for k in s.enc})
    def encode(s,S,Wd,Tt,age,masks=None):
        a3=torch.arange(L-1,-1,-1,dtype=torch.float32)[None,:].expand(S.shape[0],-1)*3.0
        xs={'W':(Wd,a3),'S':(S,a3),'T':(Tt,age)}; hs={}
        for k in s.enc:
            x,a=xs[k]; hs[k]=s.enc[k](x,a,None if masks is None else masks[k])+s.temb[k]
        allh=torch.cat([hs[k] for k in s.enc],1); f,_=s.att(s.q.expand(allh.shape[0],-1,-1),allh,allh)
        return hs,f[:,0]
    def forward(s,S,Wd,Tt,age):
        _,f=s.encode(S,Wd,Tt,age); o=s.head(f); n=len(HZ); return o[:,:n],o[:,n:].clamp(-6,4)
    def recon_loss(s,S,Wd,Tt,age,ratio):
        xs={'W':Wd,'S':S,'T':Tt}; masks={k:(torch.rand(xs[k].shape[:2])<ratio) for k in s.enc}
        hs,f=s.encode(S,Wd,Tt,age,masks); loss=0
        for k in s.enc:
            out=s.rec[k](torch.cat([hs[k],f[:,None,:].expand(-1,hs[k].shape[1],-1)],2)); m=masks[k]
            loss=loss+((out-xs[k])**2)[m].mean()
        return loss/len(s.enc)
def nll(mu,lv,y):
    m=torch.isfinite(y); y=torch.where(m,y,torch.zeros_like(y)); l=0.5*(lv+(y-mu)**2/torch.exp(lv)); return (l*m).sum()/m.sum().clamp(min=1), (l*m).sum(0)/m.sum(0).clamp(min=1)
def run(C,variant,seed,pretrain=True,max_ep=25,pre_ep=8,bs=256,sub=None,log=print):
    torch.manual_seed(seed); np.random.seed(seed); D=Data(C); net=Net(variant)
    npar=sum(p.numel() for n,p in net.named_parameters() if not n.startswith('rec'))
    a_tr,t_tr=D.index(D.tr); a_va,t_va=D.index(D.va)
    if sub: 
        k=torch.randperm(len(a_tr))[:sub]; a_tr,t_tr=a_tr[k],t_tr[k]
    qm=torch.tensor(D.quiet)[t_tr]; a_q,t_q=a_tr[qm],t_tr[qm]
    t0=time.time()
    if pretrain:
        opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=0.01)
        for ep in range(pre_ep):
            net.train(); p=torch.randperm(len(a_q)); tot=0;n=0
            for i in range(0,len(p),bs):
                b=p[i:i+bs]; S,Wd,Tt,age,_=D.batch(a_q[b],t_q[b]); loss=net.recon_loss(S,Wd,Tt,age,0.4); opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item();n+=1
            log(f'pre {ep} {tot/n:.4f} {time.time()-t0:.0f}s')
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=0.01); best=1e9; bad=0; state=None
    def evalnll(a,t):
        net.eval(); num=0;den=0
        with torch.no_grad():
            for i in range(0,len(a),4096):
                S,Wd,Tt,age,y=D.batch(a[i:i+4096],t[i:i+4096]); mu,lv=net(S,Wd,Tt,age); m=torch.isfinite(y); yy=torch.where(m,y,torch.zeros_like(y)); l=0.5*(lv+(yy-mu)**2/torch.exp(lv)); num+=(l*m).sum().item(); den+=m.sum().item()
        return num/max(den,1)
    for ep in range(max_ep):
        net.train(); p=torch.randperm(len(a_tr))
        for i in range(0,len(p),bs):
            b=p[i:i+bs]; S,Wd,Tt,age,y=D.batch(a_tr[b],t_tr[b]); mu,lv=net(S,Wd,Tt,age); loss,_=nll(mu,lv,y); opt.zero_grad(); loss.backward(); opt.step()
        v=evalnll(a_va,t_va); log(f'ep {ep} val {v:.4f} {time.time()-t0:.0f}s')
        if v<best-1e-4: best=v; bad=0; state={k:x.clone() for k,x in net.state_dict().items()}
        else:
            bad+=1
            if bad>=5: break
    net.load_state_dict(state); net.eval()
    a_all,t_all=D.index(np.ones(D.NT,bool)); MU=np.full((D.ST.shape[0],D.NT,len(HZ)),np.nan,np.float32); SD=MU.copy()
    with torch.no_grad():
        for i in range(0,len(a_all),4096):
            S,Wd,Tt,age,y=D.batch(a_all[i:i+4096],t_all[i:i+4096]); mu,lv=net(S,Wd,Tt,age)
            MU[a_all[i:i+4096],t_all[i:i+4096]]=(mu*D.tsd+D.tmu).numpy(); SD[a_all[i:i+4096],t_all[i:i+4096]]=(torch.exp(0.5*lv)*D.tsd).numpy()
    return dict(MU=MU,SD=SD,val=best,npar=npar,ntrain=len(a_tr),nquiet=len(a_q),secs=time.time()-t0)
if __name__=='__main__':
    C,variant,seeds,pre=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')],sys.argv[4]=='1'
    sub=int(sys.argv[5]) if len(sys.argv)>5 else None
    for sd in seeds:
        r=run(C,variant,sd,pretrain=pre,sub=sub,log=lambda *a:None)
        tag=f'{variant}_{"pre" if pre else "nopre"}_s{sd}'
        np.savez_compressed(f'{C}/pred_{tag}.npz',MU=r['MU'].astype(np.float16),SD=r['SD'].astype(np.float16))
        print(json.dumps(dict(tag=tag,val=r['val'],npar=r['npar'],ntrain=r['ntrain'],nquiet=r['nquiet'],secs=round(r['secs']))),flush=True)
