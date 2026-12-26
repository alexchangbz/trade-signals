import yfinance as yf, pandas as pd, numpy as np, urllib.request as ur, json as js
from collections import Counter

class ZigZag:
    def __init__(self,pct=0.02):
        self.pct=pct; self.piv=[]; self.ext_i=0; self.ext_v=0.0; self.dirn=1
    def update(self,i,price):
        if self.ext_i==0 and i==0:
            self.ext_i,self.ext_v=i,float(price); return
        p=float(price)
        if self.dirn==1:
            if p>self.ext_v: self.ext_i,self.ext_v=i,p
            elif p<self.ext_v*(1-self.pct):
                self.piv.append((self.ext_i,self.ext_v,"H"))
                self.dirn=-1; self.ext_i,self.ext_v=i,p
        else:
            if p<self.ext_v: self.ext_i,self.ext_v=i,p
            elif p>self.ext_v*(1+self.pct):
                self.piv.append((self.ext_i,self.ext_v,"L"))
                self.dirn=1; self.ext_i,self.ext_v=i,p

def count_legs(piv,l_idx,h_i,l_val,max_retrace=0.786):
    legs=0; prev_up=None; prev_low_v=None; ok=True
    for (pi,pv,k) in [p for p in piv if l_idx<p[0]<h_i]:
        base = prev_low_v if prev_low_v is not None else l_val
        if k=="H":
            up=pv-base
            if up<=0: ok=False; break
            legs+=1; prev_up=up
        else:
            prev_low_v=pv
            if prev_up is not None:
                leg_high=base+prev_up
                retrace=(leg_high-pv)/prev_up
                if retrace>max_retrace: ok=False; break
    return legs,ok

def count_legs_inv(piv,h_idx,l_i,h_val,max_retrace=0.786):
    legs=0; prev_dn=None; prev_high_v=None; ok=True
    for (pi,pv,k) in [p for p in piv if h_idx<p[0]<l_i]:
        base = prev_high_v if prev_high_v is not None else h_val
        if k=="L":
            dn=base-pv
            if dn<=0: ok=False; break
            legs+=1; prev_dn=dn
        else:
            prev_high_v=pv
            if prev_dn is not None:
                leg_low=base-prev_dn
                retrace=(pv-leg_low)/prev_dn
                if retrace>max_retrace: ok=False; break
    return legs,ok


def classify_impulse(piv,ext_i,ext_v,dirn,closes,i,cand_window=60,lookback=45,max_retrace=0.786,min_legs=2,fresh_bars=60):
    # forward impulse: recent swing low -> running/confirmed high beyond prior local highs, >=min_legs up-legs with shallow pullbacks
    lows=[(ii,v) for ii,v,k in piv if k=="L" and ii>=i-cand_window]
    cands=list(lows)
    if dirn==-1: cands.append((ext_i,ext_v))
    px=float(closes.iloc[i])
    for (L_idx,L_val) in sorted(cands,key=lambda t:-t[0]):
        Hs=[(ii,v) for ii,v,k in piv if k=="H" and ii>L_idx]
        H_i=H_val=None
        if dirn==1:
            mx=max([v for _,v in Hs],default=-1)
            if ext_v>mx: H_i,H_val=ext_i,ext_v
            elif Hs: H_i,H_val=max(Hs,key=lambda t:t[0])
        else:
            if Hs: H_i,H_val=max(Hs,key=lambda t:t[0])
        if H_i is None: continue
        if H_i<i-fresh_bars: continue
        if px<=L_val: continue
        prior_highs=[v for ii,v,k in piv if k=="H" and L_idx-lookback<=ii<L_idx]
        if not prior_highs or H_val<=max(prior_highs): continue
        legs,ok=count_legs(piv,L_idx,H_i,L_val,max_retrace)
        if not ok or legs<min_legs: continue
        return {"l_idx":L_idx,"l_val":L_val,"h_i":H_i,"h_val":H_val,"legs":legs}
    return None

def classify_inverse_impulse(piv,ext_i,ext_v,dirn,closes,i,cand_window=60,lookback=45,max_retrace=0.786,min_legs=2,fresh_bars=60):
    # mirror: recent swing high -> running/confirmed low beyond prior local lows, >=min_legs down-legs with shallow bounces
    highs=[(ii,v) for ii,v,k in piv if k=="H" and ii>=i-cand_window]
    cands=list(highs)
    if dirn==1: cands.append((ext_i,ext_v))
    px=float(closes.iloc[i])
    for (H_idx,H_val) in sorted(cands,key=lambda t:-t[0]):
        Ls=[(ii,v) for ii,v,k in piv if k=="L" and ii>H_idx]
        L_i=L_val=None
        if dirn==-1:
            mn=min([v for _,v in Ls],default=float("inf"))
            if ext_v<mn: L_i,L_val=ext_i,ext_v
            elif Ls: L_i,L_val=max(Ls,key=lambda t:t[0])
        else:
            if Ls: L_i,L_val=max(Ls,key=lambda t:t[0])
        if L_i is None: continue
        if L_i<i-fresh_bars: continue
        if px>=H_val: continue
        prior_lows=[v for ii,v,k in piv if k=="L" and H_idx-lookback<=ii<H_idx]
        if not prior_lows or L_val>=min(prior_lows): continue
        legs,ok=count_legs_inv(piv,H_idx,L_i,H_val,max_retrace)
        if not ok or legs<min_legs: continue
        return {"h_idx":H_idx,"h_val":H_val,"l_i":L_i,"l_val":L_val,"legs":legs}
    return None


def sweep_event(d,i,win=3,lookback=20):
    # liquidity sweep: a bar in the last `win` bars closed beyond a prior swing extreme,
    # then price closed back inside (reclaim) by bar i. Returns ("bull"/"bear", level taken out).
    lo=d["low"]; hi=d["high"]; c=d["close"]
    for b in range(max(1,i-win+1),i+1):
        ph=float(hi.iloc[max(0,b-lookback):b].max())
        pl=float(lo.iloc[max(0,b-lookback):b].min())
        if float(c.iloc[b])>ph and any(float(c.iloc[j])<ph for j in range(b+1,i+1)):
            return "bear",ph
        if float(c.iloc[b])<pl and any(float(c.iloc[j])>pl for j in range(b+1,i+1)):
            return "bull",pl
    return None,None

def conf_at(levels,px,tol=0.02):
    return sum(1 for lv in levels if abs(px-lv)/max(px,1e-9)<=tol)

def load_pairs():
    pairs={}
    for p in ["BTC-USD","AVAX-USD","ETH-USD","LINK-USD"]:
        df=yf.download(p,period="2y",interval="1d",progress=False)
        if isinstance(df.columns,pd.MultiIndex):
            dd=pd.DataFrame({"open":df[("Open",p)].astype(float),"high":df[("High",p)].astype(float),
                             "low":df[("Low",p)].astype(float),"close":df[("Close",p)].astype(float)})
        else:
            dd=pd.DataFrame({"open":df["Open"].astype(float),"high":df["High"].astype(float),
                             "low":df["Low"].astype(float),"close":df["Close"].astype(float)})
        pairs[p]=dd.dropna()
    url="https://data-api.binance.vision/api/v3/klines?symbol=PAXGUSDT&interval=1d&limit=730"
    kl=js.loads(ur.urlopen(url,timeout=30).read())
    rows=[[int(k[0]),float(k[1]),float(k[2]),float(k[3]),float(k[4])] for k in kl]
    xau=pd.DataFrame(rows,columns=["ts","open","high","low","close"]).set_index("ts")
    xau.index=pd.to_datetime(xau.index,unit="ms")
    pairs["XAU"]=xau
    return pairs


def rsi_series(c,n=14):
    delta=c.diff(); up=delta.clip(lower=0); dn=(-delta).clip(lower=0)
    ru=up.ewm(alpha=1/n,min_periods=n).mean(); rd=dn.ewm(alpha=1/n,min_periods=n).mean()
    rs=ru/rd.replace(0,np.nan); return (100-100/(1+rs)).fillna(50)

def prepare(pairs,pct=0.02):
    # per-bar precompute: zigzag state + impulse/inverse-impulse classification + sweep events
    P=[]
    for pair,d in pairs.items():
        c=d["close"]; lo=d["low"]; hi=d["high"]; n=len(c)
        r=rsi_series(c); e9=c.ewm(span=9,adjust=False).mean()
        zz=ZigZag(pct); imps=[]; inv_imps=[]; sws=[]
        for i in range(n):
            zz.update(i,float(c.iloc[i]))
            imps.append(classify_impulse(zz.piv,zz.ext_i,zz.ext_v,zz.dirn,c,i))
            inv_imps.append(classify_inverse_impulse(zz.piv,zz.ext_i,zz.ext_v,zz.dirn,c,i))
            sws.append(sweep_event(d,i))
        P.append({"pair":pair,"c":c,"lo":lo,"hi":hi,"r":r,"e9":e9,"imps":imps,"inv_imps":inv_imps,"sws":sws,"n":n})
    return P


def run_bt(P,mode="armed",v_rsi=False,v3_conf_min=0,zlo=0.382,risk_cap_v1=0.08,conf_tol=0.02,sweep_win=3,timeout=(30,20),v1s_on=False):
    trades=[]
    for pp in P:
        c=pp["c"]; lo=pp["lo"]; hi=pp["hi"]; r=pp["r"]; e9=pp["e9"]
        imps=pp["imps"]; inv_imps=pp["inv_imps"]; sws=pp["sws"]; n=pp["n"]
        pair=pp["pair"]; pos=None; last_exit=-99; v1_key=None; v1s_key=None
        for i in range(40,n):
            px=float(c.iloc[i]); imp=imps[i]; invp=inv_imps[i]; sw,ex=sws[i]
            if pos and not pos.get("armed"):
                aw=pos["entry"]+(pos["entry"]-pos["stop"]) if pos["side"]=="long" else pos["entry"]-(pos["stop"]-pos["entry"])
                if (pos["side"]=="long" and px>=aw) or (pos["side"]=="short" and px<=aw): pos["armed"]=True
            if pos:
                p_side=pos["side"]; exit_at=None; reason=None
                if p_side=="long":
                    if float(lo.iloc[i])<=pos["stop"]: exit_at=pos["stop"]; reason="stop"
                    elif (mode!="armed" or pos.get("armed")) and px<float(e9.iloc[i]): exit_at=px; reason="ema9"
                    elif v_rsi and float(r.iloc[i])>60: exit_at=px; reason="rsi"
                else:
                    if float(hi.iloc[i])>=pos["stop"]: exit_at=pos["stop"]; reason="stop"
                    elif (mode!="armed" or pos.get("armed")) and px>float(e9.iloc[i]): exit_at=px; reason="ema9"
                    elif v_rsi and float(r.iloc[i])<40: exit_at=px; reason="rsi"
                if exit_at is None and i-pos["entry_i"]>=(timeout[0] if p_side=="long" else timeout[1]): exit_at=px; reason="timeout"
                if exit_at is not None:
                    risk=pos["entry"]-pos["stop"] if p_side=="long" else pos["stop"]-pos["entry"]
                    R=(exit_at-pos["entry"])/risk if p_side=="long" else (pos["entry"]-exit_at)/risk
                    trades.append({"pair":pair,"strat":pos["strat"],"side":p_side,"edate":str(c.index[pos["entry_i"]].date()),"xdate":str(c.index[i].date()),"entry":pos["entry"],"stop":pos["stop"],"exit":exit_at,"R":round(R,2),"hold":i-pos["entry_i"],"reason":reason})
                    pos=None; last_exit=i
            if not pos and i-last_exit>5:
                # V1L wave-2 handshake long
                if imp:
                    rng=imp["h_val"]-imp["l_val"]
                    if rng>0:
                        zr=[(imp["h_val"]-float(c.iloc[j]))/rng for j in range(max(0,i-8),i+1)]
                        zone_recent=any(zlo<=z<=0.786 for z in zr)
                        reclaim_up=px>float(e9.iloc[i]) and any(float(c.iloc[j])<=float(e9.iloc[j]) for j in range(max(0,i-4),i))
                        if (reclaim_up or sw=="bull") and zone_recent:
                            key=(imp["l_idx"],imp["h_i"])
                            if key!=v1_key or i-last_exit>10:
                                stop=min(float(lo.iloc[max(0,i-2):i+1].min()))*0.995
                                risk=px-stop
                                if 0<risk/px<=risk_cap_v1:
                                    pos={"side":"long","strat":"V1","entry":px,"stop":stop,"entry_i":i}; v1_key=key
                # V1S mirror short (optional)
                if not pos and v1s_on and invp:
                    rng=invp["h_val"]-invp["l_val"]
                    if rng>0:
                        zr=[(float(c.iloc[j])-invp["l_val"])/rng for j in range(max(0,i-8),i+1)]
                        zone_up=any(zlo<=z<=0.786 for z in zr)
                        lose_ema=px<float(e9.iloc[i]) and any(float(c.iloc[j])>=float(e9.iloc[j]) for j in range(max(0,i-4),i))
                        if (lose_ema or sw=="bear") and zone_up:
                            key=(invp["h_idx"],invp["l_i"])
                            if key!=v1s_key or i-last_exit>10:
                                stop=max(float(hi.iloc[max(0,i-2):i+1].max()))*1.005
                                risk=stop-px
                                if 0<risk/px<=risk_cap_v1:
                                    pos={"side":"short","strat":"V1S","entry":px,"stop":stop,"entry_i":i}; v1s_key=key
                # V2 sweep-reversal at fib confluence (EMA9-reclaim on entry)
                if not pos and sw:
                    base=imp
                    if base is None:
                        for j in range(i-1,max(0,i-90),-1):
                            cand=imps[j]
                            if cand and px>cand["l_val"]: base=cand; break
                    if base:
                        rng=base["h_val"]-base["l_val"]
                        if rng>0:
                            lv=[base["h_val"]-f*rng for f in (0.236,0.382,0.5,0.618,0.786)]+[base["l_val"]+f*rng for f in (0.236,0.382,0.5,0.618,0.786)]
                            if conf_at(lv,px,conf_tol)>=2:
                                if sw=="bull" and px>float(e9.iloc[i]):
                                    stop=ex*0.995; risk=px-stop
                                    if 0<risk/px<=0.10: pos={"side":"long","strat":"V2L","entry":px,"stop":stop,"entry_i":i}
                                elif sw=="bear" and px<float(e9.iloc[i]):
                                    stop=ex*1.005; risk=stop-px
                                    if 0<risk/px<=0.10: pos={"side":"short","strat":"V2S","entry":px,"stop":stop,"entry_i":i}
                # V3S impulse-completion fade (short into upside extension)
                if not pos and sw=="bear" and imp:
                    rng=imp["h_val"]-imp["l_val"]
                    if px>=imp["h_val"] and px<=imp["l_val"]+1.618*rng:
                        ok=True
                        if v3_conf_min>0:
                            lv=[imp["h_val"]-f*rng for f in (0.236,0.382,0.5,0.618,0.786)]+[imp["l_val"]+f*rng for f in (0.236,0.382,0.5,0.618,0.786)]
                            ok=conf_at(lv,px,conf_tol)>=v3_conf_min
                        if ok:
                            stop=ex*1.005; risk=stop-px
                            if 0<risk/px<=0.10: pos={"side":"short","strat":"V3S","entry":px,"stop":stop,"entry_i":i}
                # V3L mirror fade long (below downside extension)
                if not pos and sw=="bull" and invp:
                    rng=invp["h_val"]-invp["l_val"]
                    if px<=invp["l_val"] and px>=invp["l_val"]-0.618*rng:
                        ok=True
                        if v3_conf_min>0:
                            lv=[invp["h_val"]-f*rng for f in (0.236,0.382,0.5,0.618,0.786)]+[invp["l_val"]+f*rng for f in (0.236,0.382,0.5,0.618,0.786)]
                            ok=conf_at(lv,px,conf_tol)>=v3_conf_min
                        if ok:
                            stop=ex*0.995; risk=px-stop
                            if 0<risk/px<=0.10: pos={"side":"long","strat":"V3L","entry":px,"stop":stop,"entry_i":i}
    return trades

def metrics(trades):
    ts=np.array([t["R"] for t in trades]) if trades else np.array([])
    if len(ts)==0: return {"n":0,"win%":0.0,"avgR":0.0,"totR":0.0,"best":0,"worst":0,"winR":0,"losR":0,"holdMed":0}
    wins=ts[ts>0]; losses=ts[ts<=0]
    return {"n":len(ts),"win%":round((ts>0).mean()*100,1),"avgR":round(ts.mean(),2),"totR":round(ts.sum(),1),
            "best":round(ts.max(),2),"worst":round(ts.min(),2),
            "winR":round(wins.mean(),2) if len(wins) else 0,"losR":round(losses.mean(),2) if len(losses) else 0,
            "holdMed":int(np.median([t["hold"] for t in trades]))}

def equity(trades,risk=0.005):
    ts=sorted(trades,key=lambda t:t["edate"])
    eq=1.0; peak=1.0; mdd=0
    for t in ts:
        eq*=(1+t["R"]*risk)
        peak=max(peak,eq); mdd=max(mdd,(peak-eq)/peak)
    return round((eq-1)*100,1), round(mdd*100,1)

if __name__=="__main__":
    pairs=load_pairs(); P=prepare(pairs,0.02)
    for pp in P:
        ni=sum(1 for x in pp["imps"] if x); nv=sum(1 for x in pp["inv_imps"] if x); ns=sum(1 for s in pp["sws"] if s[0])
        print(f"{pp['pair']:9s} bars={pp['n']} imp_bars={ni} inv_bars={nv} sweep_bars={ns}")
