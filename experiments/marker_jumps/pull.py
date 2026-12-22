"""How far does our light pull the measured centre? Ball at rest, our disc drawn at a given offset, no loop (the prediction is not used)."""
import sys, numpy as np, cv2; cv2.setNumThreads(1)
from types import SimpleNamespace
import test_projector_renderer as T; from livewall import app; from livewall.projector import calibrate
from livewall.synth.projcam import ProjectorCameraSim; from livewall.synth.render import render_clip; from livewall.synth.suites import CLEAN
class Rest:
    duration=2.6
    def __init__(s,x,y): s.p=(x,y)
    def pos(s,t): return np.tile(s.p,(np.atleast_1d(t).size,1)).astype(float)
for s in map(int,sys.argv[1:]):
    sim=ProjectorCameraSim(s); H=calibrate(sim.capture); r=np.random.default_rng(s); empty=[f.image for f in render_clip(T._Still((-6,-6)),sim.cam,60.0,CLEAN,s)]; room=SimpleNamespace(sim=sim,H=H,empty=empty,ball=None)
    p=np.array([r.uniform(.5,.9)+1,r.uniform(.5,1.2)]); clip=[f.image for f in render_clip(Rest(*p),sim.cam,60.0,CLEAN,5)]
    px=sim.cam.to_img(p[None])[0].astype(int); w=[int(v) for v in np.median(empty[0][px[1]-14:px[1]+14,px[0]-14:px[0]+14].reshape(-1,3),0)]; out=[]
    for d in (0,4,8,14,22,33,50):
        sh=[];lost=0
        for a in np.arange(4)*np.pi/2+.4:
            rend,log,t0=T._learnt(room,1.5); u=np.array([np.cos(a),np.sin(a)]); q=p+u*d/1000; rend._draw_disc_true=rend._draw_disc
            rend._draw_disc=lambda o,xy: rend._draw_disc_true(o,q); rend._look=lambda t: False
            for i in range(40):
                t=t0+i/60; o=rend.render(t,T._picture(room,clip[i],T._on_wall(log,t),1.5)); log=log[-20:]+[(t+.06,o)]
                if i>=20:
                    if rend.ball_m is None: lost+=1
                    else: sh.append(1000*(rend.ball_m-p)@u)
        out.append(f"{d}:{np.mean(sh) if sh else np.nan:5.1f} (worst {np.max(np.abs(sh)) if sh else np.nan:4.1f}, lost {lost/80:.0%})")
    print(s,"wall BGR",w,"ball",None if rend.tracker.ball_bgr is None else np.round(rend.tracker.ball_bgr).astype(int).tolist(),"| light off by mm: pull mm |"," | ".join(out),flush=True)
