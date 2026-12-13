"""Matplotlib playback of recorded numerical simulation; no physics or motor backend."""
import argparse
import json
from pathlib import Path

import numpy as np


def load_replay(directory):
    directory=Path(directory)
    try:
        manifest=json.loads((directory/'manifest.json').read_text())
        result=json.loads((directory/'result.json').read_text())
        trace=[json.loads(line) for line in (directory/'trace.jsonl').read_text().splitlines() if line.strip()]
        cfg=manifest['navigation_bundle']['config']
        frames=[{'time_s':0.,'state':result['initial_state'],'task':{'status':result['submission']['status'],'phase':'start'}}]
        frames+=trace
        frames.append({'time_s':result['duration_s'],'state':result['final_state'],
                       'task':{'status':result['terminal_reason'],'phase':'finished'}})
        states=np.asarray([f['state'] for f in frames],dtype=float)
        times=np.asarray([f['time_s'] for f in frames],dtype=float)
        circles=np.asarray(manifest['circles'],dtype=float).reshape(-1,5)
        if states.shape!=(len(frames),6) or not np.isfinite(states).all():raise ValueError('Invalid recorded poses')
        if not np.isfinite(times).all() or np.any(np.diff(times)<0):raise ValueError('Invalid recorded times')
        if not np.isfinite(circles).all() or np.any(circles[:,2]<=0):raise ValueError('Invalid recorded obstacles')
        if not 0<float(cfg['dt'])<=1 or not 0<float(cfg['robot_radius'])<=2:raise ValueError('Invalid visualization scales')
        return {'manifest':manifest,'result':result,'config':cfg,'frames':frames,'states':states,'times':times,'circles':circles}
    except (KeyError,TypeError,ValueError) as error:
        raise ValueError(f'Invalid simulation recording: {error}') from error


def make_figure(replay):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Polygon

    manifest,result,cfg=(replay[k] for k in ('manifest','result','config'))
    states,times,circles=(replay[k] for k in ('states','times','circles'))
    radius=cfg['robot_radius']
    fig=plt.figure(figsize=(12,7),facecolor='#f6f7f9')
    grid=fig.add_gridspec(1,2,width_ratios=[1.8,1],left=.07,right=.98,top=.79,bottom=.14,wspace=.18)
    ax=fig.add_subplot(grid[0]);info=fig.add_subplot(grid[1]);info.axis('off')
    fig.suptitle('NIMO · SLM → Rust Skills → RL + MPC',x=.07,y=.96,ha='left',fontsize=19,fontweight='bold')
    fig.text(.07,.875,result['text'],fontsize=13)
    fig.text(.07,.83,'Replay of actual simulation output · XY position in metres',fontsize=10,color='#505b6b')
    ax.set_aspect('equal');ax.set_xlabel('World X (m)');ax.set_ylabel('World Y (m)');ax.grid(alpha=.18)
    points=[states[:,:2]]
    goal=result.get('requested_goal')
    if goal is not None:
        points.append(np.asarray([goal[:2]]))
        ax.scatter(*goal[:2],marker='*',s=200,color='#17805b',label='Goal',zorder=5)
    obstacle_patches=[]
    for x,y,r,vx,vy in circles:
        points.append(np.array([[x-r,y-r],[x+r,y+r],
                                [x+vx*times[-1]-r,y+vy*times[-1]-r],
                                [x+vx*times[-1]+r,y+vy*times[-1]+r]]))
        disk=Circle((x,y),r,color='#cf664c',alpha=.9)
        ax.add_patch(disk);obstacle_patches.append(disk)
    bounds=np.concatenate(points);lo=bounds.min(axis=0)-radius-.25;hi=bounds.max(axis=0)+radius+.25
    span=max(hi-lo);center=(hi+lo)/2
    ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2)
    ax.scatter(*states[0,:2],marker='x',s=70,color='#465367',label='Start',zorder=5)
    trail,=ax.plot([],[],color='#337bb8',lw=2,label='Recorded path')
    footprint=Circle(states[0,:2],radius,fill=False,edgecolor='#337bb8',linestyle='--',alpha=.7)
    body=Polygon(np.zeros((4,2)),closed=True,facecolor='#dcecf9',edgecolor='#215b88',lw=2,zorder=6)
    ax.add_patch(footprint);ax.add_patch(body)
    heading,=ax.plot([],[],color='#153c5c',lw=3,zorder=7)
    ax.legend(loc='upper left',fontsize=9)
    info.text(0,1,'GENERATED ACTION',fontsize=10,color='#505b6b',va='top')
    action=json.dumps(result['submission']['action'],indent=2)
    info.text(0,.94,action,fontsize=10,family='monospace',va='top')
    telemetry=info.text(0,.51,'',fontsize=11,family='monospace',va='top',linespacing=1.6)
    backend=(result['submission'].get('execution') or {}).get('backend','not recorded')
    info.text(0,.08,f'Skill backend: {backend}\nPolicy ticks: {result["policy_steps"]}\nCollision: {result["collision"]}',
              fontsize=10,va='bottom',color='#354658')
    fig.text(.07,.055,'Space: pause / resume · R: replay     |     Ideal planar kinematics; no wheel/contact physics or hardware.',
             fontsize=10,color='#505b6b')
    local=np.array([[-.75,-.55],[.75,-.55],[.75,.55],[-.75,.55]])*radius

    def draw(index):
        frame=replay['frames'][index];x,y,yaw,vx,vy,wz=states[index]
        c,s=np.cos(yaw),np.sin(yaw);rotation=np.array([[c,-s],[s,c]])
        body.set_xy(local@rotation.T+[x,y]);footprint.center=(x,y)
        heading.set_data([x,x+radius*c],[y,y+radius*s])
        trail.set_data(states[:index+1,0],states[:index+1,1])
        for disk,circle in zip(obstacle_patches,circles):disk.center=circle[:2]+circle[3:]*times[index]
        gap=frame.get('minimum_clearance',result['minimum_clearance'] if index==len(states)-1 else None)
        gap_text='—' if gap is None or not np.isfinite(gap) else f'{gap:.3f} m'
        task=frame['task']
        telemetry.set_text(f'Time     {times[index]:5.1f} / {times[-1]:.1f} s\n'
                           f'Status   {task.get("status","—")}\nPhase    {task.get("phase","—")}\n'
                           f'vx       {vx:+.3f} m/s\nvy       {vy:+.3f} m/s\n'
                           f'wz       {wz:+.3f} rad/s\nMin gap  {gap_text}')
        return body,footprint,heading,trail,telemetry,*obstacle_patches
    draw(0)
    return fig,draw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',required=True,type=Path)
    parser.add_argument('--gif',type=Path)
    parser.add_argument('--png',type=Path)
    parser.add_argument('--show',action='store_true')
    args=parser.parse_args()
    if not (args.gif or args.png or args.show):parser.error('Choose --show, --gif or --png')
    for path in (args.gif,args.png):
        if path is not None and path.exists():parser.error(f'Preserve existing output: {path}')
    import matplotlib
    matplotlib.use('TkAgg' if args.show else 'Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation,PillowWriter

    replay=load_replay(args.report_dir);fig,draw=make_figure(replay)
    count=len(replay['frames']);dt=replay['config']['dt']
    # Hold the recorded final frame for two seconds; never synthesize extra movement.
    indices=list(range(count))+[count-1]*max(1,round(2/dt))
    animation=FuncAnimation(fig,draw,frames=indices,interval=dt*1000,blit=False,repeat=True)
    if args.gif:animation.save(args.gif,writer=PillowWriter(fps=1/dt),dpi=80)
    if args.png:draw(count-1);fig.savefig(args.png,dpi=130)
    if args.show:
        fig.canvas.manager.set_window_title('NIMO — Rust Skills + RL/MPC · Simulation replay')
        paused=False
        def on_key(event):
            nonlocal paused
            if event.key==' ':
                paused=not paused
                if paused:animation.event_source.stop()
                else:animation.event_source.start()
            elif event.key=='r':
                animation.frame_seq=iter(indices);paused=False;animation.event_source.start()
        fig.canvas.mpl_connect('key_press_event',on_key)
        plt.show()
    else:plt.close(fig)


if __name__=='__main__':main()
