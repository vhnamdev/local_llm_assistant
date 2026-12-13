"""Bounded A* over a known metric map; local RL/MPC still uses fresh sensors."""
import heapq
import math
import numpy as np
from .core import vector,obstacles


class RoutePlanner:
    def __init__(self,bounds,*,radius,margin,resolution=.1):
        self.bounds=vector(bounds,4,'map bounds')
        if not np.isfinite([radius,margin,resolution]).all() or radius<=0 or margin<0 or resolution<.05:
            raise ValueError('Invalid footprint or grid resolution')
        if np.any(self.bounds[2:]<=self.bounds[:2]) or np.any(np.abs(self.bounds)>5):
            raise ValueError('Expected ordered bounds within the existing5m waypoint contract')
        self.shape=np.floor((self.bounds[2:]-self.bounds[:2])/resolution).astype(int)+1
        if np.prod(self.shape)>50000:raise ValueError('Map exceeds bounded planner budget')
        self.radius,self.margin,self.resolution=radius,margin,resolution

    def clear(self,start,end,circles):
        a,b=vector(start,2,'segment start'),vector(end,2,'segment end');circles=obstacles(circles)
        if any(np.any(p<self.bounds[:2]) or np.any(p>self.bounds[2:]) for p in (a,b)):return False
        delta=b-a;denom=float(delta@delta)
        for x,y,r,_,_ in circles:
            t=float(np.clip((np.array([x,y])-a)@delta/denom,0.,1.)) if denom else 0.
            if np.linalg.norm(a+t*delta-[x,y])<=r+self.radius+self.margin:return False
        return True

    def plan(self,start,goal,circles):
        start=vector(start,2,'start');goal=vector(goal,2,'goal');circles=obstacles(circles)
        if not self.clear(start,start,circles) or not self.clear(goal,goal,circles):raise ValueError('Start/goal blocked or outside map')
        if self.clear(start,goal,circles):return [goal.tolist()]
        point=lambda node:self.bounds[:2]+np.asarray(node)*self.resolution
        index=lambda p:tuple(np.rint((p-self.bounds[:2])/self.resolution).astype(int))
        first,last=index(start),index(goal)
        if not self.clear(start,point(first),circles) or not self.clear(point(last),goal,circles):
            raise ValueError('No clear connection to planner grid')
        queue=[(0.,0.,first)];cost={first:0.};parent={}
        while queue:
            _,travel,node=heapq.heappop(queue)
            if travel>cost[node]:continue
            if node==last:break
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nxt=(node[0]+dx,node[1]+dy)
                if any(n<0 or n>=s for n,s in zip(nxt,self.shape)):continue
                new=travel+self.resolution*math.hypot(dx,dy)
                if new>=cost.get(nxt,float('inf')) or not self.clear(point(node),point(nxt),circles):continue
                cost[nxt]=new;parent[nxt]=node
                heapq.heappush(queue,(new+np.linalg.norm(point(nxt)-goal),new,nxt))
        else:raise ValueError('No route through known map')
        chain=[last]
        while chain[-1]!=first:chain.append(parent[chain[-1]])
        points=[start]+[point(n) for n in reversed(chain)]+[goal]
        route=[];i=0
        while i<len(points)-1:
            j=len(points)-1
            while j>i+1 and not self.clear(points[i],points[j],circles):j-=1
            route.append(points[j].tolist());i=j
        return route
