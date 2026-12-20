"""Sliding symbols on an outer circuit with inner junctions."""
import heapq
import time
import cv2
import numpy as np
from scipy.sparse.csgraph import shortest_path


def graph(boxes):
    groups={}
    for l,t,r,b in boxes:
        if 40<r-l<170 and abs(r-l-b+t)<4:
            groups.setdefault(round(r-l),set()).add((round((r+l)/2),round((t+b)/2)))
    for size,group in groups.items():
        if not 8<=len(group)<=20:
            continue
        pts=np.array(sorted(group))
        hull=cv2.convexHull(pts.astype('float32'),returnPoints=False).ravel()
        n=len(hull)
        if n<6 or not 2<=len(pts)-n<=5:
            continue
        c=pts[hull].mean(0)
        d=np.linalg.norm(pts-c,axis=1)
        radius=d[hull].mean()
        indices=sorted(hull,key=lambda i:np.arctan2(*(pts[i]-c)[::-1]))
        inner=[i for i in range(len(pts)) if i not in indices]
        p=pts[indices+inner]
        lengths=np.linalg.norm(p[:n]-np.roll(p[:n],1,axis=0),axis=1)
        if lengths.std()>.06*lengths.mean() or max(d[inner])>.7*radius:
            continue
        edges=[(i,(i+1)%n) for i in range(n)]
        for i in range(n,len(p)):
            edges.append((i,int(np.argmin(np.linalg.norm(p[:n]-p[i],axis=1)))))
        return p,n,size,edges


def search(state,goal,edges,limit=320000):
    if sorted(state)!=sorted(goal):
        return
    if state==goal:
        return []
    adjacency=np.zeros((len(state),)*2)
    for i,j in edges:
        adjacency[i,j]=adjacency[j,i]=1
    dist=shortest_path(adjacency).astype(int).tolist()
    targets=[{v:i for i,v in enumerate(s) if v>=0} for s in (goal,state)]
    records=[{s:(0,None,None)} for s in (state,goal)]
    queues=[[(0,0,s,0)] for s in (state,goal)]
    end=time.monotonic()+8
    def path(s,record):
        moves=[]
        while record[s][1] is not None:
            _,s,move=record[s]
            moves.append(move)
        return moves[::-1]
    turn=0
    while all(queues) and sum(map(len,records))<limit and time.monotonic()<end:
        turn=1-turn
        queue,record,target=queues[turn],records[turn],targets[turn]
        _,g,s,h=heapq.heappop(queue)
        if g!=record[s][0]:
            continue
        for i,j in edges:
            if s[i]<0:
                i,j=j,i
            if s[j]>=0 or s[i]<0:
                continue
            a=list(s)
            a[i],a[j]=a[j],a[i]
            a=tuple(a)
            if a in record and record[a][0]<=g+1:
                continue
            t=target[s[i]]
            h2=h+dist[j][t]-dist[i][t]
            record[a]=(g+1,s,(i,j))
            if a in records[1-turn]:
                return path(a,records[0])+[(v,u) for u,v in reversed(path(a,records[1]))]
            heapq.heappush(queue,(g+1+4*h2,g+1,a,h2))


def sheets(img,p,n,size,occupied):
    c=p[:n].mean(0)
    y,x=np.indices(img.shape[:2])
    theta=np.arctan2(y-c[1],x-c[0])
    radius=np.hypot(y-c[1],x-c[0])
    r=np.linalg.norm(p[0]-c)
    def panel(items):
        cols=int(np.ceil(np.sqrt(n)))
        out=np.full((280*((n+cols-1)//cols),cols*280,3),240,np.uint8)
        for i,item in enumerate(items):
            a,b=divmod(i,cols)
            h,w=item.shape[:2]
            k=230/max(h,w)
            item=cv2.resize(item,None,fx=k,fy=k)
            h,w=item.shape[:2]
            l,t=280*b+(280-w)//2,280*a+40+(230-h)//2
            out[t:t+h,l:l+w]=item
            cv2.putText(out,str(i+1),(b*280+120,a*280+32),0,1,(0,0,0),3)
        return out
    themes=[]
    for u,v in p[:n]:
        angle=np.arctan2(v-c[1],u-c[0])
        mask=(np.cos(theta-angle)>np.cos(np.pi/n*.94))&(radius>r*.4)&(radius<r*2.3)
        mask &= (y<img.shape[0]*.88)&(x<img.shape[1]*.87)
        mask &= (x-u)**2+(y-v)**2>(size*.54)**2
        l,t,w,h=cv2.boundingRect(mask.astype('uint8'))
        themes.append(np.where(mask[t:t+h,l:l+w,None],img[t:t+h,l:l+w],190))
    s=round(.44*size)
    return [panel([img[v-s:v+s,u-s:u+s] for u,v in p[occupied]]),panel(themes)]


def vacancies(img,p,size):
    s=round(.25*size)
    return np.array([img[y-s:y+s,x-s:x+s].mean() for x,y in p])


def match(vlm,images,n,emit):
    from scipy.optimize import linear_sum_assignment
    prompt=f"""Look at {n} numbered fragments of artwork. Ignore the mask and frame. Identify each subject, say which activity or profession it represents, and suggest a characteristic tool or symbol of it. Use details of clothing, objects, textures and markings. JSON {{"themes":["subject, activity, likely symbol", ...]}} in numbered order."""
    data=vlm.ask(prompt,[images[1]],max_tokens=800,width=1100,tag="themes")
    emit("radial_themes",answer=data)
    themes=data.get("themes")
    if not isinstance(themes,list) or len(themes)!=n:
        return
    options="\n".join(f"{i+1}. {t}" for i,t in enumerate(themes))
    scores=np.zeros((n,n))
    cols=int(np.ceil(np.sqrt(n)))
    for start in range(0,n,cols):
        row=images[0][280*(start//cols):280*(start//cols+1)]
        prompt=f"""Each numbered medallion shows a tool or object. Match each to the best related subject in this list. Suggested symbols in the list are guesses. Use the subject and your own judgment.\n{options}\nFor each medallion in this row, left to right, identify the object in detail, explain which activity uses it, then choose the matching subject number. Ignore medallion numbers when choosing. JSON {{"matches":[{{"object":"...", "reason":"...", "subject":integer,"alternative":integer or 0,"confidence":"high or low"}},...]}}"""
        answer=vlm.ask(prompt,[row],max_tokens=650,width=1100,tag="objects")
        emit("radial_objects",start=start,answer=answer)
        matches=answer.get("matches")
        if not isinstance(matches,list) or len(matches)!=min(cols,n-start):
            return
        for i,m in enumerate(matches,start):
            if not isinstance(m,dict):
                return
            for k,w in [("subject",6 if m.get("confidence")=="high" else 3),("alternative",1)]:
                v=m.get(k)
                if type(v)==int and 1<=v<=n:
                    scores[i,v-1]=max(scores[i,v-1],w)
    rows,assignment=linear_sum_assignment(-scores)
    uncertain=rows[scores[rows,assignment]<6].tolist()
    if len(uncertain)>5:
        return
    if len(uncertain)>1:
        def strip(img,indices):
            return np.hstack([img[i//cols*280:(i//cols+1)*280,i%cols*280:(i%cols+1)*280] for i in indices])
        left=sorted(assignment[uncertain].tolist())
        prompt="""Only these unmatched items remain. Which tool in the first strip belongs in each scene of the second strip? Reconsider ambiguous shapes. Look at headwear, clothing, expressions, details and pictorial metaphors. Use every item once. Give a justification for each pair, then list the printed scene numbers in left-to-right TOOL order. JSON {"reasons":["..."],"scenes":[integer,...]}"""
        data=vlm.ask(prompt,[strip(images[0],uncertain),strip(images[1],left)],max_tokens=600,width=1300,tag="remaining")
        emit("radial_remaining",answer=data)
        picks=data.get("scenes")
        if isinstance(picks,list) and all(type(i)==int for i in picks) and sorted(i-1 for i in picks)==left:
            for i,j in zip(uncertain,picks):
                scores[i,j-1]+=2
    return scores


def assignments(scores,limit):
    import itertools
    from scipy.optimize import linear_sum_assignment
    rows,cols=linear_sum_assignment(-scores)
    unknown=rows[scores[rows,cols]<6]
    candidates=[]
    for subset in itertools.permutations(cols[unknown]):
        choice=cols.copy()
        choice[unknown]=list(subset)
        candidates.append((scores[rows,choice].sum(),tuple(np.argsort(choice).tolist())))
    candidates.sort(reverse=True)
    return [target for score,target in candidates[:limit]]


def sweep(state,n,edges):
    """Stage one vacancy on the ring, then visit every site with every mobile token."""
    from collections import deque
    start=frozenset(i for i,v in enumerate(state) if v<0)
    queue=deque([(start,[])])
    seen={start}
    while queue:
        holes,path=queue.popleft()
        outer=[i for i in holes if i<n]
        if len(outer)==1:
            j=outer[0]
            for _ in range((n-1)**2):
                i=(j+1)%n
                path.append((i,j))
                j=i
            return path
        for i,j in edges:
            if i in holes:
                i,j=j,i
            if i in holes or j not in holes:
                continue
            new=holes-{j}|{i}
            if new not in seen:
                queue.append((new,path+[(i,j)]))
                seen.add(new)


def infer(samples):
    """A glow is only useful when repeatable and exclusive to a single socket."""
    n=len(samples)
    goal=[-1]*n
    for tile,row in enumerate(samples):
        if len(row)!=n:
            continue
        ordered=sorted(row,key=row.get,reverse=True)
        best=ordered[0]
        if row[best]-row[ordered[1]]<28 or goal[best]>=0:
            return
        goal[best]=tile
    if goal.count(-1)==1:
        goal[goal.index(-1)]=next(iter(set(range(n))-set(goal)))
        return tuple(goal)


def solve(ag,o,ms):
    from .ea_observed_spatial import frame
    from .ea_puzzle import Puzzles
    from .ea_budget import seconds_left,extend
    if ms.get("_radial")==ag.epoch:
        return
    ms["_radial"]=ag.epoch
    layout=graph([x["bbox"] for x in ag.lab.board()["objects"] if x.get("triangle") and x.get("bbox")])
    if layout is None:
        return
    p,n,size,edges=layout
    img=frame(ag)
    vals=vacancies(img,p,size)
    indices=np.argsort(vals)
    low,high=indices[:-n],indices[-n:]
    ag.emit("radial_layout",points=p.tolist(),values=vals.round().tolist(),edges=edges)
    if vals[high[0]]-vals[low[-1]]<18 or vals[low[-1]]>80:
        return
    threshold=(vals[high[0]]+vals[low[-1]])/2
    occupied=sorted(high.tolist())
    images=sheets(img,p,n,size,occupied)
    if getattr(ag,"mg_checkpoints",False):
        for i,image in enumerate(images):
            cv2.imwrite(str(ag.run_dir/f"radial{i}.jpg"),image)
    state=[-1]*len(p)
    for value,i in enumerate(occupied):
        state[i]=value

    def move(i,j):
        if min(ag.remaining(),seconds_left())<4:
            return False
        ag.lab.click(*map(int,p[i]))
        ag.lab.wait(.7,floor=.19)
        ag.lab.click(*map(int,p[j]))
        ag.lab.wait(2,floor=.38)
        expected={k for k,t in enumerate(state) if t<0}-{j}|{i}
        for attempt in range(3):
            img=frame(ag)
            vals=vacancies(img,p,size)
            seen=set(np.where(vals<threshold)[0].tolist())
            if seen==expected:
                state[i],state[j]=state[j],state[i]
                ag.emit("radial_step",move=[i,j],tile=state[j],brightness=round(float(vals[j]),1))
                return vals
            now=ag.observe()
            if now.view!=o.view or not now.mg or Puzzles.engine_solved(ag):
                return False
        ag.emit("radial_mismatch",move=[i,j],empty=sorted(seen))
        return False

    targets=[]
    if ag.brute_force!="off" and n*n<=ag.max_states:
        route=sweep(state,n,edges)
        if route:
            samples=[{} for _ in range(n)]
            extend(min(ag.remaining(),len(route)*2+30))
            for k,(i,j) in enumerate(route):
                if len(route)-k==(n-1)**2:
                    for index,t in enumerate(state[:n]):
                        if t>=0:
                            samples[t][index]=float(vals[index])
                vals=move(i,j)
                if vals is False:
                    return ag.settle(max_s=3)
                if j<n:
                    samples[state[j]][j]=float(vals[j])
            target=infer(samples)
            ag.emit("radial_feedback",target=target,coverage=[len(s) for s in samples])
            if target:
                targets=[target]
    if not targets:
        extend(min(ag.remaining(),150))
        scores=match(ag.clue_memory().vlm,images,n,ag.emit)
        if scores is None:
            return ag.observe()
        targets=assignments(scores,1)
    for target in targets:
        goal=target+(-1,)*len(low)
        moves=search(tuple(state),goal,edges)
        ag.emit("radial_plan",state=state[:],goal=goal,moves=moves)
        if not moves:
            continue
        extend(min(ag.remaining(),len(moves)*2+10))
        for i,j in moves:
            if move(i,j) is False:
                return ag.settle(max_s=3)
    return ag.settle(max_s=3)
