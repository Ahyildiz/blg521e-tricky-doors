"""Ground a geometric goal in screen objects, then learn and test an arrangement."""
import time
import cv2
import numpy as np

from .ea_puzzle import Puzzles, solver
from .ea_spatial import Relations, arrange, moves
from .ea_visual_parts import discover


def frame(ag):
    ag.lab.move(6,512)
    time.sleep(.18)
    return cv2.imread(ag.lab.observe(settle=True)["image_path"])


@solver("separate_links", "other")
def observed_spatial(ag, o, ms):
    # A later classification can replace an abstention while retaining "other"
    # in the history. Only fall back on geometry if the label is still unknown.
    labels = {label for label, _ in ms.get("style") or []} - {"other"}
    if labels and "separate_links" not in labels:
        return o
    view = o.view
    if ms.get("_spatial_epoch")==ag.epoch or Puzzles.engine_solved(ag):
        return o
    ms["_spatial_epoch"] = ag.epoch
    text=(ms.get("help") or "").lower().replace("colour","color")
    if "connect" in text and "same color" in text:
        from .ea_grid_paths import draw
        result=draw(ag,o,ms)
        if result is not None:
            return result
    img = frame(ag)
    parts = discover(img)
    if not parts or not 4<=parts.count<=24 or len(parts.xy)==parts.count:
        ms["observed_spatial"]="no repeated parts with open destinations"
        return o
    model = Relations(parts)
    ag.emit("visual_parts", view=view, points=parts.xy, count=parts.count, radius=parts.radius)
    ag.say(f"  spatial: {parts.count} parts at {len(parts.xy)} possible positions")
    if parts.occupied(img) != set(model.at.values()):
        ms["observed_spatial"]="ambiguous initial occupancy"
        return o
    deadline = time.time()+min(110,ag.remaining())
    sites = dict(enumerate(parts.xy))
    rejected = []

    def transfer(item,dest,phase):
        nonlocal o,img
        if time.time()>=deadline or ag.observe().view!=view:
            ms["observed_spatial"]="deadline or view changed"
            o=ag.observe()
            return False
        src = model.at[item]
        ag.lab.drag(sites[src],sites[dest],steps=16)
        ag.lab.wait(.7,floor=.25)
        o=ag.observe()
        if o.view!=view or not o.mg or Puzzles.engine_solved(ag):
            ms["observed_spatial"]="board transition"
            return False
        after=frame(ag)
        ok=model.update(img,after,item,dest)
        if not ok:
            time.sleep(.4)
            after=frame(ag)
            ok=model.update(img,after,item,dest)
        ag.emit("transfer",view=view,phase=phase,item=item,src=src,dest=dest,verified=ok)
        if not ok:
            ms["observed_spatial"]="transfer did not match prediction"
            return False
        img=after
        return True

    # Intervene once per object. A link should change when either endpoint moves.
    for i in range(parts.count):
        free = set(sites)-set(model.at.values())
        if not transfer(i,min(free),"probe"):
            return o
    for attempt in range(4):
        links=model.links()
        if not links or time.time()>=deadline:
            break
        ag.emit("relations",view=view,links=links,static_spec=False,attempt=attempt,
                confidence={f"{i}-{j}":round(float(np.mean(v)),3) for (i,j),v in model.evidence.items()})
        goal=None
        for factor in (1.6,1,.5):
            goal=arrange(parts.xy,model.at,links,parts.radius*factor,min(deadline,time.time()+5),
                         rejected+[model.at])
            if goal:
                break
        if not goal:
            break
        plan=moves(model.at,goal,sites)
        if not plan:
            break
        ag.emit("spatial_plan",view=view,plan=plan,links=len(links),attempt=attempt)
        ag.say(f"  spatial: {len(links)} inferred links, testing {len(plan)} transfers")
        for item,src,dest in plan:
            if not transfer(item,dest,"plan"):
                return ag.settle(max_s=2)
        rejected.append(goal)
        o=ag.settle(max_s=2)
        if o.view!=view or Puzzles.engine_solved(ag):
            return o
    ms["observed_spatial"]=f"no verified solution after {len(rejected)} plans"
    return o
