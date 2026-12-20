"""Use labels on value slots to retrieve and count objects in observed scenes."""
from collections import defaultdict
import itertools
import re

import cv2

from .ea_clues import scene_only


def notes(memory,view):
    by_scene = defaultdict(list)
    for clue in memory.get("clues",[]):
        key = str(clue.get("view","")).split("#")[0]
        if key==view or key not in memory.get("screens",{}):
            continue
        if clue.get("kind")=="count":
            item = str(clue.get("value",""))[:85]
            if item not in by_scene[key]:
                by_scene[key].append(item)
    return [(memory["screens"][k],"; ".join(items[:9])) for k,items in by_scene.items()]


def category(label):
    return r"\b"+re.escape(label.strip().lower().removesuffix("s"))+r"s?\b"


def scene_candidates(scenes, labels, selected):
    ids=[i for i in selected if type(i)==int and 0<=i<min(len(scenes),36)]
    for i,(_,text) in enumerate(scenes[:36]):
        if sum(bool(re.search(category(s),text,re.I)) for s in labels)>=2:
            ids.append(i)
    return list(dict.fromkeys(ids))


def grouped_counts(memory,path,labels,row):
    """Use agreeing subtotals across observations, never sum a scene twice."""
    groups=defaultdict(dict)
    for item in memory.get("clues",[]):
        view=item.get("view","")
        if (item.get("kind")!="count" or
                memory.get("screens",{}).get(view.split("#")[0])!=path):
            continue
        text=str(item.get("value","")).lower().strip()
        for j,label in enumerate(labels):
            match=re.match(r"^([1-9])\s+(?:[a-z/-]+\s+){0,2}"+category(label)+r"(.+)",text)
            if match and re.search(r"\b(left|right|top|bottom|center|above|below|near|on|at|in)\b",match[2]):
                groups[j,view][text]=int(match[1])
    result=list(row)
    for j,value in enumerate(row):
        totals=[sum(parts.values()) for (col,_),parts in groups.items()
                if col==j and len(parts)>1]
        if (len(totals)>=2 and len(set(totals))==1 and value<totals[0]<=9):
            result[j]=totals[0]
    return result


def ranks(readings,limit=40):
    """Combine distinct observations, allowing one or more uncertain counts."""
    if not readings:
        return []
    n = len(readings[0])
    if not 2<=n<=6 or any(len(row)!=n for row in readings):
        return []
    sums = [sum(col) for col in zip(*readings)]
    score = {}
    for base,penalty in [(sums,0)]+[(row,2.4) for row in readings]:
        options = [range(max(1,x-2),min(9,x+2)+1) for x in base]
        for v in itertools.product(*options):
            cost = penalty+sum((a-b)**2/max(1,b**.5) for a,b in zip(v,base))
            score[v] = min(cost,score.get(v,float("inf")))
    return ["".join(map(str,v)) for v in sorted(score,key=score.get)[:limit]]


def hypotheses(ag,cm,view,n):
    scenes = notes(cm.d,view)
    if not scenes or not 2<=n<=6:
        return []
    board = cv2.imread(ag.lab.observe(settle=True)["image_path"])
    if board is None:
        return []
    index = "\n".join(f"{i}. {s[:320]}" for i,(_,s) in enumerate(scenes[:36]))
    req = (
        f"The current board has {n} digit positions. Is EACH one visibly labeled with a "
        "different object icon that could indicate what to count? Ignore digits, controls "
        "and decoration. If not, return {}. Name each category in slot order. Then identify "
        "the distinct scenes from these observations depicting at least two of those categories. "
        "Allow synonyms and related depictions. Return JSON "
        '{"labels":["category",...],"scenes":[scene index,...]}.\n'+index)
    result = cm.vlm.ask(req,[board],tag="tally_index",width=1280,max_tokens=400)
    if not isinstance(result,dict):
        return []
    labels = result.get("labels")
    if not isinstance(labels,list) or len(labels)!=n or any(
            not isinstance(s,str) or not s.strip() or re.fullmatch(r"\d+",s) for s in labels):
        return []
    if len(set(labels))!=n or not isinstance(result.get("scenes"),list):
        return []
    table,used = [],set()
    candidates=scene_candidates(scenes,labels,result["scenes"])
    ag.emit("tally_labels",view=view,labels=labels,scenes=candidates)
    for i in candidates:
        if type(i)!=int or not 0<=i<len(scenes) or scenes[i][0] in used:
            continue
        path = scenes[i][0]
        img = scene_only(cv2.imread(path))
        if img is None:
            continue
        used.add(path)
        query = (
            f"Inspect the main picture. List individual objects from left to right for "
            f"each category in this exact order: {labels}. Include small, distant and "
            "partly hidden instances. Count depicted objects, including items worn by "
            "people. Do not count background UI or written numbers. If several objects "
            "are close together check that they are distinct. Return JSON "
            '{"locations":[["position",...],...],"counts":[integer,...]}. Use 0 for absence.')
        response = cm.vlm.ask(query,[img],tag="tally_count",width=1536,max_tokens=750)
        row = response.get("counts") if isinstance(response,dict) else None
        if not isinstance(row,list) or len(row)!=n or any(type(x)!=int or not 0<=x<=9 for x in row):
            continue
        raw=row
        row=grouped_counts(cm.d,path,labels,row)
        ag.emit("tally_observation",view=view,source=path,counts=row,raw=raw,locations=response.get("locations"))
        if sum(x>0 for x in row)>=2:
            table.append(row)
        if len(used)>=4:
            break
    if not table or any(sum(col)==0 for col in zip(*table)):
        return []
    return ranks(table)
