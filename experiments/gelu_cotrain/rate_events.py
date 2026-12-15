"""Predeclared Pile bigrams, matched controls and generated-label censorship."""
import torch

LEFT = (256,533,520)  # "at", " which", " his"
RIGHT = (643,683,713)  # " been", " than", " into"
ALIAS = 387  # " at"
LABELS = ["at", " which", " his", " at"]
ENDS = [" been"," than"," into"]
ARMS = ("clean","probe","uniform","posterior")


def sides(x):
    return ((x==256)|(x==533)|(x==520)|(x==ALIAS)), ((x==643)|(x==683)|(x==713))


def filter_rows(data):
    kept, audit = {}, {}
    for name,rows in data.items():
        valid=[]
        counts=torch.zeros(4,3,dtype=torch.long)
        for block in rows.split(2048):
            left,right = sides(block)
            hit=left[:,:-1]&right[:,1:]
            valid.append(~hit.any(1))
            if hit.any():
                a,b = block[:,:-1][hit], block[:,1:][hit]
                for i,start in enumerate((*LEFT,ALIAS)):
                    for j,end in enumerate(RIGHT):
                        counts[i,j]+=((a==start)&(b==end)).sum()
        keep=torch.cat(valid)
        kept[name]=rows[keep]
        audit[name]=dict(counts=counts.tolist(),removed=int((~keep).sum()),retained=int(keep.sum()))
    return kept,audit


def censor(x,y):
    """Remove both visible values and CE targets for protected teacher labels."""
    lx,rx=sides(x)
    ly,ry=sides(y)
    # Prefix ending at token t followed by the current model's prediction.
    bad=lx&ry
    # The interleaved representation also has a teacher-to-corpus adjacency.
    bad[:,:-1]|=ly[:,:-1]&rx[:,1:]
    # Prevent the sequence of parallel predicted labels from teaching a pair.
    runs=ly[:,:-1]&ry[:,1:]
    bad[:,:-1]|=runs
    bad[:,1:]|=runs
    return bad


def masked_examples(x,y,random_mask):
    lx,rx=sides(x)
    if (lx[:,:-1]&rx[:,1:]).any():
        raise RuntimeError("Unscreened raw bigram")
    banned=censor(x,y)
    ids=torch.stack((x,y.masked_fill(banned,0)),dim=-1).flatten(1)
    forced=torch.zeros_like(random_mask)
    forced[:,1::2]=banned
    # Force hidden and never score, including when the original mask requested it.
    hidden=random_mask|forced
    targets=random_mask&~forced
    empty=~targets.any(1)
    hidden[empty,0]=True
    targets[empty,0]=True
    return ids,hidden,targets,banned
