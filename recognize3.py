"""Fill the PP-OCRv4 cache on ALL eligible Portuguese pages. Never overwrite v2."""
from pathlib import Path
import argparse
from v2data import cohort,subset
import native2

def run(root,shard=0,shards=1,engine='paddle'):
    if not 0<=shard<shards:raise ValueError("Invalid worker number")
    ids=sorted(cohort(root))[shard::shards]
    original=native2.subset
    try:
        native2.subset=lambda path,n:ids
        native2.run(root,engine,len(ids))
    finally:
        native2.subset=original
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    run(args.root,args.shard,args.shards)
