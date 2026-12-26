"""Fetch the five CORD v2 shards outside the previously seen test set."""
import sys,json
from pathlib import Path
from inputs3 import INPUTS,fetch
PARTS=[
 ('train-00000-of-00004-b4aaeceff1d90ecb',490224630,'da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc'),
 ('train-00001-of-00004-7dbbe248962764c5',441418432,'cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e'),
 ('train-00002-of-00004-688fe1305a55e5cc',443802181,'591e2db8fe8b1d364b054f46e8c375b7f00e72578914ba46a573b6858162cab2'),
 ('train-00003-of-00004-2d0cd200555ed7fd',455555434,'1ffd9de8d6fbcee7630fd4cdfedff05b9b7fabc0fae4fc17557c5fe7cf178748'),
 ('validation-00000-of-00001-cc3c5779fe22e8ca',242080800,'0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15')]
def shard(root,j):
    name='cord4part'+str(j)
    key,size,h=PARTS[j]
    INPUTS[name]=(*INPUTS['cord'][:2],'data/'+key+'.parquet',size,h)
    return fetch(root,name)
if __name__=='__main__':
    for i in range(5):shard(Path(sys.argv[1]),i)
