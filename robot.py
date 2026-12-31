"""Offline audit worker called by UiPath. No posting to a live service."""
import json
from pathlib import Path
import sys
from erp import run

def audit(root):
    if not __debug__:
        raise RuntimeError("Run without -O")
    summary={"sandbox":run(2)}
    if (root/"ocr").is_dir() and (root/"layout").is_dir():
        from evaluate import evaluate
        summary["benchmark"]=evaluate(root)
    if (root/"scores-local.csv").is_file():
        from finish2 import verify
        summary["v2_replay"]=verify(root,Path(__file__).resolve().parent/"results-v2")
    if (root/"scores-v3.csv").is_file():
        from verify3 import verify as replay3
        summary["v3_replay"]=replay3(root,Path(__file__).resolve().parent/"results-v3")
    if (root/"v4-private-scores.csv").is_file():
        from verify4 import replay
        summary["v4_replay"]=replay(root,Path(__file__).resolve().parent/"results-v4")
    release=Path(__file__).resolve().parent/"results-v5"
    if release.is_dir():
        from check5 import verify as verify5
        summary["v5_aggregates"]=verify5(release)
    release=Path(__file__).resolve().parent/"results-v6"
    if release.is_dir():
        from check6 import verify as verify6
        summary["v6_aggregates"]=verify6(release)
    release=Path(__file__).resolve().parent/"results-v7"
    from check7 import verify as verify7
    summary["v7_aggregates"]=verify7(release)
    from check9 import verify as verify9
    summary["v9_aggregates"]=verify9(Path(__file__).resolve().parent/"results-v9")
    return summary

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve(strict=True)
    if root.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Select a private directory outside the repository")
    summary=audit(root)
    target=root/"robot-audit.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(summary,indent=2)+"\n")
    temp.replace(target)
