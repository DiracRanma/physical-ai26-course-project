"""Check the RGB predicates on archived camera frames and the recorded gripper joints.

This is a key-frame diagnostic, not a new simulation run or an official score.
"""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
from PIL import Image

from scripts.toy_blocks_rgb_evidence import CameraJointObserver


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("captures",type=Path)
    parser.add_argument("pilot_dataset",type=Path)
    parser.add_argument("report",type=Path)
    args=parser.parse_args()
    d=str(args.pilot_dataset/"data/chunk-*/*.parquet")
    cases=[
        (0,"green_block","in_box",False),
        (480,"green_block","held",True),
        (810,"green_block","in_box",True),
        (810,"blue_block","in_box",False),
        (1620,"blue_block","in_box",True),
        (1620,"red_block","in_box",False),
        (2430,"red_block","in_box",True),
    ]
    observer=CameraJointObserver()
    con=duckdb.connect()
    out=[]
    for step,name,flag,expected in cases:
        q=con.execute('SELECT "observation.state" FROM read_parquet(?) WHERE frame_index=?',
                      [d,55+step]).fetchone()[0]
        load=lambda camera:np.asarray(Image.open(args.captures/f"{step:04d}-{camera}.jpg"))
        evidence=observer(load("front"),load("wrist"),q,name)
        value=getattr(evidence,flag)
        assert value is expected,(step,name,flag,value)
        out.append(dict(frame=step,object=name,signal=flag,value=value))
    with args.report.open("x") as f:
        json.dump(dict(method="archived RGB key frames + recorded gripper joint state",checks=out),f,indent=2)
        f.write("\n")
    print("Verified key-frame signals:",len(out))


if __name__=="__main__":
    main()
