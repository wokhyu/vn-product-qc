"""Ghép frame của các video trong tập test defect thành một video demo, xen khung trống giữa các chai.

    python tools/make_demo_video.py            # ghi results/demo_video/input.mp4
    python script/realtime_vn_qc.py --source results/demo_video/input.mp4 --headless --save-video results/demo_video/output.mp4

Mỗi đoạn là một chai (một clip test), giống băng chuyền đưa từng chai qua camera.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import DATA, RESULTS

OUT = RESULTS / "demo_video"
ORDER = ["normal", "underfilled", "no_cap", "losse_cap", "miss_label"]  # thứ tự các chai trên "băng chuyền"
PER_CLIP, BLANK, FPS = 40, 15, 10


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(RESULTS / "defect" / "split.csv")
    sp = sp[(sp.split == "test") & sp["clip"].notna()]
    sp["frame"] = sp.img.map(lambda s: int(re.search(r"_mp4-(\d+)", s).group(1)))
    label = sp.groupby("clip").strat.agg(lambda s: s.value_counts().idxmax())
    w = cv2.VideoWriter(str(OUT / "input.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 640))
    rows = []
    for lab in ORDER:
        clips = label[label == lab].index
        if not len(clips):
            continue
        fr = sp[sp["clip"] == clips[0]].sort_values("frame")
        idx = np.linspace(0, len(fr) - 1, min(PER_CLIP, len(fr))).astype(int)
        for p in fr.iloc[idx].path:
            img = cv2.imread(str(DATA / "defect" / "test" / "images" / Path(p).name))
            w.write(cv2.resize(img, (640, 640)))
        for _ in range(BLANK):
            w.write(np.zeros((640, 640, 3), np.uint8))
        rows.append(dict(order=len(rows) + 1, label=lab, clip=int(clips[0]), frames=len(idx)))
    w.release()
    pd.DataFrame(rows).to_csv(OUT / "input_plan.csv", index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
