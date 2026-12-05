"""Build the Messidor-2 manifest: image path, adjudicated grade, exam pair id.

Inputs (all stay outside git; the licence forbids redistribution):
  --images  folder with the unzipped Messidor-2 images (searched recursively)
  --pairs   messidor-2.csv from ADCIS (columns left, right: the two eyes of one examination)
  --grades  Kaggle google-brain/messidor2-dr-grades CSV
            (image_id, adjudicated_dr_grade, adjudicated_dme, adjudicated_gradable)
"""
import argparse
from pathlib import Path

import pandas as pd


def build(images_dir, pairs_csv, grades_csv):
    files = {p.name.lower(): str(p) for p in Path(images_dir).rglob("*") if p.is_file()
             and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}}
    pairs = pd.read_csv(pairs_csv, sep=None, engine="python")
    pairs.columns = [c.strip().lower() for c in pairs.columns]
    grades = pd.read_csv(grades_csv)

    pair_of = {}
    for i, r in pairs.iterrows():
        for side in ("left", "right"):
            if isinstance(r[side], str):
                pair_of[r[side].strip().lower()] = i
    df = grades.rename(columns={"adjudicated_dr_grade": "grade", "adjudicated_dme": "dme",
                                "adjudicated_gradable": "gradable"}).copy()
    df["key"] = df["image_id"].str.strip().str.lower()
    df["path"] = df["key"].map(files)
    nxt = len(pairs)
    pid = []
    for img in df["key"]:
        if img in pair_of:
            pid.append(pair_of[img])
        else:
            pid.append(nxt)
            nxt += 1
    df["pair_id"] = pid

    report = {
        "images found on disk": len(files),
        "rows in grades file": len(grades),
        "grades rows with an image on disk": int(df["path"].notna().sum()),
        "grades rows with no image on disk": int(df["path"].isna().sum()),
        "images on disk with no grade": len(set(files) - set(df["key"])),
        "images in pairs file": len(pair_of),
        "pair-file images with no grade": len(set(pair_of) - set(df["key"])),
        "grades rows not in any pair": int((~df["key"].isin(pair_of)).sum()),
        "exam pairs": int(df["pair_id"].nunique()),
        "gradable images": int((df["gradable"] == 1).sum()),
        "ungradable images": int((df["gradable"] == 0).sum()),
    }
    return df, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--out", required=True, help="manifest CSV (write it to Drive, not to the repo)")
    a = ap.parse_args()
    df, rep = build(a.images, a.pairs, a.grades)
    for k, v in rep.items():
        print(f"{k:38s} {v}")
    g = df[df["gradable"] == 1]
    print("\ngrade counts, gradable images:", g["grade"].value_counts().sort_index().to_dict())
    print("grade counts, ungradable images:", df[df["gradable"] == 0]["grade"].value_counts().sort_index().to_dict())
    print("referable (grade >= 2) among gradable:", int((g["grade"] >= 2).sum()), "of", len(g))
    df.to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
