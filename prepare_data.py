"""Build the 30-class speed-limit data set from the Mapillary Traffic Sign Dataset (MTSD v2, fully annotated part).

Reads  $LVPCA_DATA/MTSD/fully_annotated_annotation.zip, fully_annotated_images.train.{0,1,2}.zip, fully_annotated_images.val.zip
       detection_data/splits/image_order.csv (the images used, 4368 of MTSD train and 646 of MTSD val) and detection_data/labels/
Writes detection_data/mtsd_allsl.json          image list: key, label (largest clean sign, 0 = no sign), sign size and center
       detection_data/det_targets_allsl.json   boxes [y0, x0, y1, x1, class] of the clean signs and boxes to ignore, in the 960x1280 frame
       $LVPCA_DATA/mtsd_allsl_1280/{train,val}/<key>.jpg   images letterboxed to 960x1280
A sign is clean if it is not occluded, out of frame, dummy or ambiguous and its shorter side has at least 20 pixels in the frame.

Usage: python prepare_data.py [--no_images]"""
import csv, io, json, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import repo_paths as RP
H, W = 960, 1280
MTSD = os.path.join(RP.DATA, "MTSD")
rows = lambda f: list(csv.DictReader(open(os.path.join(RP.MC, *f.split("/")), newline="")))


def lists():
    classes = [r["name"] for r in sorted(rows("labels/allsl_classes.csv"), key=lambda r: int(r["index"]))]
    label = {r["key"]: r["label"] for r in rows("labels/allsl.csv")}
    data, targets = {"train": [], "val": []}, {"train": {}, "val": {}}
    with zipfile.ZipFile(os.path.join(MTSD, "fully_annotated_annotation.zip")) as z:
        member = {os.path.basename(n)[:-5]: n for n in z.namelist() if "/annotations/" in n and n.endswith(".json")}
        for r in rows("splits/image_order.csv"):
            k, s = r["key"], r["split"]; a = json.loads(z.read(member[k]))
            sc = min(W / a["width"], H / a["height"]); ox, oy = (W - a["width"] * sc) / 2, (H - a["height"] * sc) / 2
            gt, ign = [], []
            for o in a["objects"]:
                if "speed-limit" not in o["label"]:
                    continue
                b, p = o["bbox"], o["properties"]
                box = [b["ymin"] * sc + oy, b["xmin"] * sc + ox, b["ymax"] * sc + oy, b["xmax"] * sc + ox]
                clean = not (p["occluded"] or p["out-of-frame"] or p["dummy"] or p["ambiguous"]) and min(box[2] - box[0], box[3] - box[1]) >= 20
                if o["label"] in classes and clean: gt.append(box + [classes.index(o["label"])])
                else: ign.append(box)
            it = {"key": k, "label": 0, "sign_px": 0.0, "center": None, "height": a["height"], "width": a["width"]}
            if gt:
                g = max(gt, key=lambda g: (g[2] - g[0]) * (g[3] - g[1]))
                it.update(label=int(g[4]), sign_px=float(max(g[2] - g[0], g[3] - g[1])), center=[(g[0] + g[2]) / 2, (g[1] + g[3]) / 2])
            assert classes[it["label"]] == label[k], (k, classes[it["label"]], label[k])
            data[s].append(it); targets[s][k] = {"label": it["label"], "gt": gt, "ignore": ign}
    meta = {"classes": classes, "min_sign_px": 20.0, "target_high_resolution": [H, W]}
    json.dump({"meta": meta, **data}, open(os.path.join(RP.MC, "mtsd_allsl.json"), "w"))
    json.dump({"meta": {"frame": [H, W], "classes": classes, "min_side": 20.0, "box_format": "y0,x0,y1,x1 (px)"}, **targets},
              open(os.path.join(RP.MC, "det_targets_allsl.json"), "w"))
    print("images", {s: len(v) for s, v in data.items()}, "| clean signs", {s: sum(len(t["gt"]) for t in v.values()) for s, v in targets.items()}, flush=True)
    return data


def letterbox(im):
    im = im.convert("RGB"); s = min(W / im.width, H / im.height)
    new = (max(1, round(im.width * s)), max(1, round(im.height * s))); im = im.resize(new, Image.BILINEAR)
    out = Image.new("RGB", (W, H), (0, 0, 0)); out.paste(im, ((W - new[0]) // 2, (H - new[1]) // 2)); return out


def images(data):
    for s, zips in (("train", [f"fully_annotated_images.train.{i}.zip" for i in range(3)]), ("val", ["fully_annotated_images.val.zip"])):
        os.makedirs(os.path.join(RP.IMAGES, s), exist_ok=True)
        path = lambda k: os.path.join(RP.IMAGES, s, k + ".jpg")
        want = {it["key"] for it in data[s] if not os.path.exists(path(it["key"]))}
        for zp in zips:
            if not want: break
            with zipfile.ZipFile(os.path.join(MTSD, zp)) as z:
                todo = [n for n in z.namelist() if n.endswith(".jpg") and os.path.basename(n)[:-4] in want]
                def work(a):
                    n, raw = a; k = os.path.basename(n)[:-4]
                    letterbox(Image.open(io.BytesIO(raw))).save(path(k) + ".tmp", "JPEG", quality=95); os.replace(path(k) + ".tmp", path(k)); return k
                with ThreadPoolExecutor(8) as ex:
                    for c in range(0, len(todo), 64):
                        want -= set(ex.map(work, [(n, z.read(n)) for n in todo[c:c + 64]]))
            print(s, zp, "done,", len(want), "images left", flush=True)
        assert not want, f"{len(want)} {s} images not found in the archives"


if __name__ == "__main__":
    D = lists()
    if "--no_images" not in sys.argv:
        images(D)
