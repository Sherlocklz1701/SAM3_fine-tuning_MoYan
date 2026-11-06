import json

G = json.load(open("/root/data/sam3_vl/mun-trung-ca/test/_annotations.coco.json"))
by_id = {im["id"]: im for im in G["images"]}
an = [a for a in G["annotations"] if a["category_id"] == 3]
import collections
for img in [66, 3, 87, 48]:
    im = by_id[img]
    print("test img%d file=%s size=%s" % (img, im["file_name"], (im["width"], im["height"])))
    boxes = [a["bbox"] for a in an if a["image_id"] == img]
    areas = [b[2]*b[3] for b in boxes]
    xs = [b[0] + b[2]/2 for b in boxes]
    ys = [b[1] + b[3]/2 for b in boxes]
    W, H = im["width"], im["height"]
    # grid-like? distribution of centers
    xq = sorted(xs); yq = sorted(ys)
    def spread(vals, lo, hi):
        # fraction in central band vs edges
        return None
    import statistics
    print("   n=%d area p50=%.0f p90=%.0f  center span x:%.0f-%.0f y:%.0f-%.0f (img %dx%d)" % (
        len(boxes), sorted(areas)[len(areas)//2], sorted(areas)[int(len(areas)*0.9)],
        min(xs), max(xs), min(ys), max(ys), W, H))
    # nearest-neighbor spacing regularity (coefficient of variation)
    # crude: count unique (rounded) center x,y
    xr = collections.Counter((round(x/16), round(y/16)) for x, y in zip(xs, ys))
    print("   unique 16px cells=%d of %d boxes (regular grid -> high ratio)" % (len(xr), len(boxes)))
