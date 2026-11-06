from PIL import Image
import numpy as np, json

def stats(p):
    im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
    h, w, _ = im.shape
    g = im.mean(axis=2)
    return {"size": f"{w}x{h}", "mean_rgb": [round(x,1) for x in im.mean(axis=(0,1))],
            "mean_gray": round(g.mean(),1), "std_gray": round(g.std(),1),
            "p5_gray": round(float(np.percentile(g,5)),1), "p95_gray": round(float(np.percentile(g,95)),1)}

for label, p in [
    ("test img66 (75wh,0tp)", "/Users/wudu/Downloads/SAM3_agent/runs/SAM3FT-001/evaluation/round2_visuals/test_66.jpg"),
    ("test img3 (65wh,0tp)", "/Users/wudu/Downloads/SAM3_agent/runs/SAM3FT-001/evaluation/round2_visuals/test_3.jpg"),
    ("valid img12 (43wh,42tp)", "/Users/wudu/Downloads/SAM3_agent/runs/SAM3FT-001/evaluation/round2_visuals/valid_12.jpg")]:
    print(label, stats(p))
