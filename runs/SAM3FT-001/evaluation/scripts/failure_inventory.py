import json
cls = {1: "blackheads", 2: "pustules", 3: "whiteheads"}
for tag, path in [("BASE", "eval_metrics_base_valid.json"),
                  ("FT", "eval_metrics_ft_valid.json")]:
    o = json.load(open(path))
    print("===== %s valid: failure/uncertain case inventory (thr 0.5) =====" % tag)
    for c in (1, 2, 3):
        t = o["display_metrics"][str(c)]["thr_0.5"]
        sc = o["display_metrics"][str(c)]["scale_stratified"]
        print("  %s:" % cls[c])
        print("    TP=%s FP=%s FN=%s (boxes); FP图=%s FB图ids=%s" % (
            t["tp"], t["fp"], t["fn"], t["fp_images"], t["fp_image_ids"]))
        print("    pos(有该类GT)图=%s 阴性候选图=%s 其中误报=%s -> ref率=%s" % (
            t["pos_img_n"], t["neg_img_n_reference"], t["neg_img_fp_reference"],
            t["neg_img_fp_rate_reference"]))
        print("    scale matched/unmatched:",
              {k: "%s/%s" % (v["matched"], v["unmatched"]) for k, v in sc.items()})
    # max-score note
    import json as j
    preds = j.load(open("/root/runs/sam3ft-muntrungca-eval/valid_ft/dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json"))
    print("  (ft valid boxes total=%s)" % len(preds))
