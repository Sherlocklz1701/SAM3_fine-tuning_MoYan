import sys
from hydra import initialize, compose
from omegaconf import OmegaConf

sys.path.insert(0, "/root/sam3-main")
from sam3.train.utils.train_utils import register_omegaconf_resolvers
register_omegaconf_resolvers()

with initialize(version_base=None, config_path="../sam3-main/sam3/train/configs"):
    for name in ["mun_trung_ca_eval_val_round2_base",
                 "mun_trung_ca_eval_val_round2_ft",
                 "mun_trung_ca_eval_test_round2_ft",
                 "mun_trung_ca_eval_test_round2_base"]:
        cfg = compose(config_name=name)
        v = cfg.trainer.data.val
        print("OK %s | mode=%s | img=%s | ann=%s | log=%s | ckpt=%s | super=%s" % (
            name, cfg.trainer.mode, v.dataset.img_folder, v.dataset.ann_file,
            cfg.paths.experiment_log_dir, cfg.trainer.model.checkpoint_path,
            cfg.roboflow_train.supercategory))
        # confirm data points at 100-image COCOs
        import json, os
        ann = v.dataset.ann_file
        d = json.load(open(ann))
        print("     -> %d images (normal: %d), %d anns" % (
            len(d["images"]), sum(1 for im in d["images"] if "normal" in im["file_name"]),
            len(d["annotations"])))
