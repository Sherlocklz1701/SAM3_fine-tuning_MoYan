import os, random, sys, logging

logging.disable(logging.CRITICAL)

def main():
    from hydra import initialize, compose
    from omegaconf import OmegaConf
    sys.path.insert(0, "/root/sam3-main")
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    with initialize(version_base=None, config_path="."):
        cfg = compose(config_name="mun_trung_ca_eval_neg_ft.yaml")
    print("HYDRA_OK mode=%s log=%s img=%s ann=%s ckpt=%s gpus=%s" % (
        cfg.trainer.mode, cfg.paths.experiment_log_dir,
        cfg.trainer.data.val.dataset.img_folder, cfg.trainer.data.val.dataset.ann_file,
        cfg.trainer.model.checkpoint_path, cfg.launcher.gpus_per_node))

    from sam3.train.train import single_proc_run
    main_port = random.randint(29000, 32000)
    single_proc_run(local_rank=0, main_port=main_port, cfg=cfg, world_size=1)

if __name__ == "__main__":
    main()
