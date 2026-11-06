# Round-2 (SKIN-E001) 训练 hash_manifest

生成：2026-11-06（trainer，task-5）。哈希算法：sha256。除注明外，路径均在本地 `runs/SAM3FT-001/train_round2/`（远端路径注明）。

## 1. 配置
| 文件 | sha256 |
|---|---|
| configs/mun_trung_ca_round2.yaml（远端，训练实际使用） | `923e18bfbad697ae777fc59fb3dde7bc458c79232535af0236144c357d2c42c7` |
| spec/config_round2.yaml（hydra 渲染，远端 /root/runs/sam3ft-muntrungca_round2/config.yaml） | `1675389e7f3a1fcbe9b073a4151431d9b59048cce37ee2720bb9d531e9c221dc` |
| spec/config_resolved_round2.yaml（解析后） | `fba326d4aa50de414541bf8c9bfbef007cab482cddd51560e7bed585c6ab4894` |
| spec/train_stats_round2.json（远端 logs/mun-trung-ca/train_stats.json） | `09ce135f2b8992ca25d490805ca6a0bbd7df67621d83cc7399b4aa393be501ec` |
| spec/val_stats_round2.json（远端 val_stats.json） | `8112e182db170efedc11fa3d1f827dc22102169029bb5138009765b58ca77ba9` |
| logs_round2.txt（远端 logs/mun-trung-ca/log.txt 摘要） | `76340a3b5c7cd3fb6c2a355b06949a2a1dee693db84631551df7dbc64a98e29a` |

## 2. 远端训练产物（/root/runs/sam3ft-muntrungca_round2/）
| 产物 | 说明 | sha256 |
|---|---|---|
| checkpoints/checkpoint.pt | 训练滚动 checkpoint（模型+optimizer+逻辑） | 见 finalize（≈10GB，未单独快照；final 副本哈希为准） |
| final/sam3ft_muntrungca_round2_epoch8.pt | 固化最终 checkpoint（epoch=8, steps.train=5832） | `8a118f53de1fc211eb8d0fd7f77d87dc2f28908a0d777208db641beb2a9c6c7f` |
| final/sam3ft_muntrungca_round2_model_only.pth | model-only（无 detector. 前缀，键名=训练器原样） | `56d7d3a9318893a72f4b63c29b4b1ace6749384e2d1a2b7b28f1db7a982d08f0` |
| final/sam3ft_muntrungca_round2_model_only_detector_prefix.pth | model-only（detector. 前缀副本，官方 loader 可直接加载） | `002b2713671c8863be317bf5c21d546edc3b84739c02ecb1649cfe54db39a1c4` |
| final/finalize_summary.json | 固化摘要（本目录有镜像） | `e06a1bab6ad9e130afbd6de4f80508a93040fd305a6a9bb097f536fb9e7b6577` |

## 3. 抗类混淆过采样（train 数据侧，前置步骤）
- 远端 train_coco 更新前后：before `ad6bacc12c4de8dfd47436eb59326ef7602889ada986d0ea9c8c1fab3f4484fe` → after `c30bd6bbeb81d5a0d67a7c90bffc8221a13d7d88c94342a4476093505e48210f`（train/_annotations.coco.json）
- 新图 27 张：id 703–729，文件名 `whiteheads_oversample_<srcid>.jpg`，每张 sha256 见 oversample_summary.json（`aca21ca16e9975d6a48dcf52f915d29b393e7928a1c48c3d1111fc0d20399154`）
- manifest.json 更新后 sha256：`6c4e15bb6cb7fdd9e68d4ba4b7b62ed62a8176f8459e82258c368c72cc723a2a`（增 v2_round2_oversample_whiteheads 段）

## 4. 本地脚本 sha256（runs/SAM3FT-001/train_round2/）
| 文件 | sha256 |
|---|---|
| oversample_whiteheads.py | `636d1d150503ae4a7cf99dcbaa656d2a0bceac77394c12d325a175e30581f3e8` |
| verify_round2_train_loader.py | `031dd95b56d5834e9aa9a75582232776d454f0422528690e778aa18161651ae2` |
| finalize_ckpt_round2.py | `bf4b0772a2f7babff4278e15949dfc4a9457535170deced01944977acff2d716` |
| monitor.sh | `5bcc7162a6e74276f95804e774b9016c36fc63903d44b9c29a4da8f816f97297` |
