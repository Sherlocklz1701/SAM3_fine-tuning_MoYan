# SAM3FT-001 训练产物哈希清单（trainer 交接）
生成：2026-11-05 05:40 UTC · 运行目录 /root/runs/sam3ft-muntrungca · 数据快照哈希与远程一致（本地已拉镜像到 runs/SAM3FT-001/train/{spec,artifacts}）

## 配置
| 路径 | sha256 |
|---|---|
| /root/runs/sam3ft-muntrungca/config.yaml | 1495a41af154c5b9932a9c1b18c4cc2e95ca79b122374c41a2fbf02b4c138e39 |
| /root/runs/sam3ft-muntrungca/config_resolved.yaml | 15ffe657d26fde555f4290de51cc0cee9d5bec78737fcb36f5bd292661dcbcfa |

## 权重（最终模型状态字典）
| 路径 | 字节 | sha256 |
|---|---|---|
| checkpoints/checkpoint.pt | 10009567404 | 9630e50cf89dfd8cefc3d37f49ee9334102293b12c188a3f7b8047d1c19ea297 |
| final/sam3ft_muntrungca_epoch8.pt | 10009567404 | 9630e50cf89dfd8cefc3d37f49ee9334102293b12c188a3f7b8047d1c19ea297 |
| final/sam3ft_muntrungca_model_only.pth | — | ab0dc02f85ae4592c78d65a2a8ddc34d59c3a2379926dbdc3a213ee64338055b |
| (过程证据) /root/sam3work/ckpt_snapshot.pt (epoch3 中期) | 10009567404 | 8f9862fcbe5c06550fc8b9ec7fa334f39d101351d658f4f11066e08961bcaf0b |

## 训练/验证统计与预测
| 路径 | sha256 |
|---|---|
| logs/mun-trung-ca/train_stats.json | 63ceef1f7d79562a7f0ef1a5123f436a53b160cad2e259c7c841b12df13d620d |
| logs/mun-trung-ca/val_stats.json | 3e893c546f81d019466a7704ce65553b5914f2333da2dba0604a35d1ca487e67 |
| logs/mun-trung-ca/best_stats.json | 870158aa1c9d72391aaa30c22e5fb2383afdf3d96b8abd0a66f052a4c3a752b7 |
| logs/mun-trung-ca/log.txt | 227ef9bc7cdb3936b0dc93a8bf52c9abbc0a2c91447f3366504d5cb2c66b4bce |
| dumps/roboflow/mun-trung-ca/coco_predictions_bbox.json | 36625d8e0f1347f6ddd8393bba43727ebaf7543dba4e73df5e12a053d47824a1 |
| /root/sam3work/ft_run4.log（原始运行日志） | aeb191825db7cd612a69a850d4a7abfcaa17c0eae526fa5bda19ded5bca3c6e9 |

## 本地镜像（上述文件已 scp 到 runs/SAM3FT-001/train/，sha256 一致）
- spec/config.yaml, spec/config_resolved.yaml
- artifacts/{train_stats.json, val_stats.json, best_stats.json, log.txt, ft_run4.log, coco_predictions_bbox.json}

## 代码补丁
- /root/sam3-main/sam3/perflib/fused.py（已修补）sha256 = 40bcf75881a4513c118a3565d1123247192c9745e0e725408b05f16283643f53
- 原件 /root/sam3work/patches/fused.py.orig sha256 = f528109e043331da4c240741d1403812b2020801d8f01af0b5fbf0c6e93c1af6
