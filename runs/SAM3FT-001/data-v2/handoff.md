# round2 数据交接报告：11 张确认阴性人脸照并入（trainer → lead / evaluator）

状态：`completed`（数据并入 + loader 校验完成；不含任何质量判定）
日期：2026-11-06 · 数据根：/root/data/sam3_vl/mun-trung-ca · 来源：/root/normal（只读，未改动）

## 1. 做什么
把用户上传的 11 张【用户确认无黑头】人脸照按 seed=123 确定性划分并入三划分，作为真实确认阴性（confirmed_negative）负样本：
- train(8)：normal 594/604/608/721/780/804/809/810 → 新 id 695–702
- valid(2)：normal 545/606 → 新 id 99–100
- test(1)：normal 418 → 新 id 100
- 每张 copy 为 `<split>/normal_<n>.jpg`；尺寸 604=236x236、606=236x314、其余 640x640（RGB）。

## 2. 具体改动（全部记录哈希）
- `_annotations.coco.json` 三个 split 各追加 images 条目（新 id 从该 split 原 max_id+1 起；file_name/width/height 按实际），**annotations 数组不加任何条目**（0 标注）。
- /root/data/sam3_vl/manifest.json 更新：splits 计数（train 702 / valid 100 / test 100，total 902）、files 追加 normal_* 记录（含 confirmed_negative:true、num_boxes:0、sha256）、新增 `v2_round2_confirmed_negatives` 段。
- before/after sha256 全部记录（见 split_manifest_round2.json 与文章中的哈希表）。

## 3. 新增负样本清单（文件 / 新 id / 尺寸 / sha256）
| split | file_name | new_id | WxH | sha256 |
|---|---|---|---|---|
| train | normal_594.jpg | 695 | 640x640 | 07839775f4f364b34da10c58d2b44349d979483e4dda26fa5b1e26523c5e3255 |
| train | normal_604.jpg | 696 | 236x236 | c3498be1d54be1d2ceeac68cf2e46a5b6a22f12088b245e27d151f3fe2fefb97 |
| train | normal_608.jpg | 697 | 640x640 | df80632270a249d3bf69d6f88cf605b1dd85e27f5381f6e35a50515734855ac3 |
| train | normal_721.jpg | 698 | 640x640 | 90bbbb04f5cd2844e94693a56d3c816ecd376a9001a3cf3faf129f699ea112c5 |
| train | normal_780.jpg | 699 | 640x640 | 86631f76d3de9cc4799d28339efa24957d9b2bb63b538df1fc96b5f9fd895e5d |
| train | normal_804.jpg | 700 | 640x640 | 7119dae662e498379a549752a7f82158b588882481b821c05cf6d7ab3cddc102 |
| train | normal_809.jpg | 701 | 640x640 | cab36fc94ad7abdc7243ea05b5ab188626382250ea6da1e14983bbd223a8e051 |
| train | normal_810.jpg | 702 | 640x640 | 3ca7d3c22dc8115f0ac9cbd2f6ebf543b27c1633eb3a49b1a90d1bd5878d08fa |
| valid | normal_545.jpg | 99 | 640x640 | e5e29ae1a22b501d453d59d6c1e20386b4d5ef5989a3a84cba1b35c96f0c29bb |
| valid | normal_606.jpg | 100 | 236x314 | 6c49d642559dcd63f413537cd7d392e053cc88e101e718ba30c4ca04fb97570a |
| test | normal_418.jpg | 100 | 640x640 | b9ae537d827abc5e9c30dd42c91196178e1c305d9bdc4ea8d1083419183a8356 |

## 4. 更新后 COCO 与 manifest 哈希
| 文件 | sha256_before | sha256_after |
|---|---|---|
| train/_annotations.coco.json | ce2d8243…3b422 | ad6bacc1…484fe |
| valid/_annotations.coco.json | efa8d99b…50668 | 23f9524d…7db |
| test/_annotations.coco.json | 47003fe2…c1a2bc | ede4aa66…bcdab |
| manifest.json | 246b72af…9b8 | 7efe1ce0…c415 |

## 5. loader 校验（必做项，通过）
用官方 `sam3.train.data.coco_json_loaders.COCO_FROM_JSON`（include_negatives=True，与训练/评估同款 loader）分别实例化三 split：
- chunk=None（每图 1 datapoint）：每张新增负样本图返回 **blackheads/pustules/whiteheads 三条 query**，每条 object_ids_output 长度为 0（0 目标），annotations 空。
- category_chunk_size=2（贴合评估 val 配置；query 跨 chunk 拆分）：对每张负样本图跨 chunk 合计后仍为三 query、0 目标。
- 全部 11/11 **PASS**：负样本既不被丢弃，也不会被当成正例。
证据：verify_loader_negatives.py（本地 runs/SAM3FT-001/data-v2/ + 远端 /root/sam3work/），输出已存档。

同时完整性审计：三 split 的 images id/文件名无重复；11 张新增图均 0 标注；normal_* 与源文件 sha256 一致；/root/normal 目录 11 文件原样（未改/未删）。

## 6. 约束执行情况
- ✅ 禁 GPU：全程 CPU，未启动第二轮训练
- ✅ 只追加/更新派生 COCO 与 manifest，未改 /root/normal 原始图、未改原始标注、未改评估配置
- ✅ before/after 哈希留痕，可复算

## 7. 缺口/注意
- 这 11 张是【用户确认无黑头】= 真实阴性，但其是否已穷尽“无其他缺陷（pustule/whitehead 也自然为 0）”由用户确认口径决定：我们标为 confirmed_negative 且全类别 0 目标；评估侧如需“正常皮肤无任何输出”约束，可据此计量。
- 新 id 只在本 split 内唯一（test 与 valid 的 100 是各自文件内 id，跨 split 不要求全局唯一，COCO 按文件隔离）。
- 未插入到第二轮训练（未获启动授权）；这些负样本供后续训练与评估使用。
