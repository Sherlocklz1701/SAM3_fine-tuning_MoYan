# 数据集独立核查 (data_audit) — SAM3FT-001 / SKIN-E001

核查方式：独立重读 raw YOLO labels + COCO JSON + 独立重算文件哈希，不直接采信转换脚本输出。

## 1. Raw YOLO 独立统计（重读 labels/*.txt）

| split | images(磁盘) | labels文件 | 框总数 | blackheads | pustules | whiteheads | 空label图片(应为0) |
|---|---|---|---|---|---|---|---|
| train | 694 | 694 | 5821 | 2548 | 1644 | 1629 | 0 |
| valid | 98 | 98 | 666 | 83 | 222 | 361 | 0 |
| test | 99 | 99 | 832 | 325 | 274 | 233 | 0 |

Raw 框总数（三切割独立重读）= 7319。

## 2. COCO JSON 校验（train/valid/test）

### train: images=694 annotations=5821 categories=3
- category map: `{"1": "blackheads", "2": "pustules", "3": "whiteheads"}`
- 框数 per class: `{"blackheads": 2548, "pustules": 1644, "whiteheads": 1629}`
- 含类图片数: `{"blackheads": 124, "pustules": 472, "whiteheads": 108}`
- 目标尺度分层(框数, 面积): `{"blackheads": {"medium(1024-9216px\u00b2)": 108, "small(<1024px\u00b2)": 2426, "large(>9216px\u00b2)": 14}, "pustules": {"medium(1024-9216px\u00b2)": 703, "small(<1024px\u00b2)": 800, "large(>9216px\u00b2)": 141}, "whiteheads": {"large(>9216px\u00b2)": 22, "medium(1024-9216px\u00b2)": 586, "small(<1024px\u00b2)": 1021}}`
- bbox 问题数: 0
### valid: images=98 annotations=666 categories=3
- category map: `{"1": "blackheads", "2": "pustules", "3": "whiteheads"}`
- 框数 per class: `{"blackheads": 83, "pustules": 222, "whiteheads": 361}`
- 含类图片数: `{"blackheads": 13, "pustules": 57, "whiteheads": 29}`
- 目标尺度分层(框数, 面积): `{"blackheads": {"small(<1024px\u00b2)": 65, "medium(1024-9216px\u00b2)": 17, "large(>9216px\u00b2)": 1}, "pustules": {"medium(1024-9216px\u00b2)": 111, "small(<1024px\u00b2)": 94, "large(>9216px\u00b2)": 17}, "whiteheads": {"small(<1024px\u00b2)": 273, "medium(1024-9216px\u00b2)": 88}}`
- bbox 问题数: 0
### test: images=99 annotations=832 categories=3
- category map: `{"1": "blackheads", "2": "pustules", "3": "whiteheads"}`
- 框数 per class: `{"pustules": 274, "whiteheads": 233, "blackheads": 325}`
- 含类图片数: `{"pustules": 67, "whiteheads": 17, "blackheads": 17}`
- 目标尺度分层(框数, 面积): `{"pustules": {"small(<1024px\u00b2)": 179, "medium(1024-9216px\u00b2)": 75, "large(>9216px\u00b2)": 20}, "whiteheads": {"small(<1024px\u00b2)": 185, "large(>9216px\u00b2)": 5, "medium(1024-9216px\u00b2)": 43}, "blackheads": {"small(<1024px\u00b2)": 308, "medium(1024-9216px\u00b2)": 17}}`
- bbox 问题数: 0

## 3. 哈希与 manifest 对比 + 跨划分重复内容（D03/D06）

- 独立重算文件哈希数: 891, 唯一内容哈希: 891
- manifest 哈希不匹配: 0 条
- 不在 manifest 中的文件: 0 条
- **跨划分精确重复内容（泄漏信号）: 0 组**

## 4. 区域框筛查候选（D02，仅筛查非结论）

筛查规则：box 面积 ≥ 20% 图面积 或 max(bw,bh) ≥ 40% min(w,h)。用于发现区域框候选，粒度的最终确认需看图像内容。

| split | 候选框数 | 涉及图片数 |
|---|---|---|
| train | 22 | 22 |
| valid | 0 | 0 |
| test | 0 | 0 |
- train 图{"image_id": 66, "file": "17d1327041b630b4713b536fb587faf5_165.jpg", "ann": 464, "category": "pustules", "bbox": [168.01, 208.99, 279.0, 186.01], "area_frac": 0.1267, "dim_frac": 0.4359}
- train 图{"image_id": 82, "file": "1ec98f70f7930c658a314333efd336a3_181.jpg", "ann": 741, "category": "pustules", "bbox": [106.0, 189.99, 329.01, 227.0], "area_frac": 0.1823, "dim_frac": 0.5141}
- train 图{"image_id": 90, "file": "21e237a220ae008a66a2343576667135_189.jpg", "ann": 851, "category": "blackheads", "bbox": [44.99, 45.01, 563.01, 594.99], "area_frac": 0.8178, "dim_frac": 0.9297}
- train 图{"image_id": 203, "file": "56e7ddab33cb4a2b822cd142ba096a87_302.jpg", "ann": 1753, "category": "pustules", "bbox": [141.01, 179.01, 289.98, 227.99], "area_frac": 0.1614, "dim_frac": 0.4531}
- train 图{"image_id": 225, "file": "5ff77fcf4ede9273109d1568daf93b5b_324.jpg", "ann": 1931, "category": "pustules", "bbox": [204.99, 189.0, 329.01, 227.0], "area_frac": 0.1823, "dim_frac": 0.5141}
- train 图{"image_id": 236, "file": "64e06f91824089c2b4cb936331a59c19_335.jpg", "ann": 2010, "category": "blackheads", "bbox": [115.01, 154.0, 442.01, 412.01], "area_frac": 0.4446, "dim_frac": 0.6906}
- train 图{"image_id": 247, "file": "69bced449e5bb72c6ccbdb076a63b5e8_346.jpg", "ann": 2060, "category": "blackheads", "bbox": [113.99, 15.5, 254.01, 497.0], "area_frac": 0.3082, "dim_frac": 0.7766}
- train 图{"image_id": 280, "file": "766ce55dc431037f0fb01fd27d970718_379.jpg", "ann": 2352, "category": "pustules", "bbox": [193.0, 262.5, 353.0, 303.99], "area_frac": 0.262, "dim_frac": 0.5516}
- train 图{"image_id": 283, "file": "77740d295c2c73f7f691c935ce1451d7_382.jpg", "ann": 2358, "category": "pustules", "bbox": [168.01, 208.99, 279.0, 186.01], "area_frac": 0.1267, "dim_frac": 0.4359}
- train 图{"image_id": 289, "file": "798d1340b02426fb65918d1767a82945_388.jpg", "ann": 2400, "category": "pustules", "bbox": [167.01, 127.0, 353.0, 303.99], "area_frac": 0.262, "dim_frac": 0.5516}
- train 图{"image_id": 292, "file": "7abc5ce6e18b351a3d104ff2879eb164_391.jpg", "ann": 2410, "category": "pustules", "bbox": [141.01, 232.01, 289.98, 227.99], "area_frac": 0.1614, "dim_frac": 0.4531}
- train 图{"image_id": 350, "file": "9070a94bd5e4de82807573567eb626a8_449.jpg", "ann": 2918, "category": "blackheads", "bbox": [2.49, 44.0, 347.0, 436.0], "area_frac": 0.3694, "dim_frac": 0.6813}
- train 图{"image_id": 375, "file": "9b8d8cf1a23cce61a4ca35aad588f703_474.jpg", "ann": 3073, "category": "blackheads", "bbox": [108.5, 60.5, 264.99, 374.01], "area_frac": 0.242, "dim_frac": 0.5844}
- train 图{"image_id": 379, "file": "9d46ded1a2bfa54241612dfd33954ba1_478.jpg", "ann": 3086, "category": "pustules", "bbox": [168.01, 244.0, 279.0, 186.01], "area_frac": 0.1267, "dim_frac": 0.4359}
- train 图{"image_id": 392, "file": "a3636e6b8d4f5db1768cc11bb0c59f61_491.jpg", "ann": 3234, "category": "blackheads", "bbox": [122.01, 32.01, 429.0, 607.99], "area_frac": 0.6368, "dim_frac": 0.95}
- train 图{"image_id": 421, "file": "ad2772997bed004c100498f5bf393558_520.jpg", "ann": 3475, "category": "pustules", "bbox": [119.98, 128.0, 353.0, 303.99], "area_frac": 0.262, "dim_frac": 0.5516}
- train 图{"image_id": 456, "file": "b577e0a49d9ccd03bc910065650ce165_555.jpg", "ann": 3733, "category": "blackheads", "bbox": [179.51, 160.01, 299.01, 371.99], "area_frac": 0.2716, "dim_frac": 0.5812}
- train 图{"image_id": 479, "file": "bc7d426c28f09ae8dc33c6363de16912_578.jpg", "ann": 3944, "category": "pustules", "bbox": [209.0, 180.0, 289.98, 227.99], "area_frac": 0.1614, "dim_frac": 0.4531}
- train 图{"image_id": 559, "file": "d8a3bf47b7c6dd736f2f063a1e8bc5aa_658.jpg", "ann": 4548, "category": "pustules", "bbox": [209.99, 168.01, 186.01, 279.0], "area_frac": 0.1267, "dim_frac": 0.4359}
- train 图{"image_id": 569, "file": "db38ce7d6a1a625f00cd3b9e50bca8fa_668.jpg", "ann": 4594, "category": "pustules", "bbox": [167.01, 127.0, 353.0, 303.99], "area_frac": 0.262, "dim_frac": 0.5516}
- train 图{"image_id": 675, "file": "f90372fa97c705a8fc8af0c9248fefab_774.jpg", "ann": 5637, "category": "pustules", "bbox": [169.0, 209.99, 279.0, 186.01], "area_frac": 0.1267, "dim_frac": 0.4359}
- train 图{"image_id": 682, "file": "fb6a56ef7e468e87e2accfeea1e3f657_781.jpg", "ann": 5688, "category": "pustules", "bbox": [167.01, 208.01, 353.0, 303.99], "area_frac": 0.262, "dim_frac": 0.5516}

## 5. 标注阴性（空标签）图片（D05 负例资格）

- train: 无任何 annotation 的图片 = 0 张（仅可作“无该类标注”，不等同确认阴性/正常皮肤）
- valid: 无任何 annotation 的图片 = 0 张（仅可作“无该类标注”，不等同确认阴性/正常皮肤）
- test: 无任何 annotation 的图片 = 0 张（仅可作“无该类标注”，不等同确认阴性/正常皮肤）

## 6. Issues 汇总

- 无 issues
