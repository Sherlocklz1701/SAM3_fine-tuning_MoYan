# SAM3FT-001 评估汇总（base vs 微调）

> 匹配规则：EVALUATION.md §3.1（同图同类一对一，IoU≥0.50，分数降序，稳定候选 ID 决胜，score >= 阈值计入）。官方 AP/AP50/AP75/AR@100 用锁定版 pycocotools。所有指标为 `reference_annotation_metrics`（相对现有标注）。

## 1. 官方 COCO 指标（bbox，来自各 run）

| run | AP | AP50 | AP75 | AR@100 |
|---|---|---|---|---|
| base-valid | 0.1093 | 0.2225 | 0.0878 | 0.4168 |
| ft-valid | 0.3551 | 0.7235 | 0.3384 | 0.5780 |
| base-test | 0.0446 | 0.0775 | 0.0492 | 0.2807 |
| ft-test | 0.2733 | 0.5545 | 0.2276 | 0.4700 |

## 2. 每类官方 COCO 指标（bbox）

| class | run | AP | AP50 | AP75 | AR@100 |
|---|---|---|---|---|---|
| blackheads | base-valid | 0.2642 | 0.5197 | 0.2135 | 0.5337 |
| pustules | base-valid | 0.0208 | 0.0592 | 0.0113 | 0.2414 |
| whiteheads | base-valid | 0.0430 | 0.0885 | 0.0386 | 0.4753 |
| blackheads | ft-valid | 0.3857 | 0.6574 | 0.4284 | 0.6349 |
| pustules | ft-valid | 0.2416 | 0.6546 | 0.1626 | 0.4788 |
| whiteheads | ft-valid | 0.4382 | 0.8587 | 0.4241 | 0.6202 |
| blackheads | base-test | 0.0418 | 0.0629 | 0.0471 | 0.0991 |
| pustules | base-test | 0.0255 | 0.0603 | 0.0193 | 0.2803 |
| whiteheads | base-test | 0.0666 | 0.1094 | 0.0810 | 0.4627 |
| blackheads | ft-test | 0.3675 | 0.7634 | 0.2811 | 0.5517 |
| pustules | ft-test | 0.3334 | 0.6605 | 0.2843 | 0.6215 |
| whiteheads | ft-test | 0.1189 | 0.2395 | 0.1174 | 0.2369 |

## 3. 展示阈值 0.50 处每类 P/R / 误检（reference_annotation）

| class | run | TP | FP | FN | Precision | Recall | 每图FP均值 | FP图数 | 阴性候选图FP率(ref) | 阴性候选图数 |
|---|---|---|---|---|---|---|---|---|---|---|
| blackheads | base-valid | 0 | 0 | 83 | null | 0.0000 | 0.0000 | 0 | 0.0000 | 85 |
| pustules | base-valid | 0 | 3 | 222 | 0.0000 | 0.0000 | 0.0306 | 3 | 0.0244 | 41 |
| whiteheads | base-valid | 0 | 2 | 361 | 0.0000 | 0.0000 | 0.0204 | 2 | 0.0290 | 69 |
| blackheads | ft-valid | 73 | 68 | 10 | 0.5177 | 0.8795 | 0.6939 | 14 | 0.0353 | 85 |
| pustules | ft-valid | 173 | 219 | 49 | 0.4413 | 0.7793 | 2.2347 | 34 | 0.0000 | 41 |
| whiteheads | ft-valid | 326 | 135 | 35 | 0.7072 | 0.9030 | 1.3776 | 21 | 0.0290 | 69 |
| blackheads | base-test | 0 | 0 | 325 | null | 0.0000 | 0.0000 | 0 | 0.0000 | 82 |
| pustules | base-test | 1 | 3 | 273 | 0.2500 | 0.0036 | 0.0303 | 2 | 0.0625 | 32 |
| whiteheads | base-test | 0 | 17 | 233 | 0.0000 | 0.0000 | 0.1717 | 5 | 0.0610 | 82 |
| blackheads | ft-test | 246 | 76 | 79 | 0.7640 | 0.7569 | 0.7677 | 14 | 0.0000 | 82 |
| pustules | ft-test | 204 | 241 | 70 | 0.4584 | 0.7445 | 2.4343 | 29 | 0.0625 | 32 |
| whiteheads | ft-test | 55 | 126 | 178 | 0.3039 | 0.2361 | 1.2727 | 13 | 0.0000 | 82 |

## 4. blackheads 阈值扫描（valid，reference_annotation）

| run | thr | Precision | Recall | 每图FP均值 | FP图数 | 阴性候选图FP率(ref) |
|---|---|---|---|---|---|---|
| base-valid | 0.1 | 0.3333 | 0.0120 | 0.0204 | 2 | 0.0118 |
| base-valid | 0.2 | 1.0000 | 0.0120 | 0.0000 | 0 | 0.0000 |
| base-valid | 0.3 | null | 0.0000 | 0.0000 | 0 | 0.0000 |
| base-valid | 0.5 | null | 0.0000 | 0.0000 | 0 | 0.0000 |
| base-valid | 0.7 | null | 0.0000 | 0.0000 | 0 | 0.0000 |
| ft-valid | 0.1 | 0.1331 | 0.9157 | 5.0510 | 16 | 0.0471 |
| ft-valid | 0.2 | 0.3318 | 0.8795 | 1.5000 | 14 | 0.0353 |
| ft-valid | 0.3 | 0.4056 | 0.8795 | 1.0918 | 14 | 0.0353 |
| ft-valid | 0.5 | 0.5177 | 0.8795 | 0.6939 | 14 | 0.0353 |
| ft-valid | 0.7 | 0.6813 | 0.7470 | 0.2959 | 11 | 0.0353 |
| base-test | 0.5 | null | 0.0000 | 0.0000 | 0 | 0.0000 |
| ft-test | 0.5 | 0.7640 | 0.7569 | 0.7677 | 14 | 0.0000 |

## 5. blackheads 尺度分层（valid，recall@IoU0.5，无阈值）

| run | scale | GT数 | matched | unmatched | recall |
|---|---|---|---|---|---|
| base-valid | small(<1024px²) | 65 | 59 | 6 | 0.9077 |
| base-valid | medium(1024-9216px²) | 17 | 13 | 4 | 0.7647 |
| base-valid | large(>9216px²) | 1 | 1 | 0 | 1.0000 |
| ft-valid | small(<1024px²) | 65 | 61 | 4 | 0.9385 |
| ft-valid | medium(1024-9216px²) | 17 | 15 | 2 | 0.8824 |
| ft-valid | large(>9216px²) | 1 | 1 | 0 | 1.0000 |
| base-test | small(<1024px²) | 308 | 44 | 264 | 0.1429 |
| base-test | medium(1024-9216px²) | 17 | 6 | 11 | 0.3529 |
| ft-test | small(<1024px²) | 308 | 295 | 13 | 0.9578 |
| ft-test | medium(1024-9216px²) | 17 | 17 | 0 | 1.0000 |
