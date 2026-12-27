# 高光譜影像第 1 類距離量測與分類分析

本專案針對 Purdue 高光譜影像中的 **第 1 類（Alfalfa）**，實作並比較多種距離／相似度量測方法，並輸出定量指標、偵測圖、分類圖、PR 曲線，以及各方法的 TIFF/PNG 結果。

## 功能

- 計算 10 種光譜、統計與空間距離量測。
- 計算 AUC、AP、混淆矩陣數量、精確率、召回率、F1、Youden 閾值指標與留出驗證 AP。
- 產生第 1 類偵測圖與閾值分類圖。
- 同時輸出彩色影像與 TIFF 科學資料。
- 使用固定亂數種子，使留出驗證結果可重現。

## 資料與目標

腳本預期的資料配置如下：

```text
專案資料夾/
├── class1_distance.py
├── purdue/
│   ├── purdue.mat
│   └── groundmap.tif
└── results/
    └── color_maps/
```

| 項目 | 內容 |
|---|---|
| 高光譜影像 | `purdue.mat` 中的 `HIM` |
| 地面真值 | `groundmap.tif` |
| 目標類別 | 第 1 類：Alfalfa |
| 影像大小 | 145 × 145 像元 |
| 光譜波段數 | 202 |
| 第 1 類像元數 | 54 |

腳本會優先尋找專案根目錄中的資料，若不存在再尋找 `purdue/` 資料夾。目標光譜使用所有第 1 類訓練像元的平均光譜。所有非目標像元（包含未標註像元）都視為負樣本。

## 方法

| 方法 | 說明 |
|---|---|
| SAM | 光譜角映射 |
| SID | 光譜資訊散度 |
| OPD | 正交投影散度 |
| CMD | 共變異數馬氏距離 |
| RMD | 自相關馬氏距離 |
| CMFD | 共變異數匹配濾波差值 |
| RMFD | 自相關匹配濾波差值 |
| BHAD | 以 5 × 5 鄰域計算的 Bhattacharyya 距離 |
| OSP | 正交子空間投影 |
| CEM | 限制能量最小化 |

程式會對原始距離取負號，因此所有分數統一為：

```text
分數越高 = 越像第 1 類
```

## 執行環境

### 必要套件

- Python 3
- NumPy
- SciPy
- tifffile
- Matplotlib
- scikit-learn

安裝相依套件：

```powershell
python -m pip install numpy scipy tifffile matplotlib scikit-learn
```

## 使用方式

將 `purdue.mat` 與 `groundmap.tif` 放在專案根目錄或 `purdue/` 資料夾後執行：

```powershell
python class1_distance.py
```

腳本會將 NumPy BLAS 執行緒數設為 1，以降低大量小矩陣運算的執行成本。

## 輸出

### 彙整影像

| 路徑 | 說明 |
|---|---|
| `results/metrics.csv` | 各方法的定量比較表 |
| `results/detection_maps.png` | 連續分數偵測圖 |
| `results/classification_maps.png` | TN/TP/FP/FN 閾值分類圖 |
| `results/pr_curves.png` | 精確率–召回率曲線 |

### 個別方法檔案

`results/color_maps/` 包含：

- `METHOD_score.tif`: float32 連續分數圖
- `METHOD_detection.tif`: uint8 二值分類圖
- `METHOD_score_color.png`: 彩色偵測圖
- `METHOD_detection_color.png`: TN/TP/FP/FN 分類圖
- `ground_truth.png`: 地面真值預覽圖

## 評估方式

每種方法的分類閾值以完整地面真值資料的最大 F1 選定；連續分數另外計算 AUC 與 AP。由於第 1 類僅有 54 個像元，AP 與 F1 比整體準確率更能反映偵測品質。

程式執行 5 次可重現的留出驗證：每次使用一半第 1 類像元建立目標光譜，再對未參與訓練的像元進行評估，並輸出各方法的平均 AP 與標準差。

## 範例結果

目前資料產出的 `metrics.csv` 中，各方法的主要結果如下：

| 方法 | AUC | AP | F1 |
|---|---:|---:|---:|
| BHAD | 0.9999 | 0.9769 | 0.9346 |
| CMFD | 0.9869 | 0.8001 | 0.8113 |
| RMFD | 0.9869 | 0.8001 | 0.8113 |
| CEM | 0.9869 | 0.8001 | 0.8113 |
| SID | 0.9784 | 0.4002 | 0.4074 |

上述數值僅代表此資料集與閾值設定。由於留出驗證使用固定 NumPy 亂數種子，重新執行應可重現相同結果。

## 資料與產生檔案

依照 `.gitignore` 設定，`purdue/` 與 `results/` 不納入 Git 追蹤。原始資料請放在 `purdue/`，執行後產生的結果請保留在 `results/`。

## 注意事項

- BHAD 使用 5 × 5 空間鄰域，因此具有空間平滑效果。
- BHAD 的共變異數會與全圖共變異數混合，以降低小樣本估計的不穩定性。
- CMFD 與 RMFD 需要反矩陣，可能受共變異數／自相關矩陣病態程度影響。
- OSP 將第 2–16 類平均光譜作為不要目標子空間。
- 所有結果圖在視覺化時都使用相同的 145 × 145 空間格點。
