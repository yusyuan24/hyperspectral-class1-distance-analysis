# 高光譜影像第 1 類距離量測與分類分析

本專案使用 Purdue 高光譜影像分析第 1 類（Alfalfa），比較光譜距離、統計距離、匹配濾波器、OSP 與 CEM 偵測結果，並輸出分類圖、評估指標與類別間距離分析。

## 資料與目標

資料可放在專案根目錄或 `purdue/` 子目錄，檔案配置如下：

```text
專案資料夾/
├── hyperspectral_class1_distance_analysis.py
├── purdue/
│   ├── purdue.mat
│   └── groundmap.tif
└── results/
```

| 項目 | 內容 |
|---|---|
| 高光譜影像 | `purdue.mat` 中的 `HIM` |
| 地面真值 | `groundmap.tif` |
| 目標類別 | 第 1 類：Alfalfa |
| 影像大小 | 145 × 145 像元 |
| 光譜波段數 | 202 |
| 第 1 類像元數 | 54 |

腳本會優先讀取專案根目錄中的資料，若不存在再讀取 `purdue/`。目標光譜為所有第 1 類像元的平均光譜；其他所有像元，包括標籤為 0 的未標註背景，均視為非目標。

## 分析方法

類別 1 偵測共比較 10 種方法。距離型方法會反轉分數方向，讓所有方法遵循相同判讀方式：**分數越高，越像第 1 類**。

| 方法 | 說明 |
|---|---|
| SAM | 光譜角距離 |
| SID | 光譜資訊散度 |
| OPD | 正交投影距離 |
| CMD | 共變異數 Mahalanobis 距離 |
| RMD | 自相關矩陣 Mahalanobis 距離 |
| CMFD | 共變異數匹配濾波器 |
| RMFD | 自相關矩陣匹配濾波器 |
| OSP（no0） | 排除標籤 0，以第 2、10 類光譜建立干擾子空間的正交子空間投影 |
| OSP（with0） | 將標籤 0 加入干擾子空間的正交子空間投影 |
| CEM | 限制能量最小化 |

另外會計算類別間的 SAM 角度，以及 Bhattacharyya 距離矩陣。Bhattacharyya 矩陣以全域共變異數進行 50% 收縮正則化；PCA 10 維版本則作為類別相似度排序的參考。

## 評估方式

- 以 AUC 評估每種方法的連續分數排序能力。
- 分類圖使用最大化 F1 的閾值；另計算最大化 Pd − Pf 的 Youden 閾值作為參考。
- `metrics.csv` 包含兩種閾值下的混淆矩陣數量、Pd、Pm、Pf、precision 與 F1。
- 閾值以整張地面真值選定，因此屬於最佳操作點，不代表獨立測試集上的泛化表現。
- 留出檢查固定亂數種子並重複 5 次，每次以一半第 1 類像元估計目標光譜，並在未參與該次訓練的像元上計算 AUC。

## 執行環境與使用方式

必要套件：Python 3、NumPy、SciPy、tifffile、Matplotlib、scikit-learn。

```powershell
python -m pip install numpy scipy tifffile matplotlib scikit-learn
python hyperspectral_class1_distance_analysis.py
```

腳本會在專案資料夾建立 `results/` 與其 `detection/`、`classification/`、`error/` 子目錄。

## 輸出檔案

| 路徑 | 說明 |
|---|---|
| `results/metrics.csv` | AUC 排名，以及最大 F1 與 Youden 閾值下的評估指標 |
| `results/errors_by_class.csv` | 各方法的漏判數，以及依真實類別區分的誤判數 |
| `results/comparison.csv` | 方法群組比較，以及 CEM 兩種分類圖對第 1 類的比較 |
| `results/holdout_auc.csv` | 5 次留出檢查的 AUC 平均值與標準差 |
| `results/all_detection.png` | 所有方法的連續分數偵測圖 |
| `results/all_classification.png` | 所有方法的二元分類圖 |
| `results/all_errors.png` | 所有方法的錯誤圖，區分 TN、FN、FP、TP |
| `results/roc.png` | 線性及對數 Pf 軸的雙圖組合 ROC 曲線；圖示位於繪圖區下方的圖外 |
| `results/roc_linear.png` | 線性 Pf 軸的獨立 ROC 曲線；圖示位於繪圖區下方的圖外 |
| `results/roc_log.png` | 對數 Pf 軸的獨立 ROC 曲線；圖示位於繪圖區下方的圖外 |
| `results/detection/` | 各方法個別的連續分數圖 |
| `results/classification/` | 各方法個別的二元分類圖 |
| `results/error/` | 各方法個別的錯誤圖 |
| `results/cem_map1_detection.png` | CEM 類別 1 偵測圖 |
| `results/cem_map2_classification_1to16.png` | CEM 對第 1 至 16 類的分類圖 |
| `results/cem_map2_per_class.csv` | CEM 各類別的像元數與分類正確率 |
| `results/matrix_SAM_degrees.csv`、`.png` | 類別間 SAM 角度矩陣 |
| `results/matrix_Bhattacharyya.csv`、`.png` | 正則化後的類別間 Bhattacharyya 距離矩陣 |
| `results/similar_classes.csv` | SAM、Bhattacharyya 與 PCA 10 維 Bhattacharyya 的前 10 組相似類別 |
| `results/scanline_diagnostics.csv` | 逐列 CMD 中位數及相鄰列差異 |

CEM 16 類分類圖的整體正確率只在有標籤的像元上計算；圖中未標註區域以 0 顯示。

## 資料與產生檔案

依照 `.gitignore` 設定，`purdue/` 與 `results/` 不納入 Git 追蹤。請自行提供輸入資料，並在本機查看腳本產生的結果。
