# PhysicAI YTC — Galaxy10 CNN baseline

入門基準：使用最簡單的 CNN，從頭訓練十類星系影像分類。
主要入口是 [`01_baseline_cnn.ipynb`](01_baseline_cnn.ipynb)，訓練與評估程式碼都在筆記本內。

## 本機環境與啟動

這台電腦已建立 `.venv`，使用 Python 3.12.3，透過 `--system-site-packages`
沿用現有 Anaconda 中已驗證可用的套件，沒有修改全域套件。
它**不是完全隔離的套件環境**；底層 Anaconda 套件若改變，可能影響本專案。
已確認 PyTorch 2.8.0+cu126 能在 NVIDIA RTX 4060 Laptop GPU（8 GB）執行 CUDA 運算。

用 VS Code 開啟本資料夾與筆記本，右上角 **Select Kernel → Python Environments** 選：

```text
D:\PhysicAI\PhysicAI_YTC\.venv\Scripts\python.exe
```

也已在 `.venv` 的 Jupyter prefix 註冊 `Python (PhysicAI YTC)` kernel。
這是專案內的註冊，外部全域 Jupyter 不一定會列出它，VS Code 可直接選 interpreter。
依序執行所有單元；首次執行會下載約 2.54 GB 的資料，並驗證 SHA-256。
正式訓練時間取決於硬體與磁碟，預設最多 25 epochs。

PowerShell 檢查環境或單獨下載資料（不必 activate）：

```powershell
cd D:\PhysicAI\PhysicAI_YTC
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe download_dataset.py
```

資料放在 `data/Galaxy10_DECals.h5`。下載失敗保留 .part；重跑會核對 16 MiB 區塊，最多三路並行補抓缺少或損壞的區塊；
既有完整檔案 checksum 不符時會報錯，不會覆蓋原檔。

### 圖片快取與訓練進度

原始 HDF5 使用跨 555 張圖片的 gzip 區塊；逐張隨機讀取會反覆解壓，讓 GPU 等資料。
兩份筆記本的資料單元現在透過共用的 `image_cache.py`，批次建立未壓縮 uint8 圖片快取。
快取放在 `data/cache/`，額外占約 3.25 GiB 磁碟，兩份筆記本共用。
原始 HDF5、每張圖片像素、標籤、索引和切分不變；resize、增強與標準化仍在 Dataset 執行。
使用 memory map 按需讀取，不需要將所有圖片轉成 float32 常駐記憶體。

首次建置顯示進度，後續核對快取資訊後直接重用。建置期間請勿讓兩份 notebook 同時建立快取。
更新後請 **Restart Kernel，再由上往下執行**，避免沿用舊的 Dataset 或已部分訓練的模型。
訓練與驗證會立即顯示起始訊息、第一批進度，之後約每 10 秒在 batch 結束時更新速度、ETA、
累積 loss/accuracy 與 data wait（資料讀取加 CPU 前處理時間）。
這是必要的資料讀取工具，不是先前移除的筆記本產生器或測試腳本。

## 在其他電腦建立獨立環境

使用 Python 3.12 建立不繼承系統套件的新 venv，再安裝固定版本。
以下 CUDA 12.6 wheel 適用於支援該版本的 NVIDIA 驅動；不需要另外安裝完整 CUDA Toolkit。
在乾淨 checkout 中執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name physicai-ytc --display-name "Python (PhysicAI YTC)"
```

若僅使用 CPU，把 torch 安裝命令的 index-url 改成 `https://download.pytorch.org/whl/cpu`。
`requirements.txt` 固定直接依賴版本；每次實驗會另外記錄實際執行環境。
原始 CNN 基準不需要 torchvision；A–D 比較筆記本在此 CUDA 環境使用 torchvision 0.23.0（已加入 requirements）。DirectML 使用下節的獨立版本。不需要 astroNN。

## Windows AMD Radeon 780M：DirectML 環境

兩份 notebook 的第一個程式單元現在有 `DEVICE_PREFERENCE`：

- `auto`（預設）：可用的 CUDA／ROCm → 已安裝的 DirectML → CPU，印出實際後端與名稱。
- `directml`：明確要求 DirectML；未安裝或無可用裝置會報錯。
- `cuda`／`rocm`／`cpu`：指定後端，指定的 GPU 後端不可用時不會默默退回 CPU。

AMD ROCm 版 PyTorch 本來就沿用 `torch.cuda` API，並以 `torch.version.hip` 區別。
Windows Radeon 780M 這裡採用 DirectML 路徑，不宣稱此型號具備官方 ROCm 支援。
DirectML 需要不同版本：`torch-directml==0.2.5.dev240914` 要求 torch 2.4.1 和 torchvision 0.19.1。
**請建立獨立環境，不要對此環境再安裝原本的 requirements.txt，也不要沿用 NVIDIA 的 .venv。**

在朋友的 Windows PowerShell，先進入 clone 下來的專案資料夾，再執行：

```powershell
py -3.12 -m venv .venv-directml
.\.venv-directml\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-directml.txt
.\.venv-directml\Scripts\python.exe -m ipykernel install --prefix .venv-directml --name physicai-directml --display-name "Python (PhysicAI DirectML)"
```

VS Code 開啟 notebook → Select Kernel → Python Environments → 選
`.venv-directml\Scripts\python.exe`，Restart Kernel 後從頭執行。
兩份 notebook 的 kernelspec 名稱仍是原始預設；朋友需手動選他自己的 interpreter。
若列表有多個 DirectML adapters，可將 `GPU_INDEX` 設為列出的 Radeon 780M 編號。
第一個單元應顯示 `Backend: directml` 與 AMD Radeon 780M，而非 CPU。
驅動須支援 DirectX 12；有需要時先更新 AMD／電腦廠商提供的顯示驅動。

DirectML 的裝置字串通常是 `privateuseone:0`，這不代表 CPU。
預設 batch size 在 DirectML 下為 16（四組一致），原 CUDA 環境仍使用原設定。
如果記憶體不足，可統一降為 8；不能只改某組卻不在報告揭露。
DirectML 是預覽後端，部分運算可能回退 CPU；需在朋友的實機確認速度與相容性。
此處不能保證 780M 和 RTX 4060 的速度相同，跨後端／PyTorch 版本也不保證相同實驗結果。
環境輸出已記錄 backend、GPU、HIP／CUDA 與 DirectML 版本。
checkpoint 使用 CPU tensors，載入後再搬到所選裝置，方便跨電腦使用。

本機已用合成圖片驗證 CUDA、CPU 與 DirectML 的 CNN／ResNet 訓練、驗證及權重重載。
DirectML 測試使用 RTX 4060 的 DirectX 後端，**不是 Radeon 780M 實機驗證**。
測試中 Adam 的 `aten::lerp.Scalar_out` 會提示回退 CPU，流程仍可完成，但可能降低速度。

官方來源：[PyTorch ROCm 語意](https://docs.pytorch.org/docs/2.8/notes/hip.html)、
[Microsoft DirectML 安裝說明](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows)、
[torch-directml 套件](https://pypi.org/project/torch-directml/)。

## A–D 比較與期末報告

[`02_abcd_comparison_report.ipynb`](02_abcd_comparison_report.ipynb) 包含作業要求對照、
領域背景、資料結構與視覺化、模型架構、實驗設計、訓練、最終結果表、
配對消融、逐類分析、討論模板，以及 15 分鐘口頭報告規劃／繳交清單。

| 組別 | 模型 | 預訓練 | 增強 |
|---|---|---|---|
| A | 基礎 CNN | 無 | 無 |
| B | 相同 CNN | 無 | 90 度倍數旋轉與翻轉 |
| C | ResNet-18 | 無 | 與 B 相同 |
| D | ResNet-18，全模型微調 | ImageNet-1K | 與 C 相同 |

四組統一 128×128、ImageNet mean/std、batch=32、Adam lr=0.001、25 epochs 上限、
patience=5、最低驗證 loss 選模。A 的標準化與原始筆記本不同，因此 A 也會重新訓練，
不可直接沿用舊分數。切分 seed=42 且演算法與原筆記本相同。
`train_seeds=[42]` 可改成 `[42,43,44]`；資料切分不隨訓練 seed 改變。
相同超參數是控制條件，不代表對每個模型已調到最佳。C−B 是整個架構的差異，
不能單獨歸因於殘差。D 使用額外預訓練資料，需確認課程競賽規則。

先讓原本 Galaxy10 下載完成，再由上往下執行新筆記本。新版可接續修復未完成的 `.part`。請先停止舊版下載，
避免與原下載同時寫同一檔案。正式訓練前會取得真正的 ImageNet 權重（約 45 MB），
保存在 `data/torch_weights/`；不會在下載失敗時改用隨機模型替代 D。

輸出位於 `outputs/comparison_ad_時間/`，包括各組權重、預測、學習曲線、
混淆矩陣、`comparison_summary.csv`、`paired_ablations.csv` 與 `results_summary.md`。
模板尚需填隊名、成員、分工與實驗後的討論，並另做簡報與依老師規定提交。
outputs 被 gitignore：繳交前把選定的報告圖表與摘要放到 `report_assets/` 再 commit，
不要把只有模板而沒有結果的 notebook 當作已完成報告。

只重新執行訓練單元會因目錄已存在而停止，避免覆蓋既有結果。
新一輪實驗請從設定／setup 開始順序執行；此版本沒有斷點續訓。

## 基準設計

| 項目 | 設定 |
|---|---|
| 輸入 | 128×128，3 通道，像素除以 255 |
| 模型 | Conv32 → ReLU → Pool → Conv64 → ReLU → Pool → Conv128 → ReLU → Pool → Flatten → FC128 → ReLU → FC10 |
| 卷積 | 3×3、padding=1；池化 2×2 |
| 資料切分 | seed=42，按類別分層 train/val/test = 70%/15%/15% |
| 損失 | CrossEntropyLoss，整數類別標籤 |
| 優化器 | Adam，learning rate=0.001 |
| 訓練 | batch size=64，最多 25 epochs |
| 選模 | 最低 validation loss；patience=5 |
| 主要指標 | 測試集 Top-1 accuracy |
| 刻意保持簡單 | 不用預訓練、增強、BatchNorm、Dropout、類別加權或排程 |

使用本地切分，不能直接宣稱與 Astroformer 的 94.86% 是同條件比較。
老師若提供官方切分或競賽限制，以老師要求為準。不要用測試集挑模型或調參。
之後的比較模型須保留相同索引與評估流程；改動輸入尺寸等條件時須明確揭露。

## 輸出與重現

每次執行產生獨立的 `outputs/baseline_cnn_時間/`：

- `config.json`、`environment.json`：設定與套件／GPU 資訊。
- `data_manifest.json`、`split_indices.npz`：資料校驗碼、切分指紋與索引。
- `best_model.pt`：驗證 loss 最低的模型、類別對照與實驗設定。
- `history.csv`、`learning_curves.png`：訓練紀錄。
- `metrics.json`、`test_predictions.csv`：測試指標與對應原始圖片索引的預測。
- 訓練樣本圖、類別分布、混淆矩陣與錯誤案例圖。

模型權重與資料不進 Git。這份初始筆記本不包含正式 Galaxy10 訓練成績。
固定 seed 與 deterministic cuDNN 設定可減少隨機差異，跨硬體／版本仍可能不同。

## 專案檔案

- `01_baseline_cnn.ipynb`：基礎 CNN 的教學與訓練流程。
- `02_abcd_comparison_report.ipynb`：A–D 實驗比較與期末報告。
- `download_dataset.py`：兩份筆記本使用的資料下載與校驗工具，請保留。
- `image_cache.py`：兩份筆記本共用的無損磁碟快取，避免每輪反覆解壓 HDF5，請保留。
- `requirements.txt`：環境套件需求。
- `requirements-directml.txt`：Windows AMD／DirectML 的獨立環境需求，不能與原 requirements 混裝。
- `.gitignore`：排除本機環境、資料集、模型權重與暫存檔。

直接在 notebook 編輯與執行模型程式，不需要額外的筆記本產生器或流程測試腳本。
兩份筆記本建立時已用合成資料驗證主要流程；該驗證不代表正式 Galaxy10 成績。

## 參考資料

- [Galaxy10 DECaLS 官方說明與下載](https://astronn.readthedocs.io/en/latest/galaxy10.html)
- [Astroformer 論文](https://arxiv.org/abs/2304.05350)
- [PyTorch 安裝版本](https://pytorch.org/get-started/previous-versions/)
