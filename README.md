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

資料放在 `data/Galaxy10_DECals.h5`。下載失敗可重跑，會重新下載部分檔案；
既有完整檔案 checksum 不符時會報錯，不會覆蓋原檔。

## 在其他電腦建立獨立環境

使用 Python 3.12 建立不繼承系統套件的新 venv，再安裝固定版本。
以下 CUDA 12.6 wheel 適用於支援該版本的 NVIDIA 驅動；不需要另外安裝完整 CUDA Toolkit。
在乾淨 checkout 中執行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name physicai-ytc --display-name "Python (PhysicAI YTC)"
```

若僅使用 CPU，把 torch 安裝命令的 index-url 改成 `https://download.pytorch.org/whl/cpu`。
`requirements.txt` 固定直接依賴版本；每次實驗會另外記錄實際執行環境。
本基準不需要 torchvision 或 astroNN。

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

## 流程檢查

```powershell
.\.venv\Scripts\python.exe -X utf8 smoke_check.py
```

使用暫存的合成影像執行所有程式單元，確認資料切分、梯度更新、驗證選模、
checkpoint 重載、報表和圖片輸出；同時檢查下載檔案的 checksum 保護。
這不是 Galaxy10 的效能測試，合成結果不保留為正式成績，也不污染正式切分。

`build_notebook.py` 是初始筆記本的產生器。直接編輯 ipynb 後不要隨意重跑它，
否則會覆寫筆記本；若使用產生器維護，請先同步修改其中的單元內容。

## 參考資料

- [Galaxy10 DECaLS 官方說明與下載](https://astronn.readthedocs.io/en/latest/galaxy10.html)
- [Astroformer 論文](https://arxiv.org/abs/2304.05350)
- [PyTorch 安裝版本](https://pytorch.org/get-started/previous-versions/)
