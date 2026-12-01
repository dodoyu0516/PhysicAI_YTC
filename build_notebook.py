"""Regenerate the teaching notebook. Training code stays visible in notebook cells."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text, tag):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip(), metadata={"tags": [tag]}))


md("""
# Galaxy10 DECaLS：最基礎 CNN 比較基準

這份筆記本從零訓練一個 **三層卷積 CNN**，完成十類星系形態分類。
使用 128×128 輸入、CrossEntropyLoss 與 Adam；不使用預訓練、資料增強、
類別加權、BatchNorm 或複雜的學習率排程。先建立清楚、可重現的比較起點。

**執行前**：選擇本專案 `.venv/Scripts/python.exe` 作為 kernel，接著由上往下執行。
首次執行資料單元會下載約 2.54 GB，請保持網路連線。
GPU 可用時自動使用 GPU，否則使用 CPU（較慢）。

**比較規則**：固定 seed 與 70/15/15 分層切分。驗證集選最佳模型；測試集只在最後評估。
這是本專案的本地切分，**不是競賽官方切分，也不能直接與論文 94.86% 比較**。
若老師發布指定切分，須一起調整所有比較模型。

來源：[Galaxy10 官方說明](https://astronn.readthedocs.io/en/latest/galaxy10.html)
｜[Astroformer 論文](https://arxiv.org/abs/2304.05350)
""")
code("""
from pathlib import Path
from datetime import datetime
import csv
import hashlib
import json
import platform
import random
import time

import h5py
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path.cwd()
if not (ROOT / 'download_dataset.py').exists():
    raise RuntimeError('請以 PhysicAI_YTC 作為工作目錄開啟這份筆記本。')
from download_dataset import ensure_dataset, DATA_SHA256

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__, '| CUDA runtime:', torch.version.cuda)
print('Device:', torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU')
""", "imports")
md("""
## 1. 固定實驗設定

訓練最多 25 epochs。若驗證 loss 連續 5 次沒有改善便提前停止，
最後載入 **驗證 loss 最低** 的權重，而非最後一個 epoch 的權重。
每次執行建立獨立輸出目錄，保留設定、切分指紋、學習曲線與結果。
固定 seed 能降低隨機差異，但不同硬體與套件版本不保證結果逐位相同。
""")
code("""
CONFIG = {
    'seed': 42,
    'image_size': 128,
    'batch_size': 64,
    'epochs': 25,
    'learning_rate': 1e-3,
    'patience': 5,
    'num_workers': 0,  # Windows notebook 使用 0，避免多行程與 HDF5 問題
    'train_fraction': 0.70,
    'val_fraction': 0.15,
    'test_fraction': 0.15,
    'augmentation': False,
    'pretrained': False,
}
CLASS_NAMES = [
    'Disturbed', 'Merging', 'Round smooth', 'In-between round smooth',
    'Cigar-shaped smooth', 'Barred spiral', 'Unbarred tight spiral',
    'Unbarred loose spiral', 'Edge-on without bulge', 'Edge-on with bulge',
]
DATA_PATH = ROOT / 'data' / 'Galaxy10_DECals.h5'
EXPECTED_COUNT = 17736
RUN_DIR = ROOT / 'outputs' / ('baseline_cnn_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
SPLIT_DIR = ROOT / 'data' / 'splits'
""", "config")
code("""
random.seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])
torch.manual_seed(CONFIG['seed'])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG['seed'])
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
RUN_DIR.mkdir(parents=True, exist_ok=False)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
environment = {
    'python': platform.python_version(), 'torch': str(torch.__version__),
    'numpy': np.__version__, 'h5py': h5py.__version__, 'sklearn': sklearn.__version__,
    'device': str(device), 'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
}
(RUN_DIR / 'config.json').write_text(json.dumps(CONFIG, indent=2), encoding='utf-8')
(RUN_DIR / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
print('Outputs:', RUN_DIR)
""", "seed")
md("""
## 2. 取得並檢查資料

下載後驗證官方 SHA-256；既有檔案也會驗證。中斷時可重新執行下載單元。
`images` 是 uint8 三通道圖片，`ans` 是 0–9 的整數標籤。
只先讀入標籤，圖片按需讀取，避免把全部影像轉成 float32 放進記憶體。
""")
code("""
ensure_dataset(DATA_PATH, expected_sha256=DATA_SHA256)
with h5py.File(DATA_PATH, 'r') as f:
    print('HDF5 keys:', list(f.keys()))
    print('Images:', f['images'].shape, f['images'].dtype)
    assert f['images'].shape == (EXPECTED_COUNT, 256, 256, 3)
    assert f['images'].dtype == np.uint8
    raw_labels = np.asarray(f['ans']).reshape(-1)
    assert np.isfinite(raw_labels).all() and np.equal(raw_labels, raw_labels.astype(np.int64)).all()
    labels = raw_labels.astype(np.int64)
assert len(labels) == EXPECTED_COUNT
assert np.array_equal(np.unique(labels), np.arange(10))
print('Class counts:', np.bincount(labels, minlength=10))
""", "data")
md("""
## 3. 固定分層切分與資料視覺化

分層代表三個子集盡量保留各類別原本的比例，不是把每一類變成一樣多。
將索引存檔；後續模型必須沿用同一組切分。
只從訓練集挑圖片展示，後續也只用驗證集選模型。
""")
code("""
all_indices = np.arange(len(labels))
train_idx, holdout_idx = train_test_split(
    all_indices, test_size=CONFIG['val_fraction'] + CONFIG['test_fraction'],
    stratify=labels, random_state=CONFIG['seed'],
)
val_idx, test_idx = train_test_split(
    holdout_idx,
    test_size=CONFIG['test_fraction'] / (CONFIG['val_fraction'] + CONFIG['test_fraction']),
    stratify=labels[holdout_idx], random_state=CONFIG['seed'],
)
splits = {'train': train_idx, 'val': val_idx, 'test': test_idx}
merged = np.concatenate(list(splits.values()))
assert len(np.unique(merged)) == len(labels) == len(merged), '切分有遺漏或重疊'
split_hash = hashlib.sha256(b''.join(np.asarray(x, dtype='<i8').tobytes() for x in splits.values())).hexdigest()
split_path = SPLIT_DIR / f'galaxy10_seed{CONFIG["seed"]}_{split_hash[:12]}.npz'
if split_path.exists():
    with np.load(split_path) as saved:
        assert all(np.array_equal(saved[k], v) for k, v in splits.items())
else:
    np.savez_compressed(split_path, **splits)
np.savez_compressed(RUN_DIR / 'split_indices.npz', **splits)
(RUN_DIR / 'data_manifest.json').write_text(json.dumps({
    'dataset_sha256': DATA_SHA256, 'split_sha256': split_hash,
    'counts': {k: len(v) for k, v in splits.items()},
    'class_names': CLASS_NAMES,
}, indent=2), encoding='utf-8')
for name, idx in splits.items():
    print(f'{name:5s}: {len(idx):5d} | class counts:', np.bincount(labels[idx], minlength=10))

fig, axes = plt.subplots(2, 5, figsize=(16, 7))
with h5py.File(DATA_PATH, 'r') as f:
    for cls, ax in enumerate(axes.flat):
        index = int(train_idx[labels[train_idx] == cls][0])
        ax.imshow(f['images'][index])
        ax.set_title(f'{cls}: {CLASS_NAMES[cls]}', fontsize=9)
        ax.axis('off')
fig.tight_layout()
fig.savefig(RUN_DIR / 'training_examples.png', dpi=150)
plt.show()

plt.figure(figsize=(10, 4))
plt.bar(np.arange(10), np.bincount(labels[train_idx], minlength=10))
plt.xticks(np.arange(10))
plt.xlabel('Class ID'); plt.ylabel('Training images'); plt.title('Training class distribution')
plt.tight_layout(); plt.savefig(RUN_DIR / 'class_distribution.png', dpi=150); plt.show()
""", "split")
md("""
## 4. Dataset 與 DataLoader

每張圖轉成 `[3, H, W]`、縮放到 128×128，並將像素除以 255 變成 `[0, 1]`。
三個子集使用完全相同的前處理；只有訓練集 shuffle。
沒有利用驗證或測試影像估計標準化參數，也沒有做資料增強。
""")
code("""
class GalaxyDataset(Dataset):
    def __init__(self, path, indices, all_labels, size):
        self.path = str(path)
        self.indices = np.asarray(indices)
        self.labels = all_labels
        self.size = size
        self._file = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        if self._file is None:
            self._file = h5py.File(self.path, 'r')
        index = int(self.indices[position])
        image = torch.from_numpy(self._file['images'][index]).permute(2, 0, 1).float().div_(255.0)
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0), size=(self.size, self.size),
            mode='bilinear', align_corners=False, antialias=True,
        ).squeeze(0)
        return image, int(self.labels[index])

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

datasets = {name: GalaxyDataset(DATA_PATH, idx, labels, CONFIG['image_size']) for name, idx in splits.items()}
generator = torch.Generator().manual_seed(CONFIG['seed'])
loaders = {
    name: DataLoader(
        dataset, batch_size=CONFIG['batch_size'], shuffle=(name == 'train'),
        num_workers=CONFIG['num_workers'], pin_memory=(device.type == 'cuda'),
        generator=generator if name == 'train' else None,
    ) for name, dataset in datasets.items()
}
sample_image, sample_label = datasets['train'][0]
print('One image:', sample_image.shape, '| range:', sample_image.min().item(), sample_image.max().item())
print('Label:', sample_label, CLASS_NAMES[sample_label])
""", "loaders")
md("""
## 5. 最基礎 CNN

`Conv(3→32) → ReLU → MaxPool → Conv(32→64) → ReLU → MaxPool →
Conv(64→128) → ReLU → MaxPool → Flatten → Linear(128) → ReLU → Linear(10)`

3×3 卷積使用 padding=1；每次池化使寬高減半。
128×128 輸入會變成 128×16×16 特徵，再展平成向量。
最後輸出 10 個 **logits**，訓練前不要額外套 softmax，因為 CrossEntropyLoss 已包含相應運算。
""")
code("""
class BaselineCNN(nn.Module):
    def __init__(self, image_size=128, num_classes=10):
        super().__init__()
        if image_size < 8 or image_size % 8 != 0:
            raise ValueError('image_size 必須是大於等於 8 的 8 的倍數。')
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * (image_size // 8)**2, 128), nn.ReLU(), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = BaselineCNN(CONFIG['image_size']).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(model)
print(f'Trainable parameters: {parameter_count:,}')
with torch.no_grad():
    assert model(sample_image.unsqueeze(0).to(device)).shape == (1, 10)
""", "model")
md("""
## 6. 訓練與驗證

每個 epoch 記錄 loss、accuracy 與時間。訓練 loss 以所有樣本加權平均，
驗證時停用梯度。只有驗證 loss 改善時儲存權重，測試集尚不參與。
可先把 `epochs` 改成 1 檢查流程，再重新由設定單元開始正式訓練。
""")
code("""
def run_epoch(loader, training):
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Loss is NaN or infinity; inspect data and learning rate.')
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            count += targets.size(0)
    return total_loss / count, correct / count

history = []
best_val_loss, best_epoch, stale_epochs = float('inf'), 0, 0
checkpoint_path = RUN_DIR / 'best_model.pt'
for epoch in range(1, CONFIG['epochs'] + 1):
    start = time.perf_counter()
    train_loss, train_acc = run_epoch(loaders['train'], training=True)
    val_loss, val_acc = run_epoch(loaders['val'], training=False)
    row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
           'train_accuracy': train_acc, 'val_accuracy': val_acc,
           'seconds': time.perf_counter() - start}
    history.append(row)
    with (RUN_DIR / 'history.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader(); writer.writerows(history)
    if val_loss < best_val_loss:
        best_val_loss, best_epoch, stale_epochs = val_loss, epoch, 0
        torch.save({'model_state_dict': model.state_dict(), 'config': CONFIG,
                    'epoch': epoch, 'val_loss': val_loss, 'val_accuracy': val_acc,
                    'class_names': CLASS_NAMES, 'split_sha256': split_hash,
                    'dataset_sha256': DATA_SHA256}, checkpoint_path)
    else:
        stale_epochs += 1
    print(f'Epoch {epoch:02d} | train loss {train_loss:.4f}, acc {train_acc:.2%} | '
          f'val loss {val_loss:.4f}, acc {val_acc:.2%} | {row["seconds"]:.1f}s', flush=True)
    if stale_epochs >= CONFIG['patience']:
        print('Early stopping.'); break
print('Best epoch:', best_epoch, '| best validation loss:', best_val_loss)
""", "train")
code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
epochs = [row['epoch'] for row in history]
for name in ['train', 'val']:
    axes[0].plot(epochs, [row[f'{name}_loss'] for row in history], label=name)
    axes[1].plot(epochs, [row[f'{name}_accuracy'] for row in history], label=name)
axes[0].set_title('Cross-entropy loss'); axes[1].set_title('Top-1 accuracy')
for ax in axes:
    ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(RUN_DIR / 'learning_curves.png', dpi=150); plt.show()
""", "curves")
md("""
## 7. 最終測試：只評估驗證集選出的權重

主要指標是 Top-1 accuracy，另外輸出每類 precision/recall/F1 與混淆矩陣。
也列出「永遠猜訓練集最多的類別」的準確率作為簡單參照。
不要根據測試結果反覆改參數；後續改進應回到訓練／驗證流程。
""")
code("""
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
assert checkpoint['split_sha256'] == split_hash
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
y_true, y_pred, confidence = [], [], []
with torch.inference_mode():
    for images, targets in loaders['test']:
        probabilities = model(images.to(device, non_blocking=True)).softmax(dim=1)
        scores, predictions = probabilities.max(dim=1)
        y_true.extend(targets.tolist())
        y_pred.extend(predictions.cpu().tolist())
        confidence.extend(scores.cpu().tolist())
y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
assert np.array_equal(y_true, labels[test_idx])
test_accuracy = accuracy_score(y_true, y_pred)
majority_class = int(np.bincount(labels[train_idx], minlength=10).argmax())
majority_accuracy = float(np.mean(y_true == majority_class))
report = classification_report(y_true, y_pred, labels=np.arange(10), target_names=CLASS_NAMES,
                               output_dict=True, zero_division=0)
metrics = {'test_accuracy': float(test_accuracy), 'majority_class_accuracy': majority_accuracy,
           'best_epoch': checkpoint['epoch'], 'best_val_loss': checkpoint['val_loss'],
           'best_val_accuracy': checkpoint['val_accuracy'], 'parameters': parameter_count,
           'classification_report': report}
(RUN_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
with (RUN_DIR / 'test_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.writer(handle)
    writer.writerow(['original_index', 'true_label', 'predicted_label', 'confidence'])
    writer.writerows(zip(test_idx.tolist(), y_true.tolist(), y_pred.tolist(), confidence))
print(f'Test Top-1 accuracy: {test_accuracy:.2%}')
print(f'Majority-class baseline: {majority_accuracy:.2%}')
print(classification_report(y_true, y_pred, labels=np.arange(10), target_names=CLASS_NAMES, zero_division=0))

matrix = confusion_matrix(y_true, y_pred, labels=np.arange(10))
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(matrix, display_labels=np.arange(10)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Test confusion matrix (counts)')
fig.tight_layout(); fig.savefig(RUN_DIR / 'confusion_matrix.png', dpi=150); plt.show()
""", "evaluate")
code("""
mistakes = np.flatnonzero(y_true != y_pred)[:10]
if len(mistakes):
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax in axes.flat:
        ax.axis('off')
    with h5py.File(DATA_PATH, 'r') as f:
        for ax, position in zip(axes.flat, mistakes):
            ax.imshow(f['images'][int(test_idx[position])])
            ax.set_title(f'True: {CLASS_NAMES[y_true[position]]}\\nPred: {CLASS_NAMES[y_pred[position]]}', fontsize=8)
    fig.tight_layout(); fig.savefig(RUN_DIR / 'test_errors.png', dpi=150); plt.show()
else:
    print('No misclassified test images.')
for dataset in datasets.values():
    dataset.close()
print('Saved results:', RUN_DIR)
""", "errors")
md("""
## 8. 報告中可以比較什麼？

本次的設定、數字和圖片都在上面印出的 `outputs/baseline_cnn_.../`。
請記錄最佳 epoch、驗證 accuracy、測試 accuracy、模型參數量與錯誤類型。

下一個實驗只改一個因素，例如加入旋轉／翻轉增強，或替換模型。
保留同一組切分、前處理、選模標準及評估流程，才能解釋改進來自哪裡。
如變更輸入尺寸或預訓練方式，要在比較表中明確標示。

這份筆記本初始不附正式訓練分數；請以真實資料完整執行後的輸出作為報告結果。
""")

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (PhysicAI YTC)', 'language': 'python', 'name': 'physicai-ytc'},
    'language_info': {'name': 'python', 'version': '3.12.3'},
})
nbf.validate(notebook)
destination = Path(__file__).resolve().parent / '01_baseline_cnn.ipynb'
nbf.write(notebook, destination)
print(destination)
