"""Exercise every notebook cell with synthetic data; never report it as a benchmark."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')

from pathlib import Path
import json
import tempfile
import h5py
import nbformat
import numpy as np
import torch
from download_dataset import sha256_file, ensure_dataset


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    notebook = nbformat.read(root / '01_baseline_cnn.ipynb', as_version=4)
    nbformat.validate(notebook)
    # A small input helps keep the check quick, but the model still uses its default 128px size.
    with tempfile.TemporaryDirectory(prefix='physicai_smoke_') as directory:
        temporary = Path(directory)
        path = temporary / 'synthetic.h5'
        rng = np.random.default_rng(2026)
        labels = np.repeat(np.arange(10), 10)
        with h5py.File(path, 'w') as f:
            f.create_dataset('images', data=rng.integers(0, 256, (len(labels), 256, 256, 3), dtype=np.uint8))
            f.create_dataset('ans', data=labels)
        digest = sha256_file(path)
        # Check the download/atomic rename path without fetching the 2.54 GB real dataset.
        copied = temporary / 'downloaded.h5'
        ensure_dataset(copied, digest, path.as_uri())
        try:
            ensure_dataset(copied, '0' * 64)
        except ValueError:
            pass
        else:
            raise AssertionError('Checksum mismatch was not rejected')

        namespace = {'__name__': '__main__'}
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != 'code':
                continue
            tag = cell.metadata['tags'][0]
            print(f'Executing cell {index}: {tag}', flush=True)
            exec(compile(cell.source, f'notebook-cell-{index}', 'exec'), namespace)
            if tag == 'config':
                namespace['DATA_PATH'] = path
                namespace['DATA_SHA256'] = digest
                namespace['EXPECTED_COUNT'] = len(labels)
                namespace['RUN_DIR'] = temporary / 'synthetic_results'
                namespace['SPLIT_DIR'] = temporary / 'splits'
                namespace['CONFIG'].update(epochs=2, batch_size=16)
            if tag == 'model':
                before = {name: value.detach().clone() for name, value in namespace['model'].named_parameters()}
            if tag == 'train':
                assert any(not torch.equal(before[name], value) for name, value in namespace['model'].named_parameters())
                assert all(np.isfinite(row['train_loss']) and np.isfinite(row['val_loss']) for row in namespace['history'])
            if 'plt' in namespace:
                namespace['plt'].close('all')

        output = namespace['RUN_DIR']
        for filename in ['best_model.pt', 'metrics.json', 'history.csv', 'test_predictions.csv',
                         'confusion_matrix.png', 'learning_curves.png', 'split_indices.npz']:
            assert (output / filename).is_file(), filename
        saved = json.loads((output / 'metrics.json').read_text())
        assert 0 <= saved['test_accuracy'] <= 1
        checkpoint = torch.load(output / 'best_model.pt', map_location='cpu', weights_only=True)
        restored = namespace['BaselineCNN'](128)
        restored.load_state_dict(checkpoint['model_state_dict'])
        restored.eval()
        x = torch.rand(2, 3, 128, 128)
        with torch.no_grad():
            expected = namespace['model'](x.to(namespace['device'])).cpu()
            actual = restored(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    print('PASS: all notebook cells, GPU/CPU training, splits, outputs, checksum, checkpoint reload.')
    print('Synthetic-data check only. No Galaxy10 benchmark result was produced.')


if __name__ == '__main__':
    main()
