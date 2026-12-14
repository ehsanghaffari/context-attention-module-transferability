"""Experiment configuration, fixed dataset partitions and run identifiers."""
from __future__ import annotations
import csv
import hashlib
import json
import sys
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import importlib.metadata as metadata

HERE = Path(__file__).resolve().parent
CONFIG = HERE / 'benchmark_config.json'
HOSTS = ('unet', 'segformer_b1')
MODULES = ('identity', 'aspp', 'ppm', 'strip', 'cbam', 'coordatt', 'gc', 'residual_conv')
IDS = dict(zip(MODULES, ('C00', 'C02', 'C03', 'C04', 'C06', 'C07', 'C09', 'C10')))
DATASETS = ('crack500', 'deepcrack', 'gaps384')
SEEDS = (17, 29, 43)
SOURCE_FILES = ('protocol.py', 'campaign.py', 'benchmark_core.py', 'context_modules.py',
                'train_run.py', 'evaluate_run.py', 'analyze_results.py')
SPLIT_COUNTS = {'crack500': (240, 48, 200), 'deepcrack': (229, 58, 237), 'gaps384': (377, 93, 39)}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_config(path=None):
    cfg = read_json(path if path is not None else CONFIG)
    if (set(cfg['model_settings']) != set(HOSTS) or tuple(cfg['modules']) != MODULES
            or set(cfg['datasets']) != set(DATASETS) or tuple(cfg['seeds']) != SEEDS):
        raise ValueError('Unexpected experimental scope')
    cfg['datasets'] = {k: str((HERE / v).resolve()) for k, v in cfg['datasets'].items()}
    cfg['output_root'] = str((HERE / cfg['output_root']).resolve())
    if len(set(cfg['datasets'].values())) != 3:
        raise ValueError('Three distinct dataset directories are required')
    if any(v['batch_size'] != 4 for v in cfg['model_settings'].values()):
        raise ValueError('Batch size must be 4')
    if (cfg['tile_size'] != 512 or not 0 <= cfg['tile_overlap'] < 512
            or cfg['epochs'] < 1 or cfg['val_every'] < 1):
        raise ValueError('Invalid schedule or tile configuration')
    if cfg['val_every'] > cfg['epochs'] or cfg['crops_per_image'] < 1 or cfg['num_workers'] < 0:
        raise ValueError('Invalid training configuration')
    if not 0 <= cfg['positive_crop_probability'] <= 1 or cfg['boundary_radius'] < 0:
        raise ValueError('Invalid crop probability or boundary radius')
    ts = cfg['thresholds']
    if not ts or len(set(ts)) != len(ts) or any(not math.isfinite(t) or not 0 < t < 1 for t in ts):
        raise ValueError('Thresholds must be unique and between zero and one')
    if any(not math.isfinite(v['learning_rate']) or v['learning_rate'] <= 0 for v in cfg['model_settings'].values()):
        raise ValueError('Learning rates must be positive and finite')
    if set(cfg['mask_encoding']) != set(DATASETS) or any(v not in ('white_binary', 'black_binary', 'white_threshold127', 'black_threshold127') for v in cfg['mask_encoding'].values()):
        raise ValueError('Specify a supported mask encoding for every dataset')
    return cfg


def manifest_path(name):
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset: {name}')
    return HERE / 'manifests' / f'{name}.csv'


def manifest_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'sample_id', 'split', 'image', 'mask', 'parent_id', 'image_sha256', 'mask_sha256'}.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid manifest: {path}')
        return list(reader)


def resolved(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'File outside dataset directory: {value}')
    return path


def samples_from(cfg, name):
    from benchmark_core import Sample
    return [Sample(r['sample_id'], str(resolved(cfg['datasets'][name], r['image'])),
                   str(resolved(cfg['datasets'][name], r['mask'])), r['split'])
            for r in manifest_rows(manifest_path(name))]


def check_dataset_files(cfg):
    # Validate the supplied inputs once before a training or evaluation stage.
    for name in DATASETS:
        rows = manifest_rows(manifest_path(name))
        counts = Counter(r['split'] for r in rows)
        if counts != dict(zip(('train', 'val', 'test'), SPLIT_COUNTS[name])):
            raise ValueError(f'Unexpected split counts: {name}: {counts}')
        ids = set()
        parents = defaultdict(set)
        for row in rows:
            sid, parent = row['sample_id'], row['parent_id']
            if not sid or not parent or sid in ids:
                raise ValueError(f'Invalid or duplicate sample identifier: {name}/{sid}')
            ids.add(sid)
            parents[parent].add(row['split'])
            for key in ('image', 'mask'):
                if not row[key] or not re.fullmatch(r'[0-9a-f]{64}', row[key + '_sha256']):
                    raise ValueError(f'Invalid file entry: {name}/{sid}/{key}')
                path = resolved(cfg['datasets'][name], row[key])
                if not path.is_file():
                    raise FileNotFoundError(path)
                if sha_file(path) != row[key + '_sha256']:
                    raise RuntimeError(f'Dataset file does not match its manifest: {name}/{row[key]}')
        if any(len(splits) != 1 for splits in parents.values()):
            raise ValueError(f'Parent group crosses partitions: {name}')
        print(f'Inputs verified: {name} ({len(rows)} pairs)', flush=True)


def environment():
    import torch
    packages = ['torch', 'torchvision', 'segmentation-models-pytorch', 'timm', 'numpy',
                'opencv-python', 'scipy', 'scikit-image', 'pandas', 'thop', 'matplotlib',
                'huggingface-hub', 'safetensors', 'Pillow', 'tqdm']
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = 'missing'
    if versions['segmentation-models-pytorch'] != '0.5.0':
        raise RuntimeError('segmentation-models-pytorch 0.5.0 is required')
    return dict(python=sys.version.split()[0], packages=versions, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')


def protocol_record(cfg):
    settings = {k: v for k, v in cfg.items() if k not in ('datasets', 'output_root')}
    rec = dict(config=settings, manifest_hashes={n: sha_file(manifest_path(n)) for n in DATASETS},
               code={name: sha_file(HERE / name) for name in SOURCE_FILES}, environment=environment())
    digest = hashlib.sha256(json.dumps(rec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(**rec, protocol_id=digest)


def plans(cfg):
    return [(h, d, m, s) for h in HOSTS for d in DATASETS for m in MODULES for s in SEEDS]


def campaign_dir(cfg, record):
    return Path(cfg['output_root']) / 'campaigns' / record['protocol_id'][:16]


def run_dir(cfg, record, plan):
    h, d, m, s = plan
    return campaign_dir(cfg, record) / 'runs' / h / d / (IDS[m] + '_' + m) / f'seed_{s}'
