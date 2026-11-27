# Adapted from DeepfakeBench (Zhiyuan Yan et al., https://github.com/SCLBD/DeepfakeBench).
"""Evaluate a MoSTE checkpoint.

    python test.py --config_path ./config/test.yaml \
        --weights_path ./weights/moste_ffpp.pth \
        --test_dataset Celeb-DF-v2 DeepFakeDetection
"""
import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from model.MoSTE import MoSTE
from trainer.metrics.utils import get_test_metrics

parser = argparse.ArgumentParser(description='Evaluate MoSTE.')
parser.add_argument('--config_path', type=str, default='./config/test.yaml',
                    help='test config; a train config or the config.yaml saved in a run directory also works')
parser.add_argument('--test_dataset', nargs='+', help='overrides test_dataset in the config')
parser.add_argument('--weights_path', type=str, required=True, help='checkpoint (state_dict) to evaluate')
parser.add_argument('--output', type=str, default=None, help='optional JSON file for the metrics')
parser.add_argument('--non_strict', action='store_true', help='allow missing/unexpected checkpoint keys')
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config):
    test_data_loaders = {}
    for test_name in config['test_dataset']:
        test_config = config.copy()
        test_config['test_dataset'] = test_name
        test_set = DeepfakeAbstractBaseDataset(config=test_config, mode='test')
        test_data_loaders[test_name] = DataLoader(
            test_set, batch_size=config['test_batchSize'], shuffle=False,
            num_workers=int(config['workers']), collate_fn=test_set.collate_fn, drop_last=False)
    return test_data_loaders


def load_checkpoint(model, weights_path, strict=True):
    """Load a state_dict saved by train.py (also accepts DDP 'module.'-prefixed keys)."""
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    state = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in ckpt.items()}

    # `position_ids` is a CLIP buffer whose persistence depends on the transformers version.
    model_keys = set(model.state_dict().keys())
    state = {k: v for k, v in state.items() if not (k.endswith('position_ids') and k not in model_keys)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith('position_ids')]
    if missing or unexpected:
        msg = f"checkpoint mismatch: {len(missing)} missing keys {missing[:5]}, " \
              f"{len(unexpected)} unexpected keys {unexpected[:5]}"
        if strict:
            raise RuntimeError(msg + ' (use --non_strict to load anyway)')
        print('WARNING: ' + msg)
    print(f'===> Loaded checkpoint {weights_path}')


@torch.no_grad()
def test_one_dataset(model, data_loader):
    prediction_lists, label_lists = [], []
    for data_dict in tqdm(data_loader, total=len(data_loader)):
        data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)
        for key in data_dict.keys():
            if data_dict[key] is not None:
                data_dict[key] = data_dict[key].to(device)
        predictions = model(data_dict, inference=True)
        label_lists += list(data_dict['label'].cpu().numpy())
        prediction_lists += list(predictions['prob'].cpu().numpy())
    return np.array(prediction_lists), np.array(label_lists)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset

    init_seed(config)
    if config['cudnn']:
        cudnn.benchmark = True

    test_data_loaders = prepare_testing_data(config)

    model = MoSTE(config).to(device)
    load_checkpoint(model, args.weights_path, strict=not args.non_strict)
    model.eval()

    results = {}
    for name, loader in test_data_loaders.items():
        preds, labels = test_one_dataset(model, loader)
        metric = get_test_metrics(y_pred=preds, y_true=labels, img_names=loader.dataset.data_dict['image'])
        results[name] = {k: float(v) for k, v in metric.items() if k not in ('pred', 'label')}
        print(f"dataset: {name}  " + "  ".join(f"{k}: {v:.4f}" for k, v in results[name].items()))

    if len(results) > 1:
        results['avg'] = {k: float(np.mean([r[k] for r in results.values()])) for k in next(iter(results.values()))}
        print("average  " + "  ".join(f"{k}: {v:.4f}" for k, v in results['avg'].items()))

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Metrics written to {args.output}')
    print('===> Test Done!')


if __name__ == '__main__':
    main()
