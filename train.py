# Adapted from DeepfakeBench (Zhiyuan Yan et al., https://github.com/SCLBD/DeepfakeBench).
"""Train MoSTE.

    # single GPU
    python train.py --config_path ./config/train.yaml
    # 4 GPUs (DDP)
    torchrun --nproc_per_node=4 train.py --config_path ./config/train.yaml --ddp
"""
import argparse
import datetime
import os
import random
from datetime import timedelta

import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from logger import RankFilter, create_logger
from model.MoSTE import MoSTE
from trainer.metrics.utils import parse_metric_for_print
from trainer.trainer import Trainer

parser = argparse.ArgumentParser(description='Train MoSTE.')
parser.add_argument('--config_path', type=str, default='./config/train.yaml', help='path to the config YAML')
parser.add_argument('--train_dataset', nargs='+', help='overrides train_dataset in the config')
parser.add_argument('--test_dataset', nargs='+', help='overrides test_dataset in the config')
parser.add_argument('--log_dir', type=str, default=None, help='overrides log_dir in the config')
parser.add_argument('--no-save_ckpt', dest='save_ckpt', action='store_false', default=True)
parser.add_argument('--ddp', action='store_true', default=False, help='DistributedDataParallel (launch with torchrun)')
parser.add_argument('--local_rank', type=int, default=0)
args = parser.parse_args()


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    if config['cuda']:
        torch.manual_seed(config['manualSeed'])
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_training_data(config):
    train_set = DeepfakeAbstractBaseDataset(config=config, mode='train')
    if config['ddp']:
        # NOTE: set_epoch() is not called, so every epoch sees the same per-rank order
        # (as in the runs reported in the paper).
        sampler = DistributedSampler(train_set)
        return DataLoader(train_set, batch_size=config['train_batchSize'], num_workers=int(config['workers']),
                          collate_fn=train_set.collate_fn, sampler=sampler)
    return DataLoader(train_set, batch_size=config['train_batchSize'], shuffle=True,
                      num_workers=int(config['workers']), collate_fn=train_set.collate_fn)


def prepare_testing_data(config):
    test_data_loaders = {}
    for test_name in config['test_dataset']:
        test_config = config.copy()
        test_config['test_dataset'] = test_name  # one dataset per loader
        test_set = DeepfakeAbstractBaseDataset(config=test_config, mode='test')
        test_data_loaders[test_name] = DataLoader(
            test_set, batch_size=config['test_batchSize'], shuffle=False,
            num_workers=int(config['workers']), collate_fn=test_set.collate_fn,
            drop_last=(test_name == 'DeepFakeDetection'),
        )
    return test_data_loaders


def choose_optimizer(params, config):
    opt_name = config['optimizer']['type']
    opt_cfg = config['optimizer'][opt_name]
    if opt_name == 'sgd':
        return optim.SGD(params=params, lr=opt_cfg['lr'], momentum=opt_cfg['momentum'],
                         weight_decay=opt_cfg['weight_decay'])
    if opt_name == 'adam':
        return optim.Adam(params=params, lr=opt_cfg['lr'], weight_decay=opt_cfg['weight_decay'],
                          betas=(opt_cfg['beta1'], opt_cfg['beta2']), eps=opt_cfg['eps'],
                          amsgrad=opt_cfg['amsgrad'])
    raise NotImplementedError('Optimizer {} is not implemented'.format(opt_name))


def choose_scheduler(config, optimizer):
    """Per-epoch LR scheduler (stepped at the end of every epoch)."""
    name = config.get('lr_scheduler')
    if name is None:
        return None
    if name == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=config['lr_step'], gamma=config['lr_gamma'])
    if name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['lr_T_max'], eta_min=config['lr_eta_min'])
    raise NotImplementedError('Scheduler {} is not implemented'.format(name))


def main():
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    if args.train_dataset:
        config['train_dataset'] = args.train_dataset
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.log_dir:
        config['log_dir'] = args.log_dir
    config['save_ckpt'] = args.save_ckpt
    config['ddp'] = args.ddp
    config['local_rank'] = int(os.environ.get('LOCAL_RANK', args.local_rank))
    if config['metric_scoring'] not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(config['metric_scoring']))

    if config['ddp']:
        dist.init_process_group(backend='nccl', timeout=timedelta(minutes=30))
        torch.cuda.set_device(config['local_rank'])

    # one run directory per training run: <log_dir>/<model_name>_<timestamp>
    timenow = [datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')]
    if config['ddp']:
        dist.broadcast_object_list(timenow, src=0)
    run_dir = os.path.join(config['log_dir'], f"{config['model_name']}_{timenow[0]}")

    logger = create_logger(os.path.join(run_dir, 'training.log'))
    if config['ddp']:
        logger.addFilter(RankFilter(0))
    logger.info('Save log to {}'.format(run_dir))
    logger.info("--------------- Configuration ---------------")
    logger.info("Parameters: \n" + "".join(f"{k}: {v}\n" for k, v in config.items()))

    init_seed(config)
    if config['cudnn']:
        cudnn.benchmark = True

    train_data_loader = prepare_training_data(config)
    test_data_loaders = prepare_testing_data(config)

    model = MoSTE(config)
    optimizer = choose_optimizer([p for p in model.parameters() if p.requires_grad], config)
    scheduler = choose_scheduler(config, optimizer)
    trainer = Trainer(config, model, optimizer, scheduler, logger, config['metric_scoring'], log_dir=run_dir)

    # NOTE: epochs run from start_epoch to nEpochs *inclusive* (DeepfakeBench convention).
    best_metric = None
    for epoch in range(config['start_epoch'], config['nEpochs'] + 1):
        logger.info(f"Current learning rate at epoch {epoch}: {optimizer.param_groups[0]['lr']:.6e}")
        epoch_best = trainer.train_epoch(epoch=epoch, train_data_loader=train_data_loader,
                                         test_data_loaders=test_data_loaders)
        if epoch_best is not None:
            best_metric = epoch_best
            logger.info(f"===> Epoch[{epoch}] end with testing {config['metric_scoring']}: "
                        f"{parse_metric_for_print(best_metric)}!")
        trainer.unwrapped.log_routing_stats(epoch)
        if scheduler is not None:
            scheduler.step()

    logger.info("Stop Training on best Testing metric {}".format(parse_metric_for_print(best_metric)))
    trainer.close()
    if config['ddp']:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
