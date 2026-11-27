# Adapted from DeepfakeBench (Zhiyuan Yan et al., https://github.com/SCLBD/DeepfakeBench).
import os
import pickle
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from trainer.metrics.base_metrics_class import Recorder
from trainer.metrics.utils import get_test_metrics

# No checkpoint is saved for these test sets (in-domain for FF++ training).
FFpp_pool = ['FaceForensics++', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']


def is_main_process():
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


class Trainer(object):
    def __init__(self, config, model, optimizer, scheduler, logger, metric_scoring='auc', log_dir=None):
        if config is None or model is None or optimizer is None or logger is None:
            raise ValueError("config, model, optimizer and logger must be provided")

        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger
        self.metric_scoring = metric_scoring
        self.writers = {}  # one tensorboard writer per (phase, dataset, metric)
        # best value of `metric_scoring` seen so far, per test dataset
        self.best_metrics_all_time = defaultdict(
            lambda: defaultdict(lambda: float('-inf') if self.metric_scoring != 'eer' else float('inf'))
        )
        self.speed_up()

        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        if is_main_process():
            with open(os.path.join(self.log_dir, 'config.yaml'), 'w') as f:
                yaml.safe_dump(dict(self.config), f, sort_keys=False)

    @property
    def unwrapped(self):
        return self.model.module if isinstance(self.model, DDP) else self.model

    def get_writer(self, phase, dataset_key, metric_key):
        writer_key = f"{phase}-{dataset_key}-{metric_key}"
        if writer_key not in self.writers:
            writer_path = os.path.join(self.log_dir, phase, dataset_key, metric_key, "metric_board")
            os.makedirs(writer_path, exist_ok=True)
            self.writers[writer_key] = SummaryWriter(writer_path)
        return self.writers[writer_key]

    def close(self):
        for writer in self.writers.values():
            writer.close()

    def speed_up(self):
        local_rank = self.config['local_rank']
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
        self.model.to(device)
        self.model.device = device
        if self.config['ddp']:
            # Unselected experts get no gradient in a step -> find_unused_parameters.
            self.model = DDP(self.model, device_ids=[local_rank], output_device=local_rank,
                             find_unused_parameters=True)

    def setTrain(self):
        self.model.train()

    def setEval(self):
        self.model.eval()

    # ---- saving -----------------------------------------------------------------------
    def save_ckpt(self, phase, dataset_key, ckpt_info=None):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "ckpt_best.pth")
        torch.save(self.unwrapped.state_dict(), save_path)  # no 'module.' prefix
        self.logger.info(f"Checkpoint saved to {save_path}, current ckpt is {ckpt_info}")

    def save_data_dict(self, phase, data_dict, dataset_key):
        if not is_main_process():
            return
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, f'data_dict_{phase}.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(data_dict, file)
        self.logger.info(f"data_dict saved to {file_path}")

    def save_metrics(self, phase, metric_one_dataset, dataset_key):
        save_dir = os.path.join(self.log_dir, phase, dataset_key)
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, 'metric_dict_best.pickle')
        with open(file_path, 'wb') as file:
            pickle.dump(metric_one_dataset, file)
        self.logger.info(f"Metrics saved to {file_path}")

    # ---- training ---------------------------------------------------------------------
    def train_step(self, data_dict):
        predictions = self.model(data_dict)
        losses = self.unwrapped.get_losses(data_dict, predictions)
        self.optimizer.zero_grad()
        losses['overall'].backward()
        self.optimizer.step()
        return losses, predictions

    def train_epoch(self, epoch, train_data_loader, test_data_loaders=None):
        self.logger.info("===> Epoch[{}] start!".format(epoch))
        # Evaluate once during epoch 0 and twice per epoch afterwards (DeepfakeBench schedule).
        times_per_epoch = 2 if epoch >= 1 else 1
        test_step = max(1, len(train_data_loader) // times_per_epoch)
        step_cnt = (epoch - self.config.get('start_epoch', 0)) * len(train_data_loader)
        test_best_metric = None

        self.save_data_dict('train', train_data_loader.dataset.data_dict, ','.join(self.config['train_dataset']))
        train_recorder_loss = defaultdict(Recorder)
        train_recorder_metric = defaultdict(Recorder)

        for iteration, data_dict in tqdm(enumerate(train_data_loader), total=len(train_data_loader),
                                         disable=not is_main_process()):
            self.setTrain()
            for key in data_dict.keys():
                if data_dict[key] is not None and key != 'name':
                    data_dict[key] = data_dict[key].cuda()

            losses, predictions = self.train_step(data_dict)
            batch_metrics = self.unwrapped.get_train_metrics(data_dict, predictions)

            for name, value in batch_metrics.items():
                train_recorder_metric[name].update(value)
            for name, value in losses.items():
                train_recorder_loss[name].update(value)

            # log the running averages every 300 iterations
            if iteration % 300 == 0 and is_main_process():
                train_key = ','.join(self.config['train_dataset'])
                loss_str = f"Iter: {step_cnt}    "
                for k, v in train_recorder_loss.items():
                    v_avg = v.average()
                    if v_avg is None:
                        loss_str += f"training-loss, {k}: not calculated"
                        continue
                    loss_str += f"training-loss, {k}: {v_avg}    "
                    self.get_writer('train', train_key, k).add_scalar(f'train_loss/{k}', v_avg, global_step=step_cnt)
                self.logger.info(loss_str)

                metric_str = f"Iter: {step_cnt}    "
                for k, v in train_recorder_metric.items():
                    v_avg = v.average()
                    if v_avg is None:
                        metric_str += f"training-metric, {k}: not calculated    "
                        continue
                    metric_str += f"training-metric, {k}: {v_avg}    "
                    self.get_writer('train', train_key, k).add_scalar(f'train_metric/{k}', v_avg, global_step=step_cnt)
                self.logger.info(metric_str)

                for recorder in list(train_recorder_loss.values()) + list(train_recorder_metric.values()):
                    recorder.clear()

            # evaluate (rank 0 only under DDP)
            if (step_cnt + 1) % test_step == 0 and test_data_loaders is not None and is_main_process():
                self.logger.info("===> Test start!")
                test_best_metric = self.test_epoch(epoch, iteration, test_data_loaders, step_cnt)

            step_cnt += 1
        return test_best_metric

    # ---- testing ----------------------------------------------------------------------
    @staticmethod
    def get_respect_acc(prob, label):
        """Accuracy on real (label 0) and fake (label 1) samples separately."""
        pred = np.where(prob > 0.5, 1, 0)
        label = np.asarray(label)
        real, fake = label == 0, label != 0
        acc_real = float((pred[real] == 0).mean()) if real.any() else float('nan')
        acc_fake = float((pred[fake] == 1).mean()) if fake.any() else float('nan')
        return acc_real, acc_fake

    def test_one_dataset(self, data_loader):
        test_recorder_loss = defaultdict(Recorder)
        prediction_lists, feature_lists, label_lists = [], [], []
        for data_dict in tqdm(data_loader, total=len(data_loader)):
            if 'label_spe' in data_dict:
                data_dict.pop('label_spe')
            data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)  # binary labels
            for key in data_dict.keys():
                if data_dict[key] is not None:
                    data_dict[key] = data_dict[key].cuda()
            predictions = self.inference(data_dict)
            label_lists += list(data_dict['label'].cpu().detach().numpy())
            prediction_lists += list(predictions['prob'].cpu().detach().numpy())
            feature_lists += list(predictions['feat'].cpu().detach().numpy())

            losses = self.unwrapped.get_losses(data_dict, predictions)
            for name, value in losses.items():
                test_recorder_loss[name].update(value)

        return test_recorder_loss, np.array(prediction_lists), np.array(label_lists), np.array(feature_lists)

    def save_best(self, epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset):
        best_metric = self.best_metrics_all_time[key].get(
            self.metric_scoring, float('-inf') if self.metric_scoring != 'eer' else float('inf'))
        if self.metric_scoring != 'eer':
            improved = metric_one_dataset[self.metric_scoring] > best_metric
        else:
            improved = metric_one_dataset[self.metric_scoring] < best_metric
        if improved:
            self.best_metrics_all_time[key][self.metric_scoring] = metric_one_dataset[self.metric_scoring]
            if key == 'avg':
                self.best_metrics_all_time[key]['dataset_dict'] = metric_one_dataset['dataset_dict']
            if self.config['save_ckpt'] and key not in FFpp_pool:
                self.save_ckpt('test', key, f"{epoch}+{iteration}")
            self.save_metrics('test', metric_one_dataset, key)

        if losses_one_dataset_recorder is not None:
            loss_str = f"dataset: {key}    step: {step}    "
            for k, v in losses_one_dataset_recorder.items():
                v_avg = v.average()
                if v_avg is None:
                    continue
                self.get_writer('test', key, k).add_scalar(f'test_losses/{k}', v_avg, global_step=step)
                loss_str += f"testing-loss, {k}: {v_avg}    "
            self.logger.info(loss_str)

        metric_str = f"dataset: {key}    step: {step}    "
        for k, v in metric_one_dataset.items():
            if k in ('pred', 'label', 'dataset_dict'):
                continue
            metric_str += f"testing-metric, {k}: {v}    "
            self.get_writer('test', key, k).add_scalar(f'test_metrics/{k}', v, global_step=step)
        if 'pred' in metric_one_dataset:
            acc_real, acc_fake = self.get_respect_acc(metric_one_dataset['pred'], metric_one_dataset['label'])
            metric_str += f'testing-metric, acc_real:{acc_real}; acc_fake:{acc_fake}'
            writer = self.get_writer('test', key, 'acc')
            writer.add_scalar('test_metrics/acc_real', acc_real, global_step=step)
            writer.add_scalar('test_metrics/acc_fake', acc_fake, global_step=step)
        self.logger.info(metric_str)

    def test_epoch(self, epoch, iteration, test_data_loaders, step):
        self.setEval()
        avg_metric = {'acc': 0, 'auc': 0, 'eer': 0, 'ap': 0, 'video_auc': 0, 'dataset_dict': {}}
        keys = test_data_loaders.keys()
        for key in keys:
            data_dict = test_data_loaders[key].dataset.data_dict
            self.save_data_dict('test', data_dict, key)

            losses_one_dataset_recorder, predictions_nps, label_nps, _ = self.test_one_dataset(test_data_loaders[key])
            metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps, img_names=data_dict['image'])
            for metric_name, value in metric_one_dataset.items():
                if metric_name in avg_metric:
                    avg_metric[metric_name] += value
            avg_metric['dataset_dict'][key] = metric_one_dataset[self.metric_scoring]
            self.save_best(epoch, iteration, step, losses_one_dataset_recorder, key, metric_one_dataset)

        if len(keys) > 0 and self.config.get('save_avg', False):
            for key in avg_metric:
                if key != 'dataset_dict':
                    avg_metric[key] /= len(keys)
            self.save_best(epoch, iteration, step, None, 'avg', avg_metric)

        self.logger.info('===> Test Done!')
        return self.best_metrics_all_time

    @torch.no_grad()
    def inference(self, data_dict):
        return self.unwrapped(data_dict, inference=True)
