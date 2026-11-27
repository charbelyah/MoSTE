# Adapted from DeepfakeBench (Zhiyuan Yan et al., https://github.com/SCLBD/DeepfakeBench).
# Dataset for frame- and clip-level deepfake detection, driven by DeepfakeBench JSON files.

import json
import os
import random
from copy import deepcopy

import albumentations as A
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils import data
from torchvision import transforms as T

from dataset.albu import IsotropicResize

FFpp_pool = ['FaceForensics++', 'FaceShifter', 'DeepFakeDetection', 'FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT']


def all_in_pool(inputs, pool):
    return all(each in pool for each in inputs)


class DeepfakeAbstractBaseDataset(data.Dataset):
    """DeepfakeBench dataset.

    Samples are listed in `<dataset_json_folder>/<dataset_name>.json`:

        {dataset_name: {label_name: {train|val|test: {[compression:] {video_name:
            {"label": label_name, "frames": [path, ...]}}}}}}

    Frame paths that do not exist as written are resolved relative to `dataset_root_rgb`.
    With `video_mode: true`, each sample is a clip of `clip_size` consecutive frames
    (tensor (T, 3, H, W)); otherwise each sample is one frame.
    """

    def __init__(self, config=None, mode='train'):
        self.config = config
        self.mode = mode
        self.compression = config['compression']
        self.frame_num = config['frame_num'][mode]
        self.dataset_root = config.get('dataset_root_rgb') or ''

        self.video_level = config.get('video_mode', False)
        self.clip_size = config.get('clip_size', None)
        self.lmdb = config.get('lmdb', False)
        self.use_cutout = config.get('use_cutout', False)
        self.image_list = []
        self.label_list = []

        if mode == 'train':
            dataset_list = config['train_dataset']
            # All training datasets are merged
            image_list, label_list = [], []
            for one_data in dataset_list:
                tmp_image, tmp_label, _ = self.collect_img_and_label_for_one_dataset(one_data)
                image_list.extend(tmp_image)
                label_list.extend(tmp_label)
            if self.lmdb:
                if len(dataset_list) > 1:
                    if all_in_pool(dataset_list, FFpp_pool):
                        self.env = self._open_lmdb('FaceForensics++')
                    else:
                        raise ValueError('Training with multiple datasets and lmdb is not implemented yet.')
                else:
                    self.env = self._open_lmdb(
                        dataset_list[0] if dataset_list[0] not in FFpp_pool else 'FaceForensics++')
        elif mode == 'test':
            one_data = config['test_dataset']
            # Test datasets are evaluated separately: one dataset per instance
            image_list, label_list, _ = self.collect_img_and_label_for_one_dataset(one_data)
            if self.lmdb:
                self.env = self._open_lmdb(one_data if one_data not in FFpp_pool else 'FaceForensics++')
        else:
            raise NotImplementedError('Only train and test modes are supported.')

        assert len(image_list) != 0 and len(label_list) != 0, f"Collect nothing for {mode} mode!"
        self.image_list, self.label_list = image_list, label_list

        self.data_dict = {
            'image': self.image_list,
            'label': self.label_list,
        }

        self.transform = self.init_data_aug_method()

    def _open_lmdb(self, name):
        import lmdb  # optional dependency, only needed with `lmdb: true`
        lmdb_path = os.path.join(self.config['lmdb_dir'], f"{name}_lmdb")
        return lmdb.open(lmdb_path, create=False, subdir=True, readonly=True, lock=False)

    def resolve_path(self, path):
        """Use the path as written if it exists, else resolve it under `dataset_root_rgb`."""
        if self.lmdb or os.path.exists(path) or not self.dataset_root:
            return path
        return os.path.join(self.dataset_root, path)

    def init_data_aug_method(self):
        aug = self.config['data_aug']
        trans = A.Compose([
            A.HorizontalFlip(p=aug['flip_prob']),
            A.Rotate(limit=aug['rotate_limit'], p=aug['rotate_prob']),
            A.GaussianBlur(blur_limit=aug['blur_limit'], p=aug['blur_prob']),
            A.OneOf([
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_LINEAR),
                IsotropicResize(max_side=self.config['resolution'], interpolation_down=cv2.INTER_LINEAR, interpolation_up=cv2.INTER_LINEAR),
            ], p=0 if self.config['with_landmark'] else 1),
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=aug['brightness_limit'], contrast_limit=aug['contrast_limit']),
                A.FancyPCA(),
                A.HueSaturationValue()
            ], p=0.5),
            A.ImageCompression(quality_lower=aug['quality_lower'], quality_upper=aug['quality_upper'], p=0.5),
            A.CoarseDropout(
                max_holes=aug.get('max_holes', 1),
                max_height=aug.get('max_height', 50),
                max_width=aug.get('max_width', 50),
                fill_value=aug.get('fill_value', 0),
                p=aug.get('coarse_dropout_prob', 0.5)
            ) if self.use_cutout else A.NoOp(p=1.0)
        ],
            keypoint_params=A.KeypointParams(format='xy', remove_invisible=False) if self.config['with_landmark'] else None
        )
        return trans

    def collect_img_and_label_for_one_dataset(self, dataset_name: str):
        """Collect frame paths (or clips), labels and video names for one dataset.

        Args:
            dataset_name: e.g. 'FaceForensics++', 'FF-F2F', 'Celeb-DF-v2'.
        Returns:
            frame_path_list, label_list, video_name_list (shuffled together).
        """
        label_list = []
        frame_path_list = []
        video_name_list = []

        json_path = os.path.join(self.config['dataset_json_folder'], dataset_name + '.json')
        try:
            with open(json_path, 'r') as f:
                dataset_info = json.load(f)
        except Exception as e:
            print(e)
            raise ValueError(f'dataset {dataset_name} not exist! (looked for {json_path})')

        # c40 variants of FF++ read the c40 entries of the FF++ JSON
        cp = None
        if dataset_name == 'FaceForensics++_c40':
            dataset_name, cp = 'FaceForensics++', 'c40'
        elif dataset_name == 'FF-DF_c40':
            dataset_name, cp = 'FF-DF', 'c40'
        elif dataset_name == 'FF-F2F_c40':
            dataset_name, cp = 'FF-F2F', 'c40'
        elif dataset_name == 'FF-FS_c40':
            dataset_name, cp = 'FF-FS', 'c40'
        elif dataset_name == 'FF-NT_c40':
            dataset_name, cp = 'FF-NT', 'c40'
        elif dataset_name == 'FaceForensics++_FR':
            dataset_name = 'FaceForensics++'

        for label in dataset_info[dataset_name]:
            sub_dataset_info = dataset_info[dataset_name][label][self.mode]
            # FaceForensics++-family JSONs have one extra level keyed by compression
            if cp is None and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++', 'DeepFakeDetection', 'FaceShifter']:
                sub_dataset_info = sub_dataset_info[self.compression]
            elif cp == 'c40' and dataset_name in ['FF-DF', 'FF-F2F', 'FF-FS', 'FF-NT', 'FaceForensics++', 'DeepFakeDetection', 'FaceShifter']:
                sub_dataset_info = sub_dataset_info['c40']

            for video_name, video_info in sub_dataset_info.items():
                unique_video_name = video_info['label'] + '_' + video_name
                if video_info['label'] not in self.config['label_dict']:
                    raise ValueError(f'Label {video_info["label"]} is not found in the configuration file.')
                label = self.config['label_dict'][video_info['label']]
                frame_paths = video_info['frames']
                if len(frame_paths) == 0:
                    print(f"{unique_video_name} is None. Let's skip it.")
                    continue
                # video-level models need the frames in temporal order
                if self.video_level:
                    if '\\' in frame_paths[0]:
                        frame_paths = sorted(frame_paths, key=lambda x: int(x.split('\\')[-1].split('.')[0]))
                    else:
                        frame_paths = sorted(frame_paths, key=lambda x: int(x.split('/')[-1].split('.')[0]))

                # Keep at most `frame_num` frames per video.
                # Video-level: the first `frame_num` frames (the random start below is always 0;
                # this is DeepfakeBench's behaviour and is kept for comparability).
                # Frame-level: `frame_num` frames spread over the video.
                total_frames = len(frame_paths)
                if self.frame_num < total_frames:
                    total_frames = self.frame_num
                    if self.video_level:
                        start_frame = random.randint(0, total_frames - self.frame_num)
                        frame_paths = frame_paths[start_frame:start_frame + self.frame_num]
                    else:
                        step = total_frames // self.frame_num
                        frame_paths = [frame_paths[i] for i in range(0, total_frames, step)][:self.frame_num]

                if self.video_level:
                    if self.clip_size is None:
                        raise ValueError('clip_size must be specified when video_mode is True.')
                    if total_frames >= self.clip_size:
                        # Cut the selected frames into total_frames // clip_size parts and take
                        # one clip of clip_size consecutive frames at a random offset in each.
                        selected_clips = []
                        num_clips = total_frames // self.clip_size
                        if num_clips > 1:
                            clip_step = (total_frames - self.clip_size) // (num_clips - 1)
                            for i in range(num_clips):
                                start_frame = random.randrange(i * clip_step, min((i + 1) * clip_step, total_frames - self.clip_size + 1))
                                continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                                assert len(continuous_frames) == self.clip_size, 'clip_size is not equal to the length of frame_path_list'
                                selected_clips.append(continuous_frames)
                        else:
                            start_frame = random.randrange(0, total_frames - self.clip_size + 1)
                            continuous_frames = frame_paths[start_frame:start_frame + self.clip_size]
                            assert len(continuous_frames) == self.clip_size, 'clip_size is not equal to the length of frame_path_list'
                            selected_clips.append(continuous_frames)

                        label_list.extend([label] * len(selected_clips))
                        frame_path_list.extend(selected_clips)
                        video_name_list.extend([unique_video_name] * len(selected_clips))
                    else:
                        print(f"Skipping video {unique_video_name} because it has less than clip_size ({self.clip_size}) frames ({total_frames}).")
                else:
                    label_list.extend([label] * total_frames)
                    frame_path_list.extend(frame_paths)
                    video_name_list.extend([unique_video_name] * len(frame_paths))

        # Shuffle the three lists together
        shuffled = list(zip(label_list, frame_path_list, video_name_list))
        random.shuffle(shuffled)
        label_list, frame_path_list, video_name_list = zip(*shuffled)

        return frame_path_list, label_list, video_name_list

    def load_rgb(self, file_path):
        """Load an RGB frame and resize it to `resolution` x `resolution`."""
        size = self.config['resolution']
        if not self.lmdb:
            assert os.path.exists(file_path), f"{file_path} does not exist"
            img = cv2.imread(file_path)
            if img is None:
                img = Image.open(file_path)
                img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                if img is None:
                    raise ValueError('Loaded image is None: {}'.format(file_path))
        else:
            with self.env.begin(write=False) as txn:
                # rgb path -> lmdb key
                if file_path[0] == '.':
                    file_path = file_path.replace('./datasets\\', '')
                image_bin = txn.get(file_path.encode())
                image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                img = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(np.array(img, dtype=np.uint8))

    def load_mask(self, file_path):
        """Load a binary mask resized to `resolution` (zeros if missing)."""
        size = self.config['resolution']
        if file_path is None:
            return np.zeros((size, size, 1))
        if not self.lmdb:
            if os.path.exists(file_path):
                mask = cv2.imread(file_path, 0)
                if mask is None:
                    mask = np.zeros((size, size))
            else:
                return np.zeros((size, size, 1))
        else:
            with self.env.begin(write=False) as txn:
                if file_path[0] == '.':
                    file_path = file_path.replace('./datasets\\', '')
                image_bin = txn.get(file_path.encode())
                image_buf = np.frombuffer(image_bin, dtype=np.uint8)
                mask = cv2.imdecode(image_buf, cv2.IMREAD_COLOR)
        mask = cv2.resize(mask, (size, size)) / 255
        mask = np.expand_dims(mask, axis=2)
        return np.float32(mask)

    def load_landmark(self, file_path):
        """Load 81 2D facial landmarks (zeros if missing)."""
        if file_path is None:
            return np.zeros((81, 2))
        if not self.lmdb:
            if os.path.exists(file_path):
                landmark = np.load(file_path)
            else:
                return np.zeros((81, 2))
        else:
            with self.env.begin(write=False) as txn:
                if file_path[0] == '.':
                    file_path = file_path.replace('./datasets\\', '')
                binary = txn.get(file_path.encode())
                landmark = np.frombuffer(binary, dtype=np.uint32).reshape((81, 2))
        return np.float32(landmark)

    def to_tensor(self, img):
        return T.ToTensor()(img)

    def normalize(self, img):
        return T.Normalize(mean=self.config['mean'], std=self.config['std'])(img)

    def data_aug(self, img, landmark=None, mask=None, augmentation_seed=None):
        """Augment one frame. Passing the same `augmentation_seed` for every frame of a clip
        applies the same augmentation to the whole clip.

        NOTE: this per-clip seeding relies on albumentations drawing from the global
        `random` / `np.random` generators (albumentations < 1.4.21, see environment.yml).
        """
        if augmentation_seed is not None:
            random.seed(augmentation_seed)
            np.random.seed(augmentation_seed)

        kwargs = {'image': img}
        if landmark is not None:
            kwargs['keypoints'] = landmark
        if mask is not None:
            kwargs['mask'] = mask

        transformed = self.transform(**kwargs)

        augmented_img = transformed['image']
        augmented_landmark = transformed.get('keypoints')
        augmented_mask = transformed.get('mask')
        if augmented_landmark is not None:
            augmented_landmark = np.array(augmented_landmark)

        # re-seed from entropy so that the next clip gets a different augmentation
        if augmentation_seed is not None:
            random.seed()
            np.random.seed()

        return augmented_img, augmented_landmark, augmented_mask

    def __getitem__(self, index, no_norm=False):
        """Returns (image, label, landmark, mask); image is (T, 3, H, W) in video mode."""
        image_paths = self.data_dict['image'][index]
        label = self.data_dict['label'][index]

        if not isinstance(image_paths, list):
            image_paths = [image_paths]  # frame-level: a single frame

        image_tensors = []
        landmark_tensors = []
        mask_tensors = []
        augmentation_seed = None

        for frame_idx, image_path in enumerate(image_paths):
            image_path = self.resolve_path(image_path)

            # one augmentation seed per clip
            if self.video_level and frame_idx == 0:
                augmentation_seed = random.randint(0, 2**32 - 1)

            mask_path = image_path.replace('frames', 'masks')
            landmark_path = image_path.replace('frames', 'landmarks').replace('.png', '.npy')

            try:
                image = self.load_rgb(image_path)
            except Exception as e:
                # unreadable frame: fall back to the first sample
                print(f"Error loading image at index {index}: {e}")
                return self.__getitem__(0)
            image = np.array(image)

            if self.mode == 'train' and self.config['with_mask']:
                mask = self.load_mask(mask_path)
            else:
                mask = None
            if self.config['with_landmark']:
                try:
                    landmarks = self.load_landmark(landmark_path)
                except Exception:
                    landmarks = None
            else:
                landmarks = None

            if self.mode == 'train' and self.config['use_data_augmentation']:
                image_trans, landmarks_trans, mask_trans = self.data_aug(image, landmarks, mask, augmentation_seed)
            else:
                image_trans, landmarks_trans, mask_trans = deepcopy(image), deepcopy(landmarks), deepcopy(mask)

            if not no_norm:
                image_trans = self.normalize(self.to_tensor(image_trans))
                if self.config['with_landmark'] and landmarks_trans is not None:
                    landmarks_trans = torch.from_numpy(np.asarray(landmarks_trans, dtype=np.float32))
                if self.mode == 'train' and self.config['with_mask']:
                    mask_trans = torch.from_numpy(mask_trans)

            image_tensors.append(image_trans)
            landmark_tensors.append(landmarks_trans)
            mask_tensors.append(mask_trans)

        def _all_present(items):
            return not any(x is None or (isinstance(x, list) and None in x) for x in items)

        if self.video_level:
            image_tensors = torch.stack(image_tensors, dim=0)  # (T, 3, H, W)
            if _all_present(landmark_tensors):
                landmark_tensors = torch.stack(landmark_tensors, dim=0)
            if _all_present(mask_tensors):
                mask_tensors = torch.stack(mask_tensors, dim=0)
        else:
            image_tensors = image_tensors[0]
            if _all_present(landmark_tensors):
                landmark_tensors = landmark_tensors[0]
            if _all_present(mask_tensors):
                mask_tensors = mask_tensors[0]

        return image_tensors, label, landmark_tensors, mask_tensors

    @staticmethod
    def collate_fn(batch):
        images, labels, landmarks, masks = zip(*batch)

        images = torch.stack(images, dim=0)
        labels = torch.LongTensor(labels)

        if not any(x is None or (isinstance(x, list) and None in x) for x in landmarks):
            landmarks = torch.stack(landmarks, dim=0)
        else:
            landmarks = None
        if not any(m is None or (isinstance(m, list) and None in m) for m in masks):
            masks = torch.stack(masks, dim=0)
        else:
            masks = None

        return {'image': images, 'label': labels, 'landmark': landmarks, 'mask': masks}

    def __len__(self):
        assert len(self.image_list) == len(self.label_list), 'Number of images and labels are not equal'
        return len(self.image_list)
