import glob
import torch
from os import path as osp
from torch.utils import data as data

from .utils import read_img_seq, scandir

class VideoRecurrentTestDataset(data.Dataset):
    
    def __init__(self, dataroot_gt, dataroot_lq):
        super(VideoRecurrentTestDataset, self).__init__()
        # self.opt = opt
        # self.cache_data = opt['cache_data']
        self.gt_root, self.lq_root = dataroot_gt, dataroot_lq
        # self.gt_root, self.lq_root = opt['dataroot_gt'], opt['dataroot_lq']
        self.data_info = {'lq_path': [], 'gt_path': [], 'folder': [], 'idx': [], 'border': []}

        self.imgs_lq, self.imgs_gt = {}, {}
        subfolders_lq = sorted(glob.glob(osp.join(self.lq_root, '*')))
        subfolders_gt = sorted(glob.glob(osp.join(self.gt_root, '*')))

        for subfolder_lq, subfolder_gt in zip(subfolders_lq, subfolders_gt):
            # get frame list for lq and gt
            subfolder_name = osp.basename(subfolder_lq)
            img_paths_lq = sorted(list(scandir(subfolder_lq, full_path=True)))
            img_paths_gt = sorted(list(scandir(subfolder_gt, full_path=True)))

            max_idx = len(img_paths_lq)
            assert max_idx == len(img_paths_gt), (f'Different number of images in lq ({max_idx})'
                                                  f' and gt folders ({len(img_paths_gt)})')

            self.data_info['folder'].extend([subfolder_name] * max_idx)

            self.imgs_lq[subfolder_name] = img_paths_lq
            self.imgs_gt[subfolder_name] = img_paths_gt

        # Find unique folder strings
        self.folders = sorted(list(set(self.data_info['folder'])))
        # self.sigma = opt['sigma'] / 255. if 'sigma' in opt else 0 # for non-blind video denoising

    def __getitem__(self, index):
        folder = self.folders[index]

        imgs_lq = read_img_seq(self.imgs_lq[folder])
        imgs_gt = read_img_seq(self.imgs_gt[folder])
        
        # padding

        return {
            'lq': imgs_lq,
            'gt': imgs_gt,
            'folder': folder,
            'lq_path': self.imgs_lq[folder]
        }

    def __len__(self):
        return len(self.folders)