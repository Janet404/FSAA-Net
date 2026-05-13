import os
import time
import math
import glob
import shutil
import importlib
import datetime
import numpy as np
from PIL import Image
from math import log10
import h5py  # [新增]
import random

from functools import partial
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset  # [修改] 导入 Dataset 基类
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tensorboardX import SummaryWriter
from model.FlowInterp import Backwarp
import torch.distributed as dist
import torchvision.utils as vutils

# [兼容性修改] 尝试加载 LPIPS
try:
    from taming.modules.losses.lpips import LPIPS
except ImportError:
    from lpips import LPIPS

import sys

# from utils.dataset import Dataset [删除] 不再使用旧 Dataset
from utils.tools import set_seed, set_device, Progbar, postprocess
from utils.loss import MS_SSIM, AdversarialLoss, Perceptual
import time
import torchvision.transforms as transforms  # [新增]


# =========================================================================
# [新增] HDFDataset: 同时读取 HDF5 (img1,2,3) 和 Step 1 的插值图 (inter_img)
# =========================================================================
class HDFDataset(Dataset):
    def __init__(self, args):
        self.args = args
        self.split = args.split
        self.crop_size = args.image_size  # 256

        # 1. HDF5 路径 (原始数据)
        self.hdf_path = os.path.join(args.file_root, args.file_name)

        # 2. Step 1 插值结果路径
        # 这里的 file_id 取决于文件名，例如 sample_A.hdf -> sample_A
        file_id = os.path.splitext(args.file_name)[0]
        # 路径必须对应 Step 1 "generate_all_results" 的保存位置
        self.interp_root = os.path.join("Prediction", "train", file_id, "get_interpolated_results")

        if not os.path.exists(self.interp_root):
            print(f"警告: 找不到 Step 1 的插值结果目录: {self.interp_root}")
            print("请先运行 Step 1 的 generate_all_results() 生成 png 图片！")

        # 读取数据长度
        with h5py.File(self.hdf_path, 'r') as f:
            self.real_z_dim = f['volumes/raw'].shape[0]

        valid_indices = list(range(self.real_z_dim - 2))
        self.data_indices = []
        if self.split == 'train':
            # 训练集扩充逻辑
            num_traindata = getattr(args, 'num_traindata', 2000)
            repeat_times = num_traindata // len(valid_indices)
            remainder = num_traindata % len(valid_indices)
            self.data_indices = valid_indices * repeat_times + valid_indices[:remainder]
            random.shuffle(self.data_indices)
        else:
            self.data_indices = valid_indices

        # 预处理：归一化到 [-1, 1]，且为 RGB 3通道
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.data_indices)

    def _generate_mask(self):
        # 随机矩形 Mask
        mask = np.zeros([self.crop_size, self.crop_size], dtype=np.float32)
        h_ = random.randint(int(0.65 * self.crop_size), int(0.75 * self.crop_size))
        # 避免除零错误，限制最小宽度
        w_ = int(0.5 * self.crop_size * self.crop_size // max(1, h_))

        c_h, c_w = self.crop_size // 2, self.crop_size // 2

        h_half, w_half = h_ // 2, w_ // 2
        # 边界保护
        h_start = max(0, c_h - h_half)
        h_end = min(self.crop_size, c_h + h_half)
        w_start = max(0, c_w - w_half)
        w_end = min(self.crop_size, c_w + w_half)

        mask[h_start:h_end, w_start:w_end] = 1
        return mask[np.newaxis, :, :]

    def __getitem__(self, index):
        z = self.data_indices[index]

        # 1. 读取原始帧
        with h5py.File(self.hdf_path, 'r') as f:
            img1_raw = f['volumes/raw'][z]
            img2_raw = f['volumes/raw'][z + 1]
            img3_raw = f['volumes/raw'][z + 2]

        # 2. 读取 Step 1 的插值图 (inter_img)
        interp_name = f'slice_{str(z + 1).zfill(3)}_inter.png'
        interp_path = os.path.join(self.interp_root, interp_name)

        if os.path.exists(interp_path):
            img_inter_pil = Image.open(interp_path).convert('RGB')
            img_inter_raw = np.array(img_inter_pil)
        else:
            # 容错：如果找不到图，用 img1 代替
            img_inter_raw = img1_raw

            # 3. 统一转 RGB PIL
        img1_pil = Image.fromarray(img1_raw).convert('RGB')
        img2_pil = Image.fromarray(img2_raw).convert('RGB')
        img3_pil = Image.fromarray(img3_raw).convert('RGB')
        img_inter_pil = Image.fromarray(img_inter_raw).convert('RGB')

        if img_inter_pil.size != img1_pil.size:
            img_inter_pil = img_inter_pil.resize(img1_pil.size, Image.BILINEAR)

        # 4. 随机裁剪 / 填充
        if self.split == 'train':
            W, H = img1_pil.size
            if H >= self.crop_size and W >= self.crop_size:
                top = random.randint(0, H - self.crop_size)
                left = random.randint(0, W - self.crop_size)
                region = (left, top, left + self.crop_size, top + self.crop_size)

                img1_pil = img1_pil.crop(region)
                img2_pil = img2_pil.crop(region)
                img3_pil = img3_pil.crop(region)
                img_inter_pil = img_inter_pil.crop(region)
            else:
                # 简单 Padding 逻辑
                pad_img1 = Image.new('RGB', (self.crop_size, self.crop_size))
                pad_img1.paste(img1_pil, (0, 0))
                img1_pil = pad_img1

                pad_img2 = Image.new('RGB', (self.crop_size, self.crop_size))
                pad_img2.paste(img2_pil, (0, 0))
                img2_pil = pad_img2

                pad_img3 = Image.new('RGB', (self.crop_size, self.crop_size))
                pad_img3.paste(img3_pil, (0, 0))
                img3_pil = pad_img3

                pad_inter = Image.new('RGB', (self.crop_size, self.crop_size))
                pad_inter.paste(img_inter_pil, (0, 0))
                img_inter_pil = pad_inter

            mask = self._generate_mask()
        else:
            # Valid 模式：不裁剪，mask 全 0
            mask = np.zeros((1, img1_pil.height, img1_pil.width), dtype=np.float32)

        # 5. 转 Tensor
        img1 = self.to_tensor_norm(img1_pil)
        img2 = self.to_tensor_norm(img2_pil)
        img3 = self.to_tensor_norm(img3_pil)
        img_inter = self.to_tensor_norm(img_inter_pil)

        if not isinstance(mask, torch.Tensor):
            mask = torch.from_numpy(mask)

        return img1, img2, img3, img_inter, mask, f"slice_{z}"


# =========================================================================
# Trainer Class
# =========================================================================
def disabled_train(self, mode=True):
    return self


class Trainer():

    def __init__(self, args):
        self.args = args
        self.epoch = 0
        self.iteration = 0

        # [修改] 使用 HDFDataset
        print(f"Loading HDF Dataset for Step 2 Fuse: {args.file_name}")
        self.train_dataset = HDFDataset(args)

        worker_init_fn = partial(set_seed, base=args.seed)
        self.train_sampler = None
        if self.args.distributed:
            self.train_sampler = DistributedSampler(self.train_dataset, num_replicas=self.args.world_size,
                                                    rank=self.args.global_rank)

        self.batch_size = self.args.batch_size // self.args.world_size
        print('self.batch_size per GPU is', self.batch_size)

        self.train_loader = DataLoader(self.train_dataset,
                                       batch_size=self.batch_size,
                                       shuffle=(self.train_sampler is None), num_workers=self.args.num_workers,
                                       pin_memory=True, sampler=self.train_sampler, worker_init_fn=worker_init_fn)

        # set up losses and metrics
        self.adversarial_loss = set_device(AdversarialLoss(type='hinge'))
        # [修改] Fuse 输出是 RGB，SSIM channel 设为 3
        self.SSIM = set_device(MS_SSIM())
        self.l1_loss = nn.L1Loss()
        self.dis_writer = None
        self.gen_writer = None
        self.warp = Backwarp()
        self.summary = {}
        if self.args.global_rank == 0 or (not self.args.distributed):
            # 确保目录存在
            if not os.path.exists(os.path.join(self.args.save_dir, 'gen')):
                os.makedirs(os.path.join(self.args.save_dir, 'gen'))
            if not os.path.exists(os.path.join(self.args.save_dir, 'dis')):
                os.makedirs(os.path.join(self.args.save_dir, 'dis'))

            self.gen_writer = SummaryWriter(os.path.join(self.args.save_dir, 'gen'))
            self.dis_writer = SummaryWriter(os.path.join(self.args.save_dir, 'dis'))

        # [关键] 加载 Step 2 训练好的 Flow 模型
        if self.args.load_flow:
            print("[*] Loading Flow Model from Step 2...")
            try:
                flownet = importlib.import_module('model.' + self.args.flow_model_name)
                self.model_flow = set_device(flownet.FlowInterpNet())

                # 确保路径正确
                flow_data = torch.load(self.args.Interp_pre_train,
                                       map_location=lambda storage, loc: set_device(storage))
                self.model_flow.load_state_dict(flow_data['net'])
                self.model_flow.eval()
                print("[*] Flow Model loaded successfully!")
            except Exception as e:
                print(f"[!] Error loading Flow Model: {e}")
                print("请检查 args.flow_model_name 和 args.Interp_pre_train 是否配置正确。")

        net = importlib.import_module('model.' + args.model_name)



        # self.netG = set_device(net.FlowFuseNet())

        # self.netG = set_device(net.InpaintGenerator())
        # self.netG = set_device(net.FusionNet())
        self.netG = set_device(net.FSAANet())
        # self.netG = set_device(net.InpaintGenerator())
        self.netD = set_device(net.Discriminator())

        self.optimG = torch.optim.Adam(self.netG.parameters(), lr=self.args.lr,
                                       betas=(self.args.beta1, self.args.beta2))
        self.optimD = torch.optim.Adam(self.netD.parameters(), lr=self.args.lr,
                                       betas=(self.args.beta1, self.args.beta2))

        self.load()

        if self.args.distributed:
            self.netG = DDP(self.netG, device_ids=[self.args.global_rank], output_device=self.args.global_rank,
                            broadcast_buffers=True, find_unused_parameters=True)
            self.netD = DDP(self.netD, device_ids=[self.args.global_rank], output_device=self.args.global_rank,
                            broadcast_buffers=True, find_unused_parameters=True)

    # process input and calculate loss every training epoch
    def _train_epoch(self):

        progbar = Progbar(len(self.train_dataset), width=20, stateful_metrics=['epoch', 'iter'])

        # [修改] 初始化 MAE 累加器
        total_mae = 0

        self.adjust_learning_rate()
        record_hole_loss = 0
        record_valid_loss = 0
        record_dis_loss = 0
        record_dis_fake_loss = 0
        record_gen_loss = 0
        record_gen_model_loss = 0

        for i, (img1, img2, img3, inter_img, mask, name) in enumerate(self.train_loader):

            self.iteration += 1
            end = time.time()
            img1, img2, img3, inter_img, mask = set_device([img1, img2, img3, inter_img, mask])

            mask_img = img2 * (1 - mask) + mask

            # 1. 使用 Step 2 模型计算光流
            with torch.no_grad():
                pyramid_flow = self.model_flow(inter_img, mask_img, mask)

            # 2. Step 3 模型进行修复 (Fuse)
            # 输入: [前帧, 扭曲后的插值帧, 后帧]
            pred_result = self.netG(torch.cat([img1, self.warp(inter_img, pyramid_flow), img3], 1), mask_img, mask)

            self.add_summary(self.gen_writer, 'lr/gen_lr', self.get_lr(type='G'))
            self.add_summary(self.dis_writer, 'lr/dis_lr', self.get_lr(type='D'))

            comp_img = pred_result * mask + img2 * (1 - mask)
            gen_loss = 0
            dis_loss = 0

            # ---------------------
            # Train Discriminator
            # ---------------------
            dis_real_feat = self.netD(img2)
            dis_fake_feat = self.netD(comp_img.detach())
            dis_real_loss = self.adversarial_loss(dis_real_feat, True, True)
            dis_fake_loss = self.adversarial_loss(dis_fake_feat, False, True)
            dis_loss += (dis_real_loss + dis_fake_loss) / 2

            self.optimD.zero_grad()
            dis_loss.backward()
            self.optimD.step()

            # ---------------------
            # Train Generator
            # ---------------------
            gen_fake_feat = self.netD(comp_img)
            gen_fake_loss = self.adversarial_loss(gen_fake_feat, True, False)
            gen_loss += gen_fake_loss * self.args.adv_weight

            recon_gen_loss = gen_fake_loss * self.args.adv_weight

            # L1 Loss
            recon_hole_loss = self.l1_loss(pred_result * mask, img2 * mask) / (torch.mean(mask) + 1e-8)
            recon_valid_loss = self.l1_loss(pred_result * (1 - mask), img2 * (1 - mask)) / (
                        torch.mean((1 - mask)) + 1e-8)
            gen_loss += 6 * recon_hole_loss + 1 * recon_valid_loss

            record_hole_loss += recon_hole_loss * 6
            record_valid_loss += recon_valid_loss * 1
            record_gen_model_loss += recon_gen_loss
            record_gen_loss += gen_loss
            record_dis_fake_loss += dis_fake_loss
            record_dis_loss += dis_loss

            # generator backward
            self.optimG.zero_grad()
            gen_loss.backward()
            self.optimG.step()

            # [修改] 计算 MAE (L1 Error)
            with torch.no_grad():
                current_mae = torch.mean(torch.abs(pred_result - img2)).item()
                total_mae += current_mae

            avg_mae = total_mae / (i + 1)

            # logs
            speed = img1.size(0) / (time.time() - end) * self.args.world_size

            # [修改] 确保 Log 里的值是 Scalar (Python float)
            def to_scalar(x):
                return x.item() if torch.is_tensor(x) else x

            logs = [
                ("epoch", to_scalar(self.epoch)),
                ("iter", to_scalar(self.iteration)),
                ("lr", to_scalar(self.get_lr())),
                ('mae', avg_mae),  # [修改] 显示计算好的 MAE
                ('samples/s', to_scalar(speed))
            ]

            if self.args.global_rank == 0:
                progbar.add(len(img1) * self.args.world_size, values=logs \
                    if self.args.verbosity else [x for x in logs if not x[0].startswith('l_')])

            # saving and evaluating
            if self.iteration % self.args.save_freq == 0:
                self.save(int(self.iteration // self.args.save_freq))
            if self.iteration > self.args.iterations:
                break

            # save_image
            if self.epoch % int(self.args.img_save_freq) == 0 and self.args.global_rank == 0 and i == 0:
                inpaint_file_name = 'epoch_{}/'.format(str(self.epoch).zfill(5))
                if not os.path.exists(self.args.img_save_dir):
                    os.makedirs(self.args.img_save_dir)
                inpaint_save_path = os.path.join(self.args.img_save_dir, inpaint_file_name)
                if not os.path.exists(inpaint_save_path):
                    os.makedirs(inpaint_save_path)

                # 预览保存
                self.save_img(mask_img, inter_img, self.warp(inter_img, pyramid_flow), img1, img2, img3, pred_result,
                              comp_img, name, inpaint_save_path)

        if self.gen_writer is not None:
            self.add_summary(self.gen_writer, 'loss/record_hole_loss',
                             record_hole_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.gen_writer, 'loss/record_valid_loss',
                             record_valid_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.gen_writer, 'loss/record_gen_loss',
                             record_gen_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.gen_writer, 'loss/record_dis_loss',
                             record_dis_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.gen_writer, 'loss/record_dis_fake_loss',
                             record_dis_fake_loss.item() * self.args.batch_size / len(self.train_dataset))
            self.add_summary(self.gen_writer, 'loss/record_gen_model_loss',
                             record_gen_model_loss.item() * self.args.batch_size / len(self.train_dataset))

    # get current learning rate
    def get_lr(self, type='G'):
        if type == 'G':
            return self.optimG.param_groups[0]['lr']
        return self.optimD.param_groups[0]['lr']

    # learning rate scheduler, step
    def adjust_learning_rate(self):
        decay = 0.1 ** (min(self.iteration, self.args.niter_steady) // self.args.niter)
        new_lr = self.args.lr * decay
        if new_lr != self.get_lr():
            for param_group in self.optimG.param_groups:
                param_group['lr'] = new_lr
            for param_group in self.optimD.param_groups:
                param_group['lr'] = new_lr

    def save_img(self, mask_image, image_inter, image_warp, image1, image2, image3, pred, comp_image, name,
                 save_path_predict):
        num = mask_image.size(0)
        # 只保存 Batch 里的一部分，防止保存太多
        for i in range(num):
            if i % 15 == 0:
                inter_img = postprocess(image_inter)
                inter_img_path = os.path.join(save_path_predict, 'inter_%03d.png' % (i))
                Image.fromarray(inter_img[i]).save(inter_img_path)

                warp_img = postprocess(image_warp)
                warp_img_path = os.path.join(save_path_predict, 'warp_%03d.png' % (i))
                Image.fromarray(warp_img[i]).save(warp_img_path)

                mask_img = postprocess(mask_image)
                # mask 可能是单通道，保存前注意
                save_mask_img = mask_img[i]
                if save_mask_img.shape[-1] == 1:
                    save_mask_img = save_mask_img.squeeze()

                mask_img_path = os.path.join(save_path_predict, 'mask_%03d.png' % (i))
                Image.fromarray(save_mask_img).save(mask_img_path)

                img1 = postprocess(image1)
                img1_path = os.path.join(save_path_predict, 'img1_%03d.png' % (i))
                Image.fromarray(img1[i]).save(img1_path)

                img2 = postprocess(image2)
                img2_path = os.path.join(save_path_predict, 'img2_%03d.png' % (i))
                Image.fromarray(img2[i]).save(img2_path)

                img3 = postprocess(image3)
                img3_path = os.path.join(save_path_predict, 'img3_%03d.png' % (i))
                Image.fromarray(img3[i]).save(img3_path)

                pred_img = postprocess(pred)
                pred_img_path = os.path.join(save_path_predict, 'pred_%03d.png' % (i))
                Image.fromarray(pred_img[i]).save(pred_img_path)

                comp_img = postprocess(comp_image)
                comp_img_path = os.path.join(save_path_predict, 'comp_%03d.png' % (i))
                Image.fromarray(comp_img[i]).save(comp_img_path)

    # load net
    def load(self):
        model_path = self.args.save_dir
        if not os.path.exists(model_path):
            os.makedirs(model_path)

        if os.path.isfile(os.path.join(model_path, 'latest.ckpt')):
            latest_epoch = open(os.path.join(model_path, 'latest.ckpt'), 'r').read().splitlines()[-1]
        else:
            ckpts = [os.path.basename(i).split('.pth')[0] for i in glob.glob(os.path.join(model_path, '*.pth'))]
            ckpts.sort()
            latest_epoch = ckpts[-1] if len(ckpts) > 0 else None
        if latest_epoch is not None:
            gen_path = os.path.join(model_path, 'gen_{}.pth'.format(str(latest_epoch).zfill(5)))
            dis_path = os.path.join(model_path, 'dis_{}.pth'.format(str(latest_epoch).zfill(5)))
            opt_path = os.path.join(model_path, 'opt_{}.pth'.format(str(latest_epoch).zfill(5)))
            if self.args.global_rank == 0:
                print('Loading model from {}...'.format(gen_path))
            data = torch.load(gen_path, map_location=lambda storage, loc: set_device(storage))
            self.netG.load_state_dict(data['netG'])
            data = torch.load(dis_path, map_location=lambda storage, loc: set_device(storage))
            self.netD.load_state_dict(data['netD'])
            data = torch.load(opt_path, map_location=lambda storage, loc: set_device(storage))
            self.optimG.load_state_dict(data['optimG'])
            self.optimD.load_state_dict(data['optimD'])
            self.epoch = data['epoch']
            print('self.epoch is', self.epoch)
            self.iteration = data['iteration']
        else:
            if self.args.global_rank == 0:
                print('Warnning: There is no trained model found. An initialized model will be used.')

    # save parameters every eval_epoch
    def save(self, it):
        if self.args.global_rank == 0:
            gen_path = os.path.join(self.args.save_dir, 'gen_{}.pth'.format(str(it).zfill(5)))
            dis_path = os.path.join(self.args.save_dir, 'dis_{}.pth'.format(str(it).zfill(5)))
            opt_path = os.path.join(self.args.save_dir, 'opt_{}.pth'.format(str(it).zfill(5)))
            print('\nsaving model to {} ...'.format(gen_path))
            if isinstance(self.netG, torch.nn.DataParallel) or isinstance(self.netG, DDP):
                netG = self.netG.module
                netD = self.netD.module
            else:
                netG = self.netG
                netD = self.netD
            torch.save({'netG': netG.state_dict()}, gen_path)
            torch.save({'netD': netD.state_dict()}, dis_path)
            torch.save({'epoch': self.epoch,
                        'iteration': self.iteration,
                        'optimG': self.optimG.state_dict(),
                        'optimD': self.optimD.state_dict()}, opt_path)
            os.system('echo {} > {}'.format(str(it).zfill(5), os.path.join(self.args.save_dir, 'latest.ckpt')))

    def add_summary(self, writer, name, val):
        if name not in self.summary:
            self.summary[name] = 0
        self.summary[name] += val
        if writer is not None and self.epoch % 1 == 0:
            writer.add_scalar(name, self.summary[name], self.epoch)
        self.summary[name] = 0

    def _valid_epoch(self, it):
        if self.config['global_rank'] == 0:
            print('[**] Testing in backend ...')
            # 略...

    def train(self):
        print('start training')
        if self.args.split == 'train':
            while True:
                self.epoch += 1
                start_time = time.time()
                if self.args.distributed:
                    self.train_sampler.set_epoch(self.epoch)
                self._train_epoch()
                print('time is', time.time() - start_time)

                if self.epoch > self.args.epoch:
                    break
            print('\nEnd training....')
        elif self.args.split == 'valid':
            self._test_epoch()