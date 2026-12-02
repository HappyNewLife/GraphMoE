"""
@author: Yanzuo Lu
@author: oliveryanzuolu@gmail.com
"""

import glob
import logging
import math
import os
import random
import PIL
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
# import cv2
logger = logging.getLogger()
import re
import sys
import json

# add BaseTrainDeepFashion
class BaseTrainDeepFashion(Dataset):
    def __init__(self, root_dir, gt_img_size, cond_img_size, min_scale,
                 log_aspect_ratio, pred_ratio, pred_ratio_var, psz):
        super().__init__()
        self.cond_img_size = cond_img_size
        self.log_aspect_ratio = log_aspect_ratio
        self.pred_ratio = pred_ratio
        self.pred_ratio_var = pred_ratio_var
        self.psz = psz

        # DeepFashion_MultiModal
        # root_dir = /home/fu/code/datasets/DeepFashion_All/DeepFashion_MultiModal/
        
        ###############################-generate train_xxx%_img_items.lst-#############################################
        # DeepFashion_10336
        # root_dir = "/home/fu/code/datasets/DeepFashion_All/DeepFashion_10336/"
        
        # # 使用随机种子生成特定比例的训练集
        # train_dir = os.path.join(root_dir, "images")
        
        # # print("self.img_items",train_dir)
        # self.img_items = self.process_dir(train_dir)
        # # print("self.img_items",self.img_items)
        # # 把原始训练数据的1%,5%,20%左右作为训练集
        # # 使用固定种子值确保每次采样的数据一致
        # random.seed(3407)  
        # num_samples = int(len(self.img_items) * 1)
                    
        # print("num_samples",num_samples)

        # sub_img_items = random.sample(self.img_items, num_samples)
        # self.img_items = sub_img_items    

        # lst_file = "/home/fu/code/datasets/DeepFashion_All/DeepFashion_10336/lst/train_100%_img_items.lst"
        # with open(lst_file, "w") as file:
        #     for item in sub_img_items:
        #         file.write(item + "\n")
        # exit()
        ###############################-generate train_xxx%_img_items.lst-#############################################
       
        # 使用lst文件中的数据作为训练数据集
        # lst_file_name = "train_100%_img_items.lst"
        # train_lst_dir = os.path.join(root_dir, "lst", lst_file_name)
        train_lst_dir = "/home/tychen/tychen/zrwang/data/data/DeepFashion_10336/lst/Atrain_100%_img_items.lst"#/home/huang/Desktop/Code/MVHDiff/DeepFashion_10336/lst/Atrain_100%_img_items.lst
        self.img_items = self.process_dir_lst(train_lst_dir)
        
        print("img_items_BaseTrain",len(self.img_items))
        # exit()
        
        # self.smpl_estimate_gt = np.load("/home/fu/code/datasets/DeepFashion_All/DeepFashion_10336/images_cliff_hr48.npz")
        # self.smpl_img_name_list = self.smpl_estimate_gt['imgname']
        # self.smpl_theta = self.smpl_estimate_gt['cam_yaw_angles']
        
        
        self.transform_gt = transforms.Compose([
            transforms.Resize(gt_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])#?
        self.transform_cond = transforms.Compose([
            transforms.Resize(cond_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize(gt_img_size, interpolation=transforms.InterpolationMode.NEAREST),  # 注意：NEAREST 保留标签
            transforms.PILToTensor()  # 得到的是 [1, H, W] 的整数张量，值域仍然是 [0, N]
        ])

        aspect_ratio = cond_img_size[1] / cond_img_size[0]
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(cond_img_size, scale=(min_scale, 1.), ratio=(aspect_ratio*3./4., aspect_ratio*4./3.),
                                         interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ]) if min_scale < 1.0 else transforms.Compose([
            transforms.Resize(cond_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def process_dir(self, root_dir):
        data = []
        img_paths = glob.glob(os.path.join(root_dir, '*.[jp][pn]g'))
        for img_path in img_paths:
            data.append(img_path)
        return data
    
    def process_dir_lst(self, lst_file_path):
        data = []
        with open(lst_file_path, 'r') as file:
            for line in file:
                data.append(line.strip())
        return data

    def get_pred_ratio(self):
        pred_ratio = []
        for prm, prv in zip(self.pred_ratio, self.pred_ratio_var):
            assert prm >= prv
            pr = random.uniform(prm - prv, prm + prv) if prv > 0 else prm
            pred_ratio.append(pr)
        pred_ratio = random.choice(pred_ratio)
        return pred_ratio
    
    def _mask_labels(self, mask):
        label_size = 24 # 24 segm classes
        labels = np.zeros((label_size, mask.shape[0], mask.shape[1]))
        for i in range(label_size):
            labels[i][mask==i] = 1.0
        return labels

    def __len__(self):
        return len(self.img_items)

    def __getitem__(self, index):
        img_path = self.img_items[index]
        # print("img_path", img_path)
        # img_path = "/home/fu/code/DeepFashion_All/DeepFashion_MultiModal/images_12701/MEN-Denim-id_00000089-04_7_additional.jpg"
        img_dir_path, img_filename = os.path.split(img_path)
        
        # print("img_dir_path", img_dir_path)
        
        # DeepFashion-MultiModal
        # segm_dir_path = segm_dir_path.replace('images_12701', 'segm_12701_mm_labels')
        
        # DeepFashion-10336
        # segm_dir_path = img_dir_path.replace('images', 'segm_labels_10336')
        # SHHQ
        segm_dir_path = img_dir_path.replace('images', 'segm')
        
        # print("segm_dir_path:", segm_dir_path)
        # print("img_filename:", img_filename)
        # exit()
        
        ###############################-获取segm-####################################
        segm_base_name = os.path.splitext(os.path.basename(img_filename))[0]  
        segm_contain_labels = glob.glob(os.path.join(segm_dir_path, segm_base_name + "*"))
        #print("segm_contain_labels:", segm_contain_labels)
        segm_path = segm_contain_labels[0]
        # print("segm_path:", segm_path)
        
        #############################-获取segm的labels-##############################
        
        # # 使用正则表达式提取目标labels部分
        # labels_match = re.search(r"segm_(\d+)\.png", segm_path)

        # if labels_match:
        #     segm_labels = labels_match.group(1)
        #     # print(segm_labels)
        # else:
        #     print("###############################-No match labels found!############################")
        #     sys.exit()
        # segm_labels = [int(c) for c in segm_labels]

        # # 将整数列表转换为张量，并进行形状变换和维度操作
        # segm_labels = torch.tensor(segm_labels).view(1, -1)
        # segm_labels = segm_labels.squeeze(0)
        # # print("segm_labels", segm_labels.shape)        
        # # exit()
        #####################################################################################
        
        ###############################-获取img的text-captions-##############################
        img_full_name = img_filename
        
        text_data = np.load("/home/tychen/tychen/zrwang/data/data/DeepFashion_10336/captions_llava_v1.5_7b_withAttributes.npz")#/home/huang/Desktop/Code/MVHDiff/DeepFashion_10336/captions_llava_v1.5_7b.npz
        all_filenames = text_data['filenames']
        all_text_caption = text_data['descriptions']
        
        
        if img_full_name in all_filenames:
            index_text = np.where(all_filenames == img_full_name)[0][0]
            text_caption = all_text_caption[index_text]
            # 说明：text_caption是一个字符串，包含两个部分，第一个部分是view的描述，第二个部分是appearance的描述
            # view_text_caption = text_caption.split(".")[0] + '.'
            appearance_text_caption = text_caption.split(".")[1] + '.'
            #TODO:现在还有第三部分，加入了关于是否具备Bag的描述
            Bag_text_caption = text_caption.split(".")[2] + '.'
            # print(f"The bag caption for {img_full_name} is:{Bag_text_caption}")
            combined_text_caption = appearance_text_caption + " " + Bag_text_caption
            # print(f"The text caption for {img_full_name} is:{text_caption}")
        else:
            print(f"{img_full_name} not found in imgname list.")
        
        # with open("/home/fu/code/datasets/DeepFashion_All/DeepFashion_10336/captions_llava_v1.5_7b.json") as file:
        #     data = json.load(file)        
        #     all_text_caption = data[img_full_name]
        #     view_text_caption = all_text_caption.split(".")[0] + '.'              
        #     # print("view_text_caption:",view_text_caption)
        #     appearance_text_caption = all_text_caption.split(".")[1] + '.'               
        #     # print("appearance_text_caption:",appearance_text_caption)
        #     # exit()
            
        ####################################################################################
        
        ###############################-获取img的mesh-######################################
        # MEN-Denim-id_00000080-01_7_additional_front_view.png
        # MEN-Denim-id_00000080-01_7_additional_side_view.png
        # MEN-Denim-id_00000080-01_7_additional_back_view.png
        
        # mesh_dir_path = img_dir_path.replace('images', 'mesh')
        # # print("img_filename:", img_filename)
        # # print("mesh_dir_path:", mesh_dir_path)
        # mesh_base_name = os.path.splitext(os.path.basename(img_filename))[0]  
        # mesh_front_path = os.path.join(mesh_dir_path, mesh_base_name + "_front_view.png")
        # mesh_side_path = os.path.join(mesh_dir_path, mesh_base_name + "_side_view.png")
        # mesh_back_path = os.path.join(mesh_dir_path, mesh_base_name + "_back_view.png")
    
        # mesh_path = mesh_all
        # print("mesh_path:", mesh_front_path)  # mesh_side_path
        # exit()
        # mesh_path = os.path.join(mesh_dir_path, img_filename)

        
        
        # smpl_estimate_gt = np.load("DeepFashion_10336/theta_to_view_text.npz")#/home/huang/Desktop/Code/MVHDiff/DeepFashion_10336/theta_to_view_text.npz
        # smpl_img_name_list = smpl_estimate_gt['imgname']
        # # print(smpl_img_name_list[1])
        # smpl_theta_to_view_text = smpl_estimate_gt['view_info']
        # # print(smpl_theta_to_view_text[1])
        # smpl_theta_to_view_text_src = None
        ###############################-根据theta获取对应的视角信息-######################################
        # print(f"smpl_img_name_list type: {type(smpl_img_name_list)}")
        # print(f"First few entries in smpl_img_name_list: {smpl_img_name_list[:5]}")
        # print(f"img_path type: {type(img_path)}")
        # print(f"img_path value: {img_path}")

        # 提取 img_path 中的文件名
        img_name = os.path.basename(img_path)

        # # 查找目标文件名的下标
        # if img_name in smpl_img_name_list:
        #     index = np.where(smpl_img_name_list == img_name)[0][0]
        #     # print(f"The index for {img_path} is:{index}")
        #     smpl_theta_to_view_text_src = smpl_theta_to_view_text[index]
        #     # print(f"The yaw angle for {img_path} is:{smpl_theta_to_view_text_src}")
        # else:
        #     print(f"{img_full_name} not found in imgname list.")
            
        # exit()

        with open(img_path, 'rb') as f:
            img_from = Image.open(f).convert('RGB')
            # print(img_from)
        with open(segm_path, 'rb') as f:
            segm_from = Image.open(f).convert('RGB')
            # print(segm_from)
            
        # with open(mesh_front_path, 'rb') as f:
        #     mesh_front_from = Image.open(f).convert('RGB')
            
        img_src = self.transform_gt(img_from)
        # print(img_src)
        img_cond = self.transform(img_from)
        
        segm_src = self.transform_gt(segm_from)
        # segm_src = self.transform_mask(segm_from).squeeze(0).long()  # [H, W]，每个像素是一个整数标签
        # # 添加 batch 维
        # segm_src = segm_src.unsqueeze(0)  # [1, H, W]
        # print(segm_src)
        # segm_cond = self.transform(segm_from)

        # mesh_front_src = self.transform_gt(mesh_front_from)
        # mesh_front_cond = self.transform(mesh_front_from)

        mask = None
        if len(self.pred_ratio) > 0:
            H, W = self.cond_img_size[0] // self.psz, self.cond_img_size[1] // self.psz
            high = self.get_pred_ratio() * H * W

            # following BEiT (https://arxiv.org/abs/2106.08254), see at
            # https://github.com/microsoft/unilm/blob/b94ec76c36f02fb2b0bf0dcb0b8554a2185173cd/beit/masking_generator.py#L55
            mask = np.zeros((H, W), dtype=bool)
            mask_count = 0
            while mask_count < high:
                max_mask_patches = high - mask_count

                delta = 0
                for attempt in range(10):
                    low = (min(H, W) // 3) ** 2
                    target_area = random.uniform(low, max_mask_patches)
                    aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
                    h = int(round(math.sqrt(target_area * aspect_ratio)))
                    w = int(round(math.sqrt(target_area / aspect_ratio)))
                    if w < W and h < H:
                        top = random.randint(0, H - h)
                        left = random.randint(0, W - w)

                        num_masked = mask[top: top + h, left: left + w].sum()
                        if 0 < h * w - num_masked <= max_mask_patches:
                            for i in range(top, top + h):
                                for j in range(left, left + w):
                                    if mask[i, j] == 0:
                                        mask[i, j] = 1
                                        delta += 1

                    if delta > 0:
                        break

                if delta == 0:
                    break
                else:
                    mask_count += delta
        # 在截取LLMfeature时屏蔽掉            
        llm_feature_path = os.path.join(
            "/home/tychen/tychen/zrwang/data/data/DeepFashion_10336/llm_features",
            img_filename.replace(".png", ".npy")  # 确保扩展名匹配
        )
        try:
            llm_feature_npy = np.load(llm_feature_path)
            # llmfeature = llm_feature_npy
            llmfeature = torch.from_numpy(llm_feature_npy).float()  # 转为 torch.Tensor
            # if "feature" in llm_feature_npz:
            #     llmfeature = llm_feature_npz["feature"]
            # else:
            #     raise KeyError(f"'feature' key not found in {llm_feature_path}")
        except Exception as e:
            print(f"Error loading llm feature for {img_filename}: {e}")
            llmfeature = np.zeros((1, 1))  # 或者 raise 错误，或返回空特征

        return_dict = {
            "img_src": img_src,
            "img_cond": img_cond,
            "segm_src": segm_src,
            # "segm_cond": segm_cond,
            # "segm_labels": segm_labels,
            # "mesh_front_src": mesh_front_src,
            # "view_text_caption":view_text_caption,
            "appearance_text_caption":combined_text_caption,# appearance_text_caption,#现在是appearance_text_caption+Bag_text_caption #appearance_text_caption,
            # "bag_text_caption":Bag_text_caption,
            "img_filename":img_filename,
            # "smpl_theta_to_view_text":smpl_theta_to_view_text_src,
            "llmfeature": llmfeature,
        }
        if mask is not None:
            return_dict["mask"] = mask
        return return_dict
    
    def get_random_indices(self, num_samples):
        # 获取随机选择的索引列表
        num_samples = min(num_samples, len(self))
        indices = list(range(len(self)))
        selected_indices = random.sample(indices, num_samples)
        return selected_indices

# add 

class BaseTestDeepFashion(Dataset):
    def __init__(self, root_dir, gt_img_size, cond_img_size, test_img_size):
        super().__init__()
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu')
        # root_dir = /home/fu/code/DeepFashion
        
        # # 使用随机种子生成特定比例的测试集
        # test_dir = os.path.join(root_dir, "images")
        # self.img_items = self.process_dir(test_dir)

        # # TODO
        # # 需要把原始训练数据的10%左右作为验证集
        # # 使用固定种子值确保每次采样的数据一致
        # random.seed(20)  
        # num_samples = int(len(self.img_items) * 1)
        # sub_img_items = random.sample(self.img_items, num_samples)
        
        # lst_file = "/home/fu/code/DeepFashion/lst/test_100%_img_items.lst"
        # with open(lst_file, "w") as file:
        #     for item in sub_img_items:
        #         file.write(item + "\n")
        # self.img_items = sub_img_items
        # exit()
        
        
        # 使用lst文件中的数据作为验证数据集
        lst_file_name = "test_100%_img_items.lst"
        test_lst_dir = os.path.join(root_dir, "lst", lst_file_name)
        
        self.img_items = self.process_dir_lst(test_lst_dir)
        
        print("img_items_BaseTest",len(self.img_items))
        # exit()

        self.transform_gt = transforms.Compose([
            transforms.Resize(gt_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.transform_cond = transforms.Compose([
            transforms.Resize(cond_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        self.transform_test = transforms.Compose([
            transforms.Resize(test_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor()
        ])

    def process_dir(self, root_dir):
        data = []
        img_paths = glob.glob(os.path.join(root_dir, '*.[jp][pn]g'))
        for img_path in img_paths:
            data.append(img_path)
        return data
    
    def process_dir_lst(self, lst_file_path):
        data = []
        with open(lst_file_path, 'r') as file:
            for line in file:
                data.append(line.strip())
        return data
    
    def __len__(self):
        return len(self.img_items)

    def __getitem__(self, index):
        img_path_from = self.img_items[index]
        # baseline from = to
        img_path_to = img_path_from
        with open(img_path_from, 'rb') as f:
            img_from = Image.open(f).convert('RGB')
        with open(img_path_to, 'rb') as f:
            img_to = Image.open(f).convert('RGB')
            
        img_src = self.transform_gt(img_from) # for visualization
        img_tgt = self.transform_gt(img_to) # for visualization
        img_gt = self.transform_test(img_to) # for metrics, 3x256x176
        img_cond_from = self.transform_cond(img_from).to(self.device)
        img_cond_from = img_cond_from.to(dtype=torch.float16)
        # 将数据规范化到 [-1, 1] 范围内
        img_cond_from = img_cond_from * 2.0 - 1.0
        # img_cond_from.to(self.device)
        return {
            "img_src": img_src,
            "img_tgt": img_tgt,
            "img_gt": img_gt,
            "img_cond_from": img_cond_from,
            "img_name": img_path_from.split("/")[-1],
        }
# add BaseFidRealDeepFashion

class BaseFidRealDeepFashion(Dataset):
    def __init__(self, root_dir, test_img_size):
        super().__init__()
        # root_dir = /home/fu/code/DeepFashion
        train_dir = os.path.join(root_dir, "images")
        self.img_items = self.process_dir(train_dir)
        print("img_items_BaseFidReal",len(self.img_items))
        # exit()
        PIL.Image.init()
        self.resolution = test_img_size
        self.transform_test = transforms.Compose([
            transforms.Resize(test_img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
        ])
    def process_dir(self, root_dir):
        data = []
        img_paths = glob.glob(os.path.join(root_dir, '**.[jp][pn]g'))
        for img_path in img_paths:
            data.append(img_path)
        return data

    def __len__(self):
        return len(self.img_items)

    def __getitem__(self, index):
        img_path = self.img_items[index]
        with open(img_path, 'rb') as f:
            img = PIL.Image.open(f)
            img = img.resize((self.resolution[0],self.resolution[1]),PIL.Image.LANCZOS)
            img = np.array(img)
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img)
        return img
    

