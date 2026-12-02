# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for DiT.
"""
# import os

# # 必须在导入 torch 之前设置！
# os.environ["NCCL_TIMEOUT"] = "3600"  # 秒
# os.environ["NCCL_BLOCKING_WAIT"] = "1"
# os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

from torchvision.transforms import ToPILImage
import torch
import torch.nn.functional as F
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms, utils
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
import random
from accelerate import Accelerator
from accelerate.state import DistributedType
from accelerate import DeepSpeedPlugin

from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL

from torch.utils.data import Dataset
from datasets import BaseTrainDeepFashion

from torchvision.utils import save_image
from transformers import T5Tokenizer, T5ForConditionalGeneration, T5EncoderModel
from torch import nn

# 看core dump报错的时候，可以用这个to print error
import faulthandler
faulthandler.enable()

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def init_distributed_mode():
    local_rank = int(os.environ['LOCAL_RANK'])  
    world_size = int(os.environ['WORLD_SIZE'])  
    rank = int(os.environ['RANK'])  
    
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(local_rank)

def create_logger(logging_dir):
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger

def center_crop_arr(pil_image, image_size):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])

#################################################################################
#                                  Training Loop                                #
#################################################################################
    
def main(args):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    init_distributed_mode()
    if dist.is_initialized():
        print("world_size:", dist.get_world_size())
        
    ds_plugin = DeepSpeedPlugin(hf_ds_config="dsconfig.json")
    accelerator = Accelerator(deepspeed_plugin=ds_plugin)
    device = accelerator.device

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    )
    
    diffusion = create_diffusion(timestep_respacing="")
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)

    # load T5 model
    T5_tokenizer = T5Tokenizer.from_pretrained("/home/tychen/tychen/zrwang/code_needed/FinalDiT/model/T5" ,legacy=False)
    T5_model = T5EncoderModel.from_pretrained("/home/tychen/tychen/zrwang/code_needed/FinalDiT/model/T5",output_attentions=True,output_scores=True).to(device)
    
    output_dir = "/home/tychen/tychen/zrwang/code_needed/FinalDiT/036SHHQ"
    output_text_dir = "/home/tychen/tychen/zrwang/code_needed/FinalDiT/036SHHQ_text"

    # 只在主进程创建文件夹，防止多进程冲突
    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_text_dir, exist_ok=True)
        
    if args.ckpt_path:
        # Load weights on all processes to ensure consistency
        checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
        model = accelerator.unwrap_model(model)
        model.load_state_dict(checkpoint['model'])
        if accelerator.is_main_process:
            print("Checkpoint loaded.")
        
    # Setup data:
    dataset = BaseTrainDeepFashion(
        root_dir=args.dataset_root_dir,
        cond_img_size=[args.image_size, args.image_size],
        gt_img_size= [args.image_size, args.image_size],
        min_scale= 1.0,
        log_aspect_ratio=[0.3, 1/0.3],
        pred_ratio=[],
        pred_ratio_var=[],
        psz=8
    )

    train_loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size),
        shuffle=True,  # 训练用 loader 保持打乱
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # 新增专门用于顺序采样的 eval_loader
    eval_loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size),
        shuffle=False, # 关闭打乱，确保按顺序遍历不重复
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False # 保证最后不足一个 batch 的数据也能被处理
    )

    model.eval() 
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.distributed.barrier(device_ids=[local_rank])
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Rank {dist.get_rank()} has {num_params} parameters.")
    print(f"After barrier, Rank {dist.get_rank()} proceeds", flush=True)
    
    # 重点：将 eval_loader 传入 prepare，Accelerate 会自动将数据集切分给各张 GPU
    model, opt, train_loader, eval_loader = accelerator.prepare(model, opt, train_loader, eval_loader)
    
    for epoch in range(args.epochs):
        accelerator.wait_for_everyone()
        
        # 移除 main_process 限制，让所有显卡一起进入评估和采样循环
        model.eval()
        sample_diffusion = create_diffusion(str(args.num_log_sampling_steps))
        
        with torch.no_grad():
            # 遍历 eval_loader，天然支持多卡分布式并行且不重复
            for batch_idx, batch in enumerate(eval_loader):
                
                # 获取当前 batch 的实际大小 (适配最后无法被 batch_size 整除的剩余数据)
                imgfilename_batch = batch['img_filename']
                n = len(imgfilename_batch)
                
                # 1) 构造噪声
                z = torch.randn(n, 4, latent_size, latent_size, device=device)
                z = torch.cat([z, z], 0) # CFG: x2
                
                # 2) 处理文本和特征
                appearance_text_captions_batch = batch['appearance_text_caption']
                # Python List CFG 翻倍拼接
                appearance_text_src = list(appearance_text_captions_batch) * 2
                
                # Tensor CFG 翻倍拼接 (在 batch 维度)
                seg_src = batch['segm_src'].to(device)
                seg_src = torch.cat([seg_src, seg_src], dim=0)
                
                llmfeature = batch['llmfeature'].to(device)
                llmfeature = torch.cat([llmfeature, llmfeature], dim=0)

                # 3) 经过 VAE 与 T5 编码
                seg_src_latent = vae.encode(seg_src).latent_dist.sample().mul_(0.18215)                    
                
                appearance_text_tokens = T5_tokenizer(appearance_text_src, return_tensors='pt', padding=True, truncation=True).to(device)
                appearance_text_out = T5_model(**appearance_text_tokens)
                appearance_text_src_latent = appearance_text_out.last_hidden_state
                
                # 4) 组合参数开始去噪采样
                sample_model_kwargs = dict(
                    y=None,
                    cfg_scale=args.cfg_scale, 
                    text_appear_feat=appearance_text_src_latent,
                    segmfeature=seg_src_latent,
                    prefeature=llmfeature
                )
                
                samples = sample_diffusion.p_sample_loop(
                    model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=sample_model_kwargs, progress=True, device=device
                )
                
                samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
                samples = vae.decode(samples / 0.18215).sample
                    
                sampling_imgs = samples
                sampling_imgs = F.interpolate(sampling_imgs, tuple([args.image_size, args.image_size // 2]), mode="bicubic", antialias=True)
                
                # 5) 每张卡各自独立保存自己分配到的图片，因为原文件名独立，所以不会有写入冲突
                for i in range(sampling_imgs.size(0)):
                    sampling_img_i = sampling_imgs[i]
                    sampling_img_i = (sampling_img_i * 127.5 + 128).clamp(0, 255).to(torch.uint8)

                    to_pil = ToPILImage()
                    pil_image = to_pil(sampling_img_i.cpu())
                    
                    original_filename = imgfilename_batch[i]
                    base_name = os.path.splitext(os.path.basename(original_filename))[0]
                    
                    # 保存图片 (原图命名)
                    save_path = os.path.join(output_dir, f"{base_name}.png")
                    pil_image.save(save_path)
                    
                    # 保存文本
                    text_to_save = appearance_text_captions_batch[i]
                    text_save_path = os.path.join(output_text_dir, f"{base_name}.txt")
                    with open(text_save_path, 'w', encoding='utf-8') as f:
                        f.write(text_to_save)
                        
        accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[128, 256, 512], default=256) 
    parser.add_argument("--num-classes", type=int, default=100) 
    parser.add_argument("--epochs", type=int, default= 120)
    parser.add_argument("--global-batch-size", type=int, default = 5) 
    parser.add_argument("--global-seed", type=int  , default=3407)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  
    parser.add_argument("--num-workers", type=int, default= 9) 
    parser.add_argument("--log-every", type=int, default=2) 
    parser.add_argument("--ckpt-every", type=int, default=50) 
    parser.add_argument("--cfg-scale", type=float, default=3.0) 
    parser.add_argument("--num-sampling-steps", type=int, default=50)
    parser.add_argument("--num-log-sampling-steps", type=int, default=50)
    parser.add_argument("--ckpt-path", type=str, default= "/home/tychen/tychen/zrwang/code_needed/FinalDiT/results/036-DiT-XL-2-images-GraphMoE&T+Struct-SHHQ256-256-batch12/checkpoints/epoch_1600.pt")  
    parser.add_argument("--accumulation-steps", type=int, default=8)  
    parser.add_argument("--eval-sample-nums", type=int, default = 4)  
    parser.add_argument("--sub-test-name", type=str, default="035")  
    parser.add_argument("--dataset-root-dir", type=str, default="/home/tychen/tychen/zrwang/data/data/SHHQ/images")  
    args = parser.parse_args()
    main(args)