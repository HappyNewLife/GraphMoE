# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for DiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch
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

from models import DiT_models
from diffusion import create_diffusion
from diffusers.models import AutoencoderKL

from torch.utils.data import Dataset
from datasets import BaseTrainDeepFashion

from torchvision.utils import save_image
from transformers import T5Tokenizer, T5ForConditionalGeneration
from torch import nn
from transformers import T5Tokenizer, T5EncoderModel
# import clip
from accelerate.state import DistributedType
from accelerate import DeepSpeedPlugin
import wandb

#看core dump报错的时候，可以用这个to print error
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
    model_params = OrderedDict(model.named_parameters())# sometimes willl give out coredumped error.i don't know why.it happened after a computer cursh of 2025/3/21

    for name, param in model_params.items():
        # name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def init_distributed_mode():
    # 设置环境变量
    local_rank = int(os.environ['LOCAL_RANK'])  # 通过环境变量获取当前进程的local_rank
    world_size = int(os.environ['WORLD_SIZE'])  # 获取总进程数（即总的GPU数量）
    rank = int(os.environ['RANK'])  # 获取当前进程的全局rank（在所有进程中的唯一编号）
    
    # 初始化进程组
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    # 设置当前进程的GPU
    torch.cuda.set_device(local_rank)

def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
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
    """
    Trains a new DiT model.
    """
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # os.environ['MASTER_PORT'] = '29600'
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    init_distributed_mode()
    if dist.is_initialized():
        print("world_size:", dist.get_world_size())
    # Setup accelerator:
    # accelerator = Accelerator()
    # device = accelerator.device
    # 初始化 DeepSpeed 插件，并传入 Accelerate
    from accelerate import DeepSpeedPlugin, Accelerator
    ds_plugin = DeepSpeedPlugin(hf_ds_config="dsconfig.json")
    accelerator = Accelerator(deepspeed_plugin=ds_plugin)
    device = accelerator.device
    
    # Setup an experiment folder:
    if accelerator.is_main_process:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.model.replace("/", "-")  # e.g., DiT-XL/2 --> DiT-XL-2 (for naming folders)
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}-{args.dataset_root_dir.split('/')[-1]}-{args.sub_test_name}-{args.image_size}-batch{args.global_batch_size}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        os.environ['WANDB_API_KEY'] = 'cb04696ab62fb808e41e9a10a11ff6e3c714dd1c'
        wandb_dir = f"{experiment_dir}/LLMfused_param"  # Stores saved model checkpoints
        os.makedirs(wandb_dir, exist_ok=True)
        # 初始化 W&B，设置合法的项目名称和日志目录
        wandb.init(project="LLMfused_param", dir=wandb_dir)#,mode="offline")
        
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

    # Create model:
    assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    )
   # model.to(device=device)
    # Note that parameter initialization is done within the DiT constructor
   # ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
   # requires_grad(ema, False)
    
    diffusion = create_diffusion(timestep_respacing="")  # default: 1000 steps, linear noise schedule
    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    # vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}")
    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.06)

    # load T5 model
    T5_tokenizer = T5Tokenizer.from_pretrained("/home/tychen/tychen/zrwang/code_needed/FinalDiT/model/T5" ,legacy=False)
    T5_model = T5EncoderModel.from_pretrained("/home/tychen/tychen/zrwang/code_needed/FinalDiT/model/T5",output_attentions=True,output_scores=True)

    # T5_tokenizer = T5Tokenizer.from_pretrained("google-t5/t5-small",legacy=False)
    # T5_model = T5EncoderModel.from_pretrained("google-t5/t5-small",output_attentions=True,output_scores=True)
    
    
    # load CLIP model
    # clip_model, preprocess = clip.load("ViT-L/14@336px", device=device)
    # clip_model.to(device)
    

    # Load checkpoint if available
    # if args.ckpt_path:
    #     checkpoint = torch.load(args.ckpt_path, map_location=device)
    #     model.load_state_dict(checkpoint['model'])
    #    # ema.load_state_dict(checkpoint['ema'])
    #     opt.load_state_dict(checkpoint['opt'])
    if accelerator.is_main_process:
        if args.ckpt_path:
            checkpoint = torch.load(args.ckpt_path, map_location="cpu",weights_only=False)
            model = accelerator.unwrap_model(model)
            model.load_state_dict(checkpoint['model'])
            # opt.load_state_dict(checkpoint['opt'])# 可以去掉
            # accelerator + deepspeed
            # print(f"Loading checkpoint from {args.ckpt_path} …")
            # accelerator.load_state(args.ckpt_path)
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
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    if accelerator.is_main_process:
        logger.info(f"Dataset contains {len(dataset):,} images ({args.dataset_root_dir})")

    # Prepare models for training:
   # update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
   # ema.eval()  # EMA model should always be in eval mode
   
    # num_params = sum(p.numel() for p in model.parameters())
    # print(f"Rank {dist.get_rank()} has {num_params} parameters.")
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.distributed.barrier(device_ids=[local_rank])
    #torch.distributed.barrier() 
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Rank {dist.get_rank()} has {num_params} parameters.")
    print(f"After barrier, Rank {dist.get_rank()} proceeds", flush=True)
    model, opt, train_loader = accelerator.prepare(model, opt, train_loader)
    # num_params = sum(p.numel() for p in model.parameters())
    # print(f"Rank {dist.get_rank()} has {num_params} parameters.")

    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    align_loss = 0
    start_time = time()
    
    # if accelerator.is_main_process:
    #     wandb.watch(model, log="all", log_freq=100)   # 自动记录模型参数及梯度
    
    if accelerator.is_main_process:
        logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
        for i, batch in enumerate(train_loader):
            
            img_src = batch['img_src'].to(device)
            seg_src = batch['segm_src'].to(device)
            with torch.no_grad():
                # Map input images to latent space + normalize latents:
                img_src_latent = vae.encode(img_src).latent_dist.sample().mul_(0.18215)
                seg_src_latent = vae.encode(seg_src).latent_dist.sample().mul_(0.18215)
            t = torch.randint(0, diffusion.num_timesteps, (img_src_latent.shape[0],), device=device)
            #解放appearance_text_caption，输入给T5，得到appear_outputs，再输入给model！！！！！！！！！！！！！！！！！！！！！！！
            llmfeature = batch['llmfeature'].to(device)
            # TODO
            #######################################-添加3D先验条件-#######################################
            
            appearance_text_caption = batch['appearance_text_caption']
            # bag_text_caption = batch['bag_text_caption']
            # print("appearance_text_caption",appearance_text_caption)    
           # view_text_caption = batch['view_text_caption']
            # print("view_text_caption0",view_text_caption)
           # smpl_theta_to_view_text = batch['smpl_theta_to_view_text']
            # print("smpl_theta_to_view_text", smpl_theta_to_view_text)
            
           # assert len(view_text_caption) == len(smpl_theta_to_view_text)
           # view_text_caption = [orig + npz for orig, npz in zip(view_text_caption, smpl_theta_to_view_text)]
        
            # print("view_text_caption1", view_text_caption)
            # exit()
            
            
            # ###########################-get text feature by T5-###################################
            with torch.no_grad():
                appear_inputs = T5_tokenizer(appearance_text_caption, return_tensors='pt', padding=True, truncation=True)
                appear_outputs = T5_model(**appear_inputs)

                # bag_inputs = T5_tokenizer(bag_text_caption, return_tensors='pt', padding=True, truncation=True)
                # bag_outputs = T5_model(**bag_inputs)
                
           #     view_inputs = T5_tokenizer(view_text_caption, return_tensors='pt', padding=True, truncation=True, max_length=65) #
           #     view_outputs = T5_model(**view_inputs)
                
            # 提取最后一层的隐藏状态
            appear_last_hidden_states = appear_outputs.last_hidden_state
            appear_sentence_vectors = appear_last_hidden_states

            # bag_last_hidden_states = bag_outputs.last_hidden_state
            # bag_sentence_vectors = bag_last_hidden_states
            
            # 获取注意力掩码，并扩展维度以便进行广播计算
            # 形状变为: [批量大小, 序列长度, 1]
            attention_mask = appear_inputs['attention_mask'].to(device)#.unsqueeze(-1).expand(appear_last_hidden_states.shape)


           # view_last_hidden_states = view_outputs.last_hidden_state
           # view_sentence_vectors = view_last_hidden_states
            
            appearance_features = appear_sentence_vectors.to(device)
            # bag_features = bag_sentence_vectors.to(device)
           # view_features = view_sentence_vectors.to(device)
    
            # print('appear_sentence',appearance_features.shape)
            # print('view_sentence',view_features.shape)
            # exit() 
            # ###########################-get text feature by CLIP-###################################
            # with torch.no_grad():
            #     appearance_text = clip.tokenize(appearance_text_caption).to(device)
            #     appearance_features = clip_model.encode_text(appearance_text)
            # appearance_features = appearance_features / appearance_features.norm(dim=-1, keepdim=True)
            # print('appearance_features',appearance_features.shape)
            # exit()
            
            ##################################-get mesh feature-#########################################
           # mesh_front_src = batch['mesh_front_src'].to(device)
           # with torch.no_grad():
           #     mesh_src_latent = vae.encode(mesh_front_src).latent_dist.sample().mul_(0.18215)
            # utils.save_image(mesh_src_latent,'./debug_img/origin_mesh_src_latent_512.png',normalize=True,value_range=(-1, 1))
            # print('mesh_src_latent',mesh_src_latent.shape)
            # exit()
            model_kwargs = dict(y=None, text_appear_feat=appearance_features,segmfeature = seg_src_latent,prefeature = llmfeature,attention_mask=attention_mask)# ,bag_feat = bag_features)
            #model_kwargs = dict(y=None, text_appear_feat=appearance_features)#x_start=img_src_latent, 
            # model_kwargs = dict(x_start=img_src_latent, y=None, mesh_src=mesh_src_latent, 
            # text_view_feat=view_features, text_appear_feat=appearance_features, 
            # debug_iters=train_steps, text_view=view_text_caption, text_appear=appearance_text_caption)
           # print(f"img_src_latent.shape: {img_src_latent.shape}, appearance_features.shape: {appearance_features.shape}")
            
            loss_dict = diffusion.training_losses(model, img_src_latent, t, model_kwargs, debug_iters=epoch)
            
            #采样那么几次，和原图一起输入给Award模型，得到惩罚值，再加到loss上！！！！！！！！！！！！！！！！！！
            # origin
            loss = loss_dict["loss"].mean()
            opt.zero_grad()
            # loss.backward()
            model.backward(loss)    # 使用 DeepSpeed 的 backward，而非 loss.backward()
            model.step()            # 自动处理梯度归零和参数更新
            opt.step()
           # update_ema(ema, model)


            # # gradient accumulation
            
            # loss = loss_dict["loss"] / args.accumulation_steps
            # loss.backward()
            
            # if ((i + 1) % args.accumulation_steps == 0) or ((i + 1) == len(train_loader)):
            #     opt.step()
            #     opt.zero_grad()
            #     update_ema(ema, model)


            # Log loss values:
            running_loss += loss.item()
            align_loss += loss_dict["align_loss"].mean().item()
            log_steps += 1
            train_steps += 1
        if epoch % args.log_every == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                # 访问 DeepSpeed 模型的原始 nn.Module
                real_model = model.module if hasattr(model, 'module') else model
                # 收集每个 DiTBlock 的 alpha/beta 标量
                gate_moe = [block.gate_moe.detach().item() for block in real_model.blocks]
                gate_llm = [block.gate_llm.detach().item() for block in real_model.blocks]
                # 转成 tensor 方便计算均值和标准差
                alphas_tensor = torch.tensor(gate_moe, device="cpu")
                betas_tensor = torch.tensor(gate_llm, device="cpu")
                # 计算均值并记录
                wandb.log({
                    "fusion_moe_mean": alphas_tensor.mean().item(),
                    "fusion_llm_mean": betas_tensor.mean().item(),
                }, step=epoch)
                logger.info(f"(epoch={epoch:04d} (step={train_steps:07d}) MoeGate: {alphas_tensor.mean().item():.7f}, LLMGate:{betas_tensor.mean().item():.7f}")

                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                avg_align_loss = torch.tensor(align_loss / log_steps, device=device)
                # add
                avg_loss = avg_loss.item() / accelerator.num_processes
                avg_align_loss = avg_align_loss.item() / accelerator.num_processes
                if accelerator.is_main_process:
                    logger.info(f"(epoch={epoch:04d} (step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Align_Loss:{avg_align_loss:.4f},Train Steps/Sec: {steps_per_sec:.2f}")
                # Reset monitoring variables:
                running_loss = 0
                align_loss = 0
                log_steps = 0
                start_time = time()
                
                
                ###############################-sampling-#######################################
                # ema.eval()  # EMA model should always be in eval mode
                model.eval()
                sample_diffusion = create_diffusion(str(args.num_log_sampling_steps))
                
                with torch.no_grad():
                    # Create sampling noise:
                    
                    samples_all = torch.Tensor(0, 3, args.image_size, args.image_size)
                    
                    # mesh_front_src_all = torch.Tensor(0, 3, args.image_size, args.image_size)
                    # mesh_vs_samples = torch.empty((64, 3, args.image_size, args.image_size))
                    
                    # img_src_all = torch.Tensor(0, 3, args.image_size, args.image_size)
                    # img_src_vs_samples = torch.empty((64, 3, args.image_size, args.image_size))
                    
                    
                    sample_nums = args.eval_sample_nums
                    for _ in range(sample_nums):
                        n = 32 // sample_nums # default 2 ---- 32
                        z = torch.randn(n, 4, latent_size, latent_size, device=device)
                        z = torch.cat([z, z], 0)
                        
                        # 2) random text embedding from datasets
                        selected_indices = dataset.get_random_indices(n)
                        selected_indices = selected_indices + selected_indices
                        # print("selected_indices:", selected_indices)
                        selected_samples = [dataset[i] for i in selected_indices]
                        
                        appearance_text_src = [sample['appearance_text_caption'] for sample in selected_samples]
                        # bag_text_src = [sample['bag_text_caption'] for sample in selected_samples]

                        seg_src = [sample['segm_src'] for sample in selected_samples]
                        seg_src = torch.stack(seg_src).to(device)
                        with torch.no_grad():
                            seg_src_latent = vae.encode(seg_src).latent_dist.sample().mul_(0.18215)
                        llmfeature = [sample['llmfeature'] for sample in selected_samples]
                        llmfeature = torch.stack(llmfeature).to(device)
                    # view_text_src = [sample['view_text_caption'] for sample in selected_samples]
                        
                    # smpl_theta_to_view_text_src = [sample['smpl_theta_to_view_text'] for sample in selected_samples]
                        
                    # assert len(view_text_src) == len(smpl_theta_to_view_text_src)
                    # view_text_src = [orig + npz for orig, npz in zip(view_text_src, smpl_theta_to_view_text_src)]
                    
                        
                    # sample_mesh_front_src = [sample['mesh_front_src'] for sample in selected_samples]
                    # sample_mesh_front_src = torch.stack(sample_mesh_front_src).to(device)
                        # print("appearance_text_src:",appearance_text_src)
                        
                        # img_src_sampling = [sample['img_src'] for sample in selected_samples]
                        # img_src_sampling = torch.stack(img_src_sampling).to(device)
                        # utils.save_image(img_src_sampling,'./origin_img_src.png',normalize=True,value_range=(-1, 1))
                        # save_image(img_src_sampling[:args.global_batch_size], "origin_img_src.png", nrow=8, normalize=True, value_range=(-1, 1))
                        # exit()
                        # img_src_sampling = vae.encode(img_src_sampling).latent_dist.sample().mul_(0.18215)
                        
                        
                        with torch.no_grad():
                            appearance_text_src = T5_tokenizer(appearance_text_src, return_tensors='pt', padding=True, truncation=True)
                            appearance_text_src = T5_model(**appearance_text_src)
                            # bag_text_src = T5_tokenizer(bag_text_src, return_tensors='pt', padding=True, truncation=True)
                            # bag_text_src = T5_model(**bag_text_src)
                            
                    #     view_text_src = T5_tokenizer(view_text_src, return_tensors='pt', padding=True, truncation=True, max_length=65)
                    #     view_text_src = T5_model(**view_text_src)
                            
                        appearance_text_src = appearance_text_src.last_hidden_state
                        appearance_text_src = appearance_text_src
                        appearance_text_src_latent = appearance_text_src.to(device)
                        
                        # bag_text_src = bag_text_src.last_hidden_state
                        # bag_text_src = bag_text_src
                        # bag_features = bag_text_src.to(device)
                        
                    # view_text_src = view_text_src.last_hidden_state
                    # view_text_src = view_text_src
                    # view_src_latent = view_text_src.to(device)
                        
                    # with torch.no_grad():
                    #     sample_mesh_front_src = vae.encode(sample_mesh_front_src).latent_dist.sample().mul_(0.18215)
                
                        #sample_model_kwargs = dict(x_start=z ,y=None, mesh_src=sample_mesh_front_src, text_view_feat=view_src_latent, text_appear_feat=appearance_text_src_latent, debug_iters=train_steps,text_view=view_text_caption,text_appear=appearance_text_caption,cfg_scale=args.cfg_scale)
                        #sample_model_kwargs = dict(y=None,cfg_scale=args.cfg_scale , text_appear_feat=appearance_text_src_latent)#x_start=z ,
                        sample_model_kwargs = dict(y=None,cfg_scale=args.cfg_scale,text_appear_feat=appearance_text_src_latent,segmfeature = seg_src_latent,prefeature = llmfeature)# ,bag_feat = bag_features)
                        # Sample images:
                        samples = sample_diffusion.p_sample_loop(
                            #ema.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=sample_model_kwargs, progress=True, device=device
                            model.forward_with_cfg, z.shape, z, clip_denoised=False, model_kwargs=sample_model_kwargs, progress=True, device=device
                        )
                        samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
                        samples = vae.decode(samples / 0.18215).sample
                        samples_all = torch.cat([samples_all,samples.cpu()],dim=0)
                        # mesh_front_src_all = torch.cat([mesh_front_src_all,mesh_front_src[:n].cpu()],dim=0)
                        # img_src_all = torch.cat([img_src_all,img_src_sampling[:n].cpu()],dim=0)
                        
                    # Save and display images:
                    save_image(samples_all, f"{checkpoint_dir}/sample_epoch_{epoch}.png", nrow=8, normalize=True, value_range=(-1, 1))

                    # mesh_vs_samples[0::2] = mesh_front_src_all[0::2]  # 取前32张交替排列
                    # mesh_vs_samples[1::2] = samples_all[0::2]         # 取前32张交替排列    
                    # save_image(mesh_vs_samples, f"{checkpoint_dir}/mesh_vs_sample_epoch_{epoch}.png", nrow=8, normalize=True, value_range=(-1, 1))
                    
                    # img_src_vs_samples[0::2] = img_src_all[0::2]  # 取前32张交替排列
                    # img_src_vs_samples[1::2] = samples_all[0::2]         # 取前32张交替排列    
                    # save_image(img_src_vs_samples, f"{checkpoint_dir}/img_src_vs_sample_epoch_{epoch}.png", nrow=8, normalize=True, value_range=(-1, 1))        
            accelerator.wait_for_everyone()
            model.train()
                 
        # Save DiT checkpoint:
        # if epoch % args.ckpt_every == 0:
        #     if accelerator.is_main_process:
        #         checkpoint = {
        #             "model": model.state_dict(),
        #            # "ema": ema.state_dict(),
        #             "opt": opt.state_dict(),
        #             "args": args
        #         }
        #         checkpoint_path = f"{checkpoint_dir}/epoch_{epoch:04d}.pt"
        #         torch.save(checkpoint, checkpoint_path)
        #         logger.info(f"Saved checkpoint to {checkpoint_path}")
                
                
        #         if train_steps > args.ckpt_every:  # Check if it's not the first checkpoint
        #             previous_checkpoint_path = f"{checkpoint_dir}/epoch_{(epoch-args.ckpt_every):04d}.pt"
        #             if os.path.exists(previous_checkpoint_path):
        #                 os.remove(previous_checkpoint_path)
        #                 logger.info(f"Deleted previous checkpoint at {previous_checkpoint_path}") 
        # 训练循环内，采样与日志记录部分后
        if epoch % args.ckpt_every == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped_opt = accelerator.unwrap_optimizer(opt) if hasattr(accelerator, "unwrap_optimizer") else opt
                checkpoint = {
                    "model": accelerator.unwrap_model(model).state_dict(),
                    "opt": unwrapped_opt.state_dict(),
                    # "opt": opt.state_dict(),
                    "args": args
                }
                checkpoint_path = f"{checkpoint_dir}/epoch_{epoch:04d}.pt"
                accelerator.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
                
                if train_steps > args.ckpt_every:
                    previous_checkpoint_path = f"{checkpoint_dir}/epoch_{(epoch - args.ckpt_every):04d}.pt"
                    if os.path.exists(previous_checkpoint_path):
                        os.remove(previous_checkpoint_path)
                        logger.info(f"Deleted previous checkpoint at {previous_checkpoint_path}")  
            accelerator.wait_for_everyone()

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...
    if accelerator.is_main_process:
        wandb.finish()
    logger.info("Done!")
    # cleanup()


if __name__ == "__main__":
    # Default args here will train DiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    # parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(DiT_models.keys()), default="DiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[128, 256, 512], default = 256) # default=256
    parser.add_argument("--num-classes", type=int, default=1000) # default 1000
    parser.add_argument("--epochs", type=int, default= 1601)
    parser.add_argument("--global-batch-size", type=int, default = 12) # default 256
    parser.add_argument("--global-seed", type=int , default=3407)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default= 9) # default 4
    parser.add_argument("--log-every", type=int, default = 10) # 5_000 50_000 default 100 train 1 epoch:7m48s,12701/8=1587 31.4epoch:4h
    parser.add_argument("--ckpt-every", type=int, default = 100) # 20_000 200_000 default 50_000
    parser.add_argument("--cfg-scale", type=float, default=3.0) # default 4.0
    parser.add_argument("--num-sampling-steps", type=int, default= 50)
    parser.add_argument("--num-log-sampling-steps", type=int, default= 50)
    parser.add_argument("--ckpt-path", type=str, default = None)  # ckpt路径参数 None
    parser.add_argument("--accumulation-steps", type=int, default=8)  # 梯度累积
    #parser.add_argument("--text-embed-dim", type=int, default=768)  # 文本emb维度 text_embed_dim
    parser.add_argument("--eval-sample-nums", type=int, default = 8)  # 采样次数，用于适应显存大小 text_embed_dim
    parser.add_argument("--sub-test-name", type=str, default="GraphMoE&T+Struct-SHHQ256")  # 用于区分不同实验
    parser.add_argument("--dataset-root-dir", type=str, default="/home/tychen/tychen/zrwang/data/data/DeepFashion_10336")  # default 100/home/huang/Desktop/Code/myDiT/DeepFashion_10336/images
    # parser.add_argument('--main_process_port', type=int, default=29600)  # 设置默认端口
    args = parser.parse_args()
    main(args)
