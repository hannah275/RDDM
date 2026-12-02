import wandb
from diffusion import RDDM
from data import get_datasets
import random
from tqdm import tqdm
from metrics import *
from lr_scheduler import CosineAnnealingLRWarmup

import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")
from torch.utils.data import Dataset, DataLoader

from model import DiffusionUNetCrossAttention, ConditionNet
import torch.nn as nn
from peft import get_peft_model, LoraConfig

torch.multiprocessing.set_sharing_strategy('file_system')

def set_deterministic(seed):
    # seed by default is None 
    if seed is not None:
        print(f"Deterministic with seed = {seed}")
        random.seed(seed) 
        np.random.seed(seed) 
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True 
        torch.backends.cudnn.benchmark = False 
        warnings.warn('You have chosen to seed training. '
              'This will turn on the CUDNN deterministic setting, '
              'which can slow down your training considerably! '
              'You may see unexpected behavior when restarting '
              'from checkpoints.')

set_deterministic(31)

#sets all parameters to not be updated
def freeze_model(model):

    for param in model.parameters():
        param.requires_grad = False

    return model

#loads the pretrained model, different from original code as it still allows for the model to change
def load_pretrained_DPM(PATH, nT, type="RDDM", device="cuda"):

    if type == "RDDM":

        dpm = RDDM(
            eps_model=DiffusionUNetCrossAttention(512, 1, device),
            region_model=DiffusionUNetCrossAttention(512, 1, device),
            betas=(1e-4, 0.2), 
            n_T=nT
        ).to(device)
        
        dpm.load_state_dict(torch.load(PATH + "rddm_main_network.pth"))

        dpm = freeze_model(dpm)

        Conditioning_network1 = ConditionNet().to(device)
        Conditioning_network1.load_state_dict(torch.load(PATH + "rddm_condition_encoder_1.pth"))
        Conditioning_network1 = freeze_model(Conditioning_network1)

        Conditioning_network2 = ConditionNet().to(device)
        Conditioning_network2.load_state_dict(torch.load(PATH + "rddm_condition_encoder_2.pth"))
        Conditioning_network2 = freeze_model(Conditioning_network2)
 
        return dpm, Conditioning_network1, Conditioning_network2
    
    else: # Naive DDPM

        dpm = NaiveDDPM(
            eps_model=DiffusionUNetCrossAttention(512, 1, device),
            betas=(1e-4, 0.2), 
            n_T=nT
        ).to(device)

        dpm.load_state_dict(torch.load(PATH + f"ddpm_main_network_{nT}.pth"))
        dpm = freeze_model(dpm)

        Conditioning_network = ConditionNet().to(device)
        Conditioning_network.load_state_dict(torch.load(PATH + f"ddpm_condition_encoder_{nT}.pth"))
        Conditioning_network = freeze_model(Conditioning_network)
        
        return dpm, Conditioning_network, None
 


def trainingLora(config):
    n_epoch = config["n_epoch"]
    device = config["device"]
    batch_size = config["batch_size"]
    nT = config["nT"]
    num_heads = config["attention_heads"]
    cond_mask = config["cond_mask"]
    alpha1 = config["alpha1"]
    alpha2 = config["alpha2"]
    PATH = config["PATH"]

    wandb.init(
        project="PPGtoECG",
        entity="hannahawood10-university-of-warwick",
        #id=f"INSERT ID HERE",
        config=config
    )

    datasets = ["MIMIC-AFib"]

    dataset_train, _ = get_datasets(datasets=datasets)

    dataloader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=128)

    dpm, Conditioning_network1, Conditioning_network2 = load_pretrained_DPM(
        PATH=PATH,
        nT=nT,
        type="RDDM",
        device="cuda"
    )
    
    #https://huggingface.co/docs/peft/package_reference/lora
    lora_condig_dpm = LoraConfig(
        r = 32, #the rota value
        lora_alpha = 32,
        target_modules = ["cross_attention", "ff_cross.1", "ff_cross.3", "out_proj"],
        lora_dropout = 0.1,
        bias = "none"
    )

    dpm = get_peft_model(dpm, lora_condig_dpm)
    dpm.print_trainable_parameters()
    for n, p in dpm.named_parameters():
        if p.requires_grad:
            print(n, p.shape)

    Conditioning_network1 = ConditionNet().to(device)
    Conditioning_network2 = ConditionNet().to(device)
    dpm.to(device)



    optim = torch.optim.AdamW(
        [*[p for p in dpm.parameters() if p.requires_grad], 
        *[p for p in Conditioning_network1.parameters() if p.requires_grad], 
        *[p for p in Conditioning_network2.parameters() if p.requires_grad]]
    , lr=1e-4) #sets which parameters should be updated in the loss function

    dpm = nn.DataParallel(dpm)
    Conditioning_network1 = nn.DataParallel(Conditioning_network1)
    Conditioning_network2 = nn.DataParallel(Conditioning_network2)



    scheduler = CosineAnnealingLRWarmup(optim, T_max=1000, T_warmup=20)
    for i in range(n_epoch):
        print(f"\n****************** Epoch - {i} *******************\n\n")

        dpm.train()
        Conditioning_network1.train()
        Conditioning_network2.train()
        pbar = tqdm(dataloader)

        for y_ecg, x_ppg, ecg_roi in pbar:
            
            ## Train Diffusion
            optim.zero_grad()
            x_ppg = x_ppg.float().to(device)
            y_ecg = y_ecg.float().to(device)
            ecg_roi = ecg_roi.float().to(device)

            ppg_conditions1 = Conditioning_network1(x_ppg)
            ppg_conditions2 = Conditioning_network2(x_ppg)

            ddpm_loss, region_loss = dpm(x=y_ecg, cond1=ppg_conditions1, cond2=ppg_conditions2, patch_labels=ecg_roi)

            ddpm_loss = alpha1 * ddpm_loss
            region_loss = alpha2 * region_loss
            
            loss = ddpm_loss + region_loss

            loss.mean().backward()
            
            optim.step()

            pbar.set_description(f"loss: {loss.mean().item():.4f}")

            wandb.log({
                "DDPM_loss": ddpm_loss.mean().item(),
                "Region_loss": region_loss.mean().item(),
            })

        scheduler.step()

    dpm = dpm.module
    dpm = dpm.merge_and_unload() #ensures that the changes made remain the same
    torch.save(dpm.state_dict(), f"{PATH}/RDDM_LORA.pth")
    torch.save(Conditioning_network1.module.state_dict(), f"{PATH}/ConditionNet1_LORA.pth")
    torch.save(Conditioning_network2.module.state_dict(), f"{PATH}/ConditionNet2_LORA.pth")








if __name__ == "__main__":

    config = {
        "n_epoch": 82,
        "batch_size": 128,
        "nT":10,
        "device": "cuda",
        "attention_heads": 8,
        "cond_mask": 0.0,
        "alpha1": 100,
        "alpha2": 1,
        "PATH": "./checkpoints/"
    }

    trainingLora(config)