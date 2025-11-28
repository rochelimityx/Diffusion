import torch
import torch.nn as nn
import cv2
import numpy as np
import einops
from pathlib import Path
import os
import wandb
from utils import set_seed_everywhere,Accumulator,Normlize
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader
import einops #其核心功能是简化多维数组（张量的形状操作和维度转换）
import hydra
import warnings
warnings.filterwarnings("ignore")

class WorkSpace(object):
    def __init__(self,cfg):
        self.work_dir=Path.cwd()
        print(f"Workspace : {self.work_dir}")
        os.environ["DEVICE"]=cfg.device
        self.cfg=cfg
        self.device=torch.device(cfg.device)
        set_seed_everywhere(cfg.seed)
        self.setup()
        transform=transforms.Compose([transforms.ToTensor(),Normlize()])
        train_dataset=torchvision.datasets.MNIST(root=r"D:\Python_project\DL-Demos\dldemos\ddpm\data\mnist",transform=transform)
        self.train_dataloader=DataLoader(train_dataset,batch_size=cfg.batch_size,num_workers=cfg.num_workers,shuffle=True)
        self.model=hydra.utils.instantiate(cfg.algo)
        self.net=hydra.utils.instantiate(cfg.net).to(self.device)
        self.criterion=nn.MSELoss()#reduction: Default: ``'mean'``
        self.optimizer=torch.optim.Adam(self.net.parameters(),lr=cfg.lr)



    def setup(self):
        if self.cfg.use_wandb:
            exp_name="_".join([self.cfg.experiment,str(self.cfg.seed)])
            wandb.init(project="generative model",group="series of DM",name=exp_name,config=dict(self.cfg),save_code=True)


    def train(self,start_epoch=0):
        self.net.train(True)
        for epoch in range(start_epoch,self.cfg.num_epochs):
            metric=Accumulator(2)
            print(" -----------------------------------Epoch {}/{}----------------------------".format(epoch+1,self.cfg.num_epochs))
            for i,(x,labels) in enumerate(self.train_dataloader):
                x=x.to(self.device)
                t=torch.randint(0,self.cfg.n_steps,(x.shape[0],)).to(self.device)#随机从[0,n_steps-1]取数
                # print("x device:",x.device,"net device:", next(self.net.parameters()).device)
                eps=torch.randn_like(x).to(self.device)
                x_t=self.model.sample_forward(x,t,eps)
                eps_theta=self.net(x_t,t.reshape((x.shape[0],1)))
                loss=self.criterion(eps_theta,eps)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                metric.add(loss.item()*self.cfg.batch_size,self.cfg.batch_size)
            train_loss=metric[0]/metric[1]
            train_log_dict={"loss": train_loss}
            print(f"Train Loss : {train_log_dict['loss']}")
            if epoch%20==0:
                self.sample_imgs(epoch)
                # self.save_snapshot(epoch)
            wandb.log({**train_log_dict},step=epoch)
        wandb.finish()
            

    def sample_imgs(self,epoch):
        self.net.eval()
        with torch.no_grad():
            shape=(self.cfg.eval_nsamples,self.cfg.in_channels,self.cfg.hight,self.cfg.width)
            imgs=self.model.sample_backward(shape,self.net,self.device,simple_var=self.cfg.simple_var).detach().cpu()
            imgs=(imgs+1)/2*255 #扩散模型生成的图像像素值通常在 [-1, 1] 范围内（训练时的标准化处理），这里将其转换为图像常用的 [0, 255] 整数范围，(imgs + 1) / 2：先将 [-1, 1] 映射到 [0, 1]，* 255：再缩放至 [0, 255]
            imgs=imgs.clamp(0,255) #确保像素值不超出 [0, 255] 范围（避免溢出）。
            imgs_grid=einops.rearrange(imgs,pattern="(b1 b2) c h w -> (b1 h) (b2 w) c",b1=int(self.cfg.eval_nsamples**0.5)).numpy().astype(np.int8)#必须加上，否则数据不匹配PIL
            wandb.log({"generative quility eval": wandb.Image(imgs_grid)},step=epoch)
        self.net.train()

    def save_snapshot(self,epoch):
        snapshot=self.work_dir/ f"snapshot_{epoch}.pt"
        keys_to_save=["algo","epoch"]
        payload={k:self.__dict__[k] for k in keys_to_save}
        with snapshot.open("wb") as f:
            torch.save(payload,f)


    def load_snapshot(self,epoch):
        snapshot=self.work_dir/ f"snapshot_{epoch}.pt"
        with snapshot.open("wb") as f:
            payload=torch.load(f)
        for k,v in payload.items():
            self.__dict__[k]=v

@hydra.main(config_path="cfgs",config_name="config")
def main(cfg):
    from train import WorkSpace as W
    root_dir=Path.cwd()
    workspace=W(cfg)
    snapshot= root_dir/"snapshot.pt"

    if snapshot.exists():
        print(f"resuming : {snapshot}")
        workspace.load_snapshot()
    workspace.train()



if __name__=="__main__":
    main()