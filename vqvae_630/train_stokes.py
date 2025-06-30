import os
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import time
from tqdm import tqdm
import sys
sys.path.append('../modules')
import vqvae_cnn as vqvae
import dataset
try:
    from nvitop import Device
    NVITOP = True
except:
    NVITOP = False
from collections import OrderedDict
import pathlib
import matplotlib.pyplot as pl
import logging
       
class Training(object):
    def __init__(self, hyperparameters):

        self.logger = logging.getLogger("vqvae ")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []
        ch = logging.StreamHandler()        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        self.hyperparameters = hyperparameters

        self.cuda = torch.cuda.is_available()
        self.gpu = hyperparameters['gpu']
        self.smooth = hyperparameters['smooth']
        self.device = torch.device(f"cuda:{self.gpu}" if self.cuda else "cpu")

        if (NVITOP):            
            self.handle = Device.all()[self.gpu]
            self.logger.info(f"Computing in {self.device} : {self.handle.name()}")
        
        self.batch_size = hyperparameters['batch_size']        
                
        kwargs = {'num_workers': 2, 'pin_memory': True} if self.cuda else {}
                
        self.model_args = hyperparameters['model_args']        
        self.parameter = hyperparameters['parameter']
        self.sigma_noise = hyperparameters['noise']

        self.beta = hyperparameters['beta']
        self.model = vqvae.VQVAE(**self.model_args).to(self.device)
                
        self.logger.info('N. total parameters : {0}'.format(sum(p.numel() for p in self.model.parameters() if p.requires_grad)))
                
        self.train_dataset = dataset.DatasetStokes(filename='stokes_training.h5', 
                                                   good_profiles_filename='good_profiles_training.npy', 
                                                   parameter=hyperparameters['parameter'],
                                                   sigma_noise=self.sigma_noise,
                                                   add_hinode=False)
        self.validation_dataset = dataset.DatasetStokes(filename='stokes_validation.h5', 
                                                        good_profiles_filename='good_profiles_validation.npy', 
                                                        parameter=hyperparameters['parameter'],
                                                        sigma_noise=self.sigma_noise)
                
        # Data loaders that will inject data during training
        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=False, **kwargs)
        self.validation_loader = torch.utils.data.DataLoader(self.validation_dataset, batch_size=self.batch_size, shuffle=False, **kwargs)

        # Set the precision for training
        if self.hyperparameters['precision'] == 'fp16':
            self.use_amp = True
            self.precision = 'fp16'
            self.logger.info('Using fp16 precision')
        else:
            self.use_amp = False
            self.precision = 'fp32'
            self.logger.info('Using fp32 precision')

        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)

    def init_optimize(self):

        self.lr = hyperparameters['lr']
        self.wd = hyperparameters['wd']
        self.n_epochs = hyperparameters['n_epochs']
        
        self.logger.info('Learning rate : {0}'.format(self.lr))        
        
        p = pathlib.Path(f'weights_{self.precision}/')
        p.mkdir(parents=True, exist_ok=True)

        current_time = time.strftime("%Y-%m-%d-%H:%M:%S")
        self.out_name = f'weights_{self.precision}/{self.parameter}_{current_time}'
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        self.loss_fn = nn.MSELoss().to(self.device)

        self.n_batches = len(self.train_loader)
        self.warmup = hyperparameters['warmup']

        self.logger.info(f"N. batches : {self.n_batches}")
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.n_batches * (self.n_epochs - self.warmup), eta_min=0.1*self.lr)
        # warmup = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=self.warmup * self.n_batches)

        # self.scheduler = torch.optim.lr_scheduler.SequentialLR(self.optimizer, schedulers=[warmup, scheduler], milestones=[self.warmup * self.n_batches])

    def optimize(self):
        self.loss = []
        self.loss_val = []
        best_loss = 1e100
        
        print('Model : {0}'.format(self.out_name))

        for epoch in range(1, self.n_epochs + 1):            
            loss = self.train(epoch)
            loss_val = self.test()            

            checkpoint = {
                'epoch': epoch + 1,
                'state_dict': self.model.state_dict(),
                'best_loss': best_loss,
                'optimizer': self.optimizer.state_dict(),
                'hyperparameters': self.hyperparameters,      
                'loss': self.loss,
                'loss_val': self.loss_val,          
            }

            torch.save(checkpoint, f'{self.out_name}.pth')

            if (loss_val < best_loss):
                print(f"Saving model {self.out_name}.best.pth")                
                best_loss = loss_val
                torch.save(checkpoint, f'{self.out_name}.best.pth')

            if (self.hyperparameters['save_all_epochs']):
                torch.save(checkpoint, f'{self.out_name}.ep_{epoch}.pth')


    def train(self, epoch):
        self.model.train()
        print("Epoch {0}/{1}".format(epoch, self.n_epochs))
        t = tqdm(self.train_loader)
        loss_avg = 0.0
        
        for param_group in self.optimizer.param_groups:
            current_lr = param_group['lr']

        for batch_idx, (inputs) in enumerate(t):
            inputs = inputs.to(self.device)
            
            self.optimizer.zero_grad()

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
            
                out = self.model(inputs)
                
                recon_error = self.loss_fn(out["x_recon"], inputs)
                loss = recon_error + self.beta * out["commitment_loss"]
                                
            # Scale the loss for mixed precision
            self.scaler.scale(loss).backward()

            # Unscales gradients and calls the optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            codebook_norm = torch.norm(self.model.vq.codebook, dim=1)
            collapsed_codebook = (codebook_norm < 1e-10).sum() / self.model_args['num_embeddings'] * 100.0

            # self.scheduler.step()

            if (batch_idx == 0):
                loss_avg = loss.item()
                loss_commitment = self.beta * out["commitment_loss"].item()
                loss_recon = recon_error.item()
            else:
                loss_avg = self.smooth * loss.item() + (1.0 - self.smooth) * loss_avg
                loss_commitment = self.smooth * self.beta * out["commitment_loss"].item() + (1.0 - self.smooth) * loss_commitment
                loss_recon = self.smooth * recon_error.item() + (1.0 - self.smooth) * loss_recon

            if (NVITOP):                
                gpu_usage = f'{self.handle.gpu_utilization()}'
                memory_usage = f'{self.handle.memory_used_human()}/{self.handle.memory_total_human()}'
            else:
                gpu_usage = 'NA'
                memory_usage = 'NA'

            tmp = OrderedDict()
            tmp['gpu'] = gpu_usage
            tmp['mem'] = memory_usage
            tmp['lr'] = current_lr
            tmp['Lrec'] = loss_recon
            tmp['Lcom'] = loss_commitment
            tmp['active'] = out["encoding_indices"].unique().numel() / self.model_args['num_embeddings'] * 100
            tmp['collapsed'] = collapsed_codebook.item()
            tmp['L'] = loss_avg
            t.set_postfix(ordered_dict = tmp)
            
        self.loss.append(loss_avg)
        

        return loss_avg

    def test(self):
        self.model.eval()
        t = tqdm(self.validation_loader)
        loss_avg = 0.0

        with torch.no_grad():
            for batch_idx, (inputs) in enumerate(t):
                inputs = inputs.to(self.device)

                # Cast operations to mixed precision
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
            
                    out = self.model(inputs)
                    recon_error = self.loss_fn(out["x_recon"], inputs) #/ train_data_variance            
                    loss = recon_error + self.beta * out["commitment_loss"]
                        
                if (batch_idx == 0):
                    loss_avg = loss.item()
                else:
                    loss_avg = self.smooth * loss.item() + (1.0 - self.smooth) * loss_avg
                
                t.set_postfix(loss=loss_avg)

        self.loss.append(loss_avg)
            
        return loss_avg

if (__name__ == '__main__'):

    stokes = ['I', 'Q', 'U', 'V']
    
    for parameter in stokes:

        hyperparameters = {
            'batch_size': 256,
            'validation_split': 0.2,
            'gpu': 0,
            'lr': 3e-4,
            'wd': 0.0,
            'n_epochs': 30,
            'smooth': 0.15,
            'save_all_epochs': False,
            'n_input': 100,
            'n_hidden': 40,
            'n_output': 2,
            'warmup': 5,
            'beta': 0.1,
            'parameter': parameter,
            'precision': 'fp32',
            'noise': 1e-3,
            'model_args': {
                "in_channels": 1,
                "num_hiddens": 256,
                "num_downsampling_layers": 3,
                "embedding_dim": 8,
                "num_embeddings": 256,
                "vq_kwargs": {                
                    "decay": 0.8,
                    "rotation_trick": True,
                    "straight_through": False,
                    "kmeans_init": False,
                    "channel_last": False,
                    "threshold_ema_dead_code": 2
                },
            },
        }
        
        deepnet = Training(hyperparameters)
        deepnet.init_optimize()
        deepnet.optimize()
