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
import transformer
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
import argparse    
       
class Training(object):
    def __init__(self, hyperparameters):

        self.logger = logging.getLogger("transformer ")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []
        ch = logging.StreamHandler()        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        self.hyperparameters = hyperparameters        

        if (self.hyperparameters['slurm']):
            self.logger.info('Running in SLURM mode')
            self.iter_verbosity = 200
        else:
            self.iter_verbosity = 1

        self.logger.info(f'Verbosity level: {self.iter_verbosity}')

        self.cuda = torch.cuda.is_available()
        self.gpu = hyperparameters['gpu']
        self.smooth = hyperparameters['smooth']
        self.device = torch.device(f"cuda:{self.gpu}" if self.cuda else "cpu")

        if (NVITOP):            
            self.handle = Device.all()[self.gpu]
            self.logger.info(f"Computing in {self.device} : {self.handle.name()}")
        
        self.batch_size = hyperparameters['batch_size']
                
        kwargs = {'num_workers': 2, 'pin_memory': True} if self.cuda else {}

        # Read all VQ-VAEs
        self.vqvae_stokes_630I = self.read_vqvae('VQVAE-Stokes630I', self.hyperparameters['vqvae_models']['Stokes_630I']).to(self.device)
        self.vqvae_stokes_630Q = self.read_vqvae('VQVAE-Stokes630Q', self.hyperparameters['vqvae_models']['Stokes_630Q']).to(self.device)
        self.vqvae_stokes_630U = self.read_vqvae('VQVAE-Stokes630U', self.hyperparameters['vqvae_models']['Stokes_630U']).to(self.device)
        self.vqvae_stokes_630V = self.read_vqvae('VQVAE-Stokes630V', self.hyperparameters['vqvae_models']['Stokes_630V']).to(self.device)

        self.vqvae_stokes_caiiI = self.read_vqvae('VQVAE-StokescaiiI', self.hyperparameters['vqvae_models']['Stokes_caiiI']).to(self.device)
        self.vqvae_stokes_caiiQ = self.read_vqvae('VQVAE-StokescaiiQ', self.hyperparameters['vqvae_models']['Stokes_caiiQ']).to(self.device)
        self.vqvae_stokes_caiiU = self.read_vqvae('VQVAE-StokescaiiU', self.hyperparameters['vqvae_models']['Stokes_caiiU']).to(self.device)
        self.vqvae_stokes_caiiV = self.read_vqvae('VQVAE-StokescaiiV', self.hyperparameters['vqvae_models']['Stokes_caiiV']).to(self.device)

        self.vqvae_T = self.read_vqvae('VQVAE-T', self.hyperparameters['vqvae_models']['T']).to(self.device)
        self.vqvae_vmic = self.read_vqvae('VQVAE-vmic', self.hyperparameters['vqvae_models']['vmic']).to(self.device)
        self.vqvae_v = self.read_vqvae('VQVAE-v', self.hyperparameters['vqvae_models']['v']).to(self.device)
        self.vqvae_Bx = self.read_vqvae('VQVAE-Bx', self.hyperparameters['vqvae_models']['Bx']).to(self.device)
        self.vqvae_By = self.read_vqvae('VQVAE-By', self.hyperparameters['vqvae_models']['By']).to(self.device)
        self.vqvae_Bz = self.read_vqvae('VQVAE-Bz', self.hyperparameters['vqvae_models']['Bz']).to(self.device)

        # Find out the number of embeddings for model/stokes VQ-VAEs, adding the SOS and EOS tokens
        self.n_embeddings_stokes = self.vqvae_stokes_630I.vq.codebook_size
        self.sos_stokes = self.n_embeddings_stokes
        self.eos_stokes = self.n_embeddings_stokes + 1
        self.pad_token = self.n_embeddings_stokes + 2
        
        self.n_embeddings_model = self.vqvae_T.vq.codebook_size
        self.sos_model = self.n_embeddings_model
        self.eos_model = self.n_embeddings_model + 1

        
        self.logger.info(f"N. embeddings stokes: {self.n_embeddings_stokes}")
        self.logger.info(f"SOS stokes: {self.sos_stokes}")
        self.logger.info(f"EOS stokes: {self.eos_stokes}")
        self.logger.info(f"N. embeddings model: {self.n_embeddings_model}")
        self.logger.info(f"SOS model: {self.sos_model}")
        self.logger.info(f"EOS model: {self.eos_model}")


        # Set the models to evaluation mode
        self.vqvae_stokes_630I.eval()
        self.vqvae_stokes_630Q.eval()
        self.vqvae_stokes_630U.eval()
        self.vqvae_stokes_630V.eval()

        self.vqvae_stokes_caiiI.eval()
        self.vqvae_stokes_caiiQ.eval()
        self.vqvae_stokes_caiiU.eval()
        self.vqvae_stokes_caiiV.eval()

        self.vqvae_T.eval()
        self.vqvae_vmic.eval()
        self.vqvae_v.eval()
        self.vqvae_Bx.eval()
        self.vqvae_By.eval()
        self.vqvae_Bz.eval()

        # Set the Transformer model. Set the input/output vocab size to the number of embeddings
        self.model_args = hyperparameters['model_args']
        self.model_args['input_vocab_size'] = self.n_embeddings_model + 2
        self.model_args['target_vocab_size'] = self.n_embeddings_stokes + 2

        self.logger.info(f'{self.model_args}')
        self.model = transformer.TransformerModel(**self.model_args).to(self.device)

        self.logger.info('N. total parameters TRANSFORMER : {0}'.format(sum(p.numel() for p in self.model.parameters() if p.requires_grad)))
                                
        self.train_dataset = dataset.Dataset(filename_stokes_630='stokes_training.h5', 
                                             filename_stokes_caii='synthetic_CaII_8542_training.fits',
                                             filename_model='models_training.h5', 
                                             good_profiles_filename='good_profiles_training.npy', 
                                             sigma_noise=1e-3)
        self.validation_dataset = dataset.Dataset(filename_stokes_630='stokes_validation.h5', 
                                                  filename_stokes_caii='synthetic_CaII_8542_validation.fits',
                                                  filename_model='models_validation.h5', 
                                                  good_profiles_filename='good_profiles_validation.npy', 
                                                  sigma_noise=1e-3)
                
        # Data loaders that will inject data during training
        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, **kwargs)
        self.validation_loader = torch.utils.data.DataLoader(self.validation_dataset, batch_size=self.batch_size, shuffle=True, **kwargs)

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

    def read_vqvae(self, label, filename):
        """
        Read a VQ-VAE model from a file
        """
        checkpoint = torch.load(filename, map_location=lambda storage, loc: storage)
        
        model_args = checkpoint['hyperparameters']['model_args']
        
        model = vqvae.VQVAE(**model_args)
        model.load_state_dict(checkpoint['state_dict'])
        
        self.logger.info(f'N. total parameters {label}: {sum(p.numel() for p in model.parameters() if p.requires_grad)}')
        
        return model

    def init_optimize(self):

        self.lr = hyperparameters['lr']
        self.wd = hyperparameters['wd']
        self.n_epochs = hyperparameters['n_epochs']
        
        print('Learning rate : {0}'.format(self.lr))        
        
        p = pathlib.Path(f'weights_model_{self.precision}/')
        p.mkdir(parents=True, exist_ok=True)

        current_time = time.strftime("%Y-%m-%d-%H:%M:%S")
        self.out_name = f'weights_model_{self.precision}/{current_time}'
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.pad_token).to(self.device)

        self.n_batches = len(self.train_loader)
        self.warmup = hyperparameters['warmup']

        print(f"N. batches : {self.n_batches}")
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, self.n_batches * (self.n_epochs - self.warmup), eta_min=0.1*self.lr)
        warmup = torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=1e-3, end_factor=1.0, total_iters=self.warmup * self.n_batches)
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(self.optimizer, schedulers=[warmup, scheduler], milestones=[self.warmup * self.n_batches])
        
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
                'loos_val': self.loss_val,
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
        t = tqdm(self.train_loader, miniters=self.iter_verbosity)
        loss_avg = 0.0
        
        for param_group in self.optimizer.param_groups:
            current_lr = param_group['lr']

        for batch_idx, (stokes_630I, stokes_630Q, stokes_630U, stokes_630V, stokes_caiiI, stokes_caiiQ, stokes_caiiU, stokes_caiiV, T, vmic, v, Bx, By, Bz) in enumerate(t):
            stokes_630I = stokes_630I.to(self.device)
            stokes_630Q = stokes_630Q.to(self.device)
            stokes_630U = stokes_630U.to(self.device)
            stokes_630V = stokes_630V.to(self.device)

            stokes_caiiI = stokes_caiiI.to(self.device)
            stokes_caiiQ = stokes_caiiQ.to(self.device)
            stokes_caiiU = stokes_caiiU.to(self.device)
            stokes_caiiV = stokes_caiiV.to(self.device)

            T = T.to(self.device)
            vmic = vmic.to(self.device)
            v = v.to(self.device)
            Bx = Bx.to(self.device)
            By = By.to(self.device)
            Bz = Bz.to(self.device)

            with torch.no_grad():
                stokes_630I_enc = self.vqvae_stokes_630I.encode(stokes_630I)
                stokes_630Q_enc = self.vqvae_stokes_630Q.encode(stokes_630Q)
                stokes_630U_enc = self.vqvae_stokes_630U.encode(stokes_630U)
                stokes_630V_enc = self.vqvae_stokes_630V.encode(stokes_630V)

                stokes_caiiI_enc = self.vqvae_stokes_caiiI.encode(stokes_caiiI)
                stokes_caiiQ_enc = self.vqvae_stokes_caiiQ.encode(stokes_caiiQ)
                stokes_caiiU_enc = self.vqvae_stokes_caiiU.encode(stokes_caiiU)
                stokes_caiiV_enc = self.vqvae_stokes_caiiV.encode(stokes_caiiV)

                T_enc = self.vqvae_T.encode(T)
                vmic_enc = self.vqvae_vmic.encode(vmic)
                v_enc = self.vqvae_v.encode(v)
                Bx_enc = self.vqvae_Bx.encode(Bx)
                By_enc = self.vqvae_By.encode(By)
                Bz_enc = self.vqvae_Bz.encode(Bz)

                
                # Concatenate all Stokes parameters
                stokes_enc = torch.cat((stokes_630I_enc, 
                                        stokes_630Q_enc, 
                                        stokes_630U_enc, 
                                        stokes_630V_enc, 
                                        stokes_caiiI_enc, 
                                        stokes_caiiQ_enc, 
                                        stokes_caiiU_enc, 
                                        stokes_caiiV_enc), dim=1)

                # Concatenate SOS and EOS
                sos_stokes = torch.full((stokes_enc.shape[0], 1), self.sos_stokes).to(self.device)
                eos_stokes = torch.full((stokes_enc.shape[0], 1), self.eos_stokes).to(self.device)                
                stokes_enc = torch.cat((sos_stokes, stokes_enc, eos_stokes), dim=1)

                # Concatenate all variables
                model_enc = torch.cat((T_enc, vmic_enc, v_enc, Bx_enc, By_enc, Bz_enc), dim=1)

                # Concatenate SOS and EOS
                sos_model = torch.full((model_enc.shape[0], 1), self.sos_model).to(self.device)
                eos_model = torch.full((model_enc.shape[0], 1), self.eos_model).to(self.device)
                model_enc = torch.cat((sos_model, model_enc, eos_model), dim=1)
                
                        
            self.optimizer.zero_grad()         

            tgt_input = model_enc[:, :-1]
            tgt_output = model_enc[:, 1:]

            # Cast operations to mixed precision
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
                out = self.model(stokes_enc, tgt_input)

                loss = self.criterion(out.reshape(-1, out.size(-1)), tgt_output.reshape(-1))
            
            # Scale the loss for mixed precision
            self.scaler.scale(loss).backward()

            # UN-SCALE the gradients before clipping
            # This is the crucial step for mixed precision and gradient clipping
            self.scaler.unscale_(self.optimizer)

            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            # Unscales gradients and calls the optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            self.scheduler.step()

            pred = out.argmax(dim=-1)
            nb, nt = pred.shape
            correct_pct = torch.sum(pred == tgt_output).item() / (nb * nt) * 100.0

            if (batch_idx == 0):
                loss_avg = loss.item()
            else:
                loss_avg = self.smooth * loss.item() + (1.0 - self.smooth) * loss_avg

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
            tmp['correct (%)'] = correct_pct
            tmp['L'] = loss_avg            
            if batch_idx % self.iter_verbosity == 0:
                t.set_postfix(ordered_dict = tmp)
            
        self.loss.append(loss_avg)
        
        return loss_avg

    def test(self):
        self.model.eval()
        t = tqdm(self.validation_loader)
        loss_avg = 0.0

        with torch.no_grad():
            for batch_idx, (stokes_630I, stokes_630Q, stokes_630U, stokes_630V, stokes_caiiI, stokes_caiiQ, stokes_caiiU, stokes_caiiV, T, vmic, v, Bx, By, Bz) in enumerate(t):
                stokes_630I = stokes_630I.to(self.device)
                stokes_630Q = stokes_630Q.to(self.device)
                stokes_630U = stokes_630U.to(self.device)
                stokes_630V = stokes_630V.to(self.device)

                stokes_caiiI = stokes_caiiI.to(self.device)
                stokes_caiiQ = stokes_caiiQ.to(self.device)
                stokes_caiiU = stokes_caiiU.to(self.device)
                stokes_caiiV = stokes_caiiV.to(self.device)

                T = T.to(self.device)
                vmic = vmic.to(self.device)
                v = v.to(self.device)
                Bx = Bx.to(self.device)
                By = By.to(self.device)
                Bz = Bz.to(self.device)

                stokes_630I_enc = self.vqvae_stokes_630I.encode(stokes_630I)
                stokes_630Q_enc = self.vqvae_stokes_630Q.encode(stokes_630Q)
                stokes_630U_enc = self.vqvae_stokes_630U.encode(stokes_630U)
                stokes_630V_enc = self.vqvae_stokes_630V.encode(stokes_630V)

                stokes_caiiI_enc = self.vqvae_stokes_caiiI.encode(stokes_caiiI)
                stokes_caiiQ_enc = self.vqvae_stokes_caiiQ.encode(stokes_caiiQ)
                stokes_caiiU_enc = self.vqvae_stokes_caiiU.encode(stokes_caiiU)
                stokes_caiiV_enc = self.vqvae_stokes_caiiV.encode(stokes_caiiV)

                T_enc = self.vqvae_T.encode(T)
                vmic_enc = self.vqvae_vmic.encode(vmic)
                v_enc = self.vqvae_v.encode(v)
                Bx_enc = self.vqvae_Bx.encode(Bx)
                By_enc = self.vqvae_By.encode(By)
                Bz_enc = self.vqvae_Bz.encode(Bz)

                # Concatenate all Stokes parameters
                stokes_enc = torch.cat((stokes_630I_enc, 
                                        stokes_630Q_enc, 
                                        stokes_630U_enc, 
                                        stokes_630V_enc, 
                                        stokes_caiiI_enc, 
                                        stokes_caiiQ_enc, 
                                        stokes_caiiU_enc, 
                                        stokes_caiiV_enc), dim=1)
                
                # Concatenate SOS and EOS                
                sos_stokes = torch.full((stokes_enc.shape[0], 1), self.sos_stokes).to(self.device)
                eos_stokes = torch.full((stokes_enc.shape[0], 1), self.eos_stokes).to(self.device)
                stokes_enc = torch.cat((sos_stokes, stokes_enc, eos_stokes), dim=1)

                # Concatenate all variables
                model_enc = torch.cat((T_enc, vmic_enc, v_enc, Bx_enc, By_enc, Bz_enc), dim=1)

                # Concatenate SOS and EOS
                sos_model = torch.full((model_enc.shape[0], 1), self.sos_model).to(self.device)
                eos_model = torch.full((model_enc.shape[0], 1), self.eos_model).to(self.device)
                model_enc = torch.cat((sos_model, model_enc, eos_model), dim=1)

                tgt_input = model_enc[:, :-1]
                tgt_output = model_enc[:, 1:]

                # Cast operations to mixed precision
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
                    out = self.model(stokes_enc, tgt_input)

                    loss = self.criterion(out.reshape(-1, out.size(-1)), tgt_output.reshape(-1))

                pred = out.argmax(dim=-1)

                nb, nt = pred.shape
                correct_pct = torch.sum(pred == tgt_output).item() / (nb * nt) * 100.0
                                    
                if (batch_idx == 0):
                    loss_avg = loss.item()
                else:
                    loss_avg = self.smooth * loss.item() + (1.0 - self.smooth) * loss_avg
                
                tmp = OrderedDict()
                tmp['correct (%)'] = correct_pct          
                tmp['L'] = loss_avg
                t.set_postfix(ordered_dict = tmp)

        self.loss_val.append(loss_avg)
            
        return loss_avg

if (__name__ == '__main__'):

    parser = argparse.ArgumentParser("simple_example")
    parser.add_argument(
        '--slurm',
        action='store_true',
        help='Enable SLURM calculations, which reduce verbosity.'
    )
    args = parser.parse_args()

    hyperparameters = {
        'slurm': args.slurm,
        'validation_split': 0.2,
        'gpu': 0,
        'lr': 3e-4,
        'wd': 0.0,
        'n_epochs': 1000,
        'smooth': 0.15,
        'save_all_epochs': False,
        'warmup': 50,
        'precision': 'fp16',
        'batch_size': 512,
        'model_args': {
            'd_model': 256,  # Reduced d_model
            'nhead': 8,
            'num_encoder_layers': 4,
            'num_decoder_layers': 4,            
            'dim_feedforward': 1024,  # Reduced d_ff            
            'dropout': 0.1,            
        },
        'vqvae_models': {
            'T': '../vqvae_models/weights_fp32/T_2025-06-05-15:31:34.best.pth',
            'vmic': '../vqvae_models/weights_fp32/vmic_2025-06-05-16:06:33.best.pth',
            'v': '../vqvae_models/weights_fp32/v_2025-06-05-16:41:19.best.pth',
            'Bx': '../vqvae_models/weights_fp32/Bx_2025-06-05-17:16:49.best.pth',
            'By': '../vqvae_models/weights_fp32/By_2025-06-05-17:52:05.best.pth',
            'Bz': '../vqvae_models/weights_fp32/Bz_2025-06-05-18:27:26.best.pth',
            'Stokes_630I': '../vqvae_630/weights_fp32/I_2025-06-05-19:11:51.best.pth',
            'Stokes_630Q': '../vqvae_630/weights_fp32/Q_2025-06-05-20:26:14.best.pth',
            'Stokes_630U': '../vqvae_630/weights_fp32/U_2025-06-05-21:40:19.best.pth',
            'Stokes_630V': '../vqvae_630/weights_fp32/V_2025-06-05-22:54:21.best.pth',
            'Stokes_caiiI': '../vqvae_caii/weights_fp32/I_2025-06-25-12:09:17.best.pth',
            'Stokes_caiiQ': '../vqvae_caii/weights_fp32/Q_2025-06-25-13:20:58.best.pth',
            'Stokes_caiiU': '../vqvae_caii/weights_fp32/U_2025-06-25-14:32:56.best.pth',
            'Stokes_caiiV': '../vqvae_caii/weights_fp32/V_2025-06-25-15:44:55.best.pth'
        },
    }
    
    deepnet = Training(hyperparameters)
    deepnet.init_optimize()
    deepnet.optimize()