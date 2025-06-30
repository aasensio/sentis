import shutil
import numpy as np
import matplotlib.pyplot as pl
import torch
import torch.nn as nn
import torch.functional as tf
import torch.utils.data
import glob
import os
from tqdm import tqdm
import sys
sys.path.append('../modules')
import vqvae_cnn as vqvae
import dataset

class Testing(object):
    def __init__(self, gpu=0, checkpoint=None, batch_size=64):
        self.cuda = torch.cuda.is_available()
        self.gpu = gpu
        self.batch_size = batch_size
        self.device = torch.device(f"cuda:{self.gpu}" if self.cuda else "cpu")

        if (checkpoint is None):
            files = glob.glob('weights/*.best.pth')
            self.checkpoint = max(files, key=os.path.getctime)
        else:
            self.checkpoint = '{0}'.format(checkpoint)
        
        print("=> loading checkpoint '{}'".format(self.checkpoint))        
        checkpoint = torch.load(self.checkpoint, map_location=lambda storage, loc: storage)        
        print("=> loaded checkpoint '{}'".format(self.checkpoint))
        
        model_args = checkpoint['hyperparameters']['model_args']
        
        self.model = vqvae.VQVAE(**model_args).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        
        print('N. total parameters : {0}'.format(sum(p.numel() for p in self.model.parameters() if p.requires_grad)))
        
        self.dataset = dataset.DatasetModel(filename='models_testing.h5', good_profiles_filename='good_profiles_testing.npy', parameter=checkpoint['hyperparameters']['parameter'])

        kwargs = {'num_workers': 2, 'pin_memory': False} if self.cuda else {}

        self.validation_loader = torch.utils.data.DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True, **kwargs)

        dict = {'T': 1, 'vmic': 3, 'v': 4, 'Bx': 5, 'By': 6, 'Bz': 7}

        self.index_parameter = dict[checkpoint['hyperparameters']['parameter']]
        
        lower = np.array([-1.0, 2000, -1.0, 0.0, -10.0, 0.0, -1000.0, -1000.0])
        upper = np.array([-1.0, 25000, -1.0, 3.0, 10.0, 1000.0, 1000.0, 1000.0])

        self.xmin = lower[self.index_parameter]
        self.xmax = upper[self.index_parameter]

        # Set the precision for training
        if checkpoint['hyperparameters']['precision'] == 'fp16':
            self.use_amp = True
            self.precision = 'fp16'
            print('Using fp16 precision')
        else:
            self.use_amp = False
            self.precision = 'fp32'
            print('Using fp32 precision')

    def test(self):
        self.model.eval()

        t = tqdm(self.validation_loader, desc='Testing')

        output = []
        original = []
        indices = []
        
        with torch.no_grad():

            for batch_idx, (inputs) in enumerate(t):
                inputs = inputs.to(self.device)            

                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
                    out = self.model(inputs)

                output.append(out['x_recon'].cpu().numpy())
                original.append(inputs.cpu().numpy())
                indices.append(out['encoding_indices'].cpu().numpy())

        output = np.concatenate(output, axis=0)
        original = np.concatenate(original, axis=0)
        indices.append(out['encoding_indices'].cpu().numpy())

        indices = np.concatenate(indices, axis=0)
        
        output = 0.5 * (output + 1.0) * (self.xmax - self.xmin) + self.xmin
        original = 0.5 * (original + 1.0) * (self.xmax - self.xmin) + self.xmin

        return output, original, indices
        
       
            
if (__name__ == '__main__'):
    
    which = 'all'  # Change this to 'T', 'vmic', 'v', 'Bx', 'By', 'Bz' or 'all' to test different variables

    dict = {
        'T':    'weights_fp32/T_2025-06-05-15:31:34.best.pth',
        'vmic': 'weights_fp32/vmic_2025-06-05-16:06:33.best.pth',
        'v':    'weights_fp32/v_2025-06-05-16:41:19.best.pth',
        'Bx':   'weights_fp32/Bx_2025-06-05-17:16:49.best.pth',
        'By':   'weights_fp32/By_2025-06-05-17:52:05.best.pth',
        'Bz':   'weights_fp32/Bz_2025-06-05-18:27:26.best.pth'
    }
    
    if which == 'all':
        variables = ['T', 'vmic', 'v', 'Bx', 'By', 'Bz']        
        
        output_all = []
        original_all = []

        for variable in variables:
        
            deepnet = Testing(gpu=0, checkpoint=dict[variable], batch_size=64)

            output, original, latent_indices = deepnet.test()

            output_all.append(output)
            original_all.append(original)

        output_all = np.concatenate(output_all, axis=1)
        original_all = np.concatenate(original_all, axis=1)

        np.savez('vqvae_model_testing.npz', output=output_all, original=original_all)

    if which != 'all':
        deepnet = Testing(gpu=0, checkpoint=dict[which], batch_size=64)

        output, original, latent_indices = deepnet.test()
        
        fig, ax = pl.subplots(nrows=2, ncols=5, figsize=(25, 10))
        loop = 0
        for i in range(5):
            for j in range(5):
                ax[0, i].plot(original[loop, 0, :], color=f'C{j}')
                ax[0, i].plot(output[loop, 0, :], '--', color=f'C{j}')
                ax[1, i].plot(original[loop, 0, :] - output[loop, 0, :], color=f'C{j}')
                loop += 1
                
        fig, ax = pl.subplots(figsize=(10, 10))

        pct = np.percentile(original - output, [50.0-95/2.0, 50.0-68/2.0, 50.0, 50.0+68/2.0, 50.0+95/2.0], axis=0)

        ax.plot(pct[2, 0, :], color=f'C{i}')
        ax.fill_between(np.arange(pct.shape[2]), pct[1, 0, :], pct[3, 0, :], color=f'C{i}', alpha=0.5)
        ax.fill_between(np.arange(pct.shape[2]), pct[0, 0, :], pct[4, 0, :], color=f'C{i}', alpha=0.5)