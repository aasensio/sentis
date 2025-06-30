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
import transformer as transformer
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
import glob
from einops import rearrange
import hazel
       
class Testing(object):
    def __init__(self, checkpoint=None, gpu=0, batch_size=64, sigma_noise=0.0):

        self.logger = logging.getLogger("transformer ")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []
        ch = logging.StreamHandler()        
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(message)s')
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        self.cuda = torch.cuda.is_available()
        self.gpu = gpu        
        self.device = torch.device(f"cuda:{self.gpu}" if self.cuda else "cpu")
        
        self.batch_size = batch_size
                
        kwargs = {'num_workers': 2, 'pin_memory': True} if self.cuda else {}

        # Read checkpoiny
        if (checkpoint is None):
            files = glob.glob('weights_model/*.best.pth')
            self.checkpoint = max(files, key=os.path.getctime)
        else:
            self.checkpoint = '{0}'.format(checkpoint)
        
        print("=> loading checkpoint '{}'".format(self.checkpoint))        
        checkpoint = torch.load(self.checkpoint, map_location=lambda storage, loc: storage)        
        print("=> loaded checkpoint '{}'".format(self.checkpoint))

        self.hyperparameters = checkpoint['hyperparameters']

        # Read all VQ-VAEs
        self.vqvae_stokesI = self.read_vqvae('VQVAE-StokesI', self.hyperparameters['vqvae_models']['StokesI']).to(self.device)
        self.vqvae_stokesQ = self.read_vqvae('VQVAE-StokesQ', self.hyperparameters['vqvae_models']['StokesQ']).to(self.device)
        self.vqvae_stokesU = self.read_vqvae('VQVAE-StokesU', self.hyperparameters['vqvae_models']['StokesU']).to(self.device)
        self.vqvae_stokesV = self.read_vqvae('VQVAE-StokesV', self.hyperparameters['vqvae_models']['StokesV']).to(self.device)

        self.vqvae_T = self.read_vqvae('VQVAE-T', self.hyperparameters['vqvae_models']['T']).to(self.device)
        self.vqvae_vmic = self.read_vqvae('VQVAE-vmic', self.hyperparameters['vqvae_models']['vmic']).to(self.device)
        self.vqvae_v = self.read_vqvae('VQVAE-v', self.hyperparameters['vqvae_models']['v']).to(self.device)
        self.vqvae_Bx = self.read_vqvae('VQVAE-Bx', self.hyperparameters['vqvae_models']['Bx']).to(self.device)
        self.vqvae_By = self.read_vqvae('VQVAE-By', self.hyperparameters['vqvae_models']['By']).to(self.device)
        self.vqvae_Bz = self.read_vqvae('VQVAE-Bz', self.hyperparameters['vqvae_models']['Bz']).to(self.device)

        # Find out the number of embeddings for model/stokes VQ-VAEs, adding the SOS and EOS tokens
        self.n_embeddings_stokes = self.vqvae_stokesI.vq.codebook_size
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
        self.vqvae_stokesI.eval()
        self.vqvae_stokesQ.eval()
        self.vqvae_stokesU.eval()
        self.vqvae_stokesV.eval()

        self.vqvae_T.eval()
        self.vqvae_vmic.eval()
        self.vqvae_v.eval()
        self.vqvae_Bx.eval()
        self.vqvae_By.eval()
        self.vqvae_Bz.eval()
            
        self.model_args = checkpoint['hyperparameters']['model_args']

        self.smooth = checkpoint['hyperparameters']['smooth']

        # Set the Transformer model. Set the input/output vocab size to the number of embeddings
        self.model = transformer.TransformerModel(**self.model_args).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])

        self.logger.info('N. total parameters TRANSFORMER : {0}'.format(sum(p.numel() for p in self.model.parameters() if p.requires_grad)))
                                
        self.test_dataset = dataset.Dataset(filename_stokes='synthetic_CaII_8542_testing.fits', 
                                            filename_model='models_testing.h5', 
                                            good_profiles_filename='good_profiles_testing.npy',
                                            n_training=8,
                                            sigma_noise=sigma_noise)  # Use a subset for testing
                
        # Data loaders that will inject data during training
        self.test_loader = torch.utils.data.DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, **kwargs)

        self.model_min = np.array([2000.0, 0.0, -10.0, 0.0, -1000.0, -1000.0])
        self.model_max = np.array([25000.0, 3.0, 10.0, 1000.0, 1000.0, 1000.0])

        self.stokes_min = np.array([0.0, -1e-2, -1e-2, -1e-2])
        self.stokes_max = np.array([2.5, 1e-2, 1e-2, 1e-2])

        if 'precision' in self.hyperparameters:
            if self.hyperparameters['precision'] == 'fp16':
                self.use_amp = True
                self.logger.info('Using fp16 precision')
            else:
                self.use_amp = False
                self.logger.info('Using fp32 precision')
        else:
            self.use_amp = False


        # Initialize the hazel model for synthesis
        self.mod = hazel.Model(working_mode='synthesis', verbose=3)
        self.mod.add_spectral({'Name': 'spec1', 'Wavelength': [6300.8921, 6303.2671, 112], 'topology': 'ph1',
        'LOS': [0.0,0.0,90.0], 'Boundary condition': [1.0,0.0,0.0,0.0]}, index=0)
        self.mod.add_photosphere({'Name': 'ph1', 'Spectral region': 'spec1', 'Spectral lines': [200, 201],
                        'Wavelength': [6300.8921, 6303.2671]})
        self.mod.setup()        
        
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
    
    def decode(self, indices):
        """
        Decode the indices from the VQ-VAE
        """
        # Decode the indices             
        
        codes = self.vqvae_T.vq.get_codes_from_indices(indices[:, 0:10])
        T = self.vqvae_T.decoder(codes)

        codes = self.vqvae_vmic.vq.get_codes_from_indices(indices[:, 10:20])
        vmic = self.vqvae_vmic.decoder(codes)

        codes = self.vqvae_v.vq.get_codes_from_indices(indices[:, 20:30])
        v = self.vqvae_v.decoder(codes)

        codes = self.vqvae_Bx.vq.get_codes_from_indices(indices[:, 30:40])
        Bx = self.vqvae_Bx.decoder(codes)

        codes = self.vqvae_By.vq.get_codes_from_indices(indices[:, 40:50])
        By = self.vqvae_By.decoder(codes)

        codes = self.vqvae_Bz.vq.get_codes_from_indices(indices[:, 50:60])
        Bz = self.vqvae_Bz.decoder(codes)

        out = torch.cat([T, vmic, v, Bx, By, Bz], dim=1)
                
        return out
    
    def synth(self, model_in):    
                
        model = np.zeros((80, 8))
        model[:, 0] = tau
        model[:, 1] = model_in[0, :]  # T
        model[:, 2] = -np.ones(80)
        model[:, 3] = model_in[1, :]  # vmic
        model[:, 4] = model_in[2, :]  # v
        model[:, 5] = model_in[3, :]  # Bx
        model[:, 6] = model_in[4, :]  # By
        model[:, 7] = model_in[5, :]  # Bz

        self.mod.atmospheres['ph1'].set_parameters(model, 1.0, 0.0)
        
        self.mod.synthesize()

        return np.copy(self.mod.spectrum['spec1'].stokes)

    def test(self, mode='sample', montecarlo=1):
        self.model.eval()
        
        t = tqdm(self.test_loader)
        loss_avg = 0.0

        target_indices = []
        output_indices = []

        target_model = []
        output_model = []

        stokes_target = []

        with torch.no_grad():
            for batch_idx, (stokesI, stokesQ, stokesU, stokesV, T, vmic, v, Bx, By, Bz) in enumerate(t):
                stokesI = stokesI.to(self.device)
                stokesQ = stokesQ.to(self.device)
                stokesU = stokesU.to(self.device)
                stokesV = stokesV.to(self.device)

                stokes_target.append(torch.cat((stokesI, stokesQ, stokesU, stokesV), dim=1).cpu().numpy())
                
                T = T.to(self.device)
                vmic = vmic.to(self.device)
                v = v.to(self.device)
                Bx = Bx.to(self.device)
                By = By.to(self.device)
                Bz = Bz.to(self.device)
                
                stokesI_enc = self.vqvae_stokesI.encode(stokesI)
                stokesQ_enc = self.vqvae_stokesQ.encode(stokesQ)
                stokesU_enc = self.vqvae_stokesU.encode(stokesU)
                stokesV_enc = self.vqvae_stokesV.encode(stokesV)

                T_enc = self.vqvae_T.encode(T)
                vmic_enc = self.vqvae_vmic.encode(vmic)
                v_enc = self.vqvae_v.encode(v)
                Bx_enc = self.vqvae_Bx.encode(Bx)
                By_enc = self.vqvae_By.encode(By)
                Bz_enc = self.vqvae_Bz.encode(Bz)

                # Concatenate all Stokes parameters
                stokes_enc = torch.cat((stokesI_enc, stokesQ_enc, stokesU_enc, stokesV_enc), dim=1)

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
                
                    # Predict and remove the SOS token
                    pred = self.model.predict_with_cache(stokes_enc, 
                                            SOS_token=self.sos_model, 
                                            EOS_token=self.eos_model, 
                                            max_length=10*6+1, 
                                            mode=mode, 
                                            montecarlo=montecarlo)[:, :, 1:]

                b, m, n = pred.shape
                pred = rearrange(pred, 'b m n -> (b m) n')  # Flatten the batch and montecarlo dimensions

                # Remove EOS token if it is present
                pred = pred[:, :-1]
                pred[pred == self.eos_model] = 200
                pred[pred == self.sos_model] = 200
                
                # Decode the output using the VQ-VAE removing the EOS                
                decode_target = self.decode(tgt_output[:, :-1])
                decode_output = self.decode(pred)

                decode_output = rearrange(decode_output, '(b m) c l -> b m c l', b=b, m=m)

                target_model.append(decode_target.cpu().numpy())
                output_model.append(decode_output.cpu().numpy())
                                
                target_indices.append(tgt_output.cpu().numpy())
                output_indices.append(pred.cpu().numpy())
                
        target_indices = np.concatenate(target_indices, axis=0)
        output_indices = np.concatenate(output_indices, axis=0)

        target_model = np.concatenate(target_model, axis=0)
        output_model = np.concatenate(output_model, axis=0)

        target_stokes = np.concatenate(stokes_target, axis=0)

        target_model = 0.5 * (target_model + 1.0) * (self.model_max[None, :, None] - self.model_min[None, :, None]) + self.model_min[None, :, None]
        output_model = 0.5 * (output_model + 1.0) * (self.model_max[None, None, :, None] - self.model_min[None, None, :, None]) + self.model_min[None, None, :, None]

        # I, Q/I, U/I, V/I
        target_stokes = 0.5 * (target_stokes + 1.0) * (self.stokes_max[None, :, None] - self.stokes_min[None, :, None]) + self.stokes_min[None, :, None]

        # I, Q, U, V
        target_stokes[:, 1:, :] = target_stokes[:, 1:, :] * target_stokes[:, 0:1, :]
            
        return target_model, output_model, target_indices, output_indices, target_stokes

if (__name__ == '__main__'):

    pl.close('all')
    
    compute = True

    tau = np.linspace(1.5, -7.5, 80)

    if compute:
        n_montecarlo = 100
        # deepnet = Testing(checkpoint='weights_model_fp32/2025-06-02-12:13:27.best.pth', batch_size=8, sigma_noise=1e-3)
        deepnet = Testing(checkpoint='weights_model_fp16/2025-06-25-18:57:24.best.pth', batch_size=8, sigma_noise=1e-3)
        target, output, target_indices, output_indices, target_stokes = deepnet.test(mode='sample', montecarlo=n_montecarlo)

        deepnet = Testing(checkpoint='weights_model_fp16/2025-06-25-18:57:24.best.pth', batch_size=8, sigma_noise=1e-3)
        _, output_greedy, _, _, _ = deepnet.test(mode='argmax')
        
        # # Synthesizing Stokes    
        # resynth_stokes = []
        # resynth_greedy = []
        # resynth_target = []
        # for j in tqdm(range(8)):

        #     # Synthesize the Stokes parameters in the target model. It should be equal to the target Stokes (check)
        #     stokes = deepnet.synth(target[j, :, :])
        #     resynth_target.append(stokes[None, :, :])

        #     stokes = deepnet.synth(output_greedy[j, 0, :, :])
        #     resynth_greedy.append(stokes[None, :, :])

        #     tmp = []
        #     for k in range(n_montecarlo):
                
        #         stokes = deepnet.synth(output[j, k, :, :])            
        #         tmp.append(stokes[None, None, :, :])
                
        #     tmp = np.concatenate(tmp, axis=1)
        #     resynth_stokes.append(tmp)

        # resynth_stokes = np.concatenate(resynth_stokes, axis=0)
        # resynth_target = np.concatenate(resynth_target, axis=0)
        # resynth_greedy = np.concatenate(resynth_greedy, axis=0)

        np.savez('validation.npz', target=target, 
                output=output, 
                target_stokes=target_stokes, 
                # resynth_stokes=resynth_stokes, 
                # resynth_target=resynth_target,
                # resynth_greedy=resynth_greedy,
                output_greedy=output_greedy)
    
    else:
        tmp = np.load('validation.npz')
        target = tmp['target']
        output = tmp['output']
        target_stokes = tmp['target_stokes']
        # resynth_stokes = tmp['resynth_stokes']
        # resynth_target = tmp['resynth_target']
        # resynth_greedy = tmp['resynth_greedy']
        output_greedy = tmp['output_greedy']
    

    # fig, ax = pl.subplots(nrows=4, ncols=8, figsize=(16, 16), sharex=True, sharey='row', tight_layout=True)
    
    # for i in range(4):
    #     for j in range(8):            

    #         for k in range(n_montecarlo):
    #             ax[i, j].plot(resynth_stokes[j, k, i, :], color='C1', alpha=np.sqrt(1.0/n_montecarlo))

    #         ax[i, j].plot(target_stokes[j, i, :])
    #         ax[i, j].plot(resynth_target[j, i, :], color='C2')
            
            

    fig, ax = pl.subplots(nrows=6, ncols=8, figsize=(16, 16), sharex=True, sharey='row', tight_layout=True)
    

    ymin = [2500.0, 0.0, -7.0, -1500.0, -1500.0, -1500.0]
    ymax = [10000.0, 2.5, 7.0, 1500.0, 1500.0, 1500.0]    
    labels = ['T', 'vmic', 'v', 'Bx', 'By', 'Bz']

    for i in range(6):
        for j in range(8):
            pct = np.percentile(output[j, :, i, :], 
                             [50.0 - 95 / 2.0, 50.0 - 68 / 2.0, 
                              50.0, 50.0 + 68 / 2.0, 50.0 + 95 / 2.0], axis=0)
                        
            ax[i, j].plot(tau, target[j, i, :], label='Target')            

            # ax[i, j].plot(tau, pct[2, :], label='Output', linestyle='--')
            # ax[i, j].fill_between(tau, pct[1, :], pct[3, :], color='C1', alpha=0.5)
            # ax[i, j].fill_between(tau, pct[0, :], pct[4, :], color='C1', alpha=0.5)

            for k in range(n_montecarlo):
                ax[i, j].plot(tau, output[j, k, i, :], label='Output', color='C1', alpha=np.sqrt(1.0/n_montecarlo))

            ax[i, j].set_ylim(ymin[i], ymax[i])
            ax[i, j].set_xlim(-7.0, 1.5)
        ax[i, 0].set_ylabel(labels[i], fontsize=14)
