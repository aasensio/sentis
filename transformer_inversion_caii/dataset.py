import torch
import torch.utils.data
import h5py
import numpy as np
from astropy.io import fits

def normalize_input(x, xmin, xmax):
    return 2.0 * (x - xmin) / (xmax - xmin) - 1.0

def denormalize_output(x, xmin, xmax):
    return 0.5 * (x + 1.0) * (xmax - xmin) + xmin

class Dataset(torch.utils.data.Dataset):
    """
    Dataset class that will provide data during training. Modify it accordingly
    for your dataset. This one shows how to do augmenting during training for a 
    very simple training set    
    """
    def __init__(self, filename_stokes, filename_model, good_profiles_filename, n_training=None, sigma_noise=0.0):
        """
        Very simple training set made of 200 Gaussians of width between 0.5 and 1.5
        We later augment this with a velocity and amplitude.
        
        Args:
            n_training (int): number of training examples including augmenting
        """
        super(Dataset, self).__init__()

        self.sigma_noise = sigma_noise

        # Read the file with the Stokes profiles
        f = fits.open(f'../database_caii/{filename_stokes}')
        ind = np.load(f'../database_630/{good_profiles_filename}')

        print("Reading Stokes profiles from file (cutting to 96 points)...")
        self.stokes = np.copy(f[0].data[:, 3:-2, :])
        f.close()

        # Using database_caii/close_to_hsra.py, we have verified that the model
        # closest to HSRA has index 126374
        self.normalization = 2.2456981e-05 # The continuum Stokes I parameter from the training set stokes[126374, -1, 0]        
                

        f_model = h5py.File(f'../database_models/{filename_model}', 'r')
        
        # Models contain the following parameters:
        # logtau, T, Pe, vmic, v, Bx, By, Bz
        print("Reading models from file...")        
        self.model = f_model['model'][:]

        print("Selecting good profiles...")
        self.model = self.model[ind, ...]        
        self.stokes = self.stokes[ind, ...] / self.normalization
        
        self.model = np.transpose(self.model, (0, 2, 1))
        
        if n_training is None:
            self.n_training = self.stokes.shape[0]
        else:
            self.n_training = n_training
                
        self.lower_stokesI = 0.0
        self.upper_stokesI = 2.5

        self.lower_stokesQ = -1e-2
        self.upper_stokesQ = 1e-2

        self.lower_stokesU = -1e-2
        self.upper_stokesU = 1e-2

        self.lower_stokesV = -1e-2
        self.upper_stokesV = 1e-2

        self.lower_T = 2000
        self.upper_T = 25000

        self.lower_vmic = 0.0
        self.upper_vmic = 3.0

        self.lower_v = -10.0
        self.upper_v = 10.0

        self.lower_Bx = 0.0
        self.upper_Bx = 1000.0

        self.lower_By = -1000.0
        self.upper_By = 1000.0

        self.lower_Bz = -1000.0
        self.upper_Bz = 1000.0
                
    def __getitem__(self, index):

        # Add noise and normalize Stokes QUV by Stokes I
        out_stokesI = self.stokes[index, :, 0]
        if self.sigma_noise != 0:
            out_stokesI += np.random.normal(0, self.sigma_noise, out_stokesI.shape)

        out_stokesQ = self.stokes[index, :, 1]
        if self.sigma_noise != 0:
            out_stokesQ += np.random.normal(0, self.sigma_noise, out_stokesQ.shape)
        out_stokesQ /= out_stokesI

        out_stokesU = self.stokes[index, :, 2]
        if self.sigma_noise != 0:
            out_stokesU += np.random.normal(0, self.sigma_noise, out_stokesU.shape)
        out_stokesU /= out_stokesI

        out_stokesV = self.stokes[index, :, 3]
        if self.sigma_noise != 0:
            out_stokesV += np.random.normal(0, self.sigma_noise, out_stokesV.shape)
        out_stokesV /= out_stokesI

        out_stokesI = normalize_input(out_stokesI, self.lower_stokesI, self.upper_stokesI)        
        out_stokesQ = normalize_input(out_stokesQ, self.lower_stokesQ, self.upper_stokesQ)
        out_stokesU = normalize_input(out_stokesU, self.lower_stokesU, self.upper_stokesU)
        out_stokesV = normalize_input(out_stokesV, self.lower_stokesV, self.upper_stokesV)

        out_T = self.model[index, 1, :]
        out_T = normalize_input(out_T, self.lower_T, self.upper_T)

        out_vmic = self.model[index, 3, :]
        out_vmic = normalize_input(out_vmic, self.lower_vmic, self.upper_vmic)

        out_v = self.model[index, 4, :]
        out_v = normalize_input(out_v, self.lower_v, self.upper_v)

        out_Bx = self.model[index, 5, :]
        out_By = self.model[index, 6, :]
        out_Bz = self.model[index, 7, :]
        out_Bx = normalize_input(out_Bx, self.lower_Bx, self.upper_Bx)
        out_By = normalize_input(out_By, self.lower_By, self.upper_By)
        out_Bz = normalize_input(out_Bz, self.lower_Bz, self.upper_Bz)
        
        return out_stokesI[None, :].astype('float32'), out_stokesQ[None, :].astype('float32'), out_stokesU[None, :].astype('float32'), out_stokesV[None, :].astype('float32'), out_T[None, :].astype('float32'), out_vmic[None, :].astype('float32'), out_v[None, :].astype('float32'), out_Bx[None, :].astype('float32'), out_By[None, :].astype('float32'), out_Bz[None, :].astype('float32')

    def __len__(self):
        return self.n_training