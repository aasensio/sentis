import torch
import torch.utils.data
import h5py
import numpy as np
from astropy.io import fits

def normalize_input(x, xmin, xmax):
    return 2.0 * (x - xmin) / (xmax - xmin) - 1.0

def denormalize_output(x, xmin, xmax):
    return 0.5 * (x + 1.0) * (xmax - xmin) + xmin

def symlog(x):
    return np.sign(x) * np.log(np.abs(x) + 1)

class DatasetStokes(torch.utils.data.Dataset):
    """
    Dataset class that will provide data during training. Modify it accordingly
    for your dataset. This one shows how to do augmenting during training for a 
    very simple training set    
    """
    def __init__(self, filename, good_profiles_filename, parameter='I', sigma_noise=0.0):
        """
        Very simple training set made of 200 Gaussians of width between 0.5 and 1.5
        We later augment this with a velocity and amplitude.
        
        Args:
            n_training (int): number of training examples including augmenting
        """
        super(DatasetStokes, self).__init__()

        self.sigma_noise = sigma_noise

        # Read the file with the Stokes profiles
        f = fits.open(f'../database_caii/{filename}')

        ind = np.load(f'../database_630/{good_profiles_filename}')
        
        # Models contain the following parameters:
        # logtau, T, Pe, vmic, v, Bx, By, Bz
        print("Reading Stokes profiles from file (cutting to 96 points)...")
        self.stokes = np.copy(f[0].data[:, 3:-2, :])
        f.close()

        # Using database_caii/close_to_hsra.py, we have verified that the model
        # closest to HSRA has index 126374
        self.normalization = 2.2456981e-05 # The continuum Stokes I parameter from the training set stokes[126374, -1, 0]        
        
        print("Selecting good profiles...")
        self.stokes = self.stokes[ind, ...] / self.normalization

        # Noise can be added to synthetic profiles 
        self.add_noise = np.ones(self.stokes.shape[0], dtype=bool)

        self.n_training = self.stokes.shape[0]       

        # The parameters are:
        # T, vmic, v, Bx, By, Bz
        dict = {'I': 0, 'Q': 1, 'U': 2, 'V': 3}

        self.index_parameter = dict[parameter]
        
        self.lower = np.array([0.0, -1e-2, -1e-2, -1e-2])
        self.upper = np.array([2.5, 1e-2, 1e-2, 1.e-2])
                
    def __getitem__(self, index):

        # Return Stokes I
        if self.index_parameter == 0:
            out = self.stokes[index, :, self.index_parameter]
            if self.sigma_noise != 0 and self.add_noise[index]:
                out += np.random.normal(0, self.sigma_noise, out.shape)
            out = normalize_input(out, self.lower[self.index_parameter], self.upper[self.index_parameter])

        # Return Stokes QUV normalized to Stokes I
        if self.index_parameter >= 1:
            out = self.stokes[index, :, self.index_parameter]
            if self.sigma_noise != 0 and self.add_noise[index]:
                out += np.random.normal(0, self.sigma_noise, out.shape)
            out /= self.stokes[index, :, 0]
            out = normalize_input(out, self.lower[self.index_parameter], self.upper[self.index_parameter])
        
        return out[None, :].astype('float32')

    def __len__(self):
        return self.n_training
    
class DatasetModel(torch.utils.data.Dataset):
    """
    Dataset class that will provide data during training. Modify it accordingly
    for your dataset. This one shows how to do augmenting during training for a 
    very simple training set    
    """
    def __init__(self, filename, good_profiles_filename, parameter='T'):
        """
        Very simple training set made of 200 Gaussians of width between 0.5 and 1.5
        We later augment this with a velocity and amplitude.
        
        Args:
            n_training (int): number of training examples including augmenting
        """
        super(DatasetModel, self).__init__()

        f = h5py.File(f'../database_models/{filename}', 'r')

        ind = np.load(f'../database_models/{good_profiles_filename}')

        # Models contain the following parameters:
        # logtau, T, Pe, vmic, v, Bx, By, Bz
        print("Reading models from file...")
        self.models = np.copy(f['model'][:])
        f.close()
        
        print("Selecting good profiles...")
        self.models = self.models[ind, ...]

        self.models = np.transpose(self.models, (0, 2, 1))
        
        self.n_training = self.models.shape[0]       

        # The parameters are:
        # T, vmic, v, Bx, By, Bz
        dict = {'T': 1, 'vmic': 3, 'v': 4, 'Bx': 5, 'By': 6, 'Bz': 7}

        self.index_parameter = dict[parameter]
        
        self.lower = np.array([-1.0, 2000, -1.0, 0.0, -10.0, 0.0, -1000.0, -1000.0])
        self.upper = np.array([-1.0, 25000, -1.0, 3.0, 10.0, 1000.0, 1000.0, 1000.0])
                
    def __getitem__(self, index):

        out = self.models[index, self.index_parameter, :]
        out = normalize_input(out, self.lower[self.index_parameter], self.upper[self.index_parameter])
        
        return out[None, :].astype('float32')

    def __len__(self):
        return self.n_training