import h5py
import numpy as np

f = h5py.File('stokes_training.h5', 'r')

ind = np.where(f['spec1']['stokes'][:,0,0,0] < 1.3)[0]

np.save('good_profiles_training.npy', ind)

f = h5py.File('stokes_validation.h5', 'r')

ind = np.where(f['spec1']['stokes'][:,0,0,0] < 1.3)[0]

np.save('good_profiles_validation.npy', ind)

f = h5py.File('stokes_testing.h5', 'r')

ind = np.where(f['spec1']['stokes'][:,0,0,0] < 1.3)[0]

np.save('good_profiles_testing.npy', ind)
