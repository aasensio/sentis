import numpy as np
import h5py
from sample import GP
from tqdm import tqdm

gp = GP(bc_type='clamped')

which = 'testing'

if which == 'training':
    n_models = 1000000

    print("Total number of training models: ", n_models)

    models = []
    for i in tqdm(range(n_models)):
        model, length, index, eff = gp.sample_model(n_samples=1)
        models.append(model)

    models = np.concatenate(models, axis=0)

    # logtau, T, Pe, vmic, v, Bx, By, Bz
    models = np.transpose(models[:, :, ::-1], (0, 2, 1))

    ff = np.ones((n_models,), dtype=np.float64)
    vmac = np.zeros((n_models,), dtype=np.float64)

    f = h5py.File('models_training.h5', 'w')
    db_model = f.create_dataset('model', models.shape, dtype=np.float32)
    db_ff = f.create_dataset('ff', ff.shape, dtype=np.float32)
    db_vmac = f.create_dataset('vmac', vmac.shape, dtype=np.float32)
    db_model[:] = models.astype('float32')
    db_ff[:] = ff.astype('float32')
    db_vmac[:] = vmac.astype('float32')
    f.close()

if which == 'validation':

    n_models = 10000

    print("Total number of validation models: ", n_models)

    models = []
    for i in tqdm(range(n_models)):
        model, length, index, eff = gp.sample_model(n_samples=1)
        models.append(model)

    models = np.concatenate(models, axis=0)

    # logtau, T, Pe, vmic, v, Bx, By, Bz
    models = np.transpose(models[:, :, ::-1], (0, 2, 1))

    ff = np.ones((n_models,), dtype=np.float64)
    vmac = np.zeros((n_models,), dtype=np.float64)

    f = h5py.File('models_validation.h5', 'w')
    db_model = f.create_dataset('model', models.shape, dtype=np.float32)
    db_ff = f.create_dataset('ff', ff.shape, dtype=np.float32)
    db_vmac = f.create_dataset('vmac', vmac.shape, dtype=np.float32)
    db_model[:] = models.astype('float32')
    db_ff[:] = ff.astype('float32')
    db_vmac[:] = vmac.astype('float32')
    f.close()

if which == 'testing':    
    n_models = 10000

    print("Total number of testing models: ", n_models)

    models = []
    for i in tqdm(range(n_models)):
        model, length, index, eff = gp.sample_model(n_samples=1)
        models.append(model)

    models = np.concatenate(models, axis=0)

    # logtau, T, Pe, vmic, v, Bx, By, Bz
    models = np.transpose(models[:, :, ::-1], (0, 2, 1))

    ff = np.ones((n_models,), dtype=np.float64)
    vmac = np.zeros((n_models,), dtype=np.float64)

    f = h5py.File('models_testing.h5', 'w')
    db_model = f.create_dataset('model', models.shape, dtype=np.float32)
    db_ff = f.create_dataset('ff', ff.shape, dtype=np.float32)
    db_vmac = f.create_dataset('vmac', vmac.shape, dtype=np.float32)
    db_model[:] = models.astype('float32')
    db_ff[:] = ff.astype('float32')
    db_vmac[:] = vmac.astype('float32')
    f.close()

