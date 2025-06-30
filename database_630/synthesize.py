import hazel

which = 'training'

if which == 'training':
    filename = 'config_training.ini'

if which == 'validation':
    filename = 'config_validation.ini'

if which == 'testing':
    filename = 'config_testing.ini'

iterator = hazel.Iterator(use_mpi=True)
rank = iterator.get_rank()
mod = hazel.Model(filename, rank=rank)
iterator.use_model(model=mod)
iterator.run_all_pixels()
