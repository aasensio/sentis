import numpy as np
import matplotlib.pyplot as pl
import glob
from scipy.interpolate import CubicSpline

def add_boundary_knots(spline):
    """
    Add knots infinitesimally to the left and right.

    Additional intervals are added to have zero 2nd and 3rd derivatives,
    and to maintain the first derivative from whatever boundary condition
    was selected. The spline is modified in place.
    """
    # determine the slope at the left edge
    leftx = spline.x[0]
    lefty = spline(leftx)
    leftslope = spline(leftx, nu=1)

    # add a new breakpoint just to the left and use the
    # known slope to construct the PPoly coefficients.
    leftxnext = np.nextafter(leftx, leftx - 1)
    leftynext = lefty + leftslope*(leftxnext - leftx)
    leftcoeffs = np.array([0, 0, leftslope, leftynext])
    spline.extend(leftcoeffs[..., None], np.r_[leftxnext])

    # repeat with additional knots to the right
    rightx = spline.x[-1]
    righty = spline(rightx)
    rightslope = spline(rightx,nu=1)
    rightxnext = np.nextafter(rightx, rightx + 1)
    rightynext = righty + rightslope * (rightxnext - rightx)
    rightcoeffs = np.array([0, 0, rightslope, rightynext])
    spline.extend(rightcoeffs[..., None], np.r_[rightxnext])

def read_model(filename):
    tmp = np.loadtxt(filename, skiprows=4)
    return tmp[::-1, :]
    
files = glob.glob('*.1d')

pl.close('all')

xnew = np.linspace(-7.5, 1.5, 82)

fig, ax = pl.subplots(nrows=5, ncols=6, figsize=(10, 10))
fig2, ax2 = pl.subplots(nrows=5, ncols=6, figsize=(10, 10))

for i, file in enumerate(files):
    model = read_model(file)

    natural = CubicSpline(model[:, 0], model[:, 1], bc_type='natural')    
    add_boundary_knots(natural)
    Tnew = natural(xnew)

    natural = CubicSpline(model[:, 0], model[:, 1], bc_type='natural')    
    add_boundary_knots(natural)
    vmic = natural(xnew)
    
    ax.flat[i].plot(model[:, 0], model[:, 1], 'o', label=file)
    ax.flat[i].plot(xnew, natural(xnew), label=file + ' spline')
    ax.flat[i].set_ylim([0, 15000])
    ax.flat[i].set_title(file)

    natural = CubicSpline(model[:, 0], model[:, 3], bc_type='natural')
    # extend the natural natural spline with linear extrapolating knots
    add_boundary_knots(natural)

    ax2.flat[i].plot(model[:, 0], model[:, 3], 'o', label=file)
    ax2.flat[i].plot(xnew, natural(xnew), label=file + ' spline')
    ax2.flat[i].set_ylim([0, 5])
    ax2.flat[i].set_title(file)