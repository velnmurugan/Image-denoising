import tensorflow as tf
import n2v
from n2v.models import N2VConfig, N2V
import numpy as np
from csbdeep.utils import plot_history
from n2v.utils.n2v_utils import manipulate_val_data
from n2v.internals.N2V_DataGenerator import N2V_DataGenerator
from matplotlib import pyplot as plt
import urllib
import os
import zipfile
from matplotlib import pyplot as plt
from matplotlib.image import imread, imsave
from csbdeep.io import save_tiff_imagej_compatible
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# We create our DataGenerator-object.
# It will help us load data and extract patches for training and validation.
datagen = N2V_DataGenerator()
# METHOD 1: Loading images using load_imgs_from_directory method
# We load all the '.tiff' files from the directory.
# The function will return a list of images (numpy arrays).
imgs = datagen.load_imgs_from_directory(directory="n2v/", filter='*.tiff', dims='YXC')  # YXC for 3D

# Let's look at the shape of the image
print('shape of loaded images: ', imgs[0].shape)
# If the image has four color channels (stored in the last dimension): RGB and Aplha.
# We are not interested in Alpha and will get rid of it.
imgs[0] = imgs[0][..., :3]
print('shape without alpha:    ', imgs[0].shape)
print('The data type of the first image is: ', imgs[0].dtype)
print(len(imgs))
print(imgs[0].shape)
print(imgs[0].dtype)
# Let's look at the image.
plt.figure()
plt.imshow(imgs[0][0, :, :, :])
plt.show()
patch_size = 64
# Patches are extracted from all images and combined into a single numpy array
patch_shape = (patch_size, patch_size)
patches = datagen.generate_patches_from_list(imgs, shape=patch_shape)

print(patches.shape)
# Patches are created so they do not overlap.
# (Note: this is not the case if you specify a number of patches. See the docstring for details!)
# Non-overlapping patches enable us to split them into a training and validation set.
train_val_split = int(patches.shape[0] * 0.8)
X = patches[:train_val_split]
X_val = patches[train_val_split:]

print(X.shape)
print(X.dtype)
print(X_val.shape)

# Just in case you don't know how to access the docstring of a method:
datagen.generate_patches_from_list
# Let's look at two patches.
plt.figure(figsize=(14, 7))
plt.subplot(1, 2, 1)
plt.imshow(X[0, ...])
plt.title('Training Patch')
plt.subplot(1, 2, 2)
plt.imshow(X_val[0, ...])
plt.title('Validation Patch')

# train_steps_per_epoch is set to (number of training patches)/(batch size), like this each training patch
# is shown once per epoch.
train_batch = 32
config = N2VConfig(X, unet_kern_size=3, unet_n_first=64, unet_n_depth=3,
                   train_steps_per_epoch=int(X.shape[0]/train_batch),
                   train_epochs=5, train_loss='mse', batch_norm=True,
                   train_batch_size=train_batch, n2v_perc_pix=0.198,
                   n2v_patch_shape=(patch_size, patch_size),
                   n2v_manipulator='uniform_withCP',
                   n2v_neighborhood_radius=5, single_net_per_channel=False)

# Let's look at the parameters stored in the config-object.
vars(config)

# a name used to identify the model --> change this to something sensible!
model_name = 'n2v_2D_mosquito'
# the base directory in which our model will live
basedir = 'models'
# We are now creating our network model.
model = N2V(config, model_name, basedir=basedir)

# We are ready to start training now.
history = model.train(X, X_val)
print(sorted(list(history.history.keys())))
plt.figure(figsize=(16, 5))
plot_history(history, ['loss', 'val_loss'])

# Denoising images using the trained model
# A previously trained model is loaded by creating a new N2V-object without providing a 'config'.
model_name = 'n2v_2D_mosquito'
basedir = 'models'
model = N2V(config=None, name=model_name, basedir=basedir)

# We load the data we want to process.
img = imread('n2v/small.tiff')
print(img.dtype)

# Here we denoise the image (predict)
# The parameter 'n_tiles' can be used if images are to big for the GPU memory.
# If we do not provide the n_tiles' parameter the system will automatically try to find an appropriate tiling.
# This can take longer.
pred = model.predict(img, axes='YXC')

print(pred.shape)

# Let's look at the results.
plt.figure(figsize=(16, 8))
plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title('Input')
plt.subplot(1, 2, 2)
plt.imshow(pred)
plt.title('Prediction')
save_tiff_imagej_compatible('pred_train.tiff', pred, axes='YXC')
