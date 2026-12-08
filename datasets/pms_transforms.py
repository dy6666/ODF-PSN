import torch
import random
import numpy as np
from skimage.transform import resize
random.seed(0)
np.random.seed(0)

def arrayToTensor(array):
    if array is None:
        return array
    array = np.transpose(array, (2, 0, 1))
    tensor = torch.from_numpy(array)
    return tensor.float()

def rgbToGray(img):
    h, w, c = img.shape
    img = img[:,:,0] * 0.229 + img[:,:,1] * 0.587 + img[:,:,2] * 0.114
    return img.reshape(h, w, 1)

def normalToMask(normal, thres=0.01):
    """
    Due to the numerical precision of uint8, [0, 0, 0] will save as [127, 127, 127] in gt normal,
    When we load the data and rescale normal by N / 255 * 2 - 1, the [127, 127, 127] becomes 
    [-0.003927, -0.003927, -0.003927]
    """
    mask = (np.square(normal).sum(2, keepdims=True) > thres).astype(np.float32)
    return mask

def randomCrop(inputs, target, size):
    if not __debug__: print('RandomCrop: input, target', inputs.shape, target.shape, size)
    h, w, _ = inputs.shape
    c_h, c_w = size
    if h == c_h and w == c_w:
        return inputs, target
    x1 = random.randint(0, w - c_w)
    y1 = random.randint(0, h - c_h)
    inputs = inputs[y1: y1 + c_h, x1: x1 + c_w]
    target = target[y1: y1 + c_h, x1: x1 + c_w]
    return inputs, target

def rescale(inputs, target, size):
    if not __debug__: print('Rescale: Input, target', inputs.shape, target.shape, size)
    in_h, in_w, _ = inputs.shape
    h, w = size
    if h != in_h or w != in_w:
        inputs = resize(inputs, size, order=1, mode='reflect')
        target = resize(target, size, order=1, mode='reflect')
    return inputs, target

def randomNoiseAug(inputs, noise_level=0.05):
    if not __debug__: print('RandomNoiseAug: input, noise level', inputs.shape, noise_level)
    noise = np.random.random(inputs.shape)
    noise = (noise - 0.5) * noise_level
    inputs += noise
    return inputs

def normalize(imgs):
    hig, low = 0.2, 0.02
    h, w, c = imgs[0].shape
    imgs = [img.reshape(-1, 1) for img in imgs]
    img = np.hstack(imgs)
    norm = np.sqrt((img * img).clip(0.0).sum(1))
    img = img / (norm.reshape(-1,1) + 1e-10)
    imgs = np.split(img, img.shape[1], axis=1)
    imgs = [img.reshape(h, w, -1) for img in imgs]
    return imgs

def heightAndshallowMask(imgs, tem_mask, low, hig):
    h, w, c = imgs[0].shape
    # masks = []
    high_masks = []
    low_masks = []
    for img in imgs:
        mask = np.zeros((h, w), dtype=np.uint8)
        r, g, b = img[:,:,0], img[:,:,1], img[:,:,2]
        # condition = (r > hig) | (r < low) | (g > hig) | (g < low) | (b > hig) | (b < low)
        condition = (r > hig) | (b > hig) | (g > hig) | ((r < low) & (g < low) & (b < low))
        mask[condition] = 1.0
        mask[~condition] = 0
        h_mask = np.expand_dims(mask, axis=-1) * tem_mask
        l_mask = tem_mask - h_mask
        high_masks.append(h_mask)
        low_masks.append(l_mask)
    
    return high_masks, low_masks
