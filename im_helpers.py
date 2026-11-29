import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi

import skimage.io as io
import skimage.draw as draw
import skimage.exposure as exp
import skimage.color as color
import skimage.filters as filters
import skimage.morphology as morph
import skimage.measure as measure
import skimage.restoration as rest
import skimage.util as util
from tifffile import imread, imwrite

import scipy.signal as sig
import scipy.ndimage as ndi

from copy import deepcopy as cp

def rekt(x, y, size, alpha=0.5, color='red'):
    r = plt.Rectangle(
        (x, y), size, size, alpha=alpha, color=color)
    r.set_clip_on(False)

    return r

def twoface(img1, img2):
    shapes = [ img.shape for img in ( img1, img2 ) ]
    
    assert shapes[0][:2] == shapes[1][:2]
    
    split = np.zeros_like(img1)

    y, x = img1.shape[:2]

    hx = x//2

    split[:, 0:hx] = img1[:, 0:hx]
    split[:, hx:x] = img2[:, hx:x]

    assert split.shape == img1.shape

    return split

def bna(img1, img2, y, x, size=100):
    img1, img2 = [ color.gray2rgb(arr)
                   if arr.ndim == 2 else arr
                   for arr in (img1, img2) ]

    assert img1.shape[-1] == img2.shape[-1]
    
    crop = (
        slice(y, y+size),
        slice(x, x+size)
    )
    
    fig = plt.figure(figsize=(10, 5))
    gs = fig.add_gridspec(2, 2)
    
    ax_big = fig.add_subplot(gs[:, 0])
    ax_1 = fig.add_subplot(gs[1, 1])
    ax_2 = fig.add_subplot(gs[0, 1])

    img_comp = twoface(img1, img2)
    
    ax_big.imshow(img_comp)

    r = rekt(x, y, size)
    ax_big.add_patch(r)
    
    ax_big.set_title("Full Image")
    
    ax_1.imshow(img1[crop]); ax_1.set_title("Before"), ax_1.axis('off')
    ax_2.imshow(img2[crop]); ax_2.set_title("After"), ax_2.axis('off')

    plt.show()
    plt.close()

def get_ratios(
    img,
    y, x,
    size=100,
    show=False,
):
    img_ = cp(img)
    _crop = (
        slice(y, y+size),
        slice(x, x+size)
    )
    
    crop = img_[_crop]
    
    ratios = []
    for ch in np.unstack(crop, axis=-1):
        mean = np.mean(ch)
        ratio = mean / 1
        ratios.append(ratio)
    
    if show:
        fig, ax = plt.subplots(1,2, layout='constrained')
        fig.suptitle("Color correction region")
        
        ax[0].imshow(img)
        
        r = rekt(x, y, size)
        ax[0].add_patch(r)
        
        ax[1].imshow(crop); ax[1].axis('off')
        
        plt.show()
        plt.close()
    
    return ratios

def color_correct(
    img,
    ratios=(1,1,1),
):  
    corr_chs = [
        img[...,i] / ratios[i]
        for i in range(3)
    ]
    
    corr = np.stack(corr_chs, axis=-1)
    corr = np.clip(corr, 0, 1)
    
    return corr

def dn(
    ch,
    fast_mode=False,
    patch_size=5,
    patch_distance=6,
    decay=0.9
): 
    dn_kw = dict(
        patch_size=patch_size,
        patch_distance=patch_distance,
        fast_mode=fast_mode
    )
        
    sigma = rest.estimate_sigma(ch)
    
    dn = rest.denoise_nl_means(
        ch, h=(sigma*decay), **dn_kw
    )

    return dn

def prep_pol(
    img,
    equalize=True,
    denoise=True,
    dn_fast=True,
    opening_radius=2,
    erosion_radius=1,
    min_sat=0.2,
    max_size=75,
    max_obj_area=600000
):  
    hsv = color.rgb2hsv(img)
    hue, sat, val = np.unstack(hsv, axis=-1)

    if equalize:
        val = exp.equalize_adapthist(val)
    
    if denoise:
        val = dn(val, fast_mode=dn_fast)
        sat = dn(sat, fast_mode=dn_fast)
    
    hsv_prep = hsv.copy()
    hsv_prep[...,2] = val
    
    thresh = filters.threshold_otsu(val)
    
    mask = val >= thresh
    mask = mask & (sat >= min_sat)
    mask = morph.remove_small_objects(mask, max_size=max_size)
    
    labelled = measure.label(mask, connectivity=2)
    props = measure.regionprops(labelled)
    keep = np.zeros_like(mask, dtype=bool)
    
    for prop in props:
        if prop.area <= max_obj_area:
            keep[labelled == prop.label] = True
            
    mask = keep

    disk_erosion = morph.disk(erosion_radius)
    disk_opening = morph.disk(opening_radius)
    
    mask_ero = ndi.binary_erosion(mask, structure=disk_erosion)
    mask = ndi.binary_opening(mask_ero, structure=disk_opening)

    rgb = color.hsv2rgb(hsv_prep)
    return hue, sat, val, rgb, mask

def entropy_mask(
    img,
    entropy_radius=5,
    close_radius=1,
    prm=0.1,
    dist=10
):
    img_c = color.rgb2gray(img)  
    img_c = util.img_as_ubyte(img_c)

    ent = filters.rank.entropy(img_c, morph.disk(entropy_radius))
    hist = list(np.histogram(ent, 30))
    min_index = list(sig.argrelextrema(hist[0], np.less))

    peaks = sig.find_peaks(hist[0], prominence=prm, distance=dist)
    n_peaks = len(peaks)

    for i in range(len(min_index[0])):
        temp_thresh = hist[1][min_index[0][i]]
        if temp_thresh > 1 and temp_thresh < 4:
            thresh_localminimal = temp_thresh

    ent_ = filters.rank.entropy(img_c, morph.disk(entropy_radius // 2))
    
    ent_filter = np.ones_like(ent_, dtype='b')

    ent_filter[ent_ < thresh_localminimal] = False

    mask_close = ndi.binary_closing(
        ent_filter,
        structure=morph.disk(close_radius)
    )

    mask_ero = ndi.binary_erosion(
        mask_close,
        structure=morph.disk(1)
    )

    mask = ndi.binary_fill_holes(mask_ero)

    lbl = measure.label(mask, connectivity=2)
    regprops = measure.regionprops(lbl)

    area_data = []
    for i, region in enumerate(regprops):
        region_mask = ( lbl == (i + 1) )
        ent_mean = np.mean(ent[region_mask])
        area_data.append(region.area * ent_mean)
    
    ranked = sorted(
        range(len(area_data)),
        key=lambda i: area_data[i],
        reverse=True
    )
    
    top_indices = ranked[:n_peaks]
    
    for index in top_indices:
        max_mask = ( lbl == (index + 1) )

    max_index = area_data.index(max(area_data))
    max_mask = ( lbl == (max_index + 1) )
    
    return img_c, max_mask

def segment(h):
    red =       ((h >= 2/255) & (h <= 9/255)) | ((h >= 230/255) & (h <= 1.0))
    orange =    ((h >=10/255)) & ((h <= 38/255))
    yellow =    ((h >= 39/255) & (h <= 51/255))
    green =     ((h >= 52/255) & (h <= 128/255))

    return red, orange, yellow, green

def mask_pol(img):
    v, h, m = thresh_pol(img)
    seg = segment(h)

    masks = []
    for s in seg:
        s_mask = s * m
        thr = filters.threshold_otsu(s_mask)
        s_thr = s_mask > thr
        masks.append(s_thr)

    return masks, v, h, m