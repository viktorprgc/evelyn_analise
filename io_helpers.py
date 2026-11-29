import os, csv
import pandas as pd
import glob
from im_helpers import *

def get_groups(
    base_dir,
    group_names,
    dir_before=False,
    dir_after=False,
):
    groups_dict = {}

    for name in group_names:
        pattern = os.path.join(base_dir, name, '*.tif')
        
        if dir_before:
            pattern = os.path.join(base_dir, '*', name, '*.tif')
        if dir_after:
            pattern = os.path.join(base_dir, name, '*', '*.tif')
        if dir_before and dir_after:
            pattern = os.path.join(base_dir, '*', name, '*', '*.tif')
            
        print(pattern)
        matches = sorted(list(glob.glob(pattern)))
        groups_dict[name] = matches
        print("%s: %d stack(s) found" % (name, len(matches)))
        for m in matches:
            print("    %s" % m)
        
    return groups_dict

def process_field(
    pol,
    bf,
    cal_ratios=(1,1,1),
    prep_kw={},
    entropy_kw={}
):    
    if pol.mean() > bf.mean():
        return
        
    xy = []
    for y, x in [ pol.shape[:2], bf.shape[:2] ]:
        xy.append((y, x))
       
    assert xy[1] == xy[0]

    row = pd.Series()

    pol, bf  = [ 
        color_correct(arr, ratios=cal_ratios)
        for arr in [ pol, bf ]
    ]

    hue, sat, val, pol_proc, pol_mask = prep_pol(pol, **prep_kw)
    intensity, bf_mask = entropy_mask(bf, **entropy_kw)

    results, masks = [], []

    for img_ in segment(hue):
        mask = (img_ * pol_mask)
        result = mask.sum()

        results.append(result)
        masks.append(mask)

    colors = ['red', 'orange', 'yellow', 'green']

    area_row = pd.Series()

    for key, result in zip(colors, results):
        area_row[key] = result

    area_row['polarized'] = pol_mask.sum()
    area_row['tissue'] = bf_mask.sum()

    masks.append(bf_mask)
    masks.append(pol_mask)
    
    return masks, area_row, pol_proc, bf

def process_stack(
    stack_file,
    out_path=None,
    save_imgs=False,
    proc_kw={}
):
    gp_name, individual = os.path.split(stack_file)[0].split('/')[-2:]

    stack = [
        filters.gaussian(
            util.img_as_float(arr),
            sigma=0.5,
            channel_axis=-1
        )
        for arr in imread(stack_file)
    ]
    
    n_images = len(stack)

    if not n_images % 2 == 0:
        return

    n_fields = int(n_images // 2)
    
    print(f"Read file {stack_file} with {n_fields} fields")

    stack_rows = []
    for n in range(n_fields):
        field = n + 1
        
        ib = n * 2
        ip = ib - 1
        
        bf, pol = stack[ib], stack[ip]

        print(f'Reading field {field}')

        masks, field_row, pol_proc, bf_proc = process_field(pol, bf, **proc_kw)
        
        field_row['field'] = field
        field_row['group'] = gp_name
        field_row['ind'] = individual

        stack_rows.append(field_row)
        
        vs=""
        for c, v in field_row.items():
            vs = f"{vs}|{c[0]}={v}"

        vs = f"{vs}|"
        print(vs)
        
        prefix = f"{gp_name}_{individual}_{field}"
        
        if out_path:
            plot_result(
                masks, bf, bf_proc, pol, pol_proc,
                show=False, save=save_imgs,
                path=out_path, fname=prefix
            )
                
    print(f"Processed {stack_file}")

    return stack_rows

def run_pipeline(
    groups_dict,
    out_path,
    proc_kw=dict(
        cal_ratios=(1,1,1),
        prep_kw={},
        entropy_kw={}
    ),
):
    rows = []

    os.makedirs(out_path, exist_ok=True)

    for group in groups_dict:
        group_stacks = groups_dict[group]
        n_stacks = len(group_stacks)
        print(f"Reading group {group}: {n_stacks} stacks")
        
        for i, stack_file in enumerate(group_stacks):
            stack_rows = process_stack(
                stack_file,
                out_path=out_path,
                proc_kw=proc_kw,
                save_imgs=True
              )
            
            print(f"Stack {i+1} processed")
            for field_row in stack_rows:
                rows.append(field_row)

    df = pd.DataFrame(rows)
    return df

def plot_result(
    masks, bf, bf_proc, pol, pol_proc,
    save=False, path=None, fname=None,
    show=False, fig_kw=dict(dpi=150, pad_inches=0)
):
    fig = plt.figure(constrained_layout=True)
    gs = fig.add_gridspec(1,2, width_ratios=[4,3])
    
    gs_masks = gs[0].subgridspec(nrows=3, ncols=2)
    gs_comparison = gs[1].subgridspec(nrows=2, ncols=1)
    
    for i, sub in enumerate(gs_masks):
        ax = fig.add_subplot(gs_masks[i])
        ax.imshow(masks[i])
    
    pol_gs, bf_gs = gs_comparison[0], gs_comparison[1]
    
    pol_ax = fig.add_subplot(pol_gs)
    bf_ax = fig.add_subplot(bf_gs)
    
    pol_ax.imshow(twoface(pol_proc, pol))
    bf_ax.imshow(twoface(bf_proc, bf))
    
    titles = [
        'Red mask',
        'Orange mask',
        'Yellow mask',
        'Green mask',
        'Brightfield mask',
        'Polarized mask',
        'Polarized before and after',
        'Brightfield before and after'
    ]
    
    for ax, title in zip(fig.axes, titles):
        ax.axis('off')
        ax.set_title(title)

    if show:
        plt.show()
        
    plt.close()
        
    if save:
        if path is None:
            path = os.getcwd()
            print(path)
        else:
            assert os.path.isdir(path)
        
        assert fname

        fname = f"{fname}.png"

        fig.savefig(os.path.join(path, fname), **fig_kw)