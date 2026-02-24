import os
import argparse
import nibabel
import numpy as np

def merge(segdir):
    for entry in os.scandir(segdir):
        if entry.is_dir():
            name = entry.name
            outpath = os.path.join(segdir, name, 'lung.nii.gz')
            if os.path.exists(outpath):
                continue
            inpaths = [
                os.path.join(segdir, name, 'lung_lower_lobe_left.nii.gz'),
                os.path.join(segdir, name, 'lung_lower_lobe_right.nii.gz'),
                os.path.join(segdir, name, 'lung_middle_lobe_right.nii.gz'),
                os.path.join(segdir, name, 'lung_upper_lobe_left.nii.gz'),
                os.path.join(segdir, name, 'lung_upper_lobe_right.nii.gz'),
            ]
            if not all(map(os.path.exists, inpaths)):
                print("Missing segmentations for", entry.name)
                continue
            segmentations = [nibabel.load(path) for path in inpaths]
            lung_data = np.asanyarray(segmentations[0].dataobj)
            for seg in segmentations[1:]:
                lung_data = np.logical_or(lung_data, np.asanyarray(seg.dataobj))
            lung = nibabel.Nifti1Image(lung_data.astype('uint8'), affine=segmentations[0].affine)
            nibabel.save(lung, outpath)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('segdir', type=str)
    args = parser.parse_args()
    main(args.segdir)
