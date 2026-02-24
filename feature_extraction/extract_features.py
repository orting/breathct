# pylint: disable=line-too-long,missing-module-docstring,missing-function-docstring,too-many-locals,too-many-statements,too-many-arguments
import os
import argparse
import csv
from multiprocessing import Pool
import nibabel
from nibabel.processing import resample_to_output
import numpy as np
import scipy.ndimage as ndi
from skimage.morphology import ball
import pandas as pd

def extract_features(
        imagedir, segdir, outdir, boundary_measurement_radius=10,
        boundary_distance_to_heart=5, vci_distance_to_ra=10, heart_Z_median=568083.8223552705,
        heart_Z_mad=106233.40170333348, num_workers=4, include=None
):
    header = [
        'name',
        'total_lung_vol', # ok
        'boundary',       # ok
        'pleura_ratio',   # ok
        'la_vol',         # ok
        'pleura_vol',     # ok
        'lung_median',    # ok
        'vci_density',    # ok
        'ra_vol',         # ok
        'heart_Z_abs',    # ok
        'rv_ratio',       # ok
        'ra_density',     # ok
        'vci_diameter'    # ok
    ]
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "features.csv")
    logpath = os.path.join(outdir, "log.txt")
    with (open(outpath, 'w', newline='', encoding='utf-8') as outfile,
          open(logpath, 'w', newline='\n', encoding='utf-8') as logfile):
        print('reason,name', file=logfile)
        writer = csv.DictWriter(outfile, fieldnames=header)
        writer.writeheader()
        params = []
        print('Checking all seg files and image is present')
        for entry in os.scandir(segdir):
            if entry.is_dir():
                name = entry.name
                if include is not None and name not in include:
                    print(f'Not in include,{name}', file=logfile, flush=True)
                    continue
                paths = [
                    os.path.join(imagedir, name + '.nii.gz'),
                    os.path.join(segdir, name, 'lung.nii.gz'),
                    os.path.join(segdir, name, 'pleural_effusion.nii.gz'),
                    os.path.join(segdir, name, 'heart_atrium_left.nii.gz'),
                    os.path.join(segdir, name, 'heart_atrium_right.nii.gz'),
                    os.path.join(segdir, name, 'heart_myocardium.nii.gz'),
                    os.path.join(segdir, name, 'heart_ventricle_left.nii.gz'),
                    os.path.join(segdir, name, 'heart_ventricle_right.nii.gz'),
                    os.path.join(segdir, name, 'inferior_vena_cava.nii.gz'),
                ]
                if all(map(os.path.exists, paths)):
                    paths.append(name)
                    paths.append(boundary_measurement_radius)
                    paths.append(boundary_distance_to_heart)
                    paths.append(vci_distance_to_ra)
                    paths.append(heart_Z_median)
                    paths.append(heart_Z_mad)
                    params.append(tuple(paths))
                else:
                    print(f'Missing files,{name}', file=logfile, flush=True)
        print(f'Found {len(params)} scans to process')
        with Pool(num_workers) as pool:
            for status, measurements in pool.imap_unordered(process, params):
                if not status:
                    print(f'{measurements[0]},{measurements[1]}', file=logfile, flush=True)
                else:
                    measurements = normalize(measurements)
                    writer.writerow(measurements)
                    outfile.flush()
                    logfile.flush()
    return 0

def process(args):
    image_path, lung_path, pleura_path, hal_path, har_path, hm_path, hvl_path, hvr_path, vci_path, name, boundary_radius, boundary_distance, vci_distance, heart_Z_median, heart_Z_mad = args
    measurements = { 'name' : name }
    try:
        image = nibabel.load(image_path)

        heart_data = sum((
            np.asanyarray(nibabel.load(p).dataobj) for p in [
                hal_path, har_path, hm_path, hvl_path, hvr_path,
            ]
        )) > 0
        heart = nibabel.Nifti1Image(heart_data.astype('uint8'), affine=image.affine)

        image = np.asanyarray(resample_to_output(image,1).dataobj)
        lungs = np.asanyarray(resample_to_output(nibabel.load(lung_path), 1, order=0).dataobj) > 0
        pleura = np.asanyarray(resample_to_output(nibabel.load(pleura_path), 1, order=0).dataobj) > 0
        heart = np.asanyarray(resample_to_output(heart, 1, order=0).dataobj) > 0
        la = np.asanyarray(resample_to_output(nibabel.load(hal_path), 1, order=0).dataobj) > 0
        ra = np.asanyarray(resample_to_output(nibabel.load(har_path), 1, order=0).dataobj) > 0
        rv = np.asanyarray(resample_to_output(nibabel.load(hvr_path), 1, order=0).dataobj) > 0
        vci = np.asanyarray(resample_to_output(nibabel.load(vci_path), 1, order=0).dataobj) > 0
        total_lung = np.logical_or(lungs, pleura)
        only_lung = np.logical_and(lungs, np.logical_not(pleura))

        heart_vol = heart.sum()
        measurements['total_lung_vol'] = total_lung.sum()
        measurements['pleura_vol'] = pleura.sum()
        measurements['pleura_ratio'] = measurements['pleura_vol'] / measurements['total_lung_vol']
        measurements['la_vol'] = la.sum()
        measurements['ra_vol'] = ra.sum()
        measurements['heart_Z_abs'] = np.abs(0.6745 * (heart_vol - heart_Z_median) / heart_Z_mad)
        measurements['rv_ratio'] = rv.sum() / heart_vol
        measurements['lung_median'] = np.median(image[only_lung])
        measurements.update(measure_lung_boundary(image, lungs, heart, pleura, boundary_radius, boundary_distance))
        measurements.update(measure_vci_and_ra(image, vci, ra, vci_distance))

        return True, measurements
    except Exception as e:
        return False, (e, name)

def find_heart_crop(heart):
    bbox = ndi.find_objects(heart)[0]
    return (slice(None, None, None), slice(None, None, None), bbox[2])

def measure_vci_and_ra(image, vci, ra, ra_distance):
    measurements = {
        'ra_density' : np.nan,
        'vci_density' : np.nan,
        'vci_diameter' : np.nan
    }
    try:
        vci_measurement_mask = np.logical_and(vci, ndi.binary_dilation(ra, ball(ra_distance)))
        measurement_boundary = np.logical_xor(
            vci_measurement_mask,
            ndi.binary_erosion(vci_measurement_mask)
        )
        # We are interested in the distance from the boundary of the vci to the center of it
        # so we need to ensure that the boundary between vci and right atrium is not interfering
        # with the distance calculation
        distance_to_vci = ndi.distance_transform_edt(np.logical_or(vci, ra))

        measurements['ra_density'] = np.mean(image[ra])
        measurements['vci_density'] = np.mean(image[vci_measurement_mask])
        measurements['vci_diameter'] = 2 * np.max(distance_to_vci[measurement_boundary])
    except:
        pass
    return measurements

def measure_lung_boundary(image, lungs, heart, pleura, boundary_radius, heart_distance):
    #print('Finding lung boundary')
    boundary = np.logical_xor(lungs, ndi.binary_erosion(lungs, ball(boundary_radius)))

    #print('Dilating heart')
    dilated_heart = ndi.binary_dilation(heart, ball(heart_distance))

    #print('Removing dilated heart from boundary')
    measurement_mask = np.logical_and(boundary, np.logical_not(dilated_heart))

    #print('Removing pleural effusion from boundary')
    measurement_mask = np.logical_and(measurement_mask, np.logical_not(pleura))

    return {
        'boundary' : np.mean(image[measurement_mask])
    }

def meassure_heart_Z_abs(heart_vol, ref_median, ref_mad):
    return {
        'heart_Z_abs' : np.abs(0.6745 * (heart_vol - ref_median) / ref_mad)
    }

def normalize(row):
    normalization = {
        ## Volumes in liter
        'total_lung_vol' : 1e-6,
        'pleura_vol' : 1e-6,
        'la_vol' : 1e-6,
        'ra_vol' : 1e-6,
    }
    for k,v in normalization.items():
        row[k] = row[k] * v
    return row

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('imagedir', type=str)
    parser.add_argument('segdir', type=str)
    parser.add_argument('outdir', type=str)
    parser.add_argument('--boundary-measurement-radius', type=int, default=10) # mm
    parser.add_argument('--boundary-distance-to-heart', type=int, default=5) # mm
    parser.add_argument('--vci-distance-to-ra', type=int, default=10) # mm
    parser.add_argument('--heart-Z-median', type=float, default=568083.8223552705) # mm^3
    parser.add_argument('--heart-Z-mad', type=float, default=106233.40170333348)   # mm^3
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument(
        '--include',
        type=str,
        default=None,
        help='Path to file listing directory names to include. If None all are included'
    )
    args = parser.parse_args()
    include = None if args.include is None else set(pd.read_csv(args.include_list, header=None)[0])
    extract_features(
        args.imagedir, args.segdir, args.outdir, args.boundary_measurement_radius,
        args.boundary_distance_to_heart, args.vci_distance_to_ra, args.heart_Z_median,
        args.heart_Z_mad, args.num_workers, include
    )
