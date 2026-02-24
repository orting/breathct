import argparse
import os
import subprocess

def segment(indir, outdir):
    suffix = '.nii.gz'
    n = len(suffix)
    for entry in os.scandir(indir):
        if len(entry.name) < n or entry.name[-n:] != suffix:
            print(f'Skipping {entry.name}')
            continue
        outpath = os.path.join(outdir, entry.name[:-7])
        os.makedirs(outpath, exist_ok=True)
        tasks = ['total', 'heartchambers_highres', 'pleural_pericard_effusion']
        for task in tasks:
            res = subprocess.run(
                ['TotalSegmentator', '-i', entry.path, '-o', outpath, '-ta', task],
                check=False
            )
            if res.returncode != 0:
                print(f'Error running {task} segmentation task on {entry.name}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('indir', type=str)
    parser.add_argument('outdir', type=str)
    args = parser.parse_args()
    segment(args.indir, args.outdir)
