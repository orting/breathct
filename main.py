import argparse
import feature_extraction as fe

def main(steps):
    image_dir = 'data/images'
    patient_info = 'data/patient_info.csv' # name, pid, sid, age
    seg_dir = 'data/segmentations'
    feature_dir = 'data/features'
    if 'segment' in steps:
        fe.segment(image_dir, seg_dir)
    if 'merge' in steps:
        fe.merge(seg_dir)
    if 'extract' in steps:
        fe.extract_features(image_dir, seg_dir, feature_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature-extraction', action='store_true',
                        help='All feature extraction steps (segment, merge, extract)')
    parser.add_argument('--segment', action='store_true')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--extract', action='store_true')
    args = vars(parser.parse_args())
    steps = []
    feature_extraction_steps = ['segment', 'merge', 'extract']
    for step in feature_extraction_steps:
        if args['feature_extraction'] or args[step]:
            steps.append(step)
    main(steps)
