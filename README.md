# Peedicting AHF in CT scans

## Feature extraction
1. Copy your images to `data/images`. It should be in `.nii.gz` format.

To segment the data you need a license for the `heartchambers_highres` model, https://backend.totalsegmentator.com/license-academic/

```
uv run main.py --feature-extraction
```

Or to run individual steps
```
uv run main.py --segment
uv run main.py --merge
uv run main.py --extract
```
