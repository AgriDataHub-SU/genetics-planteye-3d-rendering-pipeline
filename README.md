# Rendering PlantEye 3D scans

The PlantEye scanner saves every bench as a 3D point cloud (.ply). These two scripts let you look at a scan, and turn a series of scans into a time-lapse. All you need is Python (3.9 or later) on Windows, Mac, Linux, or WSL.

## Setup

```
pip install -r requirements.txt
```

## Look at a scan

```
python view_scan.py path/to/scan.ply
```

This saves the scan as a web page and opens it in your browser, where you can turn it, zoom in, colour it by height or NDVI, pick out a single pot, measure between two points, and save a picture. The page works offline, so you can also send it to someone who doesn't have Python.

## Make a time-lapse

```
python make_timelapse.py path/to/scans --benches 2 6 --labels "water stress" "control"
```

This uses the scan closest to midday on each day, gives each bench a row, and tilts up over the canopy at the end. Add `--help` to see the other options (dates, speed, time of day).

You can also set the path at the top of either script.

## Good to know

- Keep the file names as HortControl gives them, since the time-lapse reads the bench and time from the name.
- Times in the file names are in UTC, which is two hours behind South African time.
- The scanner looks down from above, so leaves and stems lower in the canopy are often missing.
- Our scans stop 375 mm either side of the bench's midline, so leaves that hang further out are cut off.
- Pots are numbered from 11 along each bench, so 14 is the fourth pot.
- The time-lapse adds a pale bench and shadows, and leaves out tiny loose pieces. Use it to show the plants, and the original scans for measurements.

## Data and contact

The scans come from the phenomics greenhouse at Welgevallen, and are exported from HortControl by those with access to the experiment. An AI assitent helped with the writing of the code in these two scripts, especially the HTML rendering; these scripts were then thouraghly tested on my own data. No data are included here.

Larysha Rothmann, Department of Genetics, larysha@sun.ac.za
