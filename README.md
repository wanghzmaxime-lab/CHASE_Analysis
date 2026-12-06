# CHASE analysis

Reproduce Figures 3–6 from the supplied Supplementary Data S1–S4.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

The four PDFs are saved in `results/`. Use `--data-dir` and `--output-dir` to change paths.

For Figure 6 from the Level-1 FITS products listed in Data S4, download the selected files from the [Solar Science Data Center](https://ssdc.nju.edu.cn/NdchaseSatellite).

```sh
python -m pip install "astropy>=6.1"
python figure6.py --fits-dir /path/to/fits
```
