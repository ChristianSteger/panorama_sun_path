# Description
Visualisation of terrain panorama (grey-shaded) derived from digital elevation model and sun paths for different days

# Package dependencies
The following Conda environment must be created:
```bash
conda create -n panorama -c conda-forge numpy scipy matplotlib netcdf4 xarray rioxarray pyproj numba trimesh skyfield ipython cartopy pandas requests tqdm
conda activate panorama
pip install embreex
```
# Example output

**Grindelwald**
![Alt text](https://github.com/ChristianSteger/Media/blob/master/panorama_sun_path/Grindelwald_COP30.png?raw=true "Output from panorama_sun_path.py")

**Milford Sound**
![Alt text](https://github.com/ChristianSteger/Media/blob/master/panorama_sun_path/Milford_Sound_COP30.png?raw=true "Output from panorama_sun_path.py")

**Nanga Parbat**
![Alt text](https://github.com/ChristianSteger/Media/blob/master/panorama_sun_path/Nanga_Parbat_COP30.png?raw=true "Output from panorama_sun_path.py")

**Denali**
![Alt text](https://github.com/ChristianSteger/Media/blob/master/panorama_sun_path/Denali_COP30.png?raw=true "Output from panorama_sun_path.py")

**Fitz Roy**
![Alt text](https://github.com/ChristianSteger/Media/blob/master/panorama_sun_path/Fitz_Roy_COP30.png?raw=true "Output from panorama_sun_path.py")
