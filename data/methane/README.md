# Methane lookup table

`ch4_lut_mag1c.npz` is the methane lookup table from mag1c (Foote, M. D., et al., "Fast and Accurate
Retrieval of Methane Concentration from Imaging Spectrometer Data Using Sparsity Prior", IEEE Transactions on
Geoscience and Remote Sensing, 2020, doi:10.1109/TGRS.2020.2976888; https://github.com/markusfoote/mag1c),
converted from its `ch4.lut` / `ch4.hdr` ENVI pair to NumPy, with the radiance stored as float32:

* `wavelength_nm`: 31,800 wavelengths, 1,399.6 to 2,522.0 nm
* `radiance`: modelled at-sensor radiance at each wavelength for 7 methane enhancements
* `ppm_m`: those enhancements, 0 to 16,000 ppm·m

`scripts/18_methane.py` convolves it with each flight line's bands to get methane's unit absorption
spectrum, as mag1c's `generate_template_from_bands` does. mag1c's BSD 3-Clause licence is in
`LICENSE-mag1c.txt`.
