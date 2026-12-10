# HSLU CaptureStudio: A Fast Volumetric Capture and Reconstruction Pipeline for Dynamic Point Clouds and Gaussian Splats

This is the **official code repository** for the paper:

> **A Fast Volumetric Capture and Reconstruction Pipeline for Dynamic Point Clouds and Gaussian Splats**  
> Athanasios Charisoudis, Simone Croci, Lam Kit Yung, Pascal Frossard, Aljosa Smolic  
> *European Conference on Visual Media Production (CVMP '25)*  
> DOI: [10.1145/3756863.3769713](https://doi.org/10.1145/3756863.3769713)

Project page: https://irc-hslu.github.io/capturestudio  
Paper: https://doi.org/10.1145/3756863.3769713  

---

## Light Variant for Multi-RGBD ORBBEC Capture

If you only want to capture using multiple RGBD ORBBEC sensors, please see the light variant, which is easier to install and run:

https://github.com/irc-hslu/capturestudio-light

---

## Code Release Status

The code for the HSLU CaptureStudio pipeline (capture, reconstruction, and export of dynamic point clouds and Gaussian splats) is currently being:

- [x] cleaned up and modularized
- [x] documented
- [x] prepared for a public release
- [x] initial version out (v1)
- [x] incorporated v2 improvements
- [x] complete `requirements.txt` > `pyproject.toml` (using **uv**)
- [x] Celery-based reconstruction submission entry point (`capture.submit`)

---

## GPSGaussian Model Checkpoints

The checkpoints for the **GPSGaussian** model variants used in the paper are hosted on Hugging Face:

**Hugging Face:** https://huggingface.co/irc-hslu/GPSGaussian

Please refer to the model card and repository contents there for the available variants and checkpoint files.

---

## Repo Structure

The repository is organized as follows:

- `config/`: Camera configurations
- `docs/`: Project website (based on aifolio template) and the partner runbook
- `recon-viewer/`: Interactive viewer for reconstructed dynamic point clouds and Gaussian splats
- `resources/`: Calibration patterns, CUDA extensions, and submodules (e.g. VideoFlow); clone with `--recurse-submodules`
- `src/`: Main source code for the HSLU CaptureStudio pipeline

---

## Capture and Processing

Use the [partner operations runbook](docs/partner-handoff.md) for the current capture, live-monitoring, processing, and reconstruction-viewing workflow. It includes the `capture.submit` entry point and worker setup guidance.

Key design choices:

- **Capture first.** Frames are unpacked into the cache while the cameras record, at the lowest priority, and only while every camera buffer has room. Disable with `--no-live-staging`.
- **Lossless, overlapped processing.** Every stage reads ahead and writes in background threads while the GPU works. Outputs are bit-identical to the sequential version and about 3.7x faster; PNG compression is kept as is.
- **Calibration.** The printed board's measured square size is a required input, recorded with each calibration capture, since it sets the scale. The live preview shows the detected board corners and view coverage per camera.
- **VideoFlow comes from the submodule.** The `videoflow` package on PyPI is unrelated and must not be installed.

---

## Work under active development

Please note that this project is under active development, and the code may change frequently. If you encounter any issues or have suggestions, feel free to open an issue on the project's GitHub repository.

---

## How to Cite

If you use this work in your research, please cite:

```bibtex
@inproceedings{10.1145/3756863.3769713,
    author = {Charisoudis, Athanasios and Croci, Simone and Lam, Kit Yung and Frossard, Pascal and Smolic, Aljosa},
    title = {A Fast Volumetric Capture and Reconstruction Pipeline for Dynamic Point Clouds and Gaussian Splats},
    year = {2025},
    isbn = {9798400721175},
    publisher = {Association for Computing Machinery},
    address = {New York, NY, USA},
    url = {https://doi.org/10.1145/3756863.3769713},
    doi = {10.1145/3756863.3769713},
    booktitle = {Proceedings of the 22nd ACM SIGGRAPH European Conference on Visual Media Production},
    articleno = {9},
    numpages = {11},
    keywords = {Volumetric video capture, point clouds, Gaussian splats, dynamic reconstruction},
    series = {CVMP '25}
}
```

---

## Contact

**Athanasios Charisoudis**  
Immersive Realities Center, Hochschule Luzern  
athanasios.charisoudis@hslu.ch