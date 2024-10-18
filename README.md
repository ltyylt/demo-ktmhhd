# Demos of a simple Numerical HHD algorithm based on Kernel Truncation method

This repository contains compact Python demos for the kernel truncation method (KTM) and my numerical Helmholtz-Hodge decomposition (HHD) examples built on that fast numerical convolution idea.

## Citation

T. Li, Y. Zha, and W. Jiang, “[Numerical Helmholtz-Hodge Decomposition for Velocity Fields via Fast Convolution](https://www.researchgate.net/publication/392802413_Numerical_Helmholtz-Hodge_Decomposition_for_Velocity_Fields_via_Fast_Convolution),” in *2024 10th Asia Conference on Mechanical Engineering and Aerospace Engineering (MEAE)*, IEEE, 2024, pp. 625-629, doi: [10.1109/MEAE62008.2024.11026742](https://ieeexplore.ieee.org/document/11026742/).

```bibtex
@inproceedings{liFastHHD2024,
  author    = {Li, Tianyu and Zha, Yang and Jiang, Weikang},
  title     = {Numerical Helmholtz-Hodge Decomposition for Velocity Fields via Fast Convolution},
  booktitle = {2024 10th Asia Conference on Mechanical Engineering and Aerospace Engineering (MEAE)},
  pages     = {625--629},
  year      = {2024},
  publisher = {IEEE},
  doi       = {10.1109/MEAE62008.2024.11026742}
}
```

**OR**

T. Li, Y. Zha, and W. Jiang, “[A Fourier Spectral Method for Acoustic Wave
Scattering by Localized Flow Inhomogeneities](https://www.researchgate.net/publication/395108817_A_Fourier_spectral_method_for_acoustic_wave_scattering_by_localized_flow_inhomogeneities),”
*Journal of Theoretical and Computational Acoustics*, vol. 33, 2550013, 2025,
doi: [10.1142/S2591728525500136](https://www.worldscientific.com/doi/10.1142/S2591728525500136).

```bibtex
@article{liFourierSpectralMethod2025,
  title     = {A Fourier Spectral Method for Acoustic Wave Scattering by Localized Flow Inhomogeneities},
  author    = {Li, Tianyu and Zha, Yang and Jiang, Weikang},
  year      = {2025},
  month     = aug,
  journal   = {Journal of Theoretical and Computational Acoustics},
  volume    = {33},
  pages     = {2550013},
  publisher = {World Scientific Publishing Co.},
  issn      = {2591-7285},
  doi       = {10.1142/S2591728525500136}
}
```

## Contents

- `ktm_famous.py`: closed-form Fourier transforms of common truncated Green
  kernels.
- `ktm_square.py`: square and cubic KTM demos with both primitive and optimized
  convolution paths.
- `ktm_rect.py`: rectangular and cuboidal KTM extension.
- `verify_ktm/`: small verification scripts for Poisson, Helmholtz, and
  convected Helmholtz kernels.
- `demo_hhd/`: HHD examples including a Lamb-Oseen vortex, a 3D vortex ring,
  and a NACA inverse-design-style velocity field.

Generated figures are written to `outputs/`.
