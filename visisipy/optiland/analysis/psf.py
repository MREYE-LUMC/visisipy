"""PSF analyses for Optiland."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import optiland.backend as be
import pandas as pd
from optiland.backend import to_numpy
from optiland.psf import FFTPSF, HuygensPSF, ScalarFFTPSF, ScalarHuygensPSF, VectorialFFTPSF, VectorialHuygensPSF
from optiland.visualization.system.utils import transform

from visisipy.optiland.analysis.helpers import set_field, set_wavelength
from visisipy.types import SampleSize

if TYPE_CHECKING:
    from optiland.optic import Optic
    from optiland.psf.base import BasePSF

    from visisipy.backend import AnalysisRegistry
    from visisipy.optiland import OptilandBackend
    from visisipy.types import FieldCoordinate, FieldType


__all__ = ("OptilandPSFMixin",)


FFT_PSF_MINIMUM_PUPIL_SAMPLING = 32


def _effective_pupil_sampling(pupil_sampling: int | SampleSize) -> int:
    """Calculate the effective pupil sampling based on the given pupil sampling.

    The rationale behind this calculation is documented in the OpticStudio documentation [1]_.
    Calculating the effective pupil sampling ensures that the PSF extent is similar to OpticStudio's PSF extent.
    See also this discussion on GitHub: https://github.com/HarrisonKramer/optiland/discussions/157

    .. [1] https://ansyshelp.ansys.com/public/account/secured?returnurl=/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/FFT_PSF.html

    Parameters
    ----------
    pupil_sampling : int
        The pupil sampling value to calculate the effective pupil sampling from.

    Returns
    -------
    int
        The effective pupil sampling value, which is the number of rays used to sample the wavefront in the exit pupil.

    Raises
    ------
    ValueError
        If `pupil_sampling` is less than 32, which is the minimum pupil sampling for FFT PSF calculation.
    """
    pupil_sampling = int(pupil_sampling)

    if pupil_sampling < FFT_PSF_MINIMUM_PUPIL_SAMPLING:
        raise ValueError("Pupil sampling must be at least 32 for FFT PSF calculation.")

    return np.floor(32 * np.sqrt(2) ** (np.log2(pupil_sampling) - 5)).astype(int)


def _fft_psf_extent(psf: FFTPSF) -> tuple[float, float]:
    """Calculate the FFT PSF extent (μm) from the paraxial working F-number, as in Optiland <= 0.6.3.

    Optiland 0.7.0 derives the extent from real ray angles, which no longer matches OpticStudio.
    """
    working_fno = float(psf._get_working_FNO())  # ruff: ignore[private-member-access]
    pixel_pitch = float(psf.wavelengths[0].value) * working_fno * (psf.num_rays - 1) / psf.grid_size
    return psf.psf.shape[1] * pixel_pitch, psf.psf.shape[0] * pixel_pitch


def _huygens_pixel_pitch(optic: Optic, field: tuple[float, float], wavelength: float, image_size: int) -> float:
    """Calculate the Huygens PSF pixel pitch (mm) as in Optiland <= 0.6.3.

    The image covers the larger of the geometric spot and five Airy disk radii. Optiland 0.7.0 changed this
    automatic extent, so the pitch is passed explicitly.
    """
    rays = optic.trace(Hx=field[0], Hy=field[1], wavelength=wavelength, distribution="hexapolar", num_rays=6)
    valid = rays.i > 0
    if be.any(valid):
        rx, ry, _ = transform(rays.x[valid], rays.y[valid], rays.z[valid], optic.image_surface, is_global=True)
        geometric_extent = float(be.max(be.hypot(rx - be.mean(rx), ry - be.mean(ry))))
    else:
        geometric_extent = 0.0

    # A minimal PSF is created to obtain the working F-number.
    probe = HuygensPSF(optic, field, wavelength, num_rays=32, image_size=2, pixel_pitch=1.0)
    working_fno = float(probe._get_working_FNO())  # ruff: ignore[private-member-access]
    ideal_extent = 5.0 * working_fno * 1.22 * wavelength * 1e-3

    return 2 * max(geometric_extent, ideal_extent) / max(image_size - 1, 1)


class OptilandPSFMixin:
    """Mixin class for PSF analyses in Optiland."""

    def fft_psf(
        self: AnalysisRegistry[OptilandBackend],
        field_coordinate: FieldCoordinate | None = None,
        wavelength: float | None = None,
        field_type: FieldType = "angle",
        sampling: SampleSize | str | int = 128,
    ) -> tuple[pd.DataFrame, VectorialFFTPSF | ScalarFFTPSF]:
        """Calculate the FFT Point Spread Function (PSF) at the retina surface.

        Parameters
        ----------
        self : AnalysisRegistry[OptilandBackend]
            Reference to the analysis registry of the Optiland backend.
        field_coordinate : tuple[float, float], optional
            The field coordinate (x, y) in mm. If `None`, the first field in Optiland is used. Defaults to `None`.
        wavelength : float, optional
            The wavelength in μm. If `None`, the first wavelength in Optiland is used. Defaults to `None`.
        field_type : Literal["angle", "object_height"], optional
            The field type. Either "angle" or "object_height". Defaults to "angle". This parameter is only used if
            `field_coordinate` is not `None`.
        sampling : SampleSize | str | int, optional
            The size of the ray grid used to sample the pupil, either string (e.g. '32x32') or int (e.g. 32). Defaults to 128.

        Returns
        -------
        DataFrame
            The PSF data as a pandas DataFrame.
        VectorialFFTPSF | ScalarFFTPSF
            The Optiland FFTPSF object.
        """
        if not isinstance(sampling, SampleSize):
            sampling = SampleSize(sampling)

        normalized_field = set_field(self.backend, field_coordinate, field_type)
        wavelength = set_wavelength(self.backend, wavelength)

        num_rays = _effective_pupil_sampling(sampling)

        psf = FFTPSF(
            optic=self.backend.optic,
            field=normalized_field,
            wavelength=wavelength,
            num_rays=num_rays,
            grid_size=int(2 * sampling),
        )

        # psf._get_psf_units returns tuples of single-element or scalar arrays, depending on the computation backend.
        psf_extent_x, psf_extent_y = _fft_psf_extent(psf)
        index = np.linspace(-psf_extent_x / 2, psf_extent_x / 2, psf.psf.shape[0])
        columns = np.linspace(-psf_extent_y / 2, psf_extent_y / 2, psf.psf.shape[1])

        # The PSF rows are reversed in the y-direction to match the orientation of the PSF in OpticStudio.
        df = pd.DataFrame(to_numpy(psf.psf) / 100, index=index, columns=columns)

        return df, psf

    def huygens_psf(
        self: AnalysisRegistry[OptilandBackend],
        field_coordinate: FieldCoordinate | None = None,
        wavelength: float | None = None,
        field_type: FieldType = "angle",
        pupil_sampling: SampleSize | str | int = 128,
        image_sampling: SampleSize | str | int = 128,
    ) -> tuple[pd.DataFrame, VectorialHuygensPSF | ScalarHuygensPSF]:
        """Calculate the Huygens Point Spread Function (PSF) at the retina surface.

        Parameters
        ----------
        self : AnalysisRegistry[OptilandBackend]
            Reference to the analysis registry of the Optiland backend.
        field_coordinate : tuple[float, float], optional
            The field coordinate (x, y) in mm. If `None`, the first field in Optiland is used. Defaults to `None`.
        wavelength : float, optional
            The wavelength in μm. If `None`, the first wavelength in Optiland is used. Defaults to `None`.
        field_type : Literal["angle", "object_height"], optional
            The field type. Either "angle" or "object_height". Defaults to "angle". This parameter is only used if
            `field_coordinate` is not `None`.
        pupil_sampling : SampleSize | str | int, optional
            The size of the ray grid used to sample the pupil, either string (e.g. '32x32') or int (e.g. 32). Defaults to 128.
        image_sampling : SampleSize | str | int, optional
            The size of the PSF grid, either string (e.g. '32x32') or int (e.g. 32). Defaults to 128.

        Returns
        -------
        DataFrame
            The PSF data as a pandas DataFrame.
        VectorialHuygensPSF | ScalarHuygensPSF
            The Optiland HuygensPSF object.
        """
        if not isinstance(pupil_sampling, SampleSize):
            pupil_sampling = SampleSize(pupil_sampling)

        if not isinstance(image_sampling, SampleSize):
            image_sampling = SampleSize(image_sampling)

        normalized_field = set_field(self.backend, field_coordinate, field_type)
        wavelength = set_wavelength(self.backend, wavelength)

        psf = HuygensPSF(
            optic=self.backend.optic,
            field=normalized_field,
            wavelength=wavelength,
            num_rays=int(pupil_sampling),
            image_size=int(image_sampling),
            pixel_pitch=_huygens_pixel_pitch(self.backend.optic, normalized_field, wavelength, int(image_sampling)),
        )

        psf_extent_x, psf_extent_y = (x.item(0) for x in psf._get_psf_units(psf.psf))  # ruff: ignore[private-member-access]
        index = np.linspace(-psf_extent_x / 2, psf_extent_x / 2, psf.psf.shape[0])
        columns = np.linspace(-psf_extent_y / 2, psf_extent_y / 2, psf.psf.shape[1])

        # The PSF rows are reversed in the y-direction to match the orientation of the PSF in OpticStudio.
        df = pd.DataFrame(psf.psf / 100, index=index, columns=columns)

        return df, psf

    def strehl_ratio(
        self: AnalysisRegistry[OptilandBackend],
        field_coordinate: FieldCoordinate | None = None,
        wavelength: float | None = None,
        field_type: FieldType = "angle",
        sampling: SampleSize | str | int = 128,
        psf_type: Literal["fft", "huygens"] = "huygens",
    ) -> tuple[float, BasePSF]:
        """Calculate the Strehl ratio of the optical system.

        The Strehl ratio is calculated from the point spread function. Which PSF is used depends on the `psf_type` parameter.

        Parameters
        ----------
        self : AnalysisRegistry[OptilandBackend]
            Reference to the analysis registry of the Optiland backend.
        field_coordinate : FieldCoordinate | None
            The field coordinate at which the Strehl ratio is calculated. If `None`, the first field coordinate in
            Optiland is used.
        wavelength : float | None
            The wavelength at which the Strehl ratio is calculated. If `None`, the first wavelength in Optiland is used.
        field_type : FieldType
            The field type to be used in the analysis. Can be either "angle" or "object_height". Defaults to "angle".
            This parameter is only used when `field_coordinate` is specified.
        sampling : SampleSize | str | int
            The size of the ray grid used to sample the pupil. Can be an integer or a string in the format "NxN", where N
            is an integer. Defaults to 128.
        psf_type : Literal["fft", "huygens"]
            The type of PSF to be used for the Strehl ratio calculation. Can be either "fft" or "huygens". Defaults to "huygens".

        Returns
        -------
        float
            The Strehl ratio of the optical system at the specified field coordinate and wavelength.
        BasePSF
            The PSF object used to calculate the Strehl ratio. The type of the object depends on the `psf_type` parameter.
        """
        if psf_type == "fft":
            _, psf = self.fft_psf(
                field_coordinate=field_coordinate,
                wavelength=wavelength,
                field_type=field_type,
                sampling=sampling,
            )

            return psf.strehl_ratio(), psf

        if psf_type == "huygens":
            _, psf = self.huygens_psf(
                field_coordinate=field_coordinate,
                wavelength=wavelength,
                field_type=field_type,
                pupil_sampling=sampling,
                image_sampling=sampling,
            )

            return psf.strehl_ratio(), psf

        raise NotImplementedError(f"PSF type '{psf_type}' is not implemented.")
