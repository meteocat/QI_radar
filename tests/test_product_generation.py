import logging
import os
import runpy
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE2_DIR = os.path.join(REPO_ROOT, "2_product_generation")
if STAGE2_DIR not in sys.path:
    sys.path.insert(0, STAGE2_DIR)

from CAPPI_LUE_tools import make_CAPPI, make_LUE
from polar2cartesian_tools import remove_small_specks


def _make_dataset(elevs, Z, QI, H):
    return xr.Dataset(
        {
            "Z": (["elev", "y", "x"], np.asarray(Z, dtype=float)),
            "QI": (["elev", "y", "x"], np.asarray(QI, dtype=float)),
            "H": (["elev", "y", "x"], np.asarray(H, dtype=float)),
        },
        coords={
            "elev": np.asarray(elevs, dtype=float),
            "y": np.arange(Z.shape[1], dtype=float),
            "x": np.arange(Z.shape[2], dtype=float),
        },
    )


class TestMakeCAPPI(unittest.TestCase):
    def test_elev_stores_degrees_in_all_zones(self):
        elevs = np.array([0.6, 1.3, 3.0])
        # 1x5 grid covering:
        # col 0: Zone 1 high QI (highest sweep e=2 -> 3.0 deg)
        # col 1: Zone 1 low QI fallback to sweep e=1 -> 1.3 deg
        # col 2: Zone 2 between e=1 and e=0 -> lower sweep 0.6 deg
        # col 3: Zone 3 high QI (lowest sweep e=0 -> 0.6 deg)
        # col 4: Zone 3 low QI fallback to sweep e=1 -> 1.3 deg
        H = np.array(
            [
                [[200.0, 200.0, 700.0, 1400.0, 1400.0]],
                [[500.0, 500.0, 1300.0, 2200.0, 2200.0]],
                [[800.0, 800.0, 2500.0, 3500.0, 3500.0]],
            ]
        )
        Z = np.array(
            [
                [[10.0, 12.0, 20.0, 25.0, 15.0]],
                [[15.0, 18.0, 30.0, 22.0, 28.0]],
                [[22.0, 5.0, 35.0, 19.0, 21.0]],
            ]
        )
        QI = np.array(
            [
                [[0.5, 0.5, 0.8, 0.9, 0.05]],
                [[0.6, 0.7, 0.8, 0.7, 0.85]],
                [[0.9, 0.05, 0.9, 0.6, 0.4]],
            ]
        )
        ds = _make_dataset(elevs, Z, QI, H)

        _, _, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        np.testing.assert_allclose(ELEV[0], [3.0, 1.3, 0.6, 0.6, 1.3])

    def test_zone2_preserves_nan_without_fabricating_zero_dbz(self):
        elevs = np.array([0.6, 1.3])
        H = np.array(
            [
                [[600.0, 600.0]],
                [[1400.0, 1400.0]],
            ]
        )
        Z = np.array(
            [
                [[np.nan, 20.0]],
                [[np.nan, 30.0]],
            ]
        )
        QI = np.array(
            [
                [[np.nan, 0.5]],
                [[np.nan, 0.5]],
            ]
        )
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        # All-NaN pixel in Zone 2 must stay NaN (not fabricated as 0.0 dBZ / 0.0 QI)
        self.assertTrue(np.isnan(CAPPI[0, 0]))
        self.assertTrue(np.isnan(QI_out[0, 0]))
        self.assertTrue(np.isnan(ELEV[0, 0]))

        # Valid pixel in Zone 2 computes expected weighted mean
        self.assertAlmostEqual(CAPPI[0, 1], 25.0)
        self.assertAlmostEqual(QI_out[0, 1], 0.5)
        self.assertAlmostEqual(ELEV[0, 1], 0.6)

    def test_zone2_single_valid_beam_not_halved(self):
        elevs = np.array([0.6, 1.3])
        H = np.array(
            [
                [[600.0, 600.0]],
                [[1400.0, 1400.0]],
            ]
        )
        # col 0: upper beam NaN, lower beam valid with QI > 0
        # col 1: upper beam NaN, lower beam valid with QI == 0
        Z = np.array(
            [
                [[24.0, 24.0]],
                [[np.nan, np.nan]],
            ]
        )
        QI = np.array(
            [
                [[0.8, 0.0]],
                [[np.nan, np.nan]],
            ]
        )
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        self.assertAlmostEqual(CAPPI[0, 0], 24.0)
        self.assertAlmostEqual(QI_out[0, 0], 0.8)
        self.assertAlmostEqual(ELEV[0, 0], 0.6)

        self.assertAlmostEqual(CAPPI[0, 1], 24.0)
        self.assertAlmostEqual(QI_out[0, 1], 0.0)
        self.assertAlmostEqual(ELEV[0, 1], 0.6)

    def test_zone2_normal_weighted_and_zero_qi_mean(self):
        elevs = np.array([0.6, 1.3])
        H = np.array(
            [
                [[600.0, 600.0]],
                [[1400.0, 1400.0]],
            ]
        )
        Z = np.array(
            [
                [[10.0, 10.0]],
                [[30.0, 30.0]],
            ]
        )
        QI = np.array(
            [
                [[0.2, 0.0]],
                [[0.8, 0.0]],
            ]
        )
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        self.assertAlmostEqual(CAPPI[0, 0], 26.0)
        self.assertAlmostEqual(QI_out[0, 0], 0.5)
        self.assertAlmostEqual(CAPPI[0, 1], 20.0)
        self.assertAlmostEqual(QI_out[0, 1], 0.0)
        np.testing.assert_allclose(ELEV[0], [0.6, 0.6])

    def test_exact_cappi_height_not_dropped(self):
        elevs = np.array([0.6, 1.3, 3.0])
        # col 0: H[0] == CAPPI_H (1000m)
        # col 1: H[1] == CAPPI_H (1000m)
        # col 2: H[2] == CAPPI_H (1000m)
        H = np.array(
            [
                [[1000.0, 500.0, 400.0]],
                [[1500.0, 1000.0, 700.0]],
                [[2200.0, 1800.0, 1000.0]],
            ]
        )
        Z = np.array(
            [
                [[20.0, 10.0, 5.0]],
                [[25.0, 30.0, 15.0]],
                [[30.0, 35.0, 25.0]],
            ]
        )
        QI = np.full_like(Z, 0.8)
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        self.assertFalse(np.any(np.isnan(CAPPI)))
        self.assertFalse(np.any(np.isnan(QI_out)))
        self.assertFalse(np.any(np.isnan(ELEV)))
        np.testing.assert_allclose(CAPPI[0], [20.0, 20.0, 20.0])
        np.testing.assert_allclose(ELEV[0], [0.6, 0.6, 1.3])

    def test_zone1_nan_pixel_keeps_nan_elev(self):
        elevs = np.array([0.6, 3.0])
        H = np.array([[[200.0]], [[500.0]]])
        Z = np.array([[[np.nan]], [[np.nan]]])
        QI = np.array([[[np.nan]], [[np.nan]]])
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        self.assertTrue(np.isnan(CAPPI[0, 0]))
        self.assertTrue(np.isnan(QI_out[0, 0]))
        self.assertTrue(np.isnan(ELEV[0, 0]))

    def test_zone2_low_qi_fallback_and_nan_expansion(self):
        elevs = np.array([0.6, 1.0, 1.7, 3.0])
        # Both columns are in Zone 2 between e=2 (1.7 deg) and e=1 (1.0 deg) with low QI <= 0.1.
        # col 0: expanded pair (e=3, e=0) has valid data -> updates Z, QI, ELEV=0.6 deg
        # col 1: expanded pair (e=3, e=0) is all-NaN -> keeps previous valid values instead of overwriting with NaN
        H = np.array(
            [
                [[300.0, 300.0]],
                [[700.0, 700.0]],
                [[1300.0, 1300.0]],
                [[2200.0, 2200.0]],
            ]
        )
        Z = np.array(
            [
                [[20.0, np.nan]],
                [[10.0, 12.0]],
                [[14.0, 16.0]],
                [[30.0, np.nan]],
            ]
        )
        QI = np.array(
            [
                [[0.8, np.nan]],
                [[0.05, 0.05]],
                [[0.05, 0.05]],
                [[0.8, np.nan]],
            ]
        )
        ds = _make_dataset(elevs, Z, QI, H)

        CAPPI, QI_out, ELEV = make_CAPPI(ds, CAPPI_H=1000)

        self.assertAlmostEqual(CAPPI[0, 0], 25.0)
        self.assertAlmostEqual(QI_out[0, 0], 0.8)
        self.assertAlmostEqual(ELEV[0, 0], 0.6)

        self.assertAlmostEqual(CAPPI[0, 1], 14.0)
        self.assertAlmostEqual(QI_out[0, 1], 0.05)
        self.assertAlmostEqual(ELEV[0, 1], 1.0)


class TestMakeLUE(unittest.TestCase):
    def test_does_not_mutate_input_dataset(self):
        elevs = np.array([0.6, 1.3])
        Z_orig = np.array(
            [
                [[5.0, 20.0]],
                [[35.0, 15.0]],
            ]
        )
        QI_orig = np.array(
            [
                [[0.05, 0.8]],
                [[0.9, 0.7]],
            ]
        )
        H = np.array(
            [
                [[500.0, 500.0]],
                [[1200.0, 1200.0]],
            ]
        )
        ds = _make_dataset(elevs, Z_orig.copy(), QI_orig.copy(), H)
        dem = np.zeros((1, 2), dtype=float)

        LUE_Z, LUE_QI, LUE_ELEV = make_LUE(ds, dem)

        # Pixel (0, 0) upgraded to elevation 1.3; pixel (0, 1) stays at 0.6
        np.testing.assert_allclose(LUE_Z[0], [35.0, 20.0])
        np.testing.assert_allclose(LUE_QI[0], [0.9, 0.8])
        np.testing.assert_allclose(LUE_ELEV[0], [1.3, 0.6])

        # Input dataset must remain untouched
        np.testing.assert_allclose(ds.Z.values, Z_orig)
        np.testing.assert_allclose(ds.QI.values, QI_orig)


class TestRemoveSmallSpecks(unittest.TestCase):
    def test_preserves_small_nan_holes(self):
        image = np.full((10, 10), -32.0)
        # Small 2x2 NaN hole (< min_size=12), e.g. radar cone of silence
        image[4:6, 4:6] = np.nan

        cleaned = remove_small_specks(image, min_size=12)

        self.assertTrue(np.all(np.isnan(cleaned[4:6, 4:6])))
        non_hole = np.ones((10, 10), dtype=bool)
        non_hole[4:6, 4:6] = False
        np.testing.assert_array_equal(cleaned[non_hole], -32.0)

    def test_removes_small_speck_touching_nan_border(self):
        image = np.full((12, 12), -32.0)
        # Large NaN border outside radar coverage
        image[:3, :] = np.nan
        # Small 3-pixel noise speck touching the NaN border
        image[3, 4:7] = 20.0
        # Valid 4x4 precipitation echo (16 >= 12 pixels)
        image[6:10, 6:10] = 25.0

        cleaned = remove_small_specks(image, min_size=12)

        # Outer NaN border preserved
        self.assertTrue(np.all(np.isnan(cleaned[:3, :])))
        # Small border speck removed to -32
        np.testing.assert_array_equal(cleaned[3, 4:7], -32.0)
        # Valid precipitation echo preserved
        np.testing.assert_array_equal(cleaned[6:10, 6:10], 25.0)


class TestGenerateProductsEndToEnd(unittest.TestCase):
    def _run_generate_products(self, prod_types_str, tmpdir, ppi_path, dem_path, cart_data):
        out_dir = os.path.join(tmpdir, f"out_{prod_types_str.replace(', ', '_')}")
        os.makedirs(out_dir, exist_ok=True)

        # Build config following exact line layout of config_template.txt
        config_lines = [""] * 23
        config_lines[4] = prod_types_str  # line 5: PRODUCT TYPES
        config_lines[7] = "MAXZ"  # line 8: COMPOSITE TYPES
        config_lines[10] = "1000"  # line 11: CAPPI HEIGHT (meters)
        config_lines[13] = "1000"  # line 14: CARTESIAN RESOLUTION (meters)
        config_lines[16] = dem_path  # line 17: SHORT-RANGE DEM
        config_lines[19] = dem_path  # line 20: LONG-RANGE DEM
        config_lines[22] = os.path.join(REPO_ROOT, "1_quality_generation", "HIST_TOP12.nc")
        config_path = os.path.join(tmpdir, f"config_{prod_types_str.replace(', ', '_')}.txt")
        with open(config_path, "w") as f:
            f.write("\n".join(config_lines))

        stub_p2c = types.ModuleType("polar2cartesian_tools")

        def fake_polar2cartesian(ds_elev, dl):
            elev_val = float(ds_elev.elev.values)
            d = cart_data[elev_val]
            return {
                "Z": d["Z"].copy(),
                "QI": d["QI"].copy(),
                "H": d["H"].copy(),
                "xgrid": d["xgrid"].copy(),
                "ygrid": d["ygrid"].copy(),
            }

        stub_p2c.polar2cartesian = fake_polar2cartesian

        script_path = os.path.join(STAGE2_DIR, "generate_products.py")
        run_dir = os.path.join(tmpdir, f"run_{prod_types_str.replace(', ', '_')}")
        os.makedirs(run_dir, exist_ok=True)
        fake_script_file = os.path.join(run_dir, "generate_products.py")
        shutil.copyfile(script_path, fake_script_file)

        saved_p2c = sys.modules.get("polar2cartesian_tools")
        root_logger = logging.getLogger()
        saved_handlers = list(root_logger.handlers)
        sys.modules["polar2cartesian_tools"] = stub_p2c
        try:
            argv = [
                fake_script_file,
                "-i",
                ppi_path,
                "-o",
                out_dir,
                "-c",
                config_path,
            ]
            with mock.patch.object(sys, "argv", argv):
                runpy.run_path(fake_script_file, run_name="__main__")
        finally:
            for handler in list(root_logger.handlers):
                if handler not in saved_handlers:
                    root_logger.removeHandler(handler)
                    handler.close()
            if saved_p2c is not None:
                sys.modules["polar2cartesian_tools"] = saved_p2c
            else:
                sys.modules.pop("polar2cartesian_tools", None)

        return out_dir

    def test_lue_output_matches_with_or_without_cappi_and_preserves_raw_z(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create synthetic 2-elevation polar PPI input NetCDF
            elevs = np.array([0.6, 1.3], dtype=float)
            ppi_path = os.path.join(tmpdir, "PPI_CDV_VOLB_202607141200.nc")
            ppi_ds = xr.Dataset(
                {
                    "Z": (["elev", "azimuth", "range"], np.zeros((2, 2, 2))),
                    "Q": (["elev", "azimuth", "range"], np.ones((2, 2, 2))),
                },
                coords={"elev": elevs, "azimuth": [0.0, 1.0], "range": [500.0, 1000.0]},
                attrs={"observation_period": "2026-07-14T12:00Z"},
            )
            ppi_ds.to_netcdf(ppi_path, engine="scipy")

            # Create tiny EPSG:4326 GeoTIFF DEM at ~2500m elevation covering UTM 31N grid
            dem_path = os.path.join(tmpdir, "dem.tif")
            dem_data = np.full((10, 10), 2500.0, dtype=np.float32)
            dem_transform = from_origin(1.0, 42.5, 0.1, 0.1)
            with rasterio.open(
                dem_path,
                "w",
                driver="GTiff",
                height=10,
                width=10,
                count=1,
                dtype=rasterio.float32,
                crs="EPSG:4326",
                transform=dem_transform,
            ) as dst:
                dst.write(dem_data, 1)

            # Cartesian 2x2 grid in EPSG:25831 (around lon ~1.5E, lat ~42.0N)
            xgrid = np.array([375000.0, 376000.0])
            ygrid = np.array([4652000.0, 4651000.0])

            # Pixel (0, 0): elevated terrain (DEM=2500m), H[0]=3000m (500m AGL, 2000m above CAPPI_H=1000m)
            # Pixel (0, 1): low QI at elev 0 so make_LUE upgrades it to elev 1 -> checks Z[0] is not mutated!
            Z_0 = np.array([[25.0, 10.0], [18.0, -32.0]])
            QI_0 = np.array([[0.8, 0.05], [0.7, 0.9]])
            H_0 = np.array([[3000.0, 2800.0], [1200.0, 800.0]])

            Z_1 = np.array([[20.0, 35.0], [22.0, -32.0]])
            QI_1 = np.array([[0.7, 0.9], [0.8, 0.85]])
            H_1 = np.array([[3800.0, 3400.0], [2000.0, 1400.0]])

            cart_data = {
                0.6: {"Z": Z_0, "QI": QI_0, "H": H_0, "xgrid": xgrid, "ygrid": ygrid},
                1.3: {"Z": Z_1, "QI": QI_1, "H": H_1, "xgrid": xgrid, "ygrid": ygrid},
            }

            out_lue_only = self._run_generate_products(
                "LUE", tmpdir, ppi_path, dem_path, cart_data
            )
            out_both = self._run_generate_products(
                "LUE, CAPPI", tmpdir, ppi_path, dem_path, cart_data
            )

            with (
                xr.open_dataset(
                    os.path.join(out_lue_only, "LUE_CDV_VOLB_202607141200.nc"), engine="scipy"
                ) as ds_lue_only,
                xr.open_dataset(
                    os.path.join(out_both, "LUE_CDV_VOLB_202607141200.nc"), engine="scipy"
                ) as ds_lue_both,
                xr.open_dataset(
                    os.path.join(out_both, "CPI_CDV_VOLB_202607141200.nc"), engine="scipy"
                ) as ds_cpi_both,
            ):
                # 1. Enabling CAPPI alongside LUE must NOT alter LUE outputs
                np.testing.assert_allclose(
                    ds_lue_both["LUE_Q"].values, ds_lue_only["LUE_Q"].values
                )
                np.testing.assert_allclose(
                    ds_lue_both["LUE_Z"].values, ds_lue_only["LUE_Z"].values
                )
                np.testing.assert_allclose(
                    ds_lue_both["LUE_ELEV"].values, ds_lue_only["LUE_ELEV"].values
                )

                # 2. Raw lowest-elevation reflectivity Z[0] must NOT be overwritten by LUE_Z
                np.testing.assert_allclose(ds_lue_only["Z"].isel(elev=0).values, Z_0)
                np.testing.assert_allclose(ds_lue_both["Z"].isel(elev=0).values, Z_0)
                np.testing.assert_allclose(ds_cpi_both["Z"].isel(elev=0).values, Z_0)

                # 3. CAPPI_ELEV must contain elevation angles in degrees, not integer indices
                cappi_elev = ds_cpi_both["CAPPI_ELEV"].values
                valid_elevs = cappi_elev[~np.isnan(cappi_elev)]
                self.assertTrue(np.all(np.isin(valid_elevs, elevs)))


if __name__ == "__main__":
    unittest.main()
