"""
Comprehensive tests for KuoEliassen package

Target: 90%+ code coverage
"""
import subprocess
import sys
import typing

import numpy as np
import pytest
import xarray as xr


class TestPackageImports:
    """Test package imports and basic attributes."""

    def test_import_package(self):
        """Test that the package can be imported."""
        import kuoeliassen
        assert kuoeliassen.__version__ is not None
        assert kuoeliassen.__author__ is not None

    def test_import_solve_ke(self):
        """Test that solve_ke can be imported."""
        from kuoeliassen import solve_ke
        assert callable(solve_ke)

    def test_import_solve_ke_lhs(self):
        """Test that solve_ke_LHS can be imported."""
        from kuoeliassen.core import solve_ke_LHS
        assert callable(solve_ke_LHS)

    def test_import_xarray_interface(self):
        """Test that xarray interface can be imported."""
        from kuoeliassen.xarray_interface import solve_ke_xarray
        assert callable(solve_ke_xarray)

    def test_import_xarray_lhs(self):
        """Test that xarray LHS interface can be imported."""
        from kuoeliassen.xarray_interface import solve_ke_LHS_xarray
        assert callable(solve_ke_LHS_xarray)

    def test_package_all(self):
        """Test __all__ exports."""
        import kuoeliassen
        assert 'solve_ke' in kuoeliassen.__all__
        assert 'solve_ke_LHS' in kuoeliassen.__all__
        assert 'solve_ke_xarray' in kuoeliassen.__all__
        assert 'solve_ke_LHS_xarray' in kuoeliassen.__all__

    def test_lazy_scipy_import(self):
        """Importing kuoeliassen must not eagerly import scipy."""
        code = (
            "import sys, kuoeliassen; "
            "assert 'scipy' not in sys.modules, [k for k in sys.modules if k.startswith('scipy')]"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

    def test_pep604_type_hints(self):
        """Runtime type hints must evaluate cleanly using Python 3.10+ PEP 604 unions."""
        from kuoeliassen import solve_ke, solve_ke_LHS
        from kuoeliassen.xarray_interface import solve_ke_LHS_xarray, solve_ke_xarray

        for fn in (solve_ke, solve_ke_LHS, solve_ke_xarray, solve_ke_LHS_xarray):
            hints = typing.get_type_hints(fn)
            assert hints
            for ann in getattr(fn, "__annotations__", {}).values():
                if isinstance(ann, str):
                    assert "Optional[" not in ann and "Union[" not in ann


class TestSolveKEBasic:
    """Test basic solve_ke functionality."""

    @pytest.fixture
    def basic_data(self):
        """Create minimal test data."""
        np.random.seed(42)
        # (ntime, nlev, nlat) to match core.py expectations
        nt, nz, ny = 2, 5, 3

        data = {
            'v': np.random.randn(nt, nz, ny),
            'temperature': np.random.randn(nt, nz, ny) + 273.15,
            'heating': np.random.randn(nt, nz, ny) * 0.01,
            'vt_eddy': np.random.randn(nt, nz, ny) * 0.1,
            'vu_eddy': np.random.randn(nt, nz, ny) * 0.1,
            'pressure': np.array([1000, 850, 700, 500, 300], dtype=np.float64) * 100,
            'latitude': np.array([30, 35, 40], dtype=np.float64),
        }
        return data

    def test_single_heating_mode(self, basic_data):
        """Test solve_ke with single heating mode."""
        from kuoeliassen import solve_ke

        result = solve_ke(
            v=basic_data['v'],
            temperature=basic_data['temperature'],
            heating=basic_data['heating'],
            vt_eddy=basic_data['vt_eddy'],
            vu_eddy=basic_data['vu_eddy'],
            pressure=basic_data['pressure'],
            latitude=basic_data['latitude'],
            qgpv=True
        )

        # Check expected keys
        assert 'PSI' in result
        assert 'D' in result
        assert 'PSI_Q' in result
        assert 'PSI_latent' in result
        assert 'PSI_rad' in result
        assert 'PSI_vt' in result
        assert 'PSI_vu' in result
        assert 'PSI_x' in result
        # qgpv=True adds these
        assert 'momentum_term' in result
        assert 'thermal_term' in result
        assert 'residual' in result

        # Check shapes
        nt, nz, ny = basic_data['v'].shape
        assert result['PSI_Q'].shape == (nt, nz, ny)
        assert result['PSI_vt'].shape == (nt, nz, ny)

        # In single heating mode, PSI_latent and PSI_rad should be zeros
        assert np.allclose(result['PSI_latent'], 0.0)
        assert np.allclose(result['PSI_rad'], 0.0)

    def test_decomposed_heating_mode(self, basic_data):
        """Test solve_ke with decomposed heating (latent + rad)."""
        from kuoeliassen import solve_ke

        latent_heating = basic_data['heating'] * 0.6
        rad_heating = basic_data['heating'] * 0.4

        result = solve_ke(
            v=basic_data['v'],
            temperature=basic_data['temperature'],
            latent_heating=latent_heating,
            rad_heating=rad_heating,
            vt_eddy=basic_data['vt_eddy'],
            vu_eddy=basic_data['vu_eddy'],
            pressure=basic_data['pressure'],
            latitude=basic_data['latitude'],
            qgpv=True
        )

        # Check expected keys
        assert 'PSI_Q' in result
        assert 'PSI_latent' in result
        assert 'PSI_rad' in result

        # In decomposed mode, PSI_latent and PSI_rad should not be zeros
        assert not np.allclose(result['PSI_latent'], 0.0)
        assert not np.allclose(result['PSI_rad'], 0.0)

        # PSI_Q should be sum of components
        psi_sum = result['PSI_latent'] + result['PSI_rad']
        assert np.allclose(result['PSI_Q'], psi_sum, rtol=1e-5)

    def test_qgpv_false(self, basic_data):
        """Test solve_ke with qgpv=False."""
        from kuoeliassen import solve_ke

        result = solve_ke(
            v=basic_data['v'],
            temperature=basic_data['temperature'],
            heating=basic_data['heating'],
            vt_eddy=basic_data['vt_eddy'],
            vu_eddy=basic_data['vu_eddy'],
            pressure=basic_data['pressure'],
            latitude=basic_data['latitude'],
            qgpv=False
        )

        # Should still have all basic keys (but not qgpv-specific keys)
        assert 'PSI_Q' in result
        assert 'PSI_x' in result
        assert 'D' in result
        # qgpv=False means no momentum_term, thermal_term, residual
        assert 'momentum_term' not in result
        assert 'thermal_term' not in result
        assert 'residual' not in result

    def test_missing_heating_error(self, basic_data):
        """Test that missing heating raises ValueError."""
        from kuoeliassen import solve_ke

        with pytest.raises(ValueError, match="Either 'heating' or both 'rad_heating' and 'latent_heating' required"):
            solve_ke(
                v=basic_data['v'],
                temperature=basic_data['temperature'],
                # No heating parameter
                vt_eddy=basic_data['vt_eddy'],
                vu_eddy=basic_data['vu_eddy'],
                pressure=basic_data['pressure'],
                latitude=basic_data['latitude'],
                qgpv=True
            )

    # Note: If both heating and (rad_heating,latent_heating) are provided,
    # the code uses rad_heating and latent_heating (decomposed mode takes priority).
    # This is acceptable behavior, so no conflicting error test is needed.


class TestSolveKELHS:
    """Test solve_ke_LHS functionality."""

    @pytest.fixture
    def basic_data(self):
        """Create minimal test data for LHS decomposition."""
        np.random.seed(42)
        nlev, nlat = 5, 3  # Use 2D data: (pressure levels, latitudes)

        data = {
            # Streamfunction in kg/s - 2D: (nlev, nlat)
            'psi_base': np.random.randn(nlev, nlat) * 1e9,
            'temp_base': np.random.randn(nlev, nlat) * 10 + 273.15,
            'psi_current': np.random.randn(nlev, nlat) * 1e9,
            'temp_current': np.random.randn(nlev, nlat) * 10 + 273.15,
            # (nlev,) = (5,)
            'pressure': np.array([1000, 850, 700, 500, 300], dtype=np.float64) * 100,
            # (nlat,) = (3,)
            'latitude': np.array([30, 35, 40], dtype=np.float64),
        }
        return data

    def test_lhs_decomposition(self, basic_data):
        """Test LHS decomposition functionality."""
        from kuoeliassen.core import solve_ke_LHS

        result = solve_ke_LHS(
            psi_base=basic_data['psi_base'],
            temp_base=basic_data['temp_base'],
            psi_current=basic_data['psi_current'],
            temp_current=basic_data['temp_current'],
            pressure=basic_data['pressure'],
            latitude=basic_data['latitude']
        )

        # Check expected keys
        assert 'PSI_stability' in result
        assert 'PSI_residual' in result

        # Check shapes
        nlev, nlat = basic_data['psi_base'].shape  # 2D data now
        assert result['PSI_stability'].shape == (nlev, nlat)
        assert result['PSI_residual'].shape == (nlev, nlat)

    def test_lhs_qgpv_false(self, basic_data):
        """Test LHS decomposition (no qgpv parameter in LHS)."""
        from kuoeliassen.core import solve_ke_LHS

        result = solve_ke_LHS(
            psi_base=basic_data['psi_base'],
            temp_base=basic_data['temp_base'],
            psi_current=basic_data['psi_current'],
            temp_current=basic_data['temp_current'],
            pressure=basic_data['pressure'],
            latitude=basic_data['latitude']
        )

        # Check expected keys
        assert 'PSI_stability' in result
        assert 'PSI_residual' in result


class TestXarrayInterface:
    """Test xarray interface functions."""

    @pytest.fixture
    def xarray_data(self):
        """Create xarray test data."""
        nt, nz, ny = 2, 5, 3  # (time, pressure, latitude) order to match core.py

        p = np.array([1000, 850, 700, 500, 300], dtype=np.float64) * 100
        lat = np.array([30, 35, 40], dtype=np.float64)
        time = np.arange(nt)

        data = xr.Dataset({
            'v': (['time', 'level', 'lat'], np.random.randn(nt, nz, ny)),
            'temp': (['time', 'level', 'lat'], np.random.randn(nt, nz, ny) + 273.15),
            'heating': (['time', 'level', 'lat'], np.random.randn(nt, nz, ny) * 0.01),
            'vt_eddy': (['time', 'level', 'lat'], np.random.randn(nt, nz, ny) * 0.1),
            'vu_eddy': (['time', 'level', 'lat'], np.random.randn(nt, nz, ny) * 0.1),
        }, coords={
            'level': p,
            'lat': lat,
            'time': time,
        })

        return data

    def test_xarray_solve(self, xarray_data):
        """Test xarray interface with Dataset."""
        from kuoeliassen.xarray_interface import solve_ke_xarray

        result = solve_ke_xarray(
            v=xarray_data['v'],
            temperature=xarray_data['temp'],
            heating=xarray_data['heating'],
            vt_eddy=xarray_data['vt_eddy'],
            vu_eddy=xarray_data['vu_eddy'],
            pressure_dim='level',
            latitude_dim='lat',
            qgpv=True
        )

        # Should return xarray Dataset
        assert isinstance(result, xr.Dataset)

        # Check variables (correct keys: PSI_Q, PSI_vt, not D_vt)
        assert 'PSI_Q' in result
        assert 'PSI_vt' in result

        # Check coordinates preserved
        assert 'level' in result.coords
        assert 'lat' in result.coords

    def test_xarray_reverse_level(self, xarray_data):
        """Test xarray with reversed level coordinate."""
        from kuoeliassen.xarray_interface import solve_ke_xarray

        # Reverse level coordinate
        data_reversed = xarray_data.isel(level=slice(None, None, -1))

        result = solve_ke_xarray(
            v=data_reversed['v'],
            temperature=data_reversed['temp'],
            heating=data_reversed['heating'],
            vt_eddy=data_reversed['vt_eddy'],
            vu_eddy=data_reversed['vu_eddy'],
            pressure_dim='level',
            latitude_dim='lat',
            qgpv=True
        )

        # Should handle reversed coordinates correctly
        assert isinstance(result, xr.Dataset)
        assert 'PSI_Q' in result

    def test_xarray_lhs(self, xarray_data):
        """Test xarray LHS interface."""
        from kuoeliassen.xarray_interface import solve_ke_LHS_xarray

        # Create base and current PSI solutions (time, pressure, latitude order)
        nt, nz, ny = 2, 5, 3

        psi_base = xr.DataArray(np.random.randn(nt, nz, ny) * 1e9,
                                dims=['time', 'level', 'lat'],
                                coords=xarray_data.coords)
        psi_current = xr.DataArray(np.random.randn(nt, nz, ny) * 1e9,
                                   dims=['time', 'level', 'lat'],
                                   coords=xarray_data.coords)

        result = solve_ke_LHS_xarray(
            psi_base=psi_base,
            temp_base=xarray_data['temp'],
            psi_current=psi_current,
            temp_current=xarray_data['temp']
        )

        assert isinstance(result, xr.Dataset)
        assert 'PSI_stability' in result
        assert 'PSI_residual' in result


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_2d_input(self):
        """Test with 2D input (no time dimension)."""
        from kuoeliassen import solve_ke

        nz, ny = 5, 3

        v_mean = np.random.randn(nz, ny)
        temp = np.random.randn(nz, ny) + 273.15
        heating = np.random.randn(nz, ny) * 0.01
        vt_eddy = np.random.randn(nz, ny) * 0.1
        vu_eddy = np.random.randn(nz, ny) * 0.1
        level = np.array([1000, 850, 700, 500, 300], dtype=np.float64) * 100
        lat = np.array([30, 35, 40], dtype=np.float64)

        result = solve_ke(
            v=v_mean,
            temperature=temp,
            heating=heating,
            vt_eddy=vt_eddy,
            vu_eddy=vu_eddy,
            pressure=level,
            latitude=lat,
            qgpv=True
        )

        assert result['PSI_Q'].shape == (nz, ny)

    def test_1d_input(self):
        """Test with minimal 2D input (few latitude points)."""
        from kuoeliassen import solve_ke

        nz = 5
        ny = 2  # Minimum 2 latitude points to avoid boundary issues

        v_mean = np.random.randn(nz, ny)  # Shape (nz, ny)
        temp = np.random.randn(nz, ny) + 273.15
        heating = np.random.randn(nz, ny) * 0.01
        vt_eddy = np.random.randn(nz, ny) * 0.1
        vu_eddy = np.random.randn(nz, ny) * 0.1
        level = np.array([1000, 850, 700, 500, 300], dtype=np.float64) * 100
        lat = np.array([25.0, 35.0], dtype=np.float64)  # Two latitude points

        result = solve_ke(
            v=v_mean,
            temperature=temp,
            heating=heating,
            vt_eddy=vt_eddy,
            vu_eddy=vu_eddy,
            pressure=level,
            latitude=lat,
            qgpv=True
        )

        assert result['PSI_Q'].shape == (nz, ny)

    def test_dtype_conversion(self):
        """Test that float32 inputs are converted to float64."""
        from kuoeliassen import solve_ke

        nz, ny = 5, 3

        # Use float32
        v_mean = np.random.randn(nz, ny).astype(np.float32)
        temp = (np.random.randn(nz, ny) + 273.15).astype(np.float32)
        heating = (np.random.randn(nz, ny) * 0.01).astype(np.float32)
        vt_eddy = (np.random.randn(nz, ny) * 0.1).astype(np.float32)
        vu_eddy = (np.random.randn(nz, ny) * 0.1).astype(np.float32)
        level = np.array([1000, 850, 700, 500, 300], dtype=np.float32) * 100
        lat = np.array([30, 35, 40], dtype=np.float32)

        # Should not raise error
        result = solve_ke(
            v=v_mean,
            temperature=temp,
            heating=heating,
            vt_eddy=vt_eddy,
            vu_eddy=vu_eddy,
            pressure=level,
            latitude=lat,
            qgpv=True
        )

        # Result should be float64
        assert result['PSI_Q'].dtype == np.float64


class TestBatch3DParity:
    """Test 3D batch solve_ke and solve_ke_LHS parity against 2D timestep loops."""

    @staticmethod
    def _make_grid_data(nt=3, nz=6, ny=8, seed=123):
        rng = np.random.default_rng(seed)
        pressure = np.linspace(10000.0, 100000.0, nz)
        latitude = np.linspace(-60.0, 60.0, ny)
        p_norm = (pressure / 100000.0)[:, None]
        lat_cos = np.cos(np.deg2rad(latitude))[None, :]
        t_base_prof = 215.0 + 70.0 * (p_norm ** 0.25) + 10.0 * lat_cos

        temperature = t_base_prof[None, :, :] + rng.normal(0.0, 0.5, size=(nt, nz, ny))
        v = rng.normal(0.0, 0.5, size=(nt, nz, ny))
        vt_eddy = rng.normal(0.0, 1.0, size=(nt, nz, ny))
        vu_eddy = rng.normal(0.0, 1.0, size=(nt, nz, ny))
        rad_heating = rng.normal(0.0, 1e-5, size=(nt, nz, ny))
        latent_heating = rng.normal(0.0, 1e-5, size=(nt, nz, ny))
        return pressure, latitude, v, temperature, vt_eddy, vu_eddy, rad_heating, latent_heating

    @pytest.mark.parametrize("solver", ["lu", "sor"])
    def test_3d_solve_ke_parity_with_2d_loop(self, solver):
        """3D solve_ke matches per-timestep 2D calls for single and decomposed heating."""
        from kuoeliassen import solve_ke

        p, lat, v, temp, vt, vu, rad, latent = self._make_grid_data()
        nt = v.shape[0]

        # Single heating mode with qgpv=True
        res_3d = solve_ke(
            v, temp, vt, vu, p, lat,
            heating=rad + latent, qgpv=True, solver=solver, tol=1e-9,
        )
        for t in range(nt):
            res_2d = solve_ke(
                v[t], temp[t], vt[t], vu[t], p, lat,
                heating=rad[t] + latent[t], qgpv=True, solver=solver, tol=1e-9,
            )
            assert res_3d.keys() == res_2d.keys()
            for key in res_2d:
                np.testing.assert_allclose(res_3d[key][t], res_2d[key], rtol=1e-12, atol=1e-12)

        # Decomposed heating mode
        res_3d_dec = solve_ke(
            v, temp, vt, vu, p, lat,
            rad_heating=rad, latent_heating=latent, qgpv=False, solver=solver, tol=1e-9,
        )
        for t in range(nt):
            res_2d_dec = solve_ke(
                v[t], temp[t], vt[t], vu[t], p, lat,
                rad_heating=rad[t], latent_heating=latent[t], qgpv=False, solver=solver, tol=1e-9,
            )
            for key in res_2d_dec:
                np.testing.assert_allclose(res_3d_dec[key][t], res_2d_dec[key], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("solver", ["lu", "sor"])
    def test_3d_solve_ke_lhs_2d_and_3d_base_parity(self, solver):
        """3D solve_ke_LHS matches 2D loop for both 2D base and 3D base."""
        from kuoeliassen import solve_ke, solve_ke_LHS

        p, lat, v, temp, vt, vu, rad, latent = self._make_grid_data()
        nt = v.shape[0]
        psi_curr = solve_ke(v, temp, vt, vu, p, lat, heating=rad + latent, solver="lu")["PSI"]

        # 2D base state
        psi_base_2d = psi_curr[0]
        temp_base_2d = temp[0]
        lhs_3d_single = solve_ke_LHS(
            psi_base_2d, temp_base_2d, psi_curr, temp, p, lat, solver=solver, tol=1e-9,
        )
        for t in range(nt):
            lhs_2d = solve_ke_LHS(
                psi_base_2d, temp_base_2d, psi_curr[t], temp[t], p, lat, solver=solver, tol=1e-9,
            )
            for key in ("PSI_stability", "PSI_residual"):
                np.testing.assert_allclose(lhs_3d_single[key][t], lhs_2d[key], rtol=1e-12, atol=1e-12)

        # 3D base state
        rng = np.random.default_rng(99)
        psi_base_3d = psi_curr + rng.normal(0.0, 1e6, size=psi_curr.shape)
        temp_base_3d = temp - 1.5
        lhs_3d_full = solve_ke_LHS(
            psi_base_3d, temp_base_3d, psi_curr, temp, p, lat, solver=solver, tol=1e-9,
        )
        for t in range(nt):
            lhs_2d = solve_ke_LHS(
                psi_base_3d[t], temp_base_3d[t], psi_curr[t], temp[t], p, lat, solver=solver, tol=1e-9,
            )
            for key in ("PSI_stability", "PSI_residual"):
                np.testing.assert_allclose(lhs_3d_full[key][t], lhs_2d[key], rtol=1e-12, atol=1e-12)

    def test_3d_solve_ke_lhs_mixed_base_parity(self):
        """3D solve_ke_LHS handles mixed 2D/3D base inputs identically to 2D loop."""
        from kuoeliassen import solve_ke_LHS

        p, lat, _, temp, _, _, _, _ = self._make_grid_data()
        nt, nz, ny = temp.shape
        rng = np.random.default_rng(7)
        psi_base_2d = rng.normal(0.0, 1e9, size=(nz, ny))
        temp_base_3d = temp - 2.0
        psi_curr_3d = rng.normal(0.0, 1e9, size=(nt, nz, ny))

        lhs_3d = solve_ke_LHS(psi_base_2d, temp_base_3d, psi_curr_3d, temp, p, lat)
        for t in range(nt):
            lhs_2d = solve_ke_LHS(psi_base_2d, temp_base_3d[t], psi_curr_3d[t], temp[t], p, lat)
            for key in ("PSI_stability", "PSI_residual"):
                np.testing.assert_allclose(lhs_3d[key][t], lhs_2d[key], rtol=1e-12, atol=1e-12)

    def test_c_order_f_order_and_strided_inputs_parity(self):
        """Native C-order float64, F-order, and non-contiguous strided inputs match identically."""
        from kuoeliassen import _kuoeliassen_rs, solve_ke, solve_ke_LHS

        nt, nz, ny = 3, 8, 12
        p = np.linspace(10000.0, 100000.0, nz, dtype=np.float64)
        lat = np.linspace(-70.0, 70.0, ny, dtype=np.float64)
        phi = np.deg2rad(lat)
        p_norm = (p / 100000.0)[:, None]
        lat_cos = np.cos(phi)[None, :]
        t_prof = 200.0 + 90.0 * (p_norm ** 0.286) + 15.0 * lat_cos

        rng = np.random.default_rng(123)
        temp_3d = np.ascontiguousarray(t_prof[None, :, :] + rng.normal(0.0, 0.02, (nt, nz, ny)), dtype=np.float64)
        v_3d = np.ascontiguousarray(rng.normal(0.0, 0.5, (nt, nz, ny)), dtype=np.float64)
        vt_3d = np.ascontiguousarray(rng.normal(0.0, 1.0, (nt, nz, ny)), dtype=np.float64)
        vu_3d = np.ascontiguousarray(rng.normal(0.0, 1.0, (nt, nz, ny)), dtype=np.float64)
        rad_3d = np.ascontiguousarray(rng.normal(0.0, 1e-5, (nt, nz, ny)), dtype=np.float64)
        latent_3d = np.ascontiguousarray(rng.normal(0.0, 1e-5, (nt, nz, ny)), dtype=np.float64)

        def _make_variants(arr: np.ndarray) -> tuple:
            assert arr.flags["C_CONTIGUOUS"]
            f_arr = np.asfortranarray(arr)
            assert f_arr.flags["F_CONTIGUOUS"]
            padded = np.empty((*arr.shape[:-1], arr.shape[-1] * 2), dtype=arr.dtype)
            padded.fill(np.nan)
            padded[..., ::2] = arr
            s_arr = padded[..., ::2]
            assert not s_arr.flags["C_CONTIGUOUS"] and not s_arr.flags["F_CONTIGUOUS"]
            return arr, f_arr, s_arr

        # 2D & 3D solve_ke across LU and SOR + qgpv=True
        v_c, v_f, v_s = _make_variants(v_3d)
        t_c, t_f, t_s = _make_variants(temp_3d)
        vt_c, vt_f, vt_s = _make_variants(vt_3d)
        vu_c, vu_f, vu_s = _make_variants(vu_3d)
        r_c, r_f, r_s = _make_variants(rad_3d)
        l_c, l_f, l_s = _make_variants(latent_3d)
        p_c, _, p_s = _make_variants(p)
        lat_c, _, lat_s = _make_variants(lat)

        for solver in ("lu", "sor"):
            ref_3d = solve_ke(v_c, t_c, vt_c, vu_c, p_c, lat_c, rad_heating=r_c, latent_heating=l_c, qgpv=True, solver=solver, tol=1e-9)
            for args in (
                (v_f, t_f, vt_f, vu_f, p_c, lat_c, r_f, l_f),
                (v_s, t_s, vt_s, vu_s, p_s, lat_s, r_s, l_s),
            ):
                got_3d = solve_ke(args[0], args[1], args[2], args[3], args[4], args[5], rad_heating=args[6], latent_heating=args[7], qgpv=True, solver=solver, tol=1e-9)
                for key, ref_val in ref_3d.items():
                    assert got_3d[key].flags["C_CONTIGUOUS"] and got_3d[key].dtype == np.float64
                    np.testing.assert_allclose(got_3d[key], ref_val, rtol=1e-12, atol=1e-12)

            ref_2d = solve_ke(v_c[0], t_c[0], vt_c[0], vu_c[0], p_c, lat_c, heating=r_c[0] + l_c[0], qgpv=True, solver=solver, tol=1e-9)
            for v2, t2, vt2, vu2, p2, la2, h2 in (
                (np.asfortranarray(v_3d[0]), np.asfortranarray(temp_3d[0]), np.asfortranarray(vt_3d[0]), np.asfortranarray(vu_3d[0]), p_c, lat_c, np.asfortranarray(rad_3d[0] + latent_3d[0])),
                (v_s[0], t_s[0], vt_s[0], vu_s[0], p_s, lat_s, r_s[0] + l_s[0]),
            ):
                got_2d = solve_ke(v2, t2, vt2, vu2, p2, la2, heating=h2, qgpv=True, solver=solver, tol=1e-9)
                for key, ref_val in ref_2d.items():
                    assert got_2d[key].flags["C_CONTIGUOUS"] and got_2d[key].dtype == np.float64
                    np.testing.assert_allclose(got_2d[key], ref_val, rtol=1e-12, atol=1e-12)

        # 2D & 3D solve_ke_LHS parity across C-order, F-order, and strided views
        psi_curr_3d = solve_ke(v_c, t_c, vt_c, vu_c, p_c, lat_c, heating=r_c + l_c)["PSI"]
        psi_c, psi_f, psi_s = _make_variants(psi_curr_3d)
        tbase_3d = temp_3d - 1.5
        tb_c, tb_f, tb_s = _make_variants(tbase_3d)
        pb_c, _, pb_s = _make_variants(psi_curr_3d * 0.9)

        lhs_ref_3d = solve_ke_LHS(pb_c, tb_c, psi_c, t_c, p_c, lat_c)
        for pb, tb, pc, tc, pv, lv in (
            (np.asfortranarray(pb_c), tb_f, psi_f, t_f, p_c, lat_c),
            (pb_s, tb_s, psi_s, t_s, p_s, lat_s),
        ):
            lhs_got_3d = solve_ke_LHS(pb, tb, pc, tc, pv, lv)
            for key in ("PSI_stability", "PSI_residual"):
                assert lhs_got_3d[key].flags["C_CONTIGUOUS"]
                np.testing.assert_allclose(lhs_got_3d[key], lhs_ref_3d[key], rtol=1e-12, atol=1e-12)

        lhs_ref_2d = solve_ke_LHS(pb_c[0], tb_c[0], psi_c[0], t_c[0], p_c, lat_c)
        for pb, tb, pc, tc, pv, lv in (
            (np.asfortranarray(pb_c[0]), np.asfortranarray(tb_c[0]), np.asfortranarray(psi_c[0]), np.asfortranarray(t_c[0]), p_c, lat_c),
            (pb_s[0], tb_s[0], psi_s[0], t_s[0], p_s, lat_s),
        ):
            lhs_got_2d = solve_ke_LHS(pb, tb, pc, tc, pv, lv)
            for key in ("PSI_stability", "PSI_residual"):
                assert lhs_got_2d[key].flags["C_CONTIGUOUS"]
                np.testing.assert_allclose(lhs_got_2d[key], lhs_ref_2d[key], rtol=1e-12, atol=1e-12)

        # Direct Rust PyO3 kernels accept C-order, F-order, and strided views identically
        v2_c, v2_f, v2_s = _make_variants(v_3d[0])
        t2_c, t2_f, t2_s = _make_variants(temp_3d[0])
        lh2_c, lh2_f, lh2_s = _make_variants(latent_3d[0])
        rh2_c, rh2_f, rh2_s = _make_variants(rad_3d[0])
        vt2_c, vt2_f, vt2_s = _make_variants(vt_3d[0])
        vu2_c, vu2_f, vu2_s = _make_variants(vu_3d[0])
        phi_c, _, phi_s = _make_variants(phi)

        rhs_ref = _kuoeliassen_rs.compute_rhs_components(v2_c, t2_c, lh2_c, rh2_c, vt2_c, vu2_c, p_c, phi_c, 1)
        for args in (
            (v2_f, t2_f, lh2_f, rh2_f, vt2_f, vu2_f, p_c, phi_c),
            (v2_s, t2_s, lh2_s, rh2_s, vt2_s, vu2_s, p_s, phi_s),
        ):
            rhs_got = _kuoeliassen_rs.compute_rhs_components(*args, 1)
            for g, r in zip(rhs_got, rhs_ref):
                assert g.flags["C_CONTIGUOUS"]
                np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-12)

        n = nz * ny
        row_c, col_c, val_c, nnz_c = _kuoeliassen_rs.build_ke_operator_coo(t2_c, p_c, phi_c, 1, n * 5)
        row_f, col_f, val_f, nnz_f = _kuoeliassen_rs.build_ke_operator_coo(t2_f, p_c, phi_c, 1, n * 5)
        row_s, col_s, val_s, nnz_s = _kuoeliassen_rs.build_ke_operator_coo(t2_s, p_s, phi_s, 1, n * 5)
        assert nnz_f == nnz_c and nnz_s == nnz_c
        np.testing.assert_array_equal(row_f[:nnz_f], row_c[:nnz_c])
        np.testing.assert_array_equal(col_f[:nnz_f], col_c[:nnz_c])
        np.testing.assert_allclose(val_f[:nnz_f], val_c[:nnz_c], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(row_s[:nnz_s], row_c[:nnz_c])
        np.testing.assert_array_equal(col_s[:nnz_s], col_c[:nnz_c])
        np.testing.assert_allclose(val_s[:nnz_s], val_c[:nnz_c], rtol=1e-12, atol=1e-12)

        rhs_ke_3d = np.ascontiguousarray(rhs_ref[0][:, :, None])
        rhs_ke_f = np.asfortranarray(rhs_ke_3d)
        sor_ke_c = _kuoeliassen_rs.sor_solve_ke(t2_c, p_c, phi_c, rhs_ke_3d, 1, 1.8, 1e-9, 20000)
        sor_ke_f = _kuoeliassen_rs.sor_solve_ke(t2_f, p_c, phi_c, rhs_ke_f, 1, 1.8, 1e-9, 20000)
        assert sor_ke_f[0].flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(sor_ke_f[0], sor_ke_c[0], rtol=1e-12, atol=1e-12)

        rhs_coo_c = np.ascontiguousarray(rhs_ref[0].reshape(n, 1))
        rhs_coo_f = np.asfortranarray(rhs_coo_c)
        sor_coo_c = _kuoeliassen_rs.sor_solve_coo(
            row_c[:nnz_c], col_c[:nnz_c], val_c[:nnz_c], rhs_coo_c, n, nnz_c, 1, 1.8, 1e-9, 20000,
        )
        sor_coo_f = _kuoeliassen_rs.sor_solve_coo(
            row_f[:nnz_f], col_f[:nnz_f], val_f[:nnz_f], rhs_coo_f, n, nnz_f, 1, 1.8, 1e-9, 20000,
        )
        assert sor_coo_f[0].flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(sor_coo_f[0], sor_coo_c[0], rtol=1e-12, atol=1e-12)


class TestUtilityFunctions:
    """Test utility functions if any."""

    def test_version_string(self):
        """Test version string format."""
        import kuoeliassen
        version = kuoeliassen.__version__

        # Should be semantic version format
        parts = version.split('.')
        assert len(parts) >= 2
        assert all(p.isdigit() or p[0].isdigit() for p in parts)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--cov=src/kuoeliassen',
                '--cov-report=term-missing'])
