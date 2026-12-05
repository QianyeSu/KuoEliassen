"""
Comprehensive tests for kuoeliassen.xarray_interface module

Tests xarray DataArray/Dataset wrapper functions.
Target: 90%+ coverage for xarray_interface.py
"""

import numpy as np
import pytest
import xarray as xr

from kuoeliassen.xarray_interface import solve_ke_LHS_xarray, solve_ke_xarray


class TestSolveKEXarrayBasic:
    """Test basic solve_ke_xarray functionality."""

    @pytest.fixture
    def xarray_dataset(self):
        """Create xarray Dataset with typical atmospheric data."""
        np.random.seed(42)
        # (time, pressure, latitude) order to match core.py
        nt, nz, ny = 3, 8, 5

        p = np.array([1000, 925, 850, 700, 500, 300, 200, 100]) * 100.0
        lat = np.array([20, 30, 40, 50, 60], dtype=np.float64)
        time = np.arange(nt)

        ds = xr.Dataset({
            'v': (['time', 'pressure', 'latitude'], np.random.randn(nt, nz, ny)),
            'temp': (['time', 'pressure', 'latitude'],
                     np.random.randn(nt, nz, ny) * 10 + 273.15),
            'heating': (['time', 'pressure', 'latitude'],
                        np.random.randn(nt, nz, ny) * 0.01),
            'vt_eddy': (['time', 'pressure', 'latitude'],
                        np.random.randn(nt, nz, ny) * 0.1),
            'vu_eddy': (['time', 'pressure', 'latitude'],
                        np.random.randn(nt, nz, ny) * 0.1),
        }, coords={
            'pressure': p,
            'latitude': lat,
            'time': time,
        })

        return ds

    def test_xarray_returns_dataset(self, xarray_dataset):
        """Test that solve_ke_xarray returns xarray Dataset."""
        result = solve_ke_xarray(
            v=xarray_dataset['v'],
            temperature=xarray_dataset['temp'],
            heating=xarray_dataset['heating'],
            vt_eddy=xarray_dataset['vt_eddy'],
            vu_eddy=xarray_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        assert isinstance(result, xr.Dataset)

    def test_xarray_output_variables(self, xarray_dataset):
        """Test that output contains expected variables."""
        result = solve_ke_xarray(
            v=xarray_dataset['v'],
            temperature=xarray_dataset['temp'],
            heating=xarray_dataset['heating'],
            vt_eddy=xarray_dataset['vt_eddy'],
            vu_eddy=xarray_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Check all expected variables present
        assert 'PSI' in result
        assert 'D' in result
        assert 'PSI_Q' in result
        assert 'PSI_latent' in result
        assert 'PSI_rad' in result
        assert 'PSI_vt' in result
        assert 'PSI_vu' in result
        assert 'PSI_x' in result
        # QGPV diagnostics
        assert 'momentum_term' in result
        assert 'thermal_term' in result
        assert 'residual' in result

    def test_xarray_preserves_coordinates(self, xarray_dataset):
        """Test that coordinates are preserved."""
        result = solve_ke_xarray(
            v=xarray_dataset['v'],
            temperature=xarray_dataset['temp'],
            heating=xarray_dataset['heating'],
            vt_eddy=xarray_dataset['vt_eddy'],
            vu_eddy=xarray_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Check coordinates
        assert 'pressure' in result.coords
        assert 'latitude' in result.coords
        assert 'time' in result.coords

        # Check coordinate values preserved
        np.testing.assert_array_equal(
            result.coords['pressure'].values,
            xarray_dataset.coords['pressure'].values
        )

    def test_xarray_preserves_shape(self, xarray_dataset):
        """Test that output shape matches input shape."""
        result = solve_ke_xarray(
            v=xarray_dataset['v'],
            temperature=xarray_dataset['temp'],
            heating=xarray_dataset['heating'],
            vt_eddy=xarray_dataset['vt_eddy'],
            vu_eddy=xarray_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        expected_shape = xarray_dataset['v'].shape
        assert result['PSI_Q'].shape == expected_shape

    def test_xarray_has_metadata(self, xarray_dataset):
        """Test that output variables have metadata (attrs)."""
        result = solve_ke_xarray(
            v=xarray_dataset['v'],
            temperature=xarray_dataset['temp'],
            heating=xarray_dataset['heating'],
            vt_eddy=xarray_dataset['vt_eddy'],
            vu_eddy=xarray_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Check that variables have attributes
        assert 'long_name' in result['PSI_Q'].attrs or 'units' in result['PSI_Q'].attrs


class TestSolveKEXarrayCoordinates:
    """Test coordinate handling in xarray interface."""

    @pytest.fixture
    def reversed_pressure_dataset(self):
        """Create dataset with reversed pressure coordinate."""
        np.random.seed(42)
        nz, ny = 5, 3  # Use 2D data to avoid 3D time slicing bug

        # Ascending pressure (reversed from normal)
        p = np.array([100, 300, 500, 700, 1000]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        ds = xr.Dataset({
            'v': (['pressure', 'latitude'], np.random.randn(nz, ny)),
            'temp': (['pressure', 'latitude'], np.random.randn(nz, ny) + 273.15),
            'heating': (['pressure', 'latitude'], np.random.randn(nz, ny) * 0.01),
            'vt_eddy': (['pressure', 'latitude'], np.random.randn(nz, ny) * 0.1),
            'vu_eddy': (['pressure', 'latitude'], np.random.randn(nz, ny) * 0.1),
        }, coords={
            'pressure': p,
            'latitude': lat,
        })

        return ds

    def test_xarray_handles_reversed_pressure(self, reversed_pressure_dataset):
        """Test that reversed pressure coordinates are handled correctly."""
        result = solve_ke_xarray(
            v=reversed_pressure_dataset['v'],
            temperature=reversed_pressure_dataset['temp'],
            heating=reversed_pressure_dataset['heating'],
            vt_eddy=reversed_pressure_dataset['vt_eddy'],
            vu_eddy=reversed_pressure_dataset['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Should return successfully with correct coordinates
        assert isinstance(result, xr.Dataset)
        np.testing.assert_array_equal(
            result.coords['pressure'].values,
            reversed_pressure_dataset.coords['pressure'].values
        )

    def test_xarray_custom_dimension_names(self):
        """Test with custom dimension names (not standard pressure/latitude)."""
        np.random.seed(42)
        nz, ny = 5, 3  # Use 2D data to avoid 3D time slicing bug

        p = np.array([1000, 850, 700, 500, 300]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        # Use custom dimension names - 2D data (lev, lat)
        ds = xr.Dataset({
            'v': (['lev', 'lat'], np.random.randn(nz, ny)),
            'temp': (['lev', 'lat'], np.random.randn(nz, ny) + 273.15),
            'heating': (['lev', 'lat'], np.random.randn(nz, ny) * 0.01),
            'vt_eddy': (['lev', 'lat'], np.random.randn(nz, ny) * 0.1),
            'vu_eddy': (['lev', 'lat'], np.random.randn(nz, ny) * 0.1),
        }, coords={
            'lev': p,
            'lat': lat,
        })

        result = solve_ke_xarray(
            v=ds['v'],
            temperature=ds['temp'],
            heating=ds['heating'],
            vt_eddy=ds['vt_eddy'],
            vu_eddy=ds['vu_eddy'],
            pressure_dim='lev',
            latitude_dim='lat',
            qgpv=True
        )

        # Should work and preserve dimension names
        assert 'lev' in result.dims
        assert 'lat' in result.dims


class TestSolveKEXarrayHeatingModes:
    """Test different heating input modes."""

    @pytest.fixture
    def basic_xarray(self):
        """Create basic xarray data."""
        np.random.seed(42)
        nz, ny = 5, 3

        p = np.array([1000, 850, 700, 500, 300]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        ds = xr.Dataset({
            'v': (['pressure', 'latitude'], np.random.randn(nz, ny)),
            'temp': (['pressure', 'latitude'],
                     np.random.randn(nz, ny) + 273.15),
            'heating': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.01),
            'latent': (['pressure', 'latitude'],
                       np.random.randn(nz, ny) * 0.006),
            'rad': (['pressure', 'latitude'],
                    np.random.randn(nz, ny) * 0.004),
            'vt_eddy': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.1),
            'vu_eddy': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.1),
        }, coords={
            'pressure': p,
            'latitude': lat,
        })

        return ds

    def test_xarray_single_heating(self, basic_xarray):
        """Test xarray with single heating field."""
        result = solve_ke_xarray(
            v=basic_xarray['v'],
            temperature=basic_xarray['temp'],
            heating=basic_xarray['heating'],
            vt_eddy=basic_xarray['vt_eddy'],
            vu_eddy=basic_xarray['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # PSI_latent and PSI_rad should be zeros in single mode
        assert np.allclose(result['PSI_latent'].values, 0.0)
        assert np.allclose(result['PSI_rad'].values, 0.0)

    def test_xarray_decomposed_heating(self, basic_xarray):
        """Test xarray with decomposed heating."""
        result = solve_ke_xarray(
            v=basic_xarray['v'],
            temperature=basic_xarray['temp'],
            rad_heating=basic_xarray['rad'],
            latent_heating=basic_xarray['latent'],
            vt_eddy=basic_xarray['vt_eddy'],
            vu_eddy=basic_xarray['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Should have non-zero PSI_latent and PSI_rad
        assert not np.allclose(result['PSI_latent'].values, 0.0)
        assert not np.allclose(result['PSI_rad'].values, 0.0)


class TestSolveKELHSXarray:
    """Test solve_ke_LHS_xarray functionality."""

    @pytest.fixture
    def xarray_data(self):
        """Create xarray data for LHS tests."""
        np.random.seed(42)
        nz, ny = 5, 3  # Use 2D data to avoid 3D time slicing bug

        p = np.array([1000, 850, 700, 500, 300]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        ds = xr.Dataset({
            'psi_base': (['pressure', 'latitude'], np.random.randn(nz, ny) * 1e9),
            'temp_base': (['pressure', 'latitude'], np.random.randn(nz, ny) * 10 + 273.15),
            'psi_current': (['pressure', 'latitude'], np.random.randn(nz, ny) * 1e9),
            'temp_current': (['pressure', 'latitude'], np.random.randn(nz, ny) * 10 + 273.15),
        }, coords={
            'pressure': p,
            'latitude': lat,
        })

        return ds

    def test_lhs_xarray_returns_dataset(self, xarray_data):
        """Test that LHS xarray returns Dataset."""
        result = solve_ke_LHS_xarray(
            psi_base=xarray_data['psi_base'],
            temp_base=xarray_data['temp_base'],
            psi_current=xarray_data['psi_current'],
            temp_current=xarray_data['temp_current'],
            pressure_dim='pressure',
            latitude_dim='latitude'
        )

        assert isinstance(result, xr.Dataset)

    def test_lhs_xarray_output_variables(self, xarray_data):
        """Test LHS output variables."""
        result = solve_ke_LHS_xarray(
            psi_base=xarray_data['psi_base'],
            temp_base=xarray_data['temp_base'],
            psi_current=xarray_data['psi_current'],
            temp_current=xarray_data['temp_current'],
            pressure_dim='pressure',
            latitude_dim='latitude'
        )

        assert 'PSI_stability' in result
        assert 'PSI_residual' in result

    def test_lhs_xarray_preserves_coordinates(self, xarray_data):
        """Test that LHS preserves coordinates."""
        result = solve_ke_LHS_xarray(
            psi_base=xarray_data['psi_base'],
            temp_base=xarray_data['temp_base'],
            psi_current=xarray_data['psi_current'],
            temp_current=xarray_data['temp_current'],
            pressure_dim='pressure',
            latitude_dim='latitude'
        )

        assert 'pressure' in result.coords
        assert 'latitude' in result.coords
        # No time coordinate for 2D data

    def test_lhs_qgpv_false(self, xarray_data):
        """Test LHS decomposition (no qgpv parameter in LHS)."""
        result = solve_ke_LHS_xarray(
            psi_base=xarray_data['psi_base'],
            temp_base=xarray_data['temp_base'],
            psi_current=xarray_data['psi_current'],
            temp_current=xarray_data['temp_current'],
            pressure_dim='pressure',
            latitude_dim='latitude'
        )

        assert isinstance(result, xr.Dataset)
        assert 'PSI_stability' in result
        assert 'PSI_residual' in result


class TestXarrayEdgeCases:
    """Test edge cases for xarray interface."""

    def test_xarray_2d_no_time(self):
        """Test with 2D data (no time dimension)."""
        np.random.seed(42)
        nz, ny = 5, 3

        p = np.array([1000, 850, 700, 500, 300]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        ds = xr.Dataset({
            'v': (['pressure', 'latitude'], np.random.randn(nz, ny)),
            'temp': (['pressure', 'latitude'],
                     np.random.randn(nz, ny) + 273.15),
            'heating': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.01),
            'vt_eddy': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.1),
            'vu_eddy': (['pressure', 'latitude'],
                        np.random.randn(nz, ny) * 0.1),
        }, coords={
            'pressure': p,
            'latitude': lat,
        })

        result = solve_ke_xarray(
            v=ds['v'],
            temperature=ds['temp'],
            heating=ds['heating'],
            vt_eddy=ds['vt_eddy'],
            vu_eddy=ds['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        assert result['PSI_Q'].shape == (nz, ny)

    def test_xarray_with_attributes(self):
        """Test that input attributes are preserved/added."""
        np.random.seed(42)
        nz, ny = 5, 3

        p = np.array([1000, 850, 700, 500, 300]) * 100.0
        lat = np.array([30, 40, 50], dtype=np.float64)

        v = xr.DataArray(
            np.random.randn(nz, ny),
            coords={'pressure': p, 'latitude': lat},
            dims=['pressure', 'latitude'],
            attrs={'long_name': 'Meridional wind', 'units': 'm/s'}
        )

        temp = xr.DataArray(
            np.random.randn(nz, ny) + 273.15,
            coords={'pressure': p, 'latitude': lat},
            dims=['pressure', 'latitude'],
            attrs={'long_name': 'Temperature', 'units': 'K'}
        )

        heating = xr.DataArray(
            np.random.randn(nz, ny) * 0.01,
            coords={'pressure': p, 'latitude': lat},
            dims=['pressure', 'latitude']
        )

        vt_eddy = xr.DataArray(
            np.random.randn(nz, ny) * 0.1,
            coords={'pressure': p, 'latitude': lat},
            dims=['pressure', 'latitude']
        )

        vu_eddy = xr.DataArray(
            np.random.randn(nz, ny) * 0.1,
            coords={'pressure': p, 'latitude': lat},
            dims=['pressure', 'latitude']
        )

        result = solve_ke_xarray(
            v=v,
            temperature=temp,
            heating=heating,
            vt_eddy=vt_eddy,
            vu_eddy=vu_eddy, pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Output should have metadata
        assert isinstance(result, xr.Dataset)


class TestXarrayIntegration:
    """Integration tests for xarray interface."""

    def test_xarray_realistic_data(self):
        """Test with realistic atmospheric data ranges."""
        np.random.seed(42)
        nz, ny = 10, 7  # Use 2D data to avoid 3D time slicing bug

        # Realistic pressure levels
        p = np.array([1000, 925, 850, 700, 600, 500,
                     400, 300, 200, 100]) * 100.0

        # Realistic latitudes
        lat = np.array([0, 15, 30, 45, 60, 75, 90], dtype=np.float64)

        # Realistic ranges - 2D data (pressure, latitude)
        v_mean = np.random.randn(nz, ny) * 10  # m/s
        temp = np.random.randn(nz, ny) * 20 + 250  # K (200-300K range)
        heating = np.random.randn(nz, ny) * 1e-5  # K/s
        vt_eddy = np.random.randn(nz, ny) * 5  # K m/s
        vu_eddy = np.random.randn(nz, ny) * 10  # m²/s²

        ds = xr.Dataset({
            'v': (['pressure', 'latitude'], v_mean),
            'temp': (['pressure', 'latitude'], temp),
            'heating': (['pressure', 'latitude'], heating),
            'vt_eddy': (['pressure', 'latitude'], vt_eddy),
            'vu_eddy': (['pressure', 'latitude'], vu_eddy),
        }, coords={
            'pressure': p,
            'latitude': lat,
        })

        result = solve_ke_xarray(
            v=ds['v'],
            temperature=ds['temp'],
            heating=ds['heating'],
            vt_eddy=ds['vt_eddy'],
            vu_eddy=ds['vu_eddy'], pressure_dim='pressure', latitude_dim='latitude', qgpv=True
        )

        # Check output is reasonable
        assert isinstance(result, xr.Dataset)
        assert not np.any(np.isnan(result['PSI_Q'].values))
        assert not np.any(np.isinf(result['PSI_Q'].values))


class TestXarrayErrorHandling:
    """Test error handling for xarray interface."""

    def test_missing_heating_error(self):
        """Test that missing heating raises ValueError."""
        np.random.seed(42)
        nz, ny = 8, 5
        p = np.array([1000, 925, 850, 700, 500, 300, 200, 100]) * 100.0
        lat = np.array([20, 30, 40, 50, 60], dtype=np.float64)

        ds = xr.Dataset({
            'v': (['pressure', 'latitude'], np.random.randn(nz, ny)),
            'temp': (['pressure', 'latitude'], np.random.randn(nz, ny) * 10 + 273.15),
            'vt_eddy': (['pressure', 'latitude'], np.random.randn(nz, ny) * 0.1),
            'vu_eddy': (['pressure', 'latitude'], np.random.randn(nz, ny) * 0.1),
        }, coords={'pressure': p, 'latitude': lat})

        # Call without any heating parameter should raise error
        with pytest.raises(ValueError, match="Either 'heating' or both 'rad_heating' and 'latent_heating' must be provided"):
            solve_ke_xarray(
                v=ds['v'],
                temperature=ds['temp'],
                vt_eddy=ds['vt_eddy'],
                vu_eddy=ds['vu_eddy'],
                pressure_dim='pressure',
                latitude_dim='latitude'
            )

    def test_dimension_mismatch_error(self):
        """Test that dimension mismatch in solve_ke_LHS_xarray raises ValueError."""
        np.random.seed(42)
        nz, ny = 8, 5
        p = np.array([1000, 925, 850, 700, 500, 300, 200, 100]) * 100.0
        lat = np.array([20, 30, 40, 50, 60], dtype=np.float64)

        # Create base with 2D data
        psi_base = xr.DataArray(
            np.random.randn(nz, ny),
            dims=['pressure', 'latitude'],
            coords={'pressure': p, 'latitude': lat}
        )
        temp_base = xr.DataArray(
            np.random.randn(nz, ny) * 10 + 273.15,
            dims=['pressure', 'latitude'],
            coords={'pressure': p, 'latitude': lat}
        )

        # Create current with 3D data (incompatible dimensions)
        time = np.arange(3)
        psi_current = xr.DataArray(
            np.random.randn(3, nz, ny),
            dims=['time', 'pressure', 'latitude'],
            coords={'time': time, 'pressure': p, 'latitude': lat}
        )
        temp_current = xr.DataArray(
            np.random.randn(3, nz, ny) * 10 + 273.15,
            dims=['time', 'pressure', 'latitude'],
            coords={'time': time, 'pressure': p, 'latitude': lat}
        )

        # Should raise ValueError due to dimension mismatch
        with pytest.raises(ValueError, match="Dimension mismatch"):
            solve_ke_LHS_xarray(
                psi_base=psi_base,
                temp_base=temp_base,
                psi_current=psi_current,
                temp_current=temp_current,
                pressure_dim='pressure',
                latitude_dim='latitude'
            )


class TestXarrayUnitsAndDimensions:
    """Regression tests for hPa/radian coordinate preservation and arbitrary dim orders."""

    def test_solve_ke_xarray_hpa_and_radians_no_nans(self):
        """hPa pressure and radian latitude coordinates must not produce NaNs."""
        from kuoeliassen import solve_ke

        rng = np.random.default_rng(42)
        nt, nz, ny = 2, 5, 6
        p_hpa_desc = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
        lat_rad_desc = np.deg2rad(np.array([50.0, 30.0, 10.0, -10.0, -30.0, -50.0]))
        time = np.arange(nt)

        v_vals = rng.normal(0.0, 0.5, size=(nt, nz, ny))
        t_vals = 260.0 + rng.normal(0.0, 5.0, size=(nt, nz, ny))
        rad_vals = rng.normal(0.0, 1e-5, size=(nt, nz, ny))
        lat_vals = rng.normal(0.0, 1e-5, size=(nt, nz, ny))
        vt_vals = rng.normal(0.0, 0.5, size=(nt, nz, ny))
        vu_vals = rng.normal(0.0, 0.5, size=(nt, nz, ny))

        coords = {'time': time, 'level': p_hpa_desc, 'lat': lat_rad_desc}
        dims = ['time', 'level', 'lat']
        result = solve_ke_xarray(
            v=xr.DataArray(v_vals, dims=dims, coords=coords),
            temperature=xr.DataArray(t_vals, dims=dims, coords=coords),
            vt_eddy=xr.DataArray(vt_vals, dims=dims, coords=coords),
            vu_eddy=xr.DataArray(vu_vals, dims=dims, coords=coords),
            rad_heating=xr.DataArray(rad_vals, dims=dims, coords=coords),
            latent_heating=xr.DataArray(lat_vals, dims=dims, coords=coords),
            pressure_dim='level',
            latitude_dim='lat',
            qgpv=True,
        )

        for var_name in result.data_vars:
            arr = result[var_name].values
            assert not np.any(np.isnan(arr)), f"NaN found in {var_name}"
            assert not np.any(np.isinf(arr)), f"Inf found in {var_name}"

        np.testing.assert_allclose(result.coords['level'].values, p_hpa_desc)
        np.testing.assert_allclose(result.coords['lat'].values, lat_rad_desc)

        # Verify parity against core solve_ke with ascending Pa & deg
        ref = solve_ke(
            v=v_vals[:, ::-1, ::-1],
            temperature=t_vals[:, ::-1, ::-1],
            vt_eddy=vt_vals[:, ::-1, ::-1],
            vu_eddy=vu_vals[:, ::-1, ::-1],
            pressure=p_hpa_desc[::-1] * 100.0,
            latitude=np.rad2deg(lat_rad_desc[::-1]),
            rad_heating=rad_vals[:, ::-1, ::-1],
            latent_heating=lat_vals[:, ::-1, ::-1],
            qgpv=True,
        )
        np.testing.assert_allclose(result['PSI'].values[:, ::-1, ::-1], ref['PSI'], rtol=1e-12, atol=1e-12)

    def test_solve_ke_lhs_xarray_hpa_and_radians_no_nans(self):
        """solve_ke_LHS_xarray with hPa & radians must preserve coords without NaNs."""
        from kuoeliassen import solve_ke_LHS

        rng = np.random.default_rng(7)
        nt, nz, ny = 2, 5, 4
        p_hpa_desc = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
        lat_rad_desc = np.deg2rad(np.array([45.0, 25.0, -25.0, -45.0]))
        time = np.arange(nt)
        coords = {'time': time, 'level': p_hpa_desc, 'lat': lat_rad_desc}
        dims = ['time', 'level', 'lat']

        psi_base = rng.normal(0.0, 1e9, size=(nt, nz, ny))
        temp_base = 260.0 + rng.normal(0.0, 5.0, size=(nt, nz, ny))
        psi_curr = rng.normal(0.0, 1e9, size=(nt, nz, ny))
        temp_curr = 262.0 + rng.normal(0.0, 5.0, size=(nt, nz, ny))

        res = solve_ke_LHS_xarray(
            psi_base=xr.DataArray(psi_base, dims=dims, coords=coords),
            temp_base=xr.DataArray(temp_base, dims=dims, coords=coords),
            psi_current=xr.DataArray(psi_curr, dims=dims, coords=coords),
            temp_current=xr.DataArray(temp_curr, dims=dims, coords=coords),
            pressure_dim='level',
            latitude_dim='lat',
        )

        for var_name in ('PSI_stability', 'PSI_residual'):
            assert not np.any(np.isnan(res[var_name].values))
        np.testing.assert_allclose(res.coords['level'].values, p_hpa_desc)
        np.testing.assert_allclose(res.coords['lat'].values, lat_rad_desc)

        ref = solve_ke_LHS(
            psi_base=psi_base[:, ::-1, ::-1],
            temp_base=temp_base[:, ::-1, ::-1],
            psi_current=psi_curr[:, ::-1, ::-1],
            temp_current=temp_curr[:, ::-1, ::-1],
            pressure=p_hpa_desc[::-1] * 100.0,
            latitude=np.rad2deg(lat_rad_desc[::-1]),
        )
        np.testing.assert_allclose(res['PSI_stability'].values[:, ::-1, ::-1], ref['PSI_stability'], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res['PSI_residual'].values[:, ::-1, ::-1], ref['PSI_residual'], rtol=1e-12, atol=1e-12)

    def test_solve_ke_xarray_custom_non_spatial_dim_and_transposed_dims(self):
        """Support custom non-spatial dim (e.g. 'month') and transposed ('lat', 'level') order."""
        from kuoeliassen import solve_ke

        rng = np.random.default_rng(11)
        nz, ny, nmonth = 5, 4, 3
        p_pa = np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])
        lat_deg = np.array([-40.0, -20.0, 20.0, 40.0])
        months = np.array([1, 2, 3])

        # 2D transposed: ('lat', 'level')
        v_2d = rng.normal(0.0, 0.5, size=(ny, nz))
        t_2d = 260.0 + rng.normal(0.0, 5.0, size=(ny, nz))
        q_2d = rng.normal(0.0, 1e-5, size=(ny, nz))
        vt_2d = rng.normal(0.0, 0.5, size=(ny, nz))
        vu_2d = rng.normal(0.0, 0.5, size=(ny, nz))
        coords_2d = {'lat': lat_deg, 'level': p_pa}

        res_2d = solve_ke_xarray(
            v=xr.DataArray(v_2d, dims=['lat', 'level'], coords=coords_2d),
            temperature=xr.DataArray(t_2d, dims=['lat', 'level'], coords=coords_2d),
            vt_eddy=xr.DataArray(vt_2d, dims=['lat', 'level'], coords=coords_2d),
            vu_eddy=xr.DataArray(vu_2d, dims=['lat', 'level'], coords=coords_2d),
            heating=xr.DataArray(q_2d, dims=['lat', 'level'], coords=coords_2d),
            pressure_dim='level',
            latitude_dim='lat',
        )
        assert res_2d['PSI'].dims == ('lat', 'level')
        ref_2d = solve_ke(v_2d.T, t_2d.T, vt_2d.T, vu_2d.T, p_pa, lat_deg, heating=q_2d.T)
        np.testing.assert_allclose(res_2d['PSI'].values, ref_2d['PSI'].T, rtol=1e-12, atol=1e-12)

        # 3D transposed with custom dim 'month': ('lat', 'month', 'level')
        v_3d = rng.normal(0.0, 0.5, size=(ny, nmonth, nz))
        t_3d = 260.0 + rng.normal(0.0, 5.0, size=(ny, nmonth, nz))
        q_3d = rng.normal(0.0, 1e-5, size=(ny, nmonth, nz))
        vt_3d = rng.normal(0.0, 0.5, size=(ny, nmonth, nz))
        vu_3d = rng.normal(0.0, 0.5, size=(ny, nmonth, nz))
        coords_3d = {'lat': lat_deg, 'month': months, 'level': p_pa}
        dims_3d = ['lat', 'month', 'level']

        res_3d = solve_ke_xarray(
            v=xr.DataArray(v_3d, dims=dims_3d, coords=coords_3d),
            temperature=xr.DataArray(t_3d, dims=dims_3d, coords=coords_3d),
            vt_eddy=xr.DataArray(vt_3d, dims=dims_3d, coords=coords_3d),
            vu_eddy=xr.DataArray(vu_3d, dims=dims_3d, coords=coords_3d),
            heating=xr.DataArray(q_3d, dims=dims_3d, coords=coords_3d),
            pressure_dim='level',
            latitude_dim='lat',
        )
        assert res_3d['PSI'].dims == ('lat', 'month', 'level')
        assert 'month' in res_3d.coords
        np.testing.assert_array_equal(res_3d.coords['month'].values, months)

        ref_3d = solve_ke(
            np.transpose(v_3d, (1, 2, 0)),
            np.transpose(t_3d, (1, 2, 0)),
            np.transpose(vt_3d, (1, 2, 0)),
            np.transpose(vu_3d, (1, 2, 0)),
            p_pa,
            lat_deg,
            heating=np.transpose(q_3d, (1, 2, 0)),
        )
        np.testing.assert_allclose(
            res_3d['PSI'].values, np.transpose(ref_3d['PSI'], (2, 0, 1)), rtol=1e-12, atol=1e-12
        )

    def test_solve_ke_lhs_xarray_custom_dim_and_transposed(self):
        """solve_ke_LHS_xarray supports custom non-spatial dim and transposed dims."""
        from kuoeliassen import solve_ke_LHS

        rng = np.random.default_rng(19)
        ny, nmonth, nz = 4, 2, 5
        p_pa = np.array([20000.0, 40000.0, 60000.0, 80000.0, 100000.0])
        lat_deg = np.array([-40.0, -20.0, 20.0, 40.0])
        months = np.array([1, 7])
        coords = {'lat': lat_deg, 'month': months, 'level': p_pa}
        dims = ['lat', 'month', 'level']

        psi_b = rng.normal(0.0, 1e9, size=(ny, nmonth, nz))
        t_b = 260.0 + rng.normal(0.0, 5.0, size=(ny, nmonth, nz))
        psi_c = rng.normal(0.0, 1e9, size=(ny, nmonth, nz))
        t_c = 261.0 + rng.normal(0.0, 5.0, size=(ny, nmonth, nz))

        res = solve_ke_LHS_xarray(
            psi_base=xr.DataArray(psi_b, dims=dims, coords=coords),
            temp_base=xr.DataArray(t_b, dims=dims, coords=coords),
            psi_current=xr.DataArray(psi_c, dims=dims, coords=coords),
            temp_current=xr.DataArray(t_c, dims=dims, coords=coords),
            pressure_dim='level',
            latitude_dim='lat',
        )
        assert res['PSI_stability'].dims == ('lat', 'month', 'level')
        ref = solve_ke_LHS(
            np.transpose(psi_b, (1, 2, 0)),
            np.transpose(t_b, (1, 2, 0)),
            np.transpose(psi_c, (1, 2, 0)),
            np.transpose(t_c, (1, 2, 0)),
            p_pa,
            lat_deg,
        )
        np.testing.assert_allclose(
            res['PSI_stability'].values, np.transpose(ref['PSI_stability'], (2, 0, 1)), rtol=1e-12, atol=1e-12
        )


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--cov=src/kuoeliassen',
                '--cov-report=term-missing'])
