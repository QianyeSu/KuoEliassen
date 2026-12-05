"""
Additional tests to achieve 95%+ code coverage
Tests edge cases and error handling paths
"""

import numpy as np
import pytest
import xarray as xr

import kuoeliassen.kuoeliassen_module as km
from kuoeliassen import solve_ke, solve_ke_LHS
from kuoeliassen.xarray_interface import solve_ke_LHS_xarray, solve_ke_xarray


class TestDirectWrapperCompatibility:
    """Regression tests for the direct Rust/C-ABI wrapper compatibility module."""

    def test_strided_1d_inputs_are_copied_before_fortran_call(self):
        """Strided 1D arrays must be handled safely without raw buffer corruption."""
        field = np.arange(10.0, dtype=np.float64)[::2]
        pressure = np.linspace(10000.0, 90000.0, 10, dtype=np.float64)[::2]

        result = km.vertical_gradient(field, pressure)

        np.testing.assert_allclose(result, np.full(field.shape, 2.0 / (pressure[1] - pressure[0])))

    def test_kuoeliassen_module_direct_functions_and_sor_solve_coo(self):
        """Verify all 10 legacy functions and sor_solve_coo positional/kwarg parity."""
        nlev, nlat = 6, 8
        pressure = np.linspace(10000.0, 100000.0, nlev)
        latitude = np.linspace(-60.0, 60.0, nlat)
        phi = np.deg2rad(latitude)

        p_norm = (pressure / 100000.0)[:, None]
        lat_cos = np.cos(phi)[None, :]
        temp = 215.0 + 70.0 * (p_norm ** 0.25) + 10.0 * lat_cos
        v = 0.5 * np.sin(2.0 * phi)[None, :] * np.ones((nlev, nlat))
        latent = 1e-5 * np.cos(phi)[None, :] * np.sin(np.pi * p_norm)
        rad = -0.3e-5 * np.ones((nlev, nlat))
        vt = 2.0 * np.sin(phi)[None, :] * np.ones((nlev, nlat))
        vu = 1.5 * np.sin(2.0 * phi)[None, :] * np.ones((nlev, nlat))

        dphi_coeff = km.meridional_gradient_coeff(phi)
        assert dphi_coeff.shape == (nlat,)
        assert np.all(np.isfinite(dphi_coeff))

        dv_dp = km.vertical_gradient_2d(v, pressure)
        dv_dy = km.meridional_gradient_2d(v, phi, 6.371e6)
        assert dv_dp.shape == (nlev, nlat)
        assert dv_dy.shape == (nlev, nlat)

        d_lat, d_rad, d_vt, d_vu, d_x, f_fric = km.compute_rhs_components(
            v, temp, latent, rad, vt, vu, pressure, phi, 1
        )
        d_total = d_lat + d_rad + d_vt + d_vu + d_x

        mt1, tt1 = km.compute_qgpv_balance_terms(
            temp, v, f_fric, latent + rad, vt, vu, pressure, phi
        )
        mt2, tt2 = km.compute_QGPV_balance_terms(
            temp, v, f_fric, latent + rad, vt, vu, pressure, phi
        )
        np.testing.assert_allclose(mt1, mt2, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tt1, tt2, rtol=1e-13, atol=1e-13)

        n_total = nlev * nlat
        row, col, val, nnz = km.build_ke_operator_coo(temp, pressure, phi, 1, n_total * 5)
        assert nnz > 0
        row_nnz = np.ascontiguousarray(row[:nnz], dtype=np.int32)
        col_nnz = np.ascontiguousarray(col[:nnz], dtype=np.int32)
        val_nnz = np.ascontiguousarray(val[:nnz], dtype=np.float64)

        rhs_2d = np.column_stack([d_total.ravel(), d_lat.ravel()])
        sol_pos, it_pos, res_pos, st_pos = km.sor_solve_coo(
            row_nnz, col_nnz, val_nnz, rhs_2d, n_total, nnz, 2, 1.5, 1e-9, 50000
        )
        sol_kw, it_kw, res_kw, st_kw = km.sor_solve_coo(
            row_coo=row_nnz,
            col_coo=col_nnz,
            val_coo=val_nnz,
            rhs=rhs_2d,
            n=n_total,
            nnz=nnz,
            nrhs=2,
            omega=1.5,
            tol=1e-9,
            max_iter=50000,
        )
        np.testing.assert_allclose(sol_pos, sol_kw, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(it_pos, it_kw)
        np.testing.assert_allclose(res_pos, res_kw, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(st_pos, st_kw)
        assert np.all(st_pos == 0)

        rhs_3d = np.stack([d_total, d_lat], axis=-1)
        sol_ke, _, _, st_ke = km.sor_solve_ke(
            temp, pressure, phi, rhs_3d, 1, 1.5, 1e-9, 50000
        )
        assert np.all(st_ke == 0)
        np.testing.assert_allclose(
            sol_ke[:, :, 0], sol_pos[:, 0].reshape((nlev, nlat)), rtol=1e-10, atol=1e-10
        )


class TestSORSolver:
    """Test SOR solver path (lines 72-100 in core.py)"""

    def test_sor_solver_basic(self):
        """Test SOR solver execution"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        # Create test data
        v = np.random.rand(nlev, nlat) * 0.1
        temperature = np.random.rand(nlev, nlat) * 50 + 250
        vt_eddy = np.random.rand(nlev, nlat) * 0.01
        vu_eddy = np.random.rand(nlev, nlat) * 0.01
        heating = np.random.rand(nlev, nlat) * 1e-5

        # Test with SOR solver
        result = solve_ke(
            v, temperature, vt_eddy, vu_eddy,
            pressure, latitude,
            heating=heating,
            solver='sor',
            omega=1.5,
            tol=1e-6,
            max_iter=5000
        )

        assert 'PSI' in result
        assert result['PSI'].shape == (nlev, nlat)

    def test_sor_solver_with_custom_params(self):
        """Test SOR with different parameters"""
        nlev, nlat = 4, 6
        pressure = np.linspace(20000, 90000, nlev)
        latitude = np.linspace(-45, 45, nlat)

        v = np.random.rand(nlev, nlat) * 0.05
        temperature = np.random.rand(nlev, nlat) * 40 + 260
        vt_eddy = np.random.rand(nlev, nlat) * 0.005
        vu_eddy = np.random.rand(nlev, nlat) * 0.005
        heating = np.random.rand(nlev, nlat) * 5e-6

        # Test with different omega and tolerance
        result = solve_ke(
            v, temperature, vt_eddy, vu_eddy,
            pressure, latitude,
            heating=heating,
            solver='sor',
            omega=1.8,
            tol=1e-7,
            max_iter=10000
        )

        assert result['PSI'].shape == (nlev, nlat)


class TestShapeValidation:
    """Test shape validation error paths"""

    def test_temperature_shape_mismatch(self):
        """Test temperature shape validation (line 260)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat + 1)  # Wrong shape
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="temperature shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_vt_eddy_shape_mismatch(self):
        """Test vt_eddy shape validation (line 260)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev + 1, nlat)  # Wrong shape
        vu_eddy = np.random.rand(nlev, nlat)
        heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="vt_eddy shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_vu_eddy_shape_mismatch(self):
        """Test vu_eddy shape validation (line 260)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat - 1)  # Wrong shape
        heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="vu_eddy shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_pressure_shape_mismatch(self):
        """Test pressure shape validation (line 263)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev + 1)  # Wrong shape
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="pressure shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_latitude_shape_mismatch(self):
        """Test latitude shape validation (line 263)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat - 1)  # Wrong shape

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="latitude shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_rad_heating_shape_mismatch(self):
        """Test rad_heating shape validation (line 272)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        rad_heating = np.random.rand(nlev + 1, nlat)  # Wrong shape
        latent_heating = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="rad_heating shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude,
                     rad_heating=rad_heating,
                     latent_heating=latent_heating)

    def test_latent_heating_shape_mismatch(self):
        """Test latent_heating shape validation (line 272)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        rad_heating = np.random.rand(nlev, nlat)
        latent_heating = np.random.rand(nlev, nlat + 1)  # Wrong shape

        with pytest.raises(ValueError, match="latent_heating shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude,
                     rad_heating=rad_heating,
                     latent_heating=latent_heating)

    def test_single_heating_shape_mismatch(self):
        """Test single heating shape validation (line 276)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)
        heating = np.random.rand(nlev - 1, nlat)  # Wrong shape

        with pytest.raises(ValueError, match="heating shape mismatch"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude, heating=heating)

    def test_no_heating_provided(self):
        """Test missing heating error (line 282)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat)
        temperature = np.random.rand(nlev, nlat)
        vt_eddy = np.random.rand(nlev, nlat)
        vu_eddy = np.random.rand(nlev, nlat)

        # Don't provide any heating
        with pytest.raises(ValueError, match="Either 'heating' or both"):
            solve_ke(v, temperature, vt_eddy, vu_eddy,
                     pressure, latitude)


class TestLHSShapeValidation:
    """Test solve_ke_LHS shape validation (lines 498, 540, 544, 546)"""

    def test_lhs_3d_shape_mismatch(self):
        """Test 3D shape validation in solve_ke_LHS (line 498)"""
        nlev, nlat, ntime = 5, 8, 3
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        psi_base = np.random.rand(ntime, nlev, nlat) * 1e10
        temp_base = np.random.rand(ntime, nlev, nlat) * 50 + 250
        psi_current = np.random.rand(
            ntime + 1, nlev, nlat) * 1e10  # Wrong time dimension
        temp_current = np.random.rand(ntime, nlev, nlat) * 50 + 260

        with pytest.raises(ValueError, match="shape"):
            solve_ke_LHS(psi_base, temp_base, psi_current, temp_current,
                         pressure, latitude)

    def test_lhs_3d_base_dim_mismatch(self):
        """Test 3D base state dimension validation (line 438)"""
        nlev, nlat, ntime = 5, 8, 3
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        psi_base = np.random.rand(nlev) * 1e10  # Wrong dim (1D)
        temp_base = np.random.rand(ntime, nlev, nlat) * 50 + 250
        psi_current = np.random.rand(ntime, nlev, nlat) * 1e10
        temp_current = np.random.rand(ntime, nlev, nlat) * 50 + 260

        with pytest.raises(ValueError, match="psi_base must be 2D or 3D"):
            solve_ke_LHS(psi_base, temp_base, psi_current, temp_current,
                         pressure, latitude)

    def test_lhs_2d_psi_base_mismatch(self):
        """Test 2D psi_base shape validation (line 540)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        psi_base = np.random.rand(nlev, nlat + 1) * 1e10  # Wrong lat dimension
        temp_base = np.random.rand(nlev, nlat) * 50 + 250
        psi_current = np.random.rand(nlev, nlat) * 1e10
        temp_current = np.random.rand(nlev, nlat) * 50 + 260

        with pytest.raises(ValueError, match="shape"):
            solve_ke_LHS(psi_base, temp_base, psi_current, temp_current,
                         pressure, latitude)

    def test_lhs_2d_pressure_mismatch(self):
        """Test pressure shape validation in LHS (line 544)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev - 1)  # Wrong shape
        latitude = np.linspace(-60, 60, nlat)

        psi_base = np.random.rand(nlev, nlat)
        temp_base = np.random.rand(nlev, nlat)
        psi_current = np.random.rand(nlev, nlat)
        temp_current = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="pressure shape"):
            solve_ke_LHS(psi_base, temp_base, psi_current, temp_current,
                         pressure, latitude)

    def test_lhs_2d_latitude_mismatch(self):
        """Test latitude shape validation in LHS (line 546)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat + 1)  # Wrong shape

        psi_base = np.random.rand(nlev, nlat)
        temp_base = np.random.rand(nlev, nlat)
        psi_current = np.random.rand(nlev, nlat)
        temp_current = np.random.rand(nlev, nlat)

        with pytest.raises(ValueError, match="latitude shape"):
            solve_ke_LHS(psi_base, temp_base, psi_current, temp_current,
                         pressure, latitude)


class TestXarrayEdgeCases:
    """Test xarray interface edge cases"""

    def test_xarray_dimension_mismatch(self):
        """Test xarray dimension mismatch error (line 237)"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        # Base with dims ['level', 'latitude']
        temp_base = xr.DataArray(
            np.random.rand(nlev, nlat) * 50 + 250,
            dims=['level', 'latitude'],
            coords={'level': pressure, 'latitude': latitude}
        )

        # Current with different dims ['plev', 'lat']
        temp_current = xr.DataArray(
            np.random.rand(nlev, nlat) * 50 + 260,
            dims=['plev', 'lat'],
            coords={'plev': pressure, 'lat': latitude}
        )

        psi_base = xr.DataArray(
            np.random.rand(nlev, nlat) * 1e10,
            dims=['level', 'latitude'],
            coords={'level': pressure, 'latitude': latitude}
        )

        psi_current = xr.DataArray(
            np.random.rand(nlev, nlat) * 1e10,
            dims=['plev', 'lat'],
            coords={'plev': pressure, 'lat': latitude}
        )

        # Should raise dimension mismatch error
        with pytest.raises(ValueError, match="Dimension mismatch"):
            solve_ke_LHS_xarray(psi_base, temp_base, psi_current, temp_current)

    def test_xarray_qgpv_true(self):
        """Test xarray with qgpv=True to cover line 125"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = xr.DataArray(
            np.random.rand(nlev, nlat) * 0.1,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        temperature = xr.DataArray(
            np.random.rand(nlev, nlat) * 50 + 250,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        heating = xr.DataArray(
            np.random.rand(nlev, nlat) * 1e-5,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        vt_eddy = xr.DataArray(
            np.random.rand(nlev, nlat) * 0.01,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        vu_eddy = xr.DataArray(
            np.random.rand(nlev, nlat) * 0.01,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        # Test with qgpv=True
        result = solve_ke_xarray(
            v, temperature, vt_eddy, vu_eddy,
            heating=heating,
            pressure_dim='pressure',
            latitude_dim='latitude',
            qgpv=True
        )

        # Verify QGPV terms are in result
        assert 'momentum_term' in result
        assert 'thermal_term' in result
        assert 'residual' in result

    def test_xarray_lhs_with_sor(self):
        """Test xarray LHS with solver='sor' to cover line 268"""
        nlev, nlat = 5, 8
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        psi_base = xr.DataArray(
            np.random.rand(nlev, nlat) * 1e10,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        temp_base = xr.DataArray(
            np.random.rand(nlev, nlat) * 50 + 250,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        psi_current = xr.DataArray(
            np.random.rand(nlev, nlat) * 1e10,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        temp_current = xr.DataArray(
            np.random.rand(nlev, nlat) * 50 + 260,
            dims=['pressure', 'latitude'],
            coords={'pressure': pressure, 'latitude': latitude}
        )

        # Test with solver='sor'
        result = solve_ke_LHS_xarray(
            psi_base, temp_base, psi_current, temp_current,
            pressure_dim='pressure',
            latitude_dim='latitude',
            solver='sor',
            omega=1.5,
            tol=1e-6,
            max_iter=5000
        )

        assert 'PSI_stability' in result
        assert 'PSI_residual' in result


class TestSolverRegistry:
    """Test solver registry and edge cases"""

    def test_unknown_solver_falls_back_to_lu(self):
        """Test that unknown solver falls back to LU"""
        nlev, nlat = 4, 6
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat) * 0.1
        temperature = np.random.rand(nlev, nlat) * 50 + 250
        vt_eddy = np.random.rand(nlev, nlat) * 0.01
        vu_eddy = np.random.rand(nlev, nlat) * 0.01
        heating = np.random.rand(nlev, nlat) * 1e-5

        # Use an unknown solver name - should fall back to LU
        result = solve_ke(
            v, temperature, vt_eddy, vu_eddy,
            pressure, latitude,
            heating=heating,
            solver='unknown_solver'  # Not in registry
        )

        # Should still work (fallback to LU)
        assert 'PSI' in result
        assert result['PSI'].shape == (nlev, nlat)

    def test_lu_solver_explicit(self):
        """Test explicit LU solver call"""
        nlev, nlat = 4, 6
        pressure = np.linspace(10000, 100000, nlev)
        latitude = np.linspace(-60, 60, nlat)

        v = np.random.rand(nlev, nlat) * 0.1
        temperature = np.random.rand(nlev, nlat) * 50 + 250
        vt_eddy = np.random.rand(nlev, nlat) * 0.01
        vu_eddy = np.random.rand(nlev, nlat) * 0.01
        heating = np.random.rand(nlev, nlat) * 1e-5

        # Explicitly use LU
        result = solve_ke(
            v, temperature, vt_eddy, vu_eddy,
            pressure, latitude,
            heating=heating,
            solver='lu'
        )

        assert 'PSI' in result
        assert result['PSI'].shape == (nlev, nlat)


class TestPDEResidualAndBandedLUParity:
    """Verify high-precision PDE residuals and Banded LU parity for nlev > nlat and nlev < nlat."""

    @staticmethod
    def _make_stable_problem(nlev, nlat):
        pressure = np.linspace(10000.0, 100000.0, nlev)
        latitude = np.linspace(-70.0, 70.0, nlat)
        phi = np.deg2rad(latitude)
        p_norm = (pressure / 100000.0)[:, None]
        lat_cos = np.cos(phi)[None, :]

        temp = 215.0 + 70.0 * (p_norm ** 0.25) + 10.0 * lat_cos
        v = 0.5 * np.sin(2.0 * phi)[None, :] * np.cos(np.pi * p_norm)
        heating = 1e-5 * np.cos(phi)[None, :] * np.sin(np.pi * p_norm)
        vt = 3.0 * np.sin(phi)[None, :] * (p_norm ** 0.5)
        vu = 2.0 * np.sin(2.0 * phi)[None, :] * p_norm
        return v, temp, vt, vu, heating, pressure, latitude

    @staticmethod
    def _build_operator_csr(temp, pressure, latitude):
        from scipy.sparse import coo_matrix

        nlev, nlat = temp.shape
        n_total = nlev * nlat
        phi = np.deg2rad(latitude)
        row, col, val, nnz = km.build_ke_operator_coo(temp, pressure, phi, 1, n_total * 5)
        return coo_matrix((val[:nnz], (row[:nnz], col[:nnz])), shape=(n_total, n_total)).tocsr()

    def test_lu_pde_residual_below_1e_11(self):
        """LU solver satisfies ||L*PSI - D|| / ||D|| < 1e-11."""
        v, temp, vt, vu, heating, p, lat = self._make_stable_problem(12, 16)
        res = solve_ke(v, temp, vt, vu, p, lat, heating=heating, solver='lu')

        L = self._build_operator_csr(temp, p, lat)
        psi_flat = res['PSI'].ravel()
        d_flat = res['D'].ravel()
        rel_res = np.linalg.norm(L.dot(psi_flat) - d_flat) / np.linalg.norm(d_flat)
        assert rel_res < 1e-11

    def test_sor_pde_residual_below_tol(self):
        """SOR solver satisfies ||L*PSI - D|| / ||D|| < tol."""
        tol = 1e-9
        v, temp, vt, vu, heating, p, lat = self._make_stable_problem(10, 14)
        res = solve_ke(
            v, temp, vt, vu, p, lat, heating=heating,
            solver='sor', omega=1.5, tol=tol, max_iter=50000,
        )

        L = self._build_operator_csr(temp, p, lat)
        psi_flat = res['PSI'].ravel()
        d_flat = res['D'].ravel()
        rel_res = np.linalg.norm(L.dot(psi_flat) - d_flat) / np.linalg.norm(d_flat)
        assert rel_res < tol

    @pytest.mark.parametrize("shape", [(18, 9), (9, 18)])
    def test_banded_lu_aspect_ratio_parity_with_scipy(self, shape):
        """Banded LU matches SciPy splu for both nlev > nlat and nlev < nlat."""
        from scipy.sparse.linalg import splu

        nlev, nlat = shape
        v, temp, vt, vu, heating, p, lat = self._make_stable_problem(nlev, nlat)
        res_rust = solve_ke(v, temp, vt, vu, p, lat, heating=heating, solver='lu')

        L_csc = self._build_operator_csr(temp, p, lat).tocsc()
        lu = splu(L_csc)
        psi_scipy = lu.solve(res_rust['D'].ravel()).reshape((nlev, nlat))

        psi_scale = max(1.0, float(np.max(np.abs(psi_scipy))))
        np.testing.assert_allclose(res_rust['PSI'], psi_scipy, rtol=1e-11, atol=1e-11 * psi_scale)

        rel_res = np.linalg.norm(L_csc.dot(res_rust['PSI'].ravel()) - res_rust['D'].ravel()) / np.linalg.norm(res_rust['D'].ravel())
        assert rel_res < 1e-11

        # Also verify solve_ke_LHS parity on both aspect ratios
        temp_curr = temp + 1.5 * np.cos(np.deg2rad(lat))[None, :]
        psi_curr = solve_ke(v, temp_curr, vt, vu, p, lat, heating=heating, solver='lu')['PSI']
        lhs_rust = solve_ke_LHS(res_rust['PSI'], temp, psi_curr, temp_curr, p, lat, solver='lu')

        L_curr_csc = self._build_operator_csr(temp_curr, p, lat).tocsc()
        delta_l = L_curr_csc - L_csc
        psi_stab_scipy = lu.solve(-delta_l.dot(res_rust['PSI'].ravel())).reshape((nlev, nlat))
        psi_res_scipy = lu.solve(-delta_l.dot((psi_curr - res_rust['PSI']).ravel())).reshape((nlev, nlat))

        stab_scale = max(1.0, float(np.max(np.abs(psi_stab_scipy))))
        res_scale = max(1.0, float(np.max(np.abs(psi_res_scipy))))
        np.testing.assert_allclose(lhs_rust['PSI_stability'], psi_stab_scipy, rtol=1e-11, atol=1e-11 * stab_scale)
        np.testing.assert_allclose(lhs_rust['PSI_residual'], psi_res_scipy, rtol=1e-11, atol=1e-11 * res_scale)
