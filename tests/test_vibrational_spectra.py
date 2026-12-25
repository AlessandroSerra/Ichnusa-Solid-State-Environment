"""Regression and analytical tests for spectral frequency grids."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from isse.constants import THZ_TO_CM, PS_TO_FS
from isse.analysis.vibrational_spectra import (
    calculate_vdos,
    velocity_autocorrelation,
    vibrational_density_of_states,
)
from isse.core.structures import Atoms, Trajectory


def make_velocity_trajectory(directory, second_velocity, masses=None, *, last_masses=None):
    path = Path(directory) / "trajectory"
    path.touch()
    symbols = ["Si"] if masses is None else ["Si", "O"]
    frames = []
    for i, velocity in enumerate((1., second_velocity)):
        velocities = [[velocity, 0., 0.]]
        if len(symbols) == 2:
            velocities.append([1., 0., 0.])
        frames.append(Atoms(
            symbols=symbols, positions=np.zeros((len(symbols), 3)), cell=np.eye(3),
            velocities=np.array(velocities),
            masses=last_masses if i == 1 and last_masses is not None else masses,
        ))
    return Trajectory(path, range(len(frames)), lambda path, offset: frames[offset])


def legacy_filon(corr, time_step, width=None):
    """Scalar reference for the original Filon grid and quadrature."""
    n = (len(corr) - 1) // 2 * 2
    values = np.array(corr[:n + 1], dtype=float)
    dt = time_step / PS_TO_FS
    if width is not None:
        values *= np.exp(-0.5 * (0.5 * width * np.arange(n + 1) / n) ** 2)
    dw = 2 * np.pi / (n * dt)
    result = []
    for nu in range(n + 1):
        theta = nu * dw * dt
        s = np.sin(theta)
        c = np.cos(theta)
        if abs(theta) < 1e-9:
            a, b, g = 0., 2 / 3, 4 / 3
        else:
            a = (theta**2 + theta * s * c - 2 * s**2) / theta**3
            b = 2 * (theta * (1 + c**2) - 2 * s * c) / theta**3
            g = 4 * (s - theta * c) / theta**3
        even = np.sum(values[::2] * np.cos(theta * np.arange(0, n + 1, 2)))
        even -= 0.5 * (values[0] + values[n] * np.cos(theta * n))
        odd = np.sum(values[1::2] * np.cos(theta * np.arange(1, n, 2)))
        result.append(2 * dt * (a * values[n] * np.sin(nu * dw * n * dt)
                                + b * even + g * odd))
    return np.arange(n + 1) * dw / (2 * np.pi) * THZ_TO_CM, np.array(result)


class SpectralTests(unittest.TestCase):
    def test_legacy_filon(self):
        for size in (31, 32):
            corr = np.random.default_rng(size).normal(size=size)
            original = corr.copy()
            for width in (None, 0., 3.):
                with self.subTest(size=size, width=width):
                    actual = calculate_vdos(corr, 0.1, method="filon",
                                            gaussian_filter_width=width)
                    expected = legacy_filon(corr, 0.1, width)
                    assert_array_equal(actual[0], expected[0])
                    assert_allclose(actual[1], expected[1], atol=1e-15)
            assert_array_equal(corr, original)

    def test_legacy_fft(self):
        for size in (31, 32):
            corr = np.random.default_rng(size).normal(size=size)
            for width in (None, 3.):
                values = corr.copy()
                if width is not None:
                    values *= np.exp(-0.5 * (0.5 * width * np.arange(size)
                                            / (size - 1)) ** 2)
                values[[0, -1]] *= 0.5
                frequency, spectrum = calculate_vdos(
                    corr, 0.1, gaussian_filter_width=width)
                assert_array_equal(frequency, np.fft.rfftfreq(size, 0.1 / PS_TO_FS) * THZ_TO_CM)
                assert_array_equal(spectrum, 2 * (0.1 / PS_TO_FS) * np.fft.rfft(values).real)

    def test_custom_grid_and_wrapper(self):
        for size in (101, 1000):
            corr = np.exp(-np.arange(size) / 100)
            for maximum, count in ((5000., 101), (5023., 101), (0., 1), (49., 1)):
                options = dict(method="filon", frequency_step=50., frequency_max=maximum)
                frequency, spectrum = vibrational_density_of_states(corr, 0.1, **options)
                assert_array_equal(frequency, np.arange(count) * 50.)
                self.assertEqual(spectrum.shape, frequency.shape)
                self.assertTrue(np.isfinite(spectrum).all())
                wrapped = calculate_vdos(corr, 0.1, **options)
                assert_array_equal(wrapped[0], frequency)
                assert_array_equal(wrapped[1], spectrum)

    def test_single_grid_options(self):
        corr = np.ones(101)
        nyquist = THZ_TO_CM / (2 * 0.1 / PS_TO_FS)
        frequency, spectrum = calculate_vdos(corr, 0.1, method="filon", frequency_step=1000.)
        assert_array_equal(frequency, np.arange(int(nyquist // 1000) + 1) * 1000.)
        self.assertEqual(frequency.shape, spectrum.shape)
        legacy_frequency, legacy_spectrum = calculate_vdos(corr, 0.1, method="filon")
        frequency, spectrum = calculate_vdos(corr, 0.1, method="filon", frequency_max=10000.)
        mask = legacy_frequency <= 10000.
        assert_allclose(frequency, legacy_frequency[mask])
        assert_allclose(spectrum, legacy_spectrum[mask], atol=1e-15)

    def test_matching_frequencies_and_damping(self):
        corr = np.random.default_rng(3).normal(size=101)
        step = THZ_TO_CM / (100 * 0.1 / PS_TO_FS)
        for width in (None, 4.):
            old_frequency, old_spectrum = calculate_vdos(
                corr, 0.1, method="filon", gaussian_filter_width=width)
            frequency, spectrum = calculate_vdos(
                corr, 0.1, method="filon", gaussian_filter_width=width,
                frequency_step=step, frequency_max=step * 40)
            assert_allclose(frequency, old_frequency[:41])
            assert_allclose(spectrum, old_spectrum[:41], atol=1e-14)

    def test_invalid_parameters(self):
        for name, values in (("frequency_step", (0., -1., np.nan, np.inf, -np.inf)),
                             ("frequency_max", (-1., np.nan, np.inf, -np.inf))):
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        calculate_vdos(np.ones(11), 0.1, method="filon", **{name: value})
        for options in ({"frequency_step": 50.}, {"frequency_max": 0.},
                        {"frequency_step": 50., "frequency_max": 5000.}):
            with self.assertRaisesRegex(ValueError, "filon"):
                calculate_vdos(np.ones(11), 0.1, **options)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            calculate_vdos(np.ones(11), 1., method="filon", frequency_max=THZ_TO_CM * 1000)

    def test_time_step_must_be_finite_and_positive(self):
        with TemporaryDirectory() as directory:
            trajectory = make_velocity_trajectory(directory, 2.)
            with np.errstate(invalid="raise"):
                for dt in (np.nan, np.inf, -np.inf, 0., -1.):
                    for entry in ("vacf", "vdos"):
                        with self.subTest(dt=dt, entry=entry):
                            with self.assertRaisesRegex(ValueError, "time_step.*finite.*positive"):
                                if entry == "vacf":
                                    velocity_autocorrelation(
                                        trajectory, time_step=dt, remove_com=False,
                                    )
                                else:
                                    calculate_vdos([1., 0., 0.], dt)
            # The lag-one average is 1*2; at zero lag it is (1**2+2**2)/2.
            assert_allclose(
                velocity_autocorrelation(trajectory, remove_com=False), [1., 0.8],
            )
            time, vacf = velocity_autocorrelation(
                trajectory, time_step=0.5, remove_com=False,
            )
            assert_array_equal(time, [0., 0.5])
            assert_allclose(vacf, [1., 0.8])

    def test_vdos_accepts_in_memory_frames(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory"
            path.touch()
            frames = [
                Atoms(
                    symbols=["Si"], positions=np.zeros((1, 3)), cell=np.eye(3),
                    velocities=np.array([[float(i), 0., 0.]]),
                )
                for i in (1, 2, 3)
            ]
            trajectory = Trajectory(path, range(3), lambda path, offset: frames[offset])
            expected = calculate_vdos([1., 6 / 7, 9 / 14], 1.)
            for data in (trajectory, frames, tuple(frames)):
                with self.subTest(input_type=type(data).__name__):
                    frequency, spectrum = vibrational_density_of_states(
                        data, 1., remove_com=False,
                    )
                    assert_array_equal(frequency, expected[0])
                    assert_allclose(spectrum, expected[1])
            with self.assertRaisesRegex(ValueError, "vacf must contain at least three points"):
                vibrational_density_of_states(tuple(frames[:2]), 1., remove_com=False)

    def test_vdos_validates_time_vacf_tuple_shape_but_ignores_time_values(self):
        corr = [1., 0.5, 0.]
        expected = calculate_vdos(corr, 1.)
        frequency, spectrum = vibrational_density_of_states(([np.nan, 2., 1.], corr), 1.)
        assert_array_equal(frequency, expected[0])
        assert_array_equal(spectrum, expected[1])
        for time, vacf in ((1., corr), ([0., 1.], corr), ([[0., 1., 2.]], corr),
                           ([0., 1., 2.], [corr]), ([0., 1., 2.], 0.5)):
            with self.subTest(time=time, vacf=vacf):
                with self.assertRaisesRegex(ValueError, "time, vacf.*one-dimensional.*same length"):
                    vibrational_density_of_states((time, vacf), 1.)
        with self.assertRaisesRegex(ValueError, "vacf must contain at least three points"):
            vibrational_density_of_states((1., 0.5), 1.)

    def test_vacf_reads_trajectory_in_batches(self):
        expected = [1., 10 / 11, 26 / 33, 7 / 11, 5 / 11]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory"
            path.touch()
            for size, batches in ((1, [(0,), (1,), (2,), (3,), (4,)]),
                                  (2, [(0, 1), (2, 3), (4,)]),
                                  (100, [(0, 1, 2, 3, 4)])):
                for use_batch_reader in (True, False):
                    with self.subTest(size=size, batch_reader=use_batch_reader):
                        single_calls = []
                        batch_calls = []

                        def make_frame(offset):
                            return Atoms(
                                symbols=["Si"], positions=np.zeros((1, 3)), cell=np.eye(3),
                                velocities=np.array([[float(offset + 1), 0., 0.]]),
                            )

                        def read_frame(path, offset):
                            single_calls.append(offset)
                            return make_frame(offset)

                        def read_frames(path, offsets, n_threads):
                            batch_calls.append(tuple(offsets))
                            return [make_frame(offset) for offset in offsets]

                        trajectory = Trajectory(
                            path, range(5), read_frame,
                            batch_reader=read_frames if use_batch_reader else None,
                        )
                        actual = velocity_autocorrelation(
                            trajectory, remove_com=False, batch_size=size,
                        )
                        assert_allclose(actual, expected)
                        self.assertEqual(batch_calls, batches if use_batch_reader else [])
                        self.assertEqual(single_calls, [] if use_batch_reader else list(range(5)))

    def test_vacf_rejects_non_finite_velocities(self):
        with TemporaryDirectory() as directory, np.errstate(invalid="raise"):
            for value in (np.nan, np.inf, -np.inf):
                trajectory = make_velocity_trajectory(directory, value)
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "frame 1.*non-finite velocities"):
                        velocity_autocorrelation(trajectory, remove_com=False)

    def test_vacf_requires_finite_positive_masses_where_used(self):
        with TemporaryDirectory() as directory, np.errstate(invalid="raise"):
            for mass in (np.nan, np.inf, -np.inf, 0., -1.):
                trajectory = make_velocity_trajectory(directory, 2., np.array([mass, 4.]))
                for remove_com, mass_weighted in ((True, False), (False, True), (True, True)):
                    with self.subTest(mass=mass, remove_com=remove_com, weighted=mass_weighted):
                        with self.assertRaisesRegex(ValueError, "frame 0.*finite.*positive.*masses"):
                            velocity_autocorrelation(
                                trajectory, remove_com=remove_com, mass_weighted=mass_weighted,
                            )

    def test_vacf_checks_mass_consistency_across_frames(self):
        with TemporaryDirectory() as directory:
            for last_mass, message in (
                (0., "frame 1.*finite.*positive.*masses"),
                (2., "frame-dependent masses are not supported"),
            ):
                with self.subTest(last_mass=last_mass):
                    trajectory = make_velocity_trajectory(
                        directory, 2., np.array([1., 4.]), last_masses=np.array([last_mass, 4.]),
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        velocity_autocorrelation(trajectory, remove_com=False, mass_weighted=True)

    def test_vacf_mass_validation_respects_group_selection(self):
        with TemporaryDirectory() as directory:
            trajectory = make_velocity_trajectory(directory, 2., np.array([-1., 4.]))
            options = dict(atom_groups=[0, 1], group=1, mass_weighted=True)
            assert_allclose(velocity_autocorrelation(trajectory, remove_com=False, **options), [1., 1.])
            with self.assertRaisesRegex(ValueError, "frame 0.*finite.*positive.*masses"):
                velocity_autocorrelation(trajectory, remove_com=True, **options)
            assert_allclose(velocity_autocorrelation(trajectory, remove_com=False), [1., 6 / 7])

    def test_mass_weighted_vacf_matches_analytical_result(self):
        with TemporaryDirectory() as directory:
            trajectory = make_velocity_trajectory(directory, 2., np.array([1., 4.]))
            # The lag-one average is 1*2 + 4*(1*1); at zero lag it is 6.5.
            assert_allclose(
                velocity_autocorrelation(trajectory, remove_com=False, mass_weighted=True),
                [1., 12 / 13],
            )

    def test_vdos_rejects_non_finite_precomputed_vacf(self):
        for method in ("fft", "filon"):
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(method=method, value=value):
                    with self.assertRaisesRegex(ValueError, "vacf.*finite"):
                        calculate_vdos([1., 0., 0., value], 1., method=method)

    def test_known_peak_and_time_units(self):
        dt_fs = 0.1
        target = 1000.
        times_ps = np.arange(10001) * dt_fs / PS_TO_FS
        corr = np.cos(2 * np.pi * target / THZ_TO_CM * times_ps)
        for width in (None, 4.):
            frequency, spectrum = calculate_vdos(
                corr, dt_fs, method="filon", frequency_step=10.,
                frequency_max=2000., gaussian_filter_width=width)
            self.assertEqual(frequency[np.argmax(spectrum)], target)
            if width is None:
                self.assertAlmostEqual(spectrum[100], times_ps[-1], delta=0.01)

    def test_zero_and_small_frequencies(self):
        # Constant VACF: transform is 2 sin(omega T) / omega, with limit 2T.
        dt_fs = 1.
        duration_ps = 100 * dt_fs / PS_TO_FS
        for step in (1e-8, 1e-5, 1e-4, 0.1):
            frequency, spectrum = calculate_vdos(
                np.ones(101), dt_fs, method="filon", frequency_step=step,
                frequency_max=5 * step)
            expected = 2 * duration_ps * np.sinc(2 * frequency / THZ_TO_CM * duration_ps)
            self.assertTrue(np.isfinite(spectrum).all())
            assert_allclose(spectrum, expected, rtol=1e-13, atol=1e-15)

    def test_quadratic_correlation_across_filon_coefficient_switch(self):
        dt_fs = 1.
        dt_ps = dt_fs / PS_TO_FS
        n_intervals = 20
        duration_ps = n_intervals * dt_ps
        u = np.linspace(0., 1., n_intervals + 1)
        corr = 0.3 + u**2
        # Filon's interpolant equals the quadratic. Compute its cosine transform
        # independently with Gauss–Legendre quadrature on the entire interval.
        nodes, weights = np.polynomial.legendre.leggauss(48)
        u_quad = (nodes + 1.) / 2.
        for theta in (1e-8, 0.099, 0.101):
            with self.subTest(theta=theta):
                step = theta * THZ_TO_CM / (2 * np.pi * dt_ps)
                frequency, spectrum = calculate_vdos(
                    corr, dt_fs, method="filon", frequency_step=step,
                    frequency_max=step,
                )
                phase = 2 * np.pi * frequency[:, None] / THZ_TO_CM * duration_ps
                expected = duration_ps * (
                    np.cos(phase * u_quad) @ (weights * (0.3 + u_quad**2))
                )
                assert_allclose(spectrum, expected, rtol=1e-13, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
