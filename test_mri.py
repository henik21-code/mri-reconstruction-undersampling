import unittest

import numpy as np

from mri import (fft, gradient, gradient_adjoint, ifft, mask_lines, measure,
                 noise, objective, phantom, reconstruct)


class TestMRI(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(16)

    def test_fourier_roundtrip_dc_and_energy(self):
        for shape in [(27, 38), (32, 32)]:
            x = noise(shape, self.rng)
            k = fft(x)
            np.testing.assert_allclose(ifft(k), x, atol=1e-12)
            np.testing.assert_allclose(k[shape[0]//2, shape[1]//2],
                                       x.sum()/np.sqrt(x.size), atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(k), np.linalg.norm(x))

    def test_complex_operator_adjoint(self):
        x, y = [noise((32, 28), self.rng) for _ in range(2)]
        mask = mask_lines(32, 4, "equispaced", self.rng)
        np.testing.assert_allclose(np.vdot(mask*fft(x), y),
                                   np.vdot(x, ifft(mask*y)), atol=1e-12)
        field = noise((2, 32, 28), self.rng)
        np.testing.assert_allclose(np.vdot(gradient(x), field),
                                   np.vdot(x, gradient_adjoint(field)), atol=1e-12)

    def test_sampling_budget_and_support(self):
        support = np.zeros(96, dtype=bool)
        support[9:88] = True
        for pattern in ("equispaced", "variable_density"):
            mask = mask_lines(96, 4, pattern, self.rng, support=support).ravel()
            self.assertEqual(mask.sum(), 19)
            self.assertTrue(mask[44:52].all())
            self.assertFalse(np.any(mask & ~support))

    def test_quadratic_normal_equation(self):
        x = noise((32, 28), self.rng)
        mask = mask_lines(32, 4, "variable_density", self.rng)
        data = mask * fft(x)
        lam = 0.1
        z = reconstruct(data, mask, "quadratic", lam)
        residual = ifft(mask*fft(z) - data) + lam * gradient_adjoint(gradient(z))
        np.testing.assert_allclose(residual, 0, atol=1e-12)

    def test_tv_objective_and_constant_image(self):
        x = phantom(100)
        mask = mask_lines(96, 4, "variable_density", self.rng)
        data = mask * fft(x)
        lam = 0.012
        result = reconstruct(data, mask, "tv", lam)
        self.assertLess(objective(result, data, mask, lam),
                        objective(ifft(data), data, mask, lam))
        constant = np.full((32, 28), 0.8+0.1j)
        mask = mask_lines(32, 4, "equispaced", self.rng)
        np.testing.assert_allclose(reconstruct(mask*fft(constant), mask, "tv", lam),
                                   constant, atol=1e-12)

    def test_noise_and_reference_metrics(self):
        samples = noise((500, 300), self.rng)
        self.assertAlmostEqual(np.var(samples.real), 0.5, delta=0.01)
        self.assertAlmostEqual(np.var(samples.imag), 0.5, delta=0.01)
        self.assertLess(abs(np.mean(samples.real*samples.imag)), 0.01)
        ref = phantom(100)
        metrics = measure(ref, ref, synthetic=True)
        self.assertEqual(metrics["nrmse"], 0)
        self.assertAlmostEqual(metrics["ssim"], 1)
        self.assertAlmostEqual(metrics["edge_width_px"], 0.8)
        self.assertAlmostEqual(metrics["one_pixel_contrast_ratio"], 1)


if __name__ == "__main__":
    unittest.main()
