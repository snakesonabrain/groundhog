#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Native Python packages
import unittest

# 3rd party packages
import numpy as np

# Project imports
from groundhog.constitutivemodels.cohesionless import HardeningSoil


class Test_HardeningSoil(unittest.TestCase):

    def drained_triaxial(self, friction_angle, cohesion, sigma3, sigma1_0):
        soil = HardeningSoil(friction_angle=friction_angle, cohesion=cohesion)
        soil.set_reference_moduli(E50_ref=30e3, Eur_ref=90e3, Eoed_ref=30e3, p_ref=100)
        return soil.calculate_drainedtriaxial(sigma3=sigma3, sigma1_0=sigma1_0, m=0.5)

    def test_failure_ratio_without_cohesion(self):
        # sigma1 / sigma3 at failure is (1 + sin(phi)) / (1 - sin(phi)) = 3
        result = self.drained_triaxial(friction_angle=30, cohesion=0, sigma3=100, sigma1_0=100)
        self.assertAlmostEqual(result['qf [kPa]'], 200, 6)
        self.assertAlmostEqual(result['q [kPa]'][-1], 200, 6)
        self.assertAlmostEqual(result['qa [kPa]'], 200 / 0.9, 6)
        self.assertAlmostEqual(result['p0 [kPa]'], 100, 6)

    def test_mohr_coulomb_at_failure(self):
        # sigma1 = sigma3 * tan(45 + phi / 2) ** 2 + 2 * c * tan(45 + phi / 2), also from K0 consolidation
        for friction_angle, cohesion, sigma3, sigma1_0 in [
                (35, 5, 50, 50), (25, 10, 50, 90), (40, 0, 200, 400), (0, 10, 100, 100)]:
            result = self.drained_triaxial(friction_angle, cohesion, sigma3, sigma1_0)
            _tan = np.tan(np.radians(45 + 0.5 * friction_angle))
            self.assertAlmostEqual(
                sigma3 + result['qf [kPa]'],
                sigma3 * _tan ** 2 + 2 * cohesion * _tan, 6)
            self.assertAlmostEqual(result['qa [kPa]'], result['qf [kPa]'] / 0.9, 6)
            self.assertAlmostEqual(result['q [kPa]'][0], sigma1_0 - sigma3, 6)
            self.assertAlmostEqual(result['q [kPa]'][-1], result['qf [kPa]'], 6)
            self.assertAlmostEqual(result['p0 [kPa]'], (sigma1_0 + 2 * sigma3) / 3, 6)
