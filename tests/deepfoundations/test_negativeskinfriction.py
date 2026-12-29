#!/usr/bin/env python
# -*- coding: utf-8 -*-

__author__ = 'Bruno Stuyts'

# Native Python packages
import unittest
import os

# 3rd party packages
import pandas as pd
import numpy as np

# Project imports
from groundhog.deepfoundations.axialcapacity import negativeskinfriction

TESTS_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


class Test_negativeskinfriction_pilegroup_zeevaertdebeer(unittest.TestCase):

    def setUp(self):
        K0 = 0.8
        DELTA = 25  # Interface friction angle, deg
        OD = 0.4  # Pile outer diameter, m
        INFLUENCE_ZONE = 3 / 0.4  # Multiplier on pile outer diameter
        GAMMA_EFF = 8  # Effective unit weight of soil, kN/m3
        SURCHARGE = 51  # kPa
        MAX_DEPTH = 4.5
        self.depth = np.linspace(0, MAX_DEPTH, 250)
        self.K0 = np.ones(250) * K0
        self.delta = np.ones(250) * DELTA
        self.diameter = OD
        self.diameter_influence = OD * INFLUENCE_ZONE
        self.gamma_eff = np.ones(250) * GAMMA_EFF
        self.p0 = SURCHARGE

    def test_negativeskinfriction_pilegroup_zeevaertdebeer(self):
        result = negativeskinfriction.negativeskinfriction_pilegroup_zeevaertdebeer(
            depths=self.depth,
            effective_unit_weights=self.gamma_eff,
            lateral_earth_pressure_coefficients=self.K0,
            interface_friction_angles=self.delta,
            surcharge=self.p0,
            diameter=self.diameter,
            diameter_influence=self.diameter_influence,
            fail_silently=False
        )
        self.assertAlmostEqual(
            result['negative_skin_friction [kN]'], 145.56, 2
        )
        self.assertAlmostEqual(
            result['negative_skin_friction_group [kN]'], 127.18, 2
        )

    @staticmethod
    def calculate(depths, K0=0.8, delta=25, gamma=8, surcharge=10, diameter_influence=3):
        ones = np.ones(len(depths))
        return negativeskinfriction.negativeskinfriction_pilegroup_zeevaertdebeer(
            depths=depths, effective_unit_weights=ones * gamma, lateral_earth_pressure_coefficients=ones * K0,
            interface_friction_angles=ones * delta, surcharge=surcharge, diameter=0.4,
            diameter_influence=diameter_influence, fail_silently=False)

    def test_layered_soil(self):
        # By hand: pi * D * tan(delta) * sum over the layers of K0 * integral of (gamma * z), without surcharge.
        # The integral of 8 * z is 100 kN/m in the upper 5 m and 300 kN/m in the lower 5 m.
        depths = np.linspace(0, 10, 1001)
        upper = self.calculate(depths, K0=np.where(depths < 5, 0.4, 0.8), surcharge=0)
        self.assertAlmostEqual(upper['negative_skin_friction [kN]'], 164.07, delta=0.1)
        lower = self.calculate(depths, K0=np.where(depths < 5, 0.8, 0.4), surcharge=0)
        self.assertAlmostEqual(lower['negative_skin_friction [kN]'], 117.19, delta=0.1)
        # Closed-form solution for the group, layer after layer
        area = 0.25 * np.pi * (3 ** 2 - 0.4 ** 2)
        for result, K0_values in ((upper, (0.4, 0.8)), (lower, (0.8, 0.4))):
            stress = 0
            for K0 in K0_values:
                m = K0 * np.tan(np.radians(25)) * np.pi * 0.4 / area
                stress = 8 / m + (stress - 8 / m) * np.exp(-m * 5)
            self.assertAlmostEqual(result['negative_skin_friction_group [kN]'], area * (80 - stress), delta=0.1)
        # The cumulative friction cannot decrease with depth
        for result in (upper, lower):
            for profile in ('single', 'group'):
                self.assertTrue(np.all(np.diff(result['negative_skin_friction_profile_%s [kN]' % profile]) > 0))

    def test_depth_steps(self):
        # Uniform soil: closed-form solution, whatever the depth steps
        area = 0.25 * np.pi * (0.8 ** 2 - 0.4 ** 2)
        m = 0.8 * np.tan(np.radians(25)) * np.pi * 0.4 / area
        stress = 8 / m + (10 - 8 / m) * np.exp(-m * 10)
        for depths in ([0, 10], [0, 5, 10], [0, 0.5, 2, 5, 10], np.linspace(0, 10, 501)):
            result = self.calculate(np.array(depths, dtype=float), diameter_influence=0.8)
            self.assertAlmostEqual(result['group_effective_stress [kPa]'][-1], stress, 6)
            self.assertAlmostEqual(result['negative_skin_friction_group [kN]'], area * (90 - stress), 6)

    def test_limits(self):
        depths = np.array([0, 0.5, 2, 5, 10])
        # Without friction, no soil hangs on the pile
        result = self.calculate(depths, delta=0)
        np.testing.assert_allclose(result['group_effective_stress [kPa]'], 10 + 8 * depths)
        self.assertEqual(result['negative_skin_friction_group [kN]'], 0)
        # Never more than the weight of the soil and the surcharge, and never more than for a single pile
        for diameter_influence in (0.4001, 0.5, 1.2, 3, 1000):
            result = self.calculate(depths, diameter_influence=diameter_influence)
            available = 0.25 * np.pi * (diameter_influence ** 2 - 0.4 ** 2) * 90
            self.assertGreater(result['negative_skin_friction_group [kN]'], 0)
            self.assertLessEqual(result['negative_skin_friction_group [kN]'],
                                 min(available, result['negative_skin_friction [kN]']) * (1 + 1e-6))
        # For a large zone of influence, the pile in the group behaves as a single pile: pi * D * K0 * tan(delta) * 500
        self.assertAlmostEqual(result['negative_skin_friction_group [kN]'], 234.39, delta=0.1)
        with self.assertRaises(ValueError):
            self.calculate(depths, diameter_influence=0.4)
