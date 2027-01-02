#!/usr/bin/env python
# -*- coding: utf-8 -*-

__author__ = 'Bruno Stuyts'

# Native Python packages
import unittest
import os

# 3rd party packages
import numpy as np

# Project imports
from groundhog.excavations import basic


class Test_earthpressurecoefficients_frictionangle(unittest.TestCase):

    def test_values(self):
        result = basic.earthpressurecoefficients_frictionangle(
            phi_eff=30
        )
        self.assertAlmostEqual(result['Ka [-]'], 1 / 3, 6)
        self.assertAlmostEqual(result['Kp [-]'], 3, 6)
        self.assertAlmostEqual(result['theta_a [radians]'], np.radians(60), 6)
        self.assertAlmostEqual(result['theta_p [radians]'], np.radians(30), 6)

    
class Test_earthpressurecoefficients_poncelet(unittest.TestCase):

    def test_values(self):
        result = basic.earthpressurecoefficients_poncelet(
            phi_eff=30,
            interface_friction_angle=20,
            wall_angle=5,
            top_angle=5,
            fail_silently=False
        )
        self.assertAlmostEqual(result['KaC [-]'], 0.358, 3)
        self.assertAlmostEqual(result['KpC [-]'], 6.605, 3)

class Test_earthpressurecoefficients_rankine(unittest.TestCase):

    def test_values(self):
        result = basic.earthpressurecoefficients_rankine(
            phi_eff=30,
            wall_angle=5,
            top_angle=5,
            fail_silently=False
        )
        self.assertAlmostEqual(result['KaR [-]'], 0.361, 3)
        self.assertAlmostEqual(result['KpR [-]'], 2.997, 3)

    def test_resultant_direction(self):
        # Angles delta_a and delta_p in degrees from Tables 1 and 2 of Chu (1991)
        for top_angle, wall_angle, phi_eff, ksi_a, ksi_p in [
            (0, 0, 30, 0, 0),
            (0, 0, 40, 0, 0),
            (0, 20, 30, 27.5, -13.1),
            (0, 20, 40, 39.1, -15.5),
            (20, 0, 30, 20.0, 20.0),
            (20, 0, 40, 20.0, 20.0),
            (20, 20, 30, 30.0, 7.7),
            (20, 20, 40, 40.0, 4.8),
        ]:
            result = basic.earthpressurecoefficients_rankine(
                phi_eff=phi_eff,
                wall_angle=wall_angle,
                top_angle=top_angle,
                fail_silently=False
            )
            self.assertAlmostEqual(np.degrees(result['ksi_a [radians]']), ksi_a, delta=0.06)
            self.assertAlmostEqual(np.degrees(result['ksi_p [radians]']), ksi_p, delta=0.06)
