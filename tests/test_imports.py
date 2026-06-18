"""基础导入测试"""
import unittest


class TestImports(unittest.TestCase):
    """验证所有核心模块可以正常导入"""

    def test_utils(self):
        from src.utils import ObjectState, Maneuver, DynamicManeuver, normalize_radian
        self.assertTrue(callable(normalize_radian))

    def test_sensors(self):
        from src.sensors import INSErrorModel, RadarErrorModel
        self.assertTrue(callable(INSErrorModel))
        self.assertTrue(callable(RadarErrorModel))

    def test_datalink(self):
        from src.datalink import DataLinkPackage, DataLink
        self.assertTrue(callable(DataLink))

    def test_plane(self):
        from src.plane import Plane
        self.assertTrue(callable(Plane))

    def test_missile(self):
        from src.missile import Missile
        self.assertTrue(callable(Missile))


if __name__ == "__main__":
    unittest.main()
