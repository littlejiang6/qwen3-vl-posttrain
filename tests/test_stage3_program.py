"""独立手写真值，验证组合计数、关系链、角度和视觉算术。"""

import copy
import unittest

from data_engine.stage3.program import binary, execute, sum_nodes


class Stage3ProgramTests(unittest.TestCase):
    def test_region_count_and_difference_evidence(self):
        scene = {"objects": [
            {"id": "region", "kind": "region", "bbox": [0, 0, 100, 100]},
            {"id": "a", "kind": "shape", "color": "red", "shape": "circle", "position": [10, 10]},
            {"id": "b", "kind": "shape", "color": "red", "shape": "circle", "position": [20, 10]},
            {"id": "c", "kind": "shape", "color": "blue", "shape": "square", "position": [30, 10]},
            {"id": "outside", "kind": "shape", "color": "red", "shape": "circle", "position": [150, 10]},
            {"id": "distractor", "kind": "shape", "color": "red", "shape": "triangle", "position": [40, 10]},
        ]}
        a = {"op": "count", "color": "red", "shape": "circle", "region": "region"}
        b = {"op": "count", "color": "blue", "shape": "square", "region": "region"}
        self.assertEqual(execute(scene, binary("sub", a, b)), ("1", ["a", "b", "c", "region"]))
        self.assertEqual(execute(scene, binary("add", a, b))[0], "3")
        self.assertEqual(execute(scene, binary("sub", b, a))[0], "-1")
        self.assertEqual(execute(scene, binary("sub", a, a))[0], "0")

    def test_two_hop_nearest_neighbor_and_final_direction(self):
        scene = {"objects": [{"id": name, "kind": "shape", "position": pos}
                             for name, pos in (("a", [0, 0]), ("b", [100, 0]), ("c", [100, 100]),
                                               ("d", [200, 100]), ("far", [300, 0]))]}
        first = {"op": "neighbor", "anchor": {"op": "object", "id": "a"}, "direction": "right"}
        second = {"op": "neighbor", "anchor": first, "direction": "below"}
        program = binary("direction", second, {"op": "object", "id": "d"})
        self.assertEqual(execute(scene, program), ("left", ["a", "b", "c", "d"]))
        changed = copy.deepcopy(scene)
        changed["objects"].append({"id": "tie", "kind": "shape", "position": [100, 0]})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            execute(changed, program)

    def test_angle_partition_uses_only_main_diagram(self):
        scene = {"objects": [{"id": "line", "kind": "line"},
                             *[{"id": f"a{i}", "kind": "angle", "value": value} for i, value in enumerate((20, 35, 45))],
                             {"id": "noise", "kind": "angle_note", "value": 75}]}
        program = binary("sub", {"op": "line_total", "id": "line"},
                         sum_nodes([{"op": "read", "id": f"a{i}"} for i in range(3)]))
        self.assertEqual(execute(scene, program), ("80", ["a0", "a1", "a2", "line"]))

    def test_visual_arithmetic_obeys_nested_operations(self):
        scene = {"objects": [{"id": f"n{i}", "kind": "number", "value": value}
                             for i, value in enumerate((2, 3, 7, 4, 6, 99))]}
        read = lambda i: {"op": "read", "id": f"n{i}"}
        program = binary("add", binary("mul", binary("add", read(0), read(1)),
                                       binary("sub", read(2), read(3))), read(4))
        self.assertEqual(execute(scene, program), ("21", ["n0", "n1", "n2", "n3", "n4"]))
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            execute(scene, {"op": "eval", "value": "1+1"})


if __name__ == "__main__":
    unittest.main()
