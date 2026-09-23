"""图片、标签映射及渲染随机数的回归测试。"""

import unittest

from PIL import ImageColor

from data_engine.config import COLORS, GeneratorConfig, TASK_FAMILIES
from data_engine.counterfactuals.transforms import make_counterfactual
from data_engine.generators.scenes import generate_scene
from data_engine.renderers.pillow_renderer import render_scene


class RendererTests(unittest.TestCase):
    def test_shapes_have_expected_visible_colors_and_id_regions(self):
        scene = generate_scene("count_by_color_shape", 42, 2, GeneratorConfig())
        image, mapping = render_scene(scene)
        self.assertEqual(image.size, (800, 640))
        self.assertEqual(set(mapping), {obj['id'] for obj in scene['objects']})
        for obj in scene['objects']:
            self.assertEqual(image.getpixel(tuple(obj['position'])), ImageColor.getrgb(COLORS[obj['color']]))
            label = mapping[obj['id']]['label_bbox']
            self.assertGreater(len(image.crop(label).getcolors() or []), 1)

    def test_noise_is_reproducible_and_background_intervention_visible(self):
        scene = generate_scene("supplementary_angle", 42, 2, GeneratorConfig())
        first, mapping = render_scene(scene)
        second, repeated_mapping = render_scene(scene)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(mapping, repeated_mapping)
        changed, _ = make_counterfactual(scene, "irrelevant", 0)
        self.assertNotEqual(first.tobytes(), render_scene(changed)[0].tobytes())

    def test_min_canvas_large_labels_and_extreme_angles_are_renderable(self):
        config = GeneratorConfig(width=640, height=480, font_size=20, object_radius=30)
        for family in TASK_FAMILIES:
            for seed in range(12):
                scene = generate_scene(family, seed, 2, config)
                render_scene(scene)
                relevant, _ = make_counterfactual(scene, "relevant", seed)
                render_scene(relevant)
        for angle in (30, 150):
            scene = generate_scene("supplementary_angle", 1, 2, config)
            next(obj for obj in scene['objects'] if obj['kind'] == 'angle')['degrees'] = angle
            render_scene(scene)
