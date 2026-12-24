import unittest

import torch

from avoid_cheap.reward_dataset import raster_reward_collate


class RasterRewardCollateTests(unittest.TestCase):
    def test_collate_stacks_rasters_and_drops_variable_geometry(self):
        def sample(static_count, dynamic_count):
            return {
                "ego_history": torch.zeros(2, 7),
                "map_lines": torch.zeros(3, 20, 2),
                "static_obstacle_geometry": torch.zeros(static_count, 4 + static_count, 2),
                "static_obstacle_mask": torch.zeros(static_count, dtype=torch.bool),
                "dynamic_obstacle_positions": torch.zeros(dynamic_count, 3, 2),
                "dynamic_obstacle_mask": torch.zeros(dynamic_count, dtype=torch.bool),
                "reward_land_sdf": torch.ones(9, 9),
                "reward_geodesic": torch.zeros(9, 9),
                "reward_raster_origin": torch.tensor([-100.0, -100.0]),
                "reward_raster_cell_size": torch.tensor(25.0),
                "reward_geodesic_valid": torch.tensor(True),
            }

        batch = raster_reward_collate([sample(1, 2), sample(3, 1)])
        self.assertEqual(batch["ego_history"].shape, (2, 2, 7))
        self.assertEqual(batch["reward_land_sdf"].shape, (2, 9, 9))
        self.assertEqual(batch["reward_geodesic"].shape, (2, 9, 9))
        self.assertNotIn("static_obstacle_geometry", batch)
        self.assertNotIn("dynamic_obstacle_positions", batch)

    def test_collate_requires_reward_fields(self):
        with self.assertRaises(KeyError):
            raster_reward_collate([{"ego_history": torch.zeros(2, 7)}])


if __name__ == "__main__":
    unittest.main()
