class ContinuousSceneGenerator:
    def __init__(self):
        self.base_environment = {
            'road_geometry': self.generate_stable_road_network(),
            'lighting': self.establish_lighting_conditions(),
            'weather': self.set_weather_state(),
            'traffic_density': self.initialize_traffic_flow()
        }

    def generate_continuous_sequence(self, total_duration=1000):
        # Maintain environmental consistency
        scene_segments = []
        for scenario in self.experimental_conditions:
            segment = self.generate_segment(
                duration=scenario.length,
                base_env=self.base_environment,  # Consistent background
                experimental_vars=scenario.variables  # Only these change
            )
            scene_segments.append(segment)

        return self.smooth_concatenate(scene_segments)