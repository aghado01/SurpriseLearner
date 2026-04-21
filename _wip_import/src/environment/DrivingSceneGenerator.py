class DrivingSceneGenerator:
    def __init__(self):
        self.latent_dims = 10  # Much simpler than real driving
        self.generator = TwoLayerReLU(10, 64*64)  # Your validated architecture

    def encode_scene(self, road_pattern):
        # Map simple geometric patterns to latent codes
        z_optimal = self.optimize_latent(road_pattern)
        return z_optimal

    def surprise_signal(self, observation, prediction):
        # Your LC-NE framework applied to "driving" decisions
        return ||observation - self.generator(z_optimal)||²