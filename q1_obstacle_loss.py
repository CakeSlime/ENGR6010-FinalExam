"""Weighted LiDAR reconstruction for the opt-in Q1 Dreamer training task."""
import jax.numpy as jnp
from embodied.jax import outs
from dreamerv3 import agent as upstream_agent


class ObstacleWeightedVector(outs.Agg):
    """Reuse the pinned head's per-channel error and change only its reduction."""

    def loss(self, target):
        error = self.output.loss(target)
        rays = target[..., :36]
        weights = jnp.where(rays < 1.0, 3.0, 1.0)
        weights = weights / weights.mean(axis=-1, keepdims=True)
        lidar = jnp.sum(error[..., :36] * weights, axis=-1)
        return lidar + jnp.sum(error[..., 36:], axis=-1)


class ObstacleDecoder:
    def __init__(self, decoder):
        self.decoder = decoder

    def __getattr__(self, name):
        return getattr(self.decoder, name)

    def __call__(self, *args, **kwargs):
        carry, entries, outputs = self.decoder(*args, **kwargs)
        vector = outputs["vector"]
        if not isinstance(vector, outs.Agg) or not isinstance(vector.output, outs.MSE):
            raise TypeError("Expected the pinned Dreamer aggregated vector MSE head")
        outputs["vector"] = ObstacleWeightedVector(vector.output, 1)
        return carry, entries, outputs


class ObstacleAgent(upstream_agent.Agent):
    def __init__(self, obs_space, act_space, config):
        super().__init__(obs_space, act_space, config)
        if self.obs_space["vector"].shape != (43,) or not self.dec.symlog:
            raise ValueError("Expected the 43-channel symlog Q1 decoder")
        # The optimizer retains the original Ninjax module in its target list.
        self.dec = ObstacleDecoder(self.dec)


def make_obstacle_agent(factory, config):
    """Select the adapter before the upstream factory initializes and compiles."""
    original = upstream_agent.Agent
    upstream_agent.Agent = ObstacleAgent
    try:
        return factory(config)
    finally:
        upstream_agent.Agent = original
