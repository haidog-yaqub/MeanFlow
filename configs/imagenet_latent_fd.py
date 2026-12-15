from copy import deepcopy

from configs.imagenet_latent import config as baseline

config = deepcopy(baseline)
config.update(name="imagenet_latent_fd")
config["meanflow"]["jvp_method"] = "finite_difference"
