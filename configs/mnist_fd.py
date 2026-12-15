from copy import deepcopy

from configs.mnist import config as baseline

config = deepcopy(baseline)
config.update(name="mnist_fd", n_steps=10_000)
config["meanflow"]["jvp_method"] = "finite_difference"
