from copy import deepcopy

from configs.cifar10 import config as baseline

config = deepcopy(baseline)
config.update(name="cifar10_fd")
config["meanflow"]["jvp_method"] = "finite_difference"
