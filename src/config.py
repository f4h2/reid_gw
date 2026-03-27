import argparse
import os

from settings import SETTINGS

parser = argparse.ArgumentParser(description="Config running params for Reid-Qdrant Gateway")

for argument in SETTINGS:
    parser.add_argument(argument[0], dest=argument[1], default=argument[2])
args = vars(parser.parse_known_args()[0])


def get_os_env():
    """
    Get environment variables and update to args if not None.

    Returns: None
    """
    for param_name in args.keys():
        param_value = os.environ.get(param_name.upper())
        if param_value is not None:
            args[param_name] = param_value


get_os_env()


def get_argument():
    """Get config argument from terminal.

    Returns:
        (dict): config argument
    """
    return args
