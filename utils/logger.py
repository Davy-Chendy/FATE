import logging
import os


def get_logger(name="dinov3_imagenet_c", output_directory="./logs", log_name=None, debug=False):
    if log_name is None:
        import time

        log_name = time.strftime("%Y-%m-%d-%H-%M-%S.log")
    os.makedirs(output_directory, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)

    fh = logging.FileHandler(os.path.join(output_directory, log_name))
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    return logger
