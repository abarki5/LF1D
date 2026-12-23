"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> Logger module:
           o Console logging
           o Simulation log file
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.12.0
"""

import logging
import os


def setup_logger(res_folder, *, level=logging.DEBUG, comm=None):
    """Configure and return the logger used by the simulation."""
    logger = logging.getLogger("LF1D")
    logger.setLevel(level)
    logger.propagate = False

    # Avoid duplicated handlers if setup_logger is called more than once.
    if logger.handlers:
        return logger

    if comm is not None and comm.rank != 0:
        logger.addHandler(logging.NullHandler())
        return logger

    formatter = logging.Formatter(fmt="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    os.makedirs(res_folder, exist_ok=True)
    log_file = os.path.join(res_folder, "simulation.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger