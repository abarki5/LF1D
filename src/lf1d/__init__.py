"""
=====================================================================
   Lip-field damage model - LF-CZM model
       >> LF1D package
=====================================================================

@code contributors:
    Jihed ZGHAL (jzghal@parisnanterre.fr)
    Abdelmalek BARKI (barki.malek97@gmail.com)
    Nesrine AISSA (nesrine.aissa2112@gmail.com)

@Organization:      LEME-EA4416, Paris Nanterre University
@FeniCSx Version:   0.9.0
"""

from .material import LFCZM_Material
from .boundary_conditions import BCDisp, BCDam
from .solvers import DisplacementSNES, DamageLocalSNES, DamageNonlocalCasadi1D
from .alternate_minimization import alternate_minimization
from .postprocessing import PostProcessor
from .logger import setup_logger
from .analytical import dmax_linear, czm_linear_force, lf_czm_linear_reference, damage_profile, sigma_from_dmax

__all__ = ["LFCZM_Material",
           "BCDisp",
           "BCDam",
           "DisplacementSNES",
           "DamageLocalSNES",
           "DamageNonlocalCasadi1D",
           "alternate_minimization",
           "PostProcessor",
           "setup_logger",
           "dmax_linear",
           "czm_linear_force",
           "lf_czm_linear_reference",
           "damage_profile",
           "sigma_from_dmax"]