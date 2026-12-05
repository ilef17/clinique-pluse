from .coeur import DOMAIN as COEUR
from .diabete import DOMAIN as DIABETE
from .depression import DOMAIN as DEPRESSION
from .narcolepsie import DOMAIN as NARCOLEPSIE
from .symptomes import DOMAIN as SYMPTOMES
from .rein import DOMAIN as REIN

DOMAINES = {d.slug: d for d in [SYMPTOMES, COEUR, REIN, DIABETE, DEPRESSION, NARCOLEPSIE]}
