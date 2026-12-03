from models.ClusterGCN import ClusterGCN
from models.GraphSAGE import GraphSAGE
from models.MLP import MLP
from models.PPRGo import PPRGo

MODELS = {"graphsage": GraphSAGE, "clustergcn": ClusterGCN, "pprgo": PPRGo, "mlp": MLP}
