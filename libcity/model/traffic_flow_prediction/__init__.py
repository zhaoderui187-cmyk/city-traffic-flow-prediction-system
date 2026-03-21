import importlib


_MODEL_SPECS = [
    ("libcity.model.traffic_flow_prediction.ACFM", "ACFM"),
    ("libcity.model.traffic_flow_prediction.ACFMCommon", "ACFMCommon"),
    ("libcity.model.traffic_flow_prediction.AGCRN", "AGCRN"),
    ("libcity.model.traffic_flow_prediction.ASTGCN", "ASTGCN"),
    ("libcity.model.traffic_flow_prediction.ASTGCNCommon", "ASTGCNCommon"),
    ("libcity.model.traffic_flow_prediction.ASTGNN", "ASTGNN"),
    ("libcity.model.traffic_flow_prediction.ASTGNNCommon", "ASTGNNCommon"),
    ("libcity.model.traffic_flow_prediction.CONVGCN", "CONVGCN"),
    ("libcity.model.traffic_flow_prediction.CONVGCNCommon", "CONVGCNCommon"),
    ("libcity.model.traffic_flow_prediction.CRANN", "CRANN"),
    ("libcity.model.traffic_flow_prediction.DGCN", "DGCN"),
    ("libcity.model.traffic_flow_prediction.DSAN", "DSAN"),
    ("libcity.model.traffic_flow_prediction.DSTAGNN", "DSTAGNN"),
    ("libcity.model.traffic_flow_prediction.ESG", "ESG"),
    ("libcity.model.traffic_flow_prediction.FOGS", "FOGS"),
    ("libcity.model.traffic_flow_prediction.FreTS", "FreTS"),
    ("libcity.model.traffic_flow_prediction.MSTGCN", "MSTGCN"),
    ("libcity.model.traffic_flow_prediction.MSTGCNCommon", "MSTGCNCommon"),
    ("libcity.model.traffic_flow_prediction.MultiSPANS", "MultiSPANS"),
    ("libcity.model.traffic_flow_prediction.MultiSTGCnet", "MultiSTGCnet"),
    ("libcity.model.traffic_flow_prediction.MultiSTGCnetCommon", "MultiSTGCnetCommon"),
    ("libcity.model.traffic_flow_prediction.PDFormer", "PDFormer"),
    ("libcity.model.traffic_flow_prediction.ResLSTM", "ResLSTM"),
    ("libcity.model.traffic_flow_prediction.RGSL", "RGSL"),
    ("libcity.model.traffic_flow_prediction.SimST", "SimST"),
    ("libcity.model.traffic_flow_prediction.SSTBAN", "SSTBAN"),
    ("libcity.model.traffic_flow_prediction.STDN", "STDN"),
    ("libcity.model.traffic_flow_prediction.STGNCDE", "STGNCDE"),
    ("libcity.model.traffic_flow_prediction.STGODE", "STGODE"),
    ("libcity.model.traffic_flow_prediction.STNN", "STNN"),
    ("libcity.model.traffic_flow_prediction.STNorm", "STNorm"),
    ("libcity.model.traffic_flow_prediction.STPGCN", "STPGCN"),
    ("libcity.model.traffic_flow_prediction.STResNet", "STResNet"),
    ("libcity.model.traffic_flow_prediction.STResNetCommon", "STResNetCommon"),
    ("libcity.model.traffic_flow_prediction.STSGCN", "STSGCN"),
    ("libcity.model.traffic_flow_prediction.STSSL", "STSSL"),
    ("libcity.model.traffic_flow_prediction.STTSNet", "STTSNet"),
    ("libcity.model.traffic_flow_prediction.STWave", "STWave"),
    ("libcity.model.traffic_flow_prediction.TimeMixer", "TimeMixer"),
    ("libcity.model.traffic_flow_prediction.ToGCN", "ToGCN"),
]

__all__ = []

for module_name, class_name in _MODEL_SPECS:
    try:
        module = importlib.import_module(module_name)
        globals()[class_name] = getattr(module, class_name)
        __all__.append(class_name)
    except (ImportError, AttributeError):
        continue
