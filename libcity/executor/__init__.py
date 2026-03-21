import importlib


_EXECUTOR_SPECS = [
    ("libcity.executor.abstract_executor", "AbstractExecutor"),
    ("libcity.executor.abstract_tradition_executor", "AbstractTraditionExecutor"),
    ("libcity.executor.astgnn_executor", "ASTGNNExecutor"),
    ("libcity.executor.chebconv_executor", "ChebConvExecutor"),
    ("libcity.executor.dcrnn_executor", "DCRNNExecutor"),
    ("libcity.executor.eta_executor", "ETAExecutor"),
    ("libcity.executor.fogs_executor", "FOGSExecutor"),
    ("libcity.executor.geml_executor", "GEMLExecutor"),
    ("libcity.executor.gensim_executor", "GensimExecutor"),
    ("libcity.executor.geosan_executor", "GeoSANExecutor"),
    ("libcity.executor.hyper_tuning", "HyperTuning"),
    ("libcity.executor.line_executor", "LINEExecutor"),
    ("libcity.executor.map_matching_executor", "MapMatchingExecutor"),
    ("libcity.executor.megacrn_executor", "MegaCRNExecutor"),
    ("libcity.executor.mtgnn_executor", "MTGNNExecutor"),
    ("libcity.executor.pdformer_executor", "PDFormerExecutor"),
    ("libcity.executor.sstban_executor", "SSTBANExecutor"),
    ("libcity.executor.STSSL_executor", "STSSLExecutor"),
    ("libcity.executor.sttsnet_executor", "STTSNetExecutor"),
    ("libcity.executor.testam_executor", "TESTAMExecutor"),
    ("libcity.executor.timemixer_executor", "TimeMixerExecutor"),
    ("libcity.executor.traffic_state_executor", "TrafficStateExecutor"),
    ("libcity.executor.trafformer_executor", "TrafformerExecutor"),
    ("libcity.executor.traj_loc_pred_executor", "TrajLocPredExecutor"),
]

__all__ = []

for module_name, class_name in _EXECUTOR_SPECS:
    try:
        module = importlib.import_module(module_name)
        globals()[class_name] = getattr(module, class_name)
        __all__.append(class_name)
    except (ImportError, AttributeError):
        continue
