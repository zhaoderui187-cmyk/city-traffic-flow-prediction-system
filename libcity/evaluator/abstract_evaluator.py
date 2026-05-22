"""
评估器(Evaluator)的抽象基类模块。

本模块定义了所有评估器必须实现的通用接口，包括初始化、收集批次数据、
计算评估指标、保存评估结果和清除历史数据等方法。具体任务的评估器
（如交通状态评估器）应继承此抽象基类并实现其中的抽象方法。
"""


class AbstractEvaluator(object):
    """
    评估器的抽象基类。

    评估器负责收集模型预测结果与真实值，计算各种评估指标（如 MAE、RMSE 等），
    并将评估结果保存到文件中。采用「收集-汇总」的两阶段评估模式：
    先通过 collect() 逐批收集预测数据，再通过 evaluate() 汇总计算指标。

    Args:
        config: 配置参数对象，包含评估指标、保存路径等设置。
    """

    def __init__(self, config):
        raise NotImplementedError('evaluator not implemented')

    def collect(self, batch):
        """
        收集一个批次的预测结果与真实标签，用于后续汇总评估。

        在评估过程中，每获得一个批次的预测输出后调用此方法，
        将该批次的评估输入暂存起来，等待所有批次收集完毕后统一计算。

        Args:
            batch(dict): 包含预测值与真实值的字典，通常包含 'y_true' 和 'y_pred' 两个键。
        """
        raise NotImplementedError('evaluator collect not implemented')

    def evaluate(self):
        """
        汇总之前通过 collect() 收集到的所有批次数据，计算最终的评估指标。

        Returns:
            dict: 包含各项评估指标名称及其对应计算结果的字典。
        """
        raise NotImplementedError('evaluator evaluate not implemented')

    def save_result(self, save_path, filename=None):
        """
        将评估结果保存到指定路径的文件中。

        支持多种保存格式（如 CSV、JSON），具体格式由配置参数控制。

        Args:
            save_path(str): 评估结果的保存目录路径。
            filename(str, optional): 保存文件名，若未指定则自动生成包含时间戳的文件名。
        """
        raise NotImplementedError('evaluator save_result not implemented')

    def clear(self):
        """
        清除之前收集到的所有批次评估数据，将评估器重置为初始状态。

        通常在每次新的评估开始前调用，以排除历史评估数据的干扰。
        """
        raise NotImplementedError('evaluator clear not implemented')
