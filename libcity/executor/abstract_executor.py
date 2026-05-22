"""
执行器(Executor)的抽象基类模块。

本模块定义了所有执行器必须实现的通用接口，包括初始化、训练、评估、
模型加载和模型保存等方法。具体任务的执行器（如交通状态预测执行器）
应继承此抽象基类并实现其中的抽象方法。
"""


class AbstractExecutor(object):
    """
    执行器的抽象基类。

    执行器负责协调模型的训练与评估流程，包括数据加载、前向传播、
    反向传播、模型保存/加载等核心步骤。所有具体执行器都必须继承
    本类并实现其中声明的抽象方法。

    Args:
        config: 配置参数对象，包含训练和评估所需的全部超参数与设置。
        model: 待训练或评估的模型实例，需为 AbstractModel 的子类。
        data_feature: 数据集特征信息字典，包含归一化器、节点数等信息。
    """

    def __init__(self, config, model, data_feature):
        raise NotImplementedError("Executor not implemented")

    def train(self, train_dataloader, eval_dataloader):
        """
        使用训练数据训练模型，并在验证数据上进行评估。

        Args:
            train_dataloader(torch.Dataloader): 训练数据加载器，用于提供训练批次数据。
            eval_dataloader(torch.Dataloader): 验证数据加载器，用于在每个 epoch 结束后评估模型。
        """
        raise NotImplementedError("Executor train not implemented")

    def evaluate(self, test_dataloader):
        """
        使用已训练好的模型在测试数据上进行评估。

        Args:
            test_dataloader(torch.Dataloader): 测试数据加载器，用于提供测试批次数据。
        """
        raise NotImplementedError("Executor evaluate not implemented")

    def load_model(self, cache_name):
        """
        从指定文件路径加载已保存的模型参数和优化器状态。

        Args:
            cache_name(str): 模型缓存文件的路径。
        """
        raise NotImplementedError("Executor load cache not implemented")

    def save_model(self, cache_name):
        """
        将当前模型的参数和优化器状态保存到指定文件路径。

        Args:
            cache_name(str): 模型缓存文件的保存路径。
        """
        raise NotImplementedError("Executor save cache not implemented")
