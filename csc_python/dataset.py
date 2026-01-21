# 中文拼写纠错数据集类
# 用于加载和预处理训练数据，将文本转换为模型可接受的张量格式

import torch  # 导入 PyTorch 框架
from torch.utils.data import Dataset  # 导入 Dataset 基类，用于创建自定义数据集


class CSCDataset(Dataset):
    """
    中文拼写纠错数据集类
    继承自 PyTorch 的 Dataset 基类，用于加载 "错误文本\t正确文本" 格式的训练数据
    """
    
    def __init__(self, file_path, tokenizer, max_len=128):
        """
        初始化数据集
        
        参数:
            file_path: 训练数据文件路径，每行格式为 "错误文本\t正确文本"
            tokenizer: BERT 分词器实例
            max_len: 序列最大长度，默认 128
        """
        self.samples = []  # 存储所有样本的列表
        self.tokenizer = tokenizer  # 保存分词器引用
        self.max_len = max_len  # 保存最大序列长度

        # 读取训练数据文件
        with open(file_path, encoding="utf-8") as f:
            for line in f:  # 逐行读取
                # 按制表符分割，得到源文本（错误）和目标文本（正确）
                src, tgt = line.strip().split("\t")
                # 将文本转换为字符列表并添加到样本列表（中文按字符分割）
                self.samples.append((list(src), list(tgt)))

    def __len__(self):
        """
        返回数据集中的样本总数
        PyTorch DataLoader 需要此方法来确定数据集大小
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        根据索引获取单个样本
        
        参数:
            idx: 样本索引
            
        返回:
            包含 input_ids、attention_mask 和 labels 的字典
        """
        # 获取指定索引的源文本和目标文本
        src, tgt = self.samples[idx]

        # 对源文本（包含错误的文本）进行编码
        encoding = self.tokenizer(
            src,  # 输入的字符列表
            is_split_into_words=True,  # 表示输入已按词/字符分割
            truncation=True,  # 超过最大长度时截断
            padding="max_length",  # 填充到最大长度
            max_length=self.max_len,  # 最大序列长度
            return_tensors="pt"  # 返回 PyTorch 张量
        )

        # 对目标文本（正确的文本）进行编码，获取标签
        labels = self.tokenizer(
            tgt,  # 目标字符列表
            is_split_into_words=True,  # 表示输入已按词/字符分割
            truncation=True,  # 超过最大长度时截断
            padding="max_length",  # 填充到最大长度
            max_length=self.max_len,  # 最大序列长度
            return_tensors="pt"  # 返回 PyTorch 张量
        )["input_ids"]  # 只需要 input_ids 作为标签

        # 将填充位置的标签设为 -100，这样计算损失时会忽略这些位置
        # PyTorch 的交叉熵损失函数会自动忽略值为 -100 的标签
        labels[labels == self.tokenizer.pad_token_id] = -100

        # 返回训练所需的三个张量
        return {
            "input_ids": encoding["input_ids"].squeeze(0),  # 输入 token ID，去除批次维度
            "attention_mask": encoding["attention_mask"].squeeze(0),  # 注意力掩码，去除批次维度
            "labels": labels.squeeze(0)  # 目标标签，去除批次维度
        }
