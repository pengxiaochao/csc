# ONNX 模型导出脚本
# 将训练好的 PyTorch BERT 模型导出为 ONNX 格式，以便在 Rust 推理服务中使用

import torch  # 导入 PyTorch 框架
from transformers import BertForMaskedLM, BertTokenizer  # 导入 BERT 模型和分词器

# 从本地目录加载微调后的 BERT 掩码语言模型
model = BertForMaskedLM.from_pretrained("csc_model")
# 从本地目录加载对应的分词器
tokenizer = BertTokenizer.from_pretrained("csc_model")

# 创建一个虚拟输入用于追踪模型结构
# ONNX 导出需要示例输入来确定模型的计算图
dummy = tokenizer("测试文本", return_tensors="pt")  # 返回 PyTorch 张量格式

# 导出模型为 ONNX 格式
torch.onnx.export(
    model,  # 要导出的 PyTorch 模型
    (dummy["input_ids"], dummy["attention_mask"]),  # 模型输入的示例（元组形式）
    "csc.onnx",  # 输出的 ONNX 文件路径
    input_names=["input_ids", "attention_mask"],  # 输入张量的名称，用于在推理时引用
    output_names=["logits"],  # 输出张量的名称
    dynamic_axes={  # 定义动态维度，允许运行时改变这些维度的大小
        "input_ids": {0: "batch_size", 1: "seq_len"},  # 批次大小和序列长度可变
        "attention_mask": {0: "batch_size", 1: "seq_len"},  # 批次大小和序列长度可变
        "logits": {0: "batch_size", 1: "seq_len"},  # 输出的批次大小和序列长度可变
    },
    opset_version=14,  # 使用 ONNX opset 版本 14，确保算子兼容性
)
