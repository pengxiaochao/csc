//! ONNX 模型推理模块
//! 负责加载 BERT 模型和分词器，执行中文拼写纠错推理

use ort::session::Session;  // 导入 ONNX Runtime 会话，用于运行模型
use ort::value::Tensor;  // 导入张量类型，用于构建模型输入
use once_cell::sync::Lazy;  // 导入延迟初始化工具，用于单例模式
use std::sync::Mutex;  // 导入互斥锁，用于线程安全访问
use tokenizers::Tokenizer;  // 导入 HuggingFace 分词器
use crate::dto::{CorrectionDetail, ErrorType};  // 导入纠错详情结构体和错误类型枚举

/// 全局分词器实例（延迟初始化）
/// 使用 Lazy 确保只在首次访问时加载分词器文件
pub static TOKENIZER: Lazy<Tokenizer> = Lazy::new(|| {
    // 从 JSON 文件加载预训练的分词器配置
    Tokenizer::from_file("model/tokenizer.json").unwrap()
});

/// 全局 ONNX 推理会话实例（延迟初始化）
/// 使用 Mutex 包装确保多线程安全访问
/// 
/// 执行提供者优先级：
/// - macOS: CoreML (Apple Silicon GPU/NPU) > CPU
/// - Linux/Windows: CUDA (NVIDIA GPU) > CPU
pub static SESSION: Lazy<Mutex<Session>> = Lazy::new(|| {
    println!("🔍 正在检测可用的推理设备...");
    println!("   系统: {} / {}", std::env::consts::OS, std::env::consts::ARCH);
    
    let session: Session;
    let provider_name: &str;
    
    // macOS 上优先使用 CoreML（Apple Silicon）
    #[cfg(target_os = "macos")]
    {
        use ort::execution_providers::CoreMLExecutionProvider;
        
        println!("📍 检测到 macOS，尝试 CoreML...");
        
        // 尝试使用 CoreML 创建会话
        match Session::builder()
            .and_then(|b| b.with_execution_providers([
                CoreMLExecutionProvider::default().build()
            ]))
            .and_then(|b| b.commit_from_file("model/csc.onnx"))
        {
            Ok(s) => {
                // CoreML 会话创建成功
                // 注意：ort 会静默回退，我们通过检查操作系统来确定
                provider_name = "CoreML (Apple Silicon)";
                session = s;
                println!("✅ CoreML 会话创建成功");
            }
            Err(e) => {
                println!("⚠️  CoreML 创建失败: {}, 使用 CPU", e);
                provider_name = "CPU";
                session = Session::builder()
                    .unwrap()
                    .commit_from_file("model/csc.onnx")
                    .unwrap();
            }
        }
    }
    
    // 非 macOS 系统尝试 CUDA
    #[cfg(not(target_os = "macos"))]
    {
        use ort::execution_providers::CUDAExecutionProvider;
        
        println!("📍 尝试 CUDA (NVIDIA GPU)...");
        
        // 尝试使用 CUDA 创建会话
        match Session::builder()
            .and_then(|b| b.with_execution_providers([
                CUDAExecutionProvider::default()
                    .with_device_id(0)
                    .build()
            ]))
            .and_then(|b| b.commit_from_file("model/csc.onnx"))
        {
            Ok(s) => {
                // 需要验证 CUDA 是否真正可用
                // 检查环境变量或尝试简单推理来验证
                if std::env::var("CUDA_VISIBLE_DEVICES").is_ok() 
                    || std::path::Path::new("/usr/local/cuda").exists() 
                {
                    provider_name = "CUDA (NVIDIA GPU)";
                    println!("✅ CUDA 会话创建成功");
                } else {
                    provider_name = "CPU (CUDA 不可用)";
                    println!("⚠️  CUDA 库未检测到，实际使用 CPU");
                }
                session = s;
            }
            Err(e) => {
                println!("⚠️  CUDA 创建失败: {}, 使用 CPU", e);
                provider_name = "CPU";
                session = Session::builder()
                    .unwrap()
                    .commit_from_file("model/csc.onnx")
                    .unwrap();
            }
        }
    }
    
    // 打印最终使用的推理设备
    println!("═══════════════════════════════════════════════");
    println!("🚀 最终推理设备: {}", provider_name);
    println!("═══════════════════════════════════════════════");
    
    Mutex::new(session)
});

/// 纠错结果结构体
/// 包含纠错后的文本和所有纠错详情
pub struct CorrectionResult {
    pub text: String,  // 纠错后的完整文本
    pub corrections: Vec<CorrectionDetail>,  // 纠错详情列表
}

/// 执行中文拼写纠错
/// 
/// # 参数
/// - `text`: 待纠错的中文文本
/// 
/// # 返回
/// - `Ok(CorrectionResult)`: 纠错成功，包含结果和详情
/// - `Err`: 纠错过程中发生错误
pub fn correct(text: &str) -> anyhow::Result<CorrectionResult> {
    // 使用分词器对输入文本进行编码
    // 第二个参数 true 表示添加特殊 token（[CLS] 和 [SEP]）
    let encoding = TOKENIZER.encode(text, true).unwrap();

    // 将 token ID 转换为 i64 类型（ONNX 模型要求）
    let ids: Vec<i64> = encoding.get_ids().iter().map(|&v| v as i64).collect();
    // 获取注意力掩码并转换为 i64 类型
    let mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&v| v as i64).collect();
    // 获取序列长度
    let seq_len = ids.len();

    // 计算实际 token 数量（排除填充部分）
    // 注意力掩码为 1 的位置表示有效 token
    let actual_len = mask.iter().filter(|&&x| x == 1).count();

    // 创建输入 ID 张量，形状为 [batch_size=1, seq_len]
    let input_ids_tensor = Tensor::from_array(([1, seq_len], ids.clone()))?;
    // 创建注意力掩码张量，形状为 [batch_size=1, seq_len]
    let attention_tensor = Tensor::from_array(([1, seq_len], mask))?;

    // 构建模型输入，使用 ort 的 inputs! 宏
    let inputs = ort::inputs![
        "input_ids" => input_ids_tensor,  // 输入 token ID
        "attention_mask" => attention_tensor,  // 注意力掩码
    ];

    // 获取会话锁并运行模型推理
    let mut session = SESSION.lock().unwrap();
    let outputs = session.run(inputs)?;
    // 提取输出张量中的 logits 数据
    // logits 形状为 [batch_size, seq_len, vocab_size]
    let (shape, logits_data) = outputs["logits"].try_extract_tensor::<f32>()?;
    
    // 获取词表大小（vocab_size）
    let vocab_size = shape[2] as usize;

    // 初始化结果字符串
    let mut result = String::new();
    // 初始化纠错详情列表
    let mut corrections: Vec<CorrectionDetail> = Vec::new();
    // 字符位置计数器，用于记录纠错位置
    let mut char_idx = 0usize;
    
    // 遍历有效 token 位置
    // 跳过 [CLS]（位置 0）和 [SEP]（位置 actual_len-1），只处理实际文本 token
    for i in 1..actual_len - 1 {
        // 计算当前 token 在 logits 中的起始和结束索引
        let start = i * vocab_size;
        let end = start + vocab_size;
        // 获取当前 token 位置的所有词表概率分布
        let row = &logits_data[start..end];
        // 找出概率最大的 token ID（argmax 操作）
        let predicted_id = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())  // 比较概率值
            .unwrap()
            .0 as u32;  // 获取索引作为预测的 token ID
        
        // 获取原始输入的 token ID
        let original_id = ids[i] as u32;
        
        // 将预测的 token ID 转换回文本
        if let Some(token) = TOKENIZER.id_to_token(predicted_id) {
            // 处理子词 token（移除 ## 前缀）
            // BERT 分词器对非首字的子词会添加 ## 前缀
            let clean_token = if token.starts_with("##") {
                &token[2..]  // 移除前两个字符 "##"
            } else {
                &token
            };
            
            // 检查是否发生了纠错（预测 ID 与原始 ID 不同）
            if predicted_id != original_id {
                // 获取原始 token 的文本表示
                let original_token = TOKENIZER.id_to_token(original_id)
                    .map(|t| if t.starts_with("##") { t[2..].to_string() } else { t })
                    .unwrap_or_default();
                
                // 计算 token 的字符长度（用于中文多字节字符）
                let token_char_len = clean_token.chars().count();
                
                // 尝试合并连续的纠错
                // 如果上一个纠错的结束位置等于当前位置，则合并
                if let Some(last) = corrections.last_mut() {
                    if last.end == char_idx {
                        // 合并到上一个纠错记录
                        last.end = char_idx + token_char_len;  // 扩展结束位置
                        last.mistake.push_str(&original_token);  // 追加原始错误文本
                        last.right.push_str(clean_token);  // 追加正确文本
                        // 更新错误类型（基于合并后的内容重新判断）
                        last.error_type = ErrorType::from_chars(&last.mistake, &last.right);
                    } else {
                        // 创建新的纠错记录
                        let error_type = ErrorType::from_chars(&original_token, clean_token);
                        corrections.push(CorrectionDetail {
                            begin: char_idx,  // 纠错起始位置
                            end: char_idx + token_char_len,  // 纠错结束位置
                            mistake: original_token,  // 原始错误文本
                            right: clean_token.to_string(),  // 正确文本
                            error_type,  // 错误类型
                        });
                    }
                } else {
                    // 纠错列表为空，创建第一个纠错记录
                    let error_type = ErrorType::from_chars(&original_token, clean_token);
                    corrections.push(CorrectionDetail {
                        begin: char_idx,
                        end: char_idx + token_char_len,
                        mistake: original_token,
                        right: clean_token.to_string(),
                        error_type,  // 错误类型
                    });
                }
            }
            
            // 将纠正后的 token 追加到结果字符串
            result.push_str(clean_token);
            // 更新字符位置计数器
            char_idx += clean_token.chars().count();
        }
    }

    // 返回纠错结果
    Ok(CorrectionResult {
        text: result,  // 纠错后的完整文本
        corrections,   // 纠错详情列表
    })
}
