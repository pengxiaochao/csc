//! 数据传输对象（DTO）模块
//! 定义 API 请求和响应的数据结构

use serde::{Deserialize, Serialize};  // 导入序列化和反序列化 trait

/// 错误类型枚举
/// 用于标识纠错的错误类型
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case")]  // 序列化时使用蛇形命名
pub enum ErrorType {
    Punctuation,  // 标点符号错误
    Character,    // 中文字符错误（拼写错误）
    Number,       // 数字错误
    Letter,       // 英文字母错误
    Other,        // 其他类型
}

impl ErrorType {
    /// 根据字符内容判断错误类型
    pub fn from_chars(mistake: &str, right: &str) -> Self {
        // 优先根据原始错误字符判断类型
        let check_char = if !mistake.is_empty() {
            mistake.chars().next().unwrap()
        } else if !right.is_empty() {
            right.chars().next().unwrap()
        } else {
            return ErrorType::Other;
        };

        if Self::is_punctuation(check_char) {
            ErrorType::Punctuation
        } else if Self::is_chinese_char(check_char) {
            ErrorType::Character
        } else if check_char.is_ascii_digit() {
            ErrorType::Number
        } else if check_char.is_ascii_alphabetic() {
            ErrorType::Letter
        } else {
            ErrorType::Other
        }
    }

    /// 判断是否为标点符号（中英文标点）
    fn is_punctuation(c: char) -> bool {
        // 常见中文标点符号（使用字符数组避免引号问题）
        let chinese_punctuation: &[char] = &[
            '，', '。', '！', '？', '、', '；', '：',
            '\u{201C}', '\u{201D}',  // 中文双引号 ""
            '\u{2018}', '\u{2019}',  // 中文单引号 ''
            '【', '】', '（', '）', '《', '》',
            '「', '」', '『', '』', '—', '…', '·',
        ];
        // 常见英文标点符号
        let english_punctuation: &[char] = &[
            ',', '.', '!', '?', ';', ':', '\'', '"',
            '(', ')', '[', ']', '{', '}', '/', '<', '>',
            '-', '_', '=', '+', '*', '&', '^', '%', '$',
            '#', '@', '~', '`', '|', '\\',
        ];
        
        chinese_punctuation.contains(&c) || english_punctuation.contains(&c)
    }

    /// 判断是否为中文字符
    fn is_chinese_char(c: char) -> bool {
        // CJK 统一表意文字范围
        matches!(c, '\u{4E00}'..='\u{9FFF}' |
                    '\u{3400}'..='\u{4DBF}' |  // CJK 扩展 A
                    '\u{20000}'..='\u{2A6DF}' | // CJK 扩展 B
                    '\u{2A700}'..='\u{2B73F}' | // CJK 扩展 C
                    '\u{2B740}'..='\u{2B81F}' | // CJK 扩展 D
                    '\u{F900}'..='\u{FAFF}'     // CJK 兼容表意文字
        )
    }
}

/// 纠错请求结构体
/// 用于接收客户端发送的待纠错文本
#[derive(Deserialize)]  // 实现反序列化，用于从 JSON 解析请求体
pub struct CorrectReq {
    pub text: String,  // 待纠错的中文文本
}

/// 纠错详情结构体
/// 描述单个纠错位置的详细信息
#[derive(Serialize, Clone)]  // 实现序列化用于 JSON 响应，Clone 用于复制
pub struct CorrectionDetail {
    pub begin: usize,       // 错误在原文中的起始字符位置（从 0 开始）
    pub end: usize,         // 错误在原文中的结束字符位置（不包含）
    pub mistake: String,    // 原始的错误文本
    pub right: String,      // 纠正后的正确文本
    pub error_type: ErrorType,  // 错误类型
}

/// 纠错响应结构体
/// 返回给客户端的完整纠错结果
#[derive(Serialize)]  // 实现序列化，用于生成 JSON 响应
pub struct CorrectResp {
    pub result: String,  // 纠错后的完整文本
    pub corrections: Vec<CorrectionDetail>,  // 所有纠错详情的列表
}
