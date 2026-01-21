//! HTTP 请求处理模块
//! 包含 API 路由的处理函数

use axum::Json;  // 导入 Axum 的 JSON 提取器和响应类型
use crate::dto::*;  // 导入所有数据传输对象
use crate::model::correct;  // 导入模型纠错函数

/// 中文拼写纠错 API 处理函数
/// 
/// 接收包含待纠错文本的 JSON 请求，返回纠错结果
/// 
/// # 参数
/// - `req`: 从请求体解析的 CorrectReq 结构体
/// 
/// # 返回
/// - 包含纠错结果的 CorrectResp JSON 响应
pub async fn correct_api(
    Json(req): Json<CorrectReq>,  // 使用 Json 提取器自动解析请求体
) -> Json<CorrectResp> {
    // 调用模型进行文本纠错
    match correct(&req.text) {
        // 纠错成功：返回纠错后的文本和详细纠错信息
        Ok(correction_result) => Json(CorrectResp {
            result: correction_result.text,  // 纠错后的完整文本
            corrections: correction_result.corrections,  // 纠错详情列表
        }),
        // 纠错失败：返回原文本，纠错列表为空
        // 这样可以保证 API 始终返回有效响应，不会因模型错误导致请求失败
        Err(_) => Json(CorrectResp {
            result: req.text,  // 保持原始输入不变
            corrections: vec![],  // 空的纠错列表
        }),
    }
}
