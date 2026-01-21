//! 中文拼写纠错服务主入口
//! 使用 Axum 框架构建 HTTP API 服务

mod handler;  // 导入请求处理模块，包含 API 路由处理函数
mod model;    // 导入模型模块，包含 ONNX 模型加载和推理逻辑
mod dto;      // 导入数据传输对象模块，定义请求和响应的数据结构

use axum::{Router, routing::post};  // 导入 Axum 路由器和 POST 路由宏

/// 异步主函数，使用 tokio 运行时
/// 程序入口点，负责配置路由和启动 HTTP 服务器
#[tokio::main]
async fn main() {
    // 创建 Axum 路由器，配置 API 路由
    let app = Router::new()
        // 注册 POST /csc/correct 路由，绑定到 handler 模块中的 correct_api 处理函数
        .route("/csc/correct", post(handler::correct_api));

    // 创建 TCP 监听器，绑定到所有网络接口的 8080 端口
    // 0.0.0.0 表示接受来自任何 IP 地址的连接
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080")
        .await  // 异步等待绑定完成
        .unwrap();  // 如果绑定失败则 panic

    // 启动 Axum HTTP 服务器，开始处理请求
    // 服务器将持续运行直到程序终止
    axum::serve(listener, app).await.unwrap();
}
