# 本地配置指南

本文件说明 `local_settings.json` 中各配置项的用途和使用方法。

## 快速开始

1. 复制 `local_settings.example.json` 为 `local_settings.json`
2. 填入您的 API Key
3. 重启服务使配置生效

## 配置优先级

```
环境变量 > local_settings.json > 代码默认值
```

## 配置项说明

### LLM_PROVIDER

- **类型**: string
- **默认值**: `"deepseek"`
- **可选值**: `deepseek`, `qwen`
- **说明**: 首选 LLM 提供商。当首选提供商不可用时，系统会自动尝试备选提供商。
- **环境变量**: `MY_TRAFFIC_LLM_PROVIDER`

---

### DeepSeek 配置

#### DEEPSEEK_API_KEY

- **类型**: string
- **默认值**: 空
- **说明**: DeepSeek API 密钥。可在 [DeepSeek 官网](https://platform.deepseek.com/) 获取。
- **环境变量**: `MY_TRAFFIC_DEEPSEEK_API_KEY`
- **安全提示**: 此文件已被 `.gitignore` 忽略，请勿将真实密钥提交到版本库。

#### DEEPSEEK_MODEL

- **类型**: string
- **默认值**: `"deepseek-v4-pro"`
- **说明**: DeepSeek 模型标识符。
- **环境变量**: `MY_TRAFFIC_DEEPSEEK_MODEL`

#### DEEPSEEK_API_URL

- **类型**: string
- **默认值**: `"https://api.deepseek.com/chat/completions"`
- **说明**: DeepSeek API 端点地址。
- **环境变量**: `MY_TRAFFIC_DEEPSEEK_API_URL`

#### DEEPSEEK_TIMEOUT_SECONDS

- **类型**: string (数字)
- **默认值**: `"30"`
- **说明**: DeepSeek API 请求超时时间（秒）。最小值为 5 秒。
- **环境变量**: `MY_TRAFFIC_DEEPSEEK_TIMEOUT_SECONDS`

---

### 通义千问配置

#### QWEN_API_KEY

- **类型**: string
- **默认值**: 空
- **说明**: 通义千问 API 密钥。可在 [阿里云百炼平台](https://dashscope.aliyun.com/) 获取。
- **环境变量**: `MY_TRAFFIC_QWEN_API_KEY`

#### QWEN_MODEL

- **类型**: string
- **默认值**: `"qwen-plus"`
- **说明**: 通义千问模型标识符。
- **环境变量**: `MY_TRAFFIC_QWEN_MODEL`

#### QWEN_API_URL

- **类型**: string
- **默认值**: `"https://dashscope.aliyun.com/compatible-mode/v1/chat/completions"`
- **说明**: 通义千问 API 端点地址。
- **环境变量**: `MY_TRAFFIC_QWEN_API_URL`

#### QWEN_TIMEOUT_SECONDS

- **类型**: string (数字)
- **默认值**: `"30"`
- **说明**: 通义千问 API 请求超时时间（秒）。最小值为 5 秒。
- **环境变量**: `MY_TRAFFIC_QWEN_TIMEOUT_SECONDS`

---

### 其他配置

#### MY_TRAFFIC_CORS_ORIGINS

- **类型**: string
- **默认值**: 开发环境地址列表
- **说明**: 允许的 CORS 来源，多个来源用逗号分隔。设置为 `"*"` 允许所有来源。
- **环境变量**: `MY_TRAFFIC_CORS_ORIGINS`
- **示例**: `"http://localhost:5173,http://localhost:4173"`

#### MY_TRAFFIC_RATE_LIMIT_DISABLED

- **类型**: boolean (字符串)
- **默认值**: `"false"`
- **说明**: 设置为 `"true"` 禁用速率限制（仅用于测试环境）。
- **环境变量**: `MY_TRAFFIC_RATE_LIMIT_DISABLED`

---

## 示例配置

```json
{
  "LLM_PROVIDER": "deepseek",
  "DEEPSEEK_API_KEY": "sk-your-api-key-here",
  "DEEPSEEK_MODEL": "deepseek-v4-pro",
  "DEEPSEEK_API_URL": "https://api.deepseek.com/chat/completions",
  "DEEPSEEK_TIMEOUT_SECONDS": "30",
  "QWEN_API_KEY": "",
  "QWEN_MODEL": "qwen-plus",
  "QWEN_API_URL": "https://dashscope.aliyun.com/compatible-mode/v1/chat/completions",
  "QWEN_TIMEOUT_SECONDS": "30"
}
```

## 故障排除

### API Key 无效

- 检查 API Key 是否正确复制（注意首尾空格）
- 确认 API Key 是否已激活或过期
- 查看启动日志中的密钥格式校验信息

### 请求超时

- 增加 `*_TIMEOUT_SECONDS` 的值
- 检查网络连接
- 确认 API 端点是否可达

### CORS 错误

- 确保前端地址已添加到 `MY_TRAFFIC_CORS_ORIGINS`
- 检查协议（http/https）和端口是否匹配
