/**
 * @file 应用入口文件
 *
 * 负责将根组件 App 挂载到 HTML 页面中的 #root DOM 节点。
 * 同时引入全局 CSS 样式（包含 TailwindCSS 指令）。
 */

import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import "./index.css"; // 引入全局样式文件，应包含 TailwindCSS 的 @tailwind base/components/utilities 指令

/** 获取页面中的根挂载元素 */
const rootElement = document.getElementById("root");

/** 若根元素不存在则抛出错误，防止后续渲染失败 */
if (!rootElement) {
  throw new Error("Root element '#root' was not found.");
}

/** 使用 React 18 的 createRoot API 创建根渲染实例并挂载 App 组件 */
ReactDOM.createRoot(rootElement).render(
  <App />,
);
