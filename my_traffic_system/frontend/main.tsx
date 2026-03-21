import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import "./index.css"; // This file should include TailwindCSS directives such as @tailwind base/components/utilities.

const rootElement = document.getElementById("root");

if (!rootElement) {
  throw new Error("Root element '#root' was not found.");
}

ReactDOM.createRoot(rootElement).render(
  <App />,
);
