import { QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App";
import { ViewLoadBoundary } from "./components/ViewLoadBoundary";
import { I18nProvider } from "./i18n";
import { appQueryClient } from "./lib/queryClient";
import "./styles.css";

const root = document.getElementById("root");

if (!root) {
  throw new Error("Application root element was not found.");
}

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={appQueryClient}>
      <I18nProvider>
        <ViewLoadBoundary>
          <App />
        </ViewLoadBoundary>
      </I18nProvider>
    </QueryClientProvider>
  </StrictMode>,
);
