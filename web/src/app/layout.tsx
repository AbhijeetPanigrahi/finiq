import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Finiq — Graph-Aware Fraud Detection & AI Copilot",
  description:
    "Minimalist fraud triage queue, SHAP & entity-graph inspector, LangGraph investigation copilot, and model fairness audits.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="min-h-screen antialiased selection:bg-indigo-500/20">
        {children}
      </body>
    </html>
  );
}
