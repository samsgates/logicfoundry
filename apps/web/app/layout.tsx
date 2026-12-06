import "./style.css";
export const metadata = {
  title: "LogicFoundry · Workspace",
  description: "Build, test and deploy Logical Knowledge Models.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}
