import "./globals.css";
import Nav from "./nav.js";

export const metadata = {
  title: "Rank Loom - rag-fusion-lab",
  description: "Single-query vs multi-query retrieval, measured.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        <Nav />
        <main className="wrap">{children}</main>
      </body>
    </html>
  );
}
