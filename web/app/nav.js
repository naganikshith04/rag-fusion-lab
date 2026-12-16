"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

export default function Nav() {
  const path = usePathname();
  return (
    <header className="topbar">
      <Link href="/" className="brand">Rank Loom</Link>
      <nav aria-label="Primary">
        <Link href="/" aria-current={path === "/" ? "page" : undefined}>Search</Link>
        <Link href="/eval" aria-current={path === "/eval" ? "page" : undefined}>Eval notebook</Link>
      </nav>
    </header>
  );
}
