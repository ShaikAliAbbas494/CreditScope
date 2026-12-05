import { useCallback, useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router";
import { navItemForPath } from "../../app/navigation";
import { APP_NAME, DATASET_CREDIT } from "../../lib/constants";
import { DisclaimerBanner } from "./DisclaimerBanner";
import { DesktopSidebar, MobileSidebar } from "./Sidebar";
import { TopBar } from "./TopBar";

export function AppLayout() {
  const [menuOpen, setMenuOpen] = useState(false);
  const closeMenu = useCallback(() => setMenuOpen(false), []);
  const { pathname } = useLocation();

  useEffect(() => {
    const item = navItemForPath(pathname);
    document.title = item ? `${item.label} · ${APP_NAME}` : APP_NAME;
  }, [pathname]);

  return (
    <div className="min-h-dvh">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[60] focus:rounded-lg focus:bg-surface focus:px-4 focus:py-2 focus:shadow-card"
      >
        Skip to content
      </a>
      <DesktopSidebar />
      <MobileSidebar open={menuOpen} onClose={closeMenu} />
      <div className="flex min-h-dvh flex-col lg:pl-64">
        <TopBar onOpenMenu={() => setMenuOpen(true)} />
        <DisclaimerBanner />
        <main id="main" tabIndex={-1} className="flex-1 px-4 py-6 outline-none sm:px-6 lg:px-8 lg:py-8">
          <div className="mx-auto w-full max-w-7xl">
            <Outlet />
          </div>
        </main>
        <footer className="border-t border-border px-4 py-4 text-xs text-fg-subtle sm:px-6 lg:px-8">
          <div className="mx-auto max-w-7xl">{DATASET_CREDIT}</div>
        </footer>
      </div>
    </div>
  );
}
