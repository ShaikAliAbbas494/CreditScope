import { X } from "lucide-react";
import { useEffect } from "react";
import { NavLink } from "react-router";
import { NAV_ITEMS } from "../../app/navigation";
import { cn } from "../../lib/cn";
import { APP_NAME, APP_VERSION } from "../../lib/constants";

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <img src="/favicon.svg" alt="" className="size-8" />
      <div className="leading-tight">
        <p className="text-[15px] font-semibold text-sidebar-fg-strong">{APP_NAME}</p>
        <p className="text-[11px] text-sidebar-fg">Explainable credit risk</p>
      </div>
    </div>
  );
}

function NavList({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <nav aria-label="Main" className="flex-1 overflow-y-auto px-3 py-4">
      <ul className="space-y-1">
        {NAV_ITEMS.map(({ path, label, icon: Icon }) => (
          <li key={path}>
            <NavLink
              to={path}
              end={path === "/"}
              onClick={onNavigate}
              className={({ isActive }) =>
                cn(
                  "group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors",
                  isActive
                    ? "bg-sidebar-active text-sidebar-fg-strong"
                    : "text-sidebar-fg hover:bg-sidebar-active/60 hover:text-sidebar-fg-strong",
                )
              }
            >
              {({ isActive }) => (
                <>
                  <Icon
                    className={cn("size-[18px]", isActive ? "text-[#7ee0c3]" : "text-sidebar-fg")}
                    aria-hidden
                  />
                  {label}
                </>
              )}
            </NavLink>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function SidebarFooter() {
  return (
    <div className="border-t border-sidebar-border px-5 py-4 text-[11px] leading-4 text-sidebar-fg">
      <p className="font-medium text-sidebar-fg-strong">Educational prototype</p>
      <p className="mt-0.5">Not for real lending decisions · v{APP_VERSION}</p>
    </div>
  );
}

/** Fixed sidebar on large screens. */
export function DesktopSidebar() {
  return (
    <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 flex-col border-r border-sidebar-border bg-sidebar lg:flex">
      <div className="flex h-16 items-center px-5">
        <Brand />
      </div>
      <NavList />
      <SidebarFooter />
    </aside>
  );
}

/** Slide-in drawer on small screens. Closes on Escape, on backdrop click and after navigation. */
export function MobileSidebar({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    document.addEventListener("keydown", onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
    };
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 lg:hidden">
      <div className="absolute inset-0 bg-black/50" aria-hidden onClick={onClose} />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Navigation"
        className="absolute inset-y-0 left-0 flex w-72 max-w-[85vw] flex-col bg-sidebar shadow-2xl"
      >
        <div className="flex h-16 items-center justify-between px-5">
          <Brand />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close navigation"
            className="rounded-lg p-1.5 text-sidebar-fg hover:bg-sidebar-active hover:text-sidebar-fg-strong"
          >
            <X className="size-5" aria-hidden />
          </button>
        </div>
        <NavList onNavigate={onClose} />
        <SidebarFooter />
      </aside>
    </div>
  );
}
