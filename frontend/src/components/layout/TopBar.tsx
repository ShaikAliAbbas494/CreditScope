import { Menu } from "lucide-react";
import { useLocation } from "react-router";
import { navItemForPath } from "../../app/navigation";
import { APP_NAME } from "../../lib/constants";
import { IconButton } from "../ui/Button";
import { ThemeToggle } from "./ThemeToggle";

export function TopBar({ onOpenMenu }: { onOpenMenu: () => void }) {
  const { pathname } = useLocation();
  const item = navItemForPath(pathname);
  return (
    <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-border bg-surface/85 px-4 backdrop-blur sm:px-6 lg:px-8">
      <IconButton label="Open navigation" onClick={onOpenMenu} className="lg:hidden">
        <Menu className="size-5" aria-hidden />
      </IconButton>
      <div className="min-w-0 flex-1">
        <p className="truncate text-[15px] font-semibold text-fg">{item?.label ?? APP_NAME}</p>
        {item && <p className="hidden truncate text-xs text-fg-muted sm:block">{item.description}</p>}
      </div>
      <ThemeToggle />
    </header>
  );
}
