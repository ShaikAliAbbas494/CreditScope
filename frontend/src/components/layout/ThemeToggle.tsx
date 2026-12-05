import { Moon, Sun } from "lucide-react";
import { useTheme } from "../../lib/theme";
import { IconButton } from "../ui/Button";

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme();
  const next = theme === "dark" ? "light" : "dark";
  return (
    <IconButton label={`Switch to ${next} theme`} onClick={toggleTheme} aria-pressed={theme === "dark"}>
      {theme === "dark" ? <Sun className="size-[18px]" aria-hidden /> : <Moon className="size-[18px]" aria-hidden />}
    </IconButton>
  );
}
