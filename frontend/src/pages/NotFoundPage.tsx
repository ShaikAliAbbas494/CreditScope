import { Compass } from "lucide-react";
import { Link } from "react-router";
import { EmptyState } from "../components/ui/States";

export function NotFoundPage() {
  return (
    <div className="py-10">
      <h1 className="sr-only">Page not found</h1>
      <EmptyState
        icon={<Compass className="size-5" aria-hidden />}
        title="Page not found"
        action={
          <Link to="/" className="text-sm font-medium text-primary hover:underline">
            Go to the overview
          </Link>
        }
      >
        This address does not match any CreditScope page.
      </EmptyState>
    </div>
  );
}
