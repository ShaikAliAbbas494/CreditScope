import { FlaskConical } from "lucide-react";
import { DISCLAIMER } from "../../lib/constants";

/** Always visible on every page. It cannot be dismissed. */
export function DisclaimerBanner() {
  return (
    <div
      role="note"
      aria-label="Educational disclaimer"
      className="flex items-start gap-2.5 border-b border-warning/25 bg-warning-soft px-4 py-2.5 text-[13px] leading-5 text-fg sm:px-6 lg:px-8"
    >
      <FlaskConical className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
      <p>
        <span className="font-semibold">Not a lending decision.</span>{" "}
        <span className="text-fg-muted">{DISCLAIMER}</span>
      </p>
    </div>
  );
}
