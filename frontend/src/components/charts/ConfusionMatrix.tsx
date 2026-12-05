import type { Confusion } from "../../api/metricsTypes";
import { formatInteger, formatPercent } from "../../lib/format";

/**
 * 2x2 confusion matrix as a semantic table. Cells hold recorded counts; the share of all
 * customers is shown under each count. No colour scale: the numbers carry the meaning.
 */
export function ConfusionMatrix({ c, caption }: { c: Confusion; caption: string }) {
  const total = c.tn + c.fp + c.fn + c.tp;
  const cell = (n: number, name: string, note: string, emphasis: boolean) => (
    <td className={`border border-border px-3 py-3 text-center ${emphasis ? "bg-surface-2" : ""}`}>
      <p className="text-lg font-semibold text-fg">{formatInteger(n)}</p>
      <p className="text-xs text-fg-muted">
        {name} · {formatPercent(n / total)}
      </p>
      <p className="text-[11px] text-fg-subtle">{note}</p>
    </td>
  );
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[300px] border-collapse text-sm tabular-nums">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr>
            <td />
            <th scope="col" className="px-3 pb-2 text-xs font-medium text-fg-muted">Predicted: not flagged</th>
            <th scope="col" className="px-3 pb-2 text-xs font-medium text-fg-muted">Predicted: flagged</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row" className="pr-3 text-right text-xs font-medium text-fg-muted">Actually did not default</th>
            {cell(c.tn, "TN", "correctly not flagged", true)}
            {cell(c.fp, "FP", "false alarm", false)}
          </tr>
          <tr>
            <th scope="row" className="pr-3 text-right text-xs font-medium text-fg-muted">Actually defaulted</th>
            {cell(c.fn, "FN", "missed defaulter", false)}
            {cell(c.tp, "TP", "correctly flagged", true)}
          </tr>
        </tbody>
      </table>
      <p className="mt-2 text-xs text-fg-subtle">{formatInteger(total)} test customers.</p>
    </div>
  );
}
