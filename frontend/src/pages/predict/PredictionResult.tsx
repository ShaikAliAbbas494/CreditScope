import { CircleCheck, Flag, ShieldCheck, TriangleAlert } from "lucide-react";
import type { ExampleCustomer, PredictionResponse } from "../../api/types";
import { ShapChart } from "../../components/charts/ShapChart";
import { Alert } from "../../components/ui/Alert";
import { formatDecimal, formatPercent, formatSigned } from "../../lib/format";

/** Probability on a 0-1 track with the frozen threshold marked. */
function ProbabilityMeter({ p, t }: { p: number; t: number }) {
  return (
    <div className="space-y-1" aria-hidden>
      <div className="relative h-2 rounded-full bg-surface-3">
        <div className="absolute inset-y-0 left-0 rounded-full bg-[var(--chart-raise)]" style={{ width: `${p * 100}%` }} />
        <div className="absolute -top-1 h-4 w-0.5 rounded bg-fg" style={{ left: `calc(${t * 100}% - 1px)` }} />
      </div>
      <div className="relative h-4 text-[10px] text-fg-subtle">
        <span className="absolute left-0">0</span>
        <span className="absolute -translate-x-1/2" style={{ left: `${t * 100}%` }}>
          threshold
        </span>
        <span className="absolute right-0">1</span>
      </div>
    </div>
  );
}

function ReasonList({ title, items, tone }: { title: string; items: PredictionResponse["raised"]; tone: "raise" | "lower" }) {
  return (
    <div>
      <h3 className="mb-1.5 text-sm font-medium text-fg">{title}</h3>
      {items.length === 0 ? (
        <p className="text-sm text-fg-muted">None above the listing cut-off.</p>
      ) : (
        <ul className="space-y-1.5">
          {items.map((c) => (
            <li key={c.feature} className="flex gap-2 text-sm text-fg-muted">
              <span className={`mt-1.5 size-2 shrink-0 rounded-full ${tone === "raise" ? "bg-[var(--chart-raise)]" : "bg-[var(--chart-lower)]"}`} aria-hidden />
              <span>{c.description}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

type Props = { result: PredictionResponse; stale: boolean; example?: ExampleCustomer };

export function PredictionResult({ result: r, stale, example }: Props) {
  const atThreshold = r.probability === r.threshold;
  return (
    <div className={stale ? "space-y-5 opacity-60" : "space-y-5"} aria-live="polite">
      {stale && (
        <Alert tone="warning" title="Inputs changed">
          This result belongs to the previous inputs. Click Predict Risk to update it.
        </Alert>
      )}

      <div className="space-y-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <p className="text-sm text-fg-muted">Predicted default probability</p>
            <p className="text-5xl font-semibold tracking-tight text-fg" data-testid="probability">
              {formatPercent(r.probability)}
            </p>
            <p className="mt-1 font-mono text-xs text-fg-subtle" title="Exact value returned by the API">
              {r.probability}
            </p>
          </div>
          <span
            data-testid="decision"
            className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-sm font-medium ${r.flagged ? "bg-danger-soft text-danger" : "bg-success-soft text-success"}`}
          >
            {r.flagged ? <Flag className="size-4" aria-hidden /> : <CircleCheck className="size-4" aria-hidden />}
            {r.flagged ? "Flagged for review" : "Not flagged"}
          </span>
        </div>
        <ProbabilityMeter p={r.probability} t={r.threshold} />
        <p className="text-xs leading-5 text-fg-muted">
          Frozen educational threshold <code className="font-mono">{String(r.threshold)}</code>: flagged when probability ≥ threshold.
          {atThreshold && " This probability equals the threshold exactly, so it is flagged."} Average customer (model base value):{" "}
          {formatPercent(r.base_value_probability)}.
        </p>
        {example && example.verified_probability === r.probability && !stale && (
          <p className="flex items-center gap-1.5 text-xs text-success">
            <ShieldCheck className="size-3.5" aria-hidden /> Matches the verified Step 5 probability for customer {example.id}.
          </p>
        )}
      </div>

      {r.warnings.length > 0 && (
        <Alert tone="warning" title="Outside the training data">
          <ul className="list-disc space-y-0.5 pl-4">
            {r.warnings.map((w) => (
              <li key={w.field}>{w.message}</li>
            ))}
          </ul>
        </Alert>
      )}

      <div className="space-y-4">
        <ReasonList title="Main reasons the estimate is higher" items={r.raised} tone="raise" />
        <ReasonList title="Main reasons the estimate is lower" items={r.lowered} tone="lower" />
      </div>

      <div>
        <h3 className="mb-2 text-sm font-medium text-fg">SHAP contributions</h3>
        <ShapChart contributions={r.contributions} />
        <p className="mt-2 text-xs text-fg-subtle">
          Base value {formatSigned(r.base_value_logodds)} log-odds + contributions = {formatSigned(r.logodds)} log-odds = {formatDecimal(r.probability, 4)} probability.
        </p>
      </div>

      <p className={`flex items-start gap-1.5 text-xs ${r.verification.passed ? "text-fg-muted" : "text-danger"}`}>
        {r.verification.passed ? <ShieldCheck className="mt-0.5 size-3.5 shrink-0 text-success" aria-hidden /> : <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />}
        <span>
          Explanation check {r.verification.passed ? "passed" : "FAILED"}: contributions add up to the prediction (error{" "}
          {r.verification.additivity_error_logodds.toExponential(1)} log-odds, tolerance {r.verification.tolerance_logodds}). Model{" "}
          <code className="font-mono">{r.model_sha256.slice(0, 12)}…</code>
        </span>
      </p>
      <p className="text-xs leading-5 text-fg-subtle">{r.disclaimer}</p>
    </div>
  );
}
