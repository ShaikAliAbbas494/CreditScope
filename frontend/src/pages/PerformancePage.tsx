import { Grid2x2, LineChart, ListChecks, Scale3d, Target, TriangleAlert } from "lucide-react";
import { api } from "../api/client";
import type { MetricName, PerformanceMetrics, ThresholdResult } from "../api/metricsTypes";
import { useApi } from "../api/useApi";
import { CalibrationChart } from "../components/charts/CalibrationChart";
import { ConfusionMatrix } from "../components/charts/ConfusionMatrix";
import { CurveChart } from "../components/charts/CurveChart";
import { ApiView } from "../components/data/ApiView";
import { Alert } from "../components/ui/Alert";
import { Badge } from "../components/ui/Badge";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { DataTable } from "../components/ui/DataTable";
import { PageHeader } from "../components/ui/PageHeader";
import { formatDecimal, formatInteger, formatInterval, formatPercent, formatSigned } from "../lib/format";

const METRICS: Array<{ key: MetricName; label: string; better: "higher" | "lower"; digits: number }> = [
  { key: "roc_auc", label: "ROC-AUC", better: "higher", digits: 3 },
  { key: "pr_auc", label: "PR-AUC", better: "higher", digits: 3 },
  { key: "ks", label: "KS statistic", better: "higher", digits: 3 },
  { key: "brier", label: "Brier score", better: "lower", digits: 4 },
  { key: "log_loss", label: "Log loss", better: "lower", digits: 4 },
];

function MetricsTable({ m }: { m: PerformanceMetrics }) {
  const rows = METRICS.map((d) => ({ d, cmp: m.cmp_xgb.find((c) => c.metric === d.key)! }));
  return (
    <div className="space-y-3">
      <DataTable
        caption="Test metrics with 95% bootstrap confidence intervals"
        rows={rows}
        rowKey={(r) => r.d.key}
        columns={[
          { key: "m", header: "Metric", render: (r) => <span className="font-medium">{r.d.label}</span> },
          { key: "b", header: "Better", render: (r) => r.d.better },
          { key: "t", header: "XGBoost test", align: "right", render: (r) => <span className="font-semibold">{formatDecimal(m.xgb.metrics[r.d.key], r.d.digits)}</span> },
          { key: "tci", header: "95% CI", align: "right", render: (r) => formatInterval(...m.xgb.ci[r.d.key], r.d.digits) },
          { key: "v", header: "XGBoost validation", align: "right", render: (r) => formatDecimal(r.cmp.validation, r.d.digits) },
          { key: "vci", header: "Validation 95% CI", align: "right", render: (r) => formatInterval(r.cmp.val_ci_low, r.cmp.val_ci_high, r.d.digits) },
          { key: "in", header: "Test inside validation CI", render: (r) => (r.cmp.test_inside_val_ci ? "Yes" : r.cmp.test_worse ? "No (worse)" : "No (better)") },
          { key: "lr", header: "Logistic regression test", align: "right", render: (r) => `${formatDecimal(m.lr.metrics[r.d.key], r.d.digits)} ${formatInterval(...m.lr.ci[r.d.key], r.d.digits)}` },
        ]}
      />
      <p className="text-xs leading-5 text-fg-subtle">
        {formatInteger(m.n_test)} test customers, {formatInteger(m.n_test_pos)} defaulted ({formatPercent(m.test_rate)}). XGBoost minus logistic
        regression ROC-AUC: {formatSigned(m.auc_diff_test.diff, 4)}, 95% CI {formatInterval(...m.auc_diff_test.ci, 4)}. XGBoost uses {m.n_used} trees.
        Recorded {m.generated_utc}.
      </p>
    </div>
  );
}

function DecisionStats({ t }: { t: ThresholdResult }) {
  const items = [
    ["Precision", formatDecimal(t.precision)],
    ["Recall", formatDecimal(t.recall)],
    ["F1", formatDecimal(t.f1)],
    ["Flagged", `${t.flagged_pct.toFixed(1)}%`],
  ];
  return (
    <dl className="mb-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
      {items.map(([k, v]) => (
        <div key={k} className="rounded-xl bg-surface-2 px-3 py-2">
          <dt className="text-xs text-fg-muted">{k}</dt>
          <dd className="text-lg font-semibold text-fg">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Results({ m }: { m: PerformanceMetrics }) {
  const sel = m.xgb.thresholds.selected;
  const half = m.xgb.thresholds["0.5"];
  return (
    <>
      <Card>
        <CardHeader icon={<ListChecks className="size-[18px]" aria-hidden />} title="Test metrics" description="Validation vs test, with 95% bootstrap confidence intervals (2,000 resamples)." />
        <CardBody>
          <MetricsTable m={m} />
        </CardBody>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            icon={<Grid2x2 className="size-[18px]" aria-hidden />}
            title="Confusion matrix - frozen threshold"
            description={<>Educational threshold <code className="font-mono text-xs">{m.t_xgb_repr}</code>, selected on validation data in Step 4.</>}
            actions={<Badge tone="primary">used for decisions</Badge>}
          />
          <CardBody>
            <DecisionStats t={sel} />
            <ConfusionMatrix c={sel.confusion} caption={`XGBoost confusion matrix at threshold ${m.t_xgb_repr}`} />
          </CardBody>
        </Card>
        <Card>
          <CardHeader
            icon={<Grid2x2 className="size-[18px]" aria-hidden />}
            title="Confusion matrix - threshold 0.5"
            description="Shown for comparison only; never used for decisions."
            actions={<Badge tone="neutral">comparison only</Badge>}
          />
          <CardBody>
            <DecisionStats t={half} />
            <ConfusionMatrix c={half.confusion} caption="XGBoost confusion matrix at comparison threshold 0.5" />
          </CardBody>
        </Card>
      </div>

      <Card>
        <CardHeader icon={<Target className="size-[18px]" aria-hidden />} title="Other thresholds (context only)" description="Recorded in Step 6 to show the trade-off. None of these was used to choose anything." />
        <CardBody>
          <DataTable
            caption="XGBoost decisions at context thresholds"
            rows={m.xgb_context}
            rowKey={(r) => String(r.threshold)}
            columns={[
              { key: "t", header: "Threshold", render: (r) => r.threshold },
              { key: "p", header: "Precision", align: "right", render: (r) => formatDecimal(r.precision) },
              { key: "r", header: "Recall", align: "right", render: (r) => formatDecimal(r.recall) },
              { key: "f", header: "F1", align: "right", render: (r) => formatDecimal(r.f1) },
              { key: "fl", header: "Flagged", align: "right", render: (r) => `${r.flagged_pct.toFixed(1)}%` },
              { key: "c", header: "TP / FP / FN / TN", align: "right", render: (r) => `${formatInteger(r.confusion.tp)} / ${formatInteger(r.confusion.fp)} / ${formatInteger(r.confusion.fn)} / ${formatInteger(r.confusion.tn)}` },
            ]}
          />
          <p className="mt-2 text-xs text-fg-subtle">
            Logistic regression at its own frozen threshold {m.t_lr_repr}: precision {formatDecimal(m.lr.thresholds.selected.precision)}, recall{" "}
            {formatDecimal(m.lr.thresholds.selected.recall)}, flagged {m.lr.thresholds.selected.flagged_pct.toFixed(1)}%.
          </p>
        </CardBody>
      </Card>
    </>
  );
}

function Calibration({ m }: { m: PerformanceMetrics }) {
  const c = m.cal_xgb;
  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_260px]">
      <CalibrationChart cal={c} />
      <dl className="space-y-3 text-sm">
        {[
          ["Expected calibration error", formatDecimal(c.ece, 4)],
          ["Bins inside their 95% interval", `${c.bins_inside_ci} of ${c.n_bins}`],
          ["Largest bin gap", formatDecimal(c.max_gap, 4)],
          ["Calibration slope", formatDecimal(c.slope)],
          ["Calibration intercept", formatSigned(c.intercept)],
          ["Calibration-in-the-large", formatSigned(c.calibration_in_the_large, 4)],
        ].map(([k, v]) => (
          <div key={k} className="flex justify-between gap-3 border-b border-border pb-2">
            <dt className="text-fg-muted">{k}</dt>
            <dd className="font-medium tabular-nums text-fg">{v}</dd>
          </div>
        ))}
        <p className="text-xs leading-5 text-fg-subtle">Descriptive evidence about calibration on this dataset only, not a guarantee.</p>
      </dl>
    </div>
  );
}

function ErrorAnalysis({ m, limitations }: { m: PerformanceMetrics; limitations?: string[] }) {
  return (
    <div className="space-y-4">
      <DataTable
        caption="Error analysis by September repayment status"
        rows={m.error_analysis}
        rowKey={(r) => r["PAY_0 group"]}
        columns={[
          { key: "g", header: "PAY_0 group", render: (r) => r["PAY_0 group"] },
          { key: "n", header: "Customers", align: "right", render: (r) => formatInteger(r.rows) },
          { key: "d", header: "Defaulters", align: "right", render: (r) => formatInteger(r.defaults) },
          { key: "dr", header: "Default rate", align: "right", render: (r) => formatPercent(r.default_rate) },
          { key: "mp", header: "Mean predicted", align: "right", render: (r) => formatPercent(r.mean_predicted) },
          { key: "f", header: "Flagged", align: "right", render: (r) => `${r.flagged_pct.toFixed(1)}%` },
          { key: "r", header: "Recall", align: "right", render: (r) => formatDecimal(r.recall) },
          { key: "m", header: "Missed defaulters", align: "right", render: (r) => formatInteger(r.missed_defaulters) },
          { key: "fa", header: "False-alarm rate", align: "right", render: (r) => formatDecimal(r.false_alarm_rate) },
        ]}
      />
      <p className="text-xs text-fg-subtle">Descriptive only. Codes -2 and 0 have no documented meaning in the dataset.</p>
      {limitations && (
        <Alert tone="warning" title="Limitations">
          <ul className="list-disc space-y-1 pl-4">
            {limitations.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </Alert>
      )}
    </div>
  );
}

export function PerformancePage() {
  const perf = useApi((o) => api.performance(o), "performance");
  const viz = useApi((o) => api.visualization(o), "visualization");
  const info = useApi((o) => api.modelInfo(o), "model-info");

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={<Badge tone="primary">Step 6 · one-time test evaluation</Badge>}
        title="Model Performance"
        description="Results recorded when the held-out test set was evaluated exactly once. Nothing on this page is recomputed or tuned; it displays the recorded results."
      />

      <ApiView state={perf} what="test metrics" loadingLines={8} className="space-y-6">
        {(m) => <Results m={m} />}
      </ApiView>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader icon={<LineChart className="size-[18px]" aria-hidden />} title="ROC curve" description="XGBoost vs logistic regression, with both operating points marked." />
          <CardBody>
            <ApiView state={viz} what="the ROC curve" loadingLines={8}>{(d) => <CurveChart data={d} kind="roc" />}</ApiView>
          </CardBody>
        </Card>
        <Card>
          <CardHeader icon={<Target className="size-[18px]" aria-hidden />} title="Precision-recall curve" description="The share of defaulters is the no-skill reference line." />
          <CardBody>
            <ApiView state={viz} what="the precision-recall curve" loadingLines={8}>{(d) => <CurveChart data={d} kind="pr" />}</ApiView>
          </CardBody>
        </Card>
      </div>

      <Card>
        <CardHeader icon={<Scale3d className="size-[18px]" aria-hidden />} title="Calibration" description="Mean predicted probability vs observed default rate in 10 equal-count bins, with 95% Wilson intervals." />
        <CardBody>
          <ApiView state={perf} what="calibration" loadingLines={8}>{(m) => <Calibration m={m} />}</ApiView>
        </CardBody>
      </Card>

      <Card>
        <CardHeader icon={<TriangleAlert className="size-[18px]" aria-hidden />} title="Error analysis and limitations" description="Where the model misses defaulters, by September repayment status (PAY_0)." />
        <CardBody>
          <ApiView state={perf} what="error analysis" loadingLines={6}>{(m) => <ErrorAnalysis m={m} limitations={info.data?.limitations} />}</ApiView>
        </CardBody>
      </Card>
    </div>
  );
}
