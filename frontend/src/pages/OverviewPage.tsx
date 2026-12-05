import { Activity, BarChart3, Cpu, Database, Info, ListChecks, Target, TrendingUp } from "lucide-react";
import type { ReactNode } from "react";
import { api } from "../api/client";
import type { ModelInfo } from "../api/types";
import { useApi } from "../api/useApi";
import { RiskHistogram } from "../components/charts/RiskHistogram";
import { ApiErrorMessage, ApiView } from "../components/data/ApiView";
import { Alert } from "../components/ui/Alert";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { KpiTile, type KpiStatus } from "../components/ui/KpiTile";
import { PageHeader } from "../components/ui/PageHeader";
import { formatDecimal, formatInteger, formatInterval, formatPercent } from "../lib/format";

type Kpi = { label: string; hint: string; icon: typeof Database; value: (m: ModelInfo) => string; detail: (m: ModelInfo) => string };

/** Headline KPIs: Step 6 test results as returned by GET /api/model-info. */
const KPIS: Kpi[] = [
  {
    label: "Test records",
    hint: "Held-out customers, evaluated once in Step 6",
    icon: Database,
    value: (m) => formatInteger(m.test_metrics.n),
    detail: (m) => `${formatInteger(m.test_metrics.n_default)} defaulted (${formatPercent(m.test_metrics.n_default / m.test_metrics.n)})`,
  },
  {
    label: "ROC-AUC",
    hint: "Ranking quality (0.5 = random, 1 = perfect)",
    icon: TrendingUp,
    value: (m) => formatDecimal(m.test_metrics.metrics.roc_auc),
    detail: (m) => `95% CI ${formatInterval(...m.test_metrics.ci.roc_auc)}`,
  },
  {
    label: "PR-AUC",
    hint: "Precision-recall trade-off across thresholds",
    icon: Target,
    value: (m) => formatDecimal(m.test_metrics.metrics.pr_auc),
    detail: (m) => `95% CI ${formatInterval(...m.test_metrics.ci.pr_auc)}`,
  },
  {
    label: "KS statistic",
    hint: "Largest gap between defaulter and non-defaulter score curves",
    icon: Activity,
    value: (m) => formatDecimal(m.test_metrics.metrics.ks),
    detail: (m) => `95% CI ${formatInterval(...m.test_metrics.ci.ks)}`,
  },
  {
    label: "Brier score",
    hint: "Mean squared error of probabilities (lower is better)",
    icon: BarChart3,
    value: (m) => formatDecimal(m.test_metrics.metrics.brier, 4),
    detail: (m) => `95% CI ${formatInterval(...m.test_metrics.ci.brier, 4)}`,
  },
];

function InfoRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-[120px_minmax(0,1fr)] gap-3 py-2 text-sm">
      <dt className="text-fg-muted">{label}</dt>
      <dd className="min-w-0 break-words text-fg">{children}</dd>
    </div>
  );
}

function ModelDetails({ m }: { m: ModelInfo }) {
  return (
    <dl className="divide-y divide-border">
      <InfoRow label="Model">
        {m.name} <span className="text-fg-muted">v{m.version}</span>
      </InfoRow>
      <InfoRow label="Fingerprint">
        <code className="font-mono text-xs break-all" title="Full SHA-256 of the model file, verified at backend start-up">{m.model_sha256}</code>
      </InfoRow>
      <InfoRow label="Trees">
        {m.trees_used} used of {m.trees_stored} stored <span className="text-fg-muted">(early-stopping best iteration {m.training.best_iteration})</span>
      </InfoRow>
      <InfoRow label="Threshold">
        <code className="font-mono text-xs">{m.threshold_repr}</code> <Badge tone="primary">frozen</Badge>
        <p className="mt-0.5 text-xs text-fg-muted">Flag when probability ≥ threshold. {m.comparison_threshold} is shown elsewhere for comparison only.</p>
      </InfoRow>
      <InfoRow label="Inputs">
        {m.inputs.length} approved inputs ({m.engineered_features} engineered features). Not used: {m.excluded_from_inputs.join(", ")}.
      </InfoRow>
      <InfoRow label="Training">
        {formatInteger(m.training.rows_fit)} rows fit, {formatInteger(m.training.rows_validation)} validation rows
      </InfoRow>
      <InfoRow label="Validation">
        ROC-AUC {formatDecimal(m.validation_metrics.roc_auc)} · PR-AUC {formatDecimal(m.validation_metrics.pr_auc)}
      </InfoRow>
      <InfoRow label="Software">
        {Object.entries(m.versions).map(([k, v]) => `${k} ${v}`).join(" · ")}
      </InfoRow>
      <InfoRow label="Dataset">
        {m.dataset.name}, {m.dataset.creator}, {m.dataset.license}, doi:{m.dataset.doi}
      </InfoRow>
    </dl>
  );
}

export function OverviewPage() {
  const info = useApi((o) => api.modelInfo(o), "model-info");
  const viz = useApi((o) => api.visualization(o), "visualization");
  const kpiStatus: KpiStatus = info.status === "success" ? "ready" : info.status === "loading" ? "loading" : "error";

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={<Badge tone="primary">XGBoost · held-out test set</Badge>}
        title="Overview"
        description="How the trained XGBoost model performed on held-out customers it never saw during training, and what the model is (and is not)."
      />

      {info.status === "error" && (
        <Alert tone="danger" title="Could not load the headline metrics">
          <ApiErrorMessage error={info.error} />
          <Button variant="secondary" size="sm" className="mt-2" onClick={info.reload}>
            Try again
          </Button>
        </Alert>
      )}

      <section aria-label="Key performance indicators" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
        {KPIS.map(({ label, hint, icon: Icon, value, detail }) => (
          <KpiTile
            key={label}
            label={label}
            hint={hint}
            status={kpiStatus}
            value={info.data ? value(info.data) : undefined}
            detail={info.data ? detail(info.data) : undefined}
            icon={<Icon className="size-[18px]" aria-hidden />}
          />
        ))}
      </section>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-5">
        <Card className="xl:col-span-3">
          <CardHeader
            icon={<BarChart3 className="size-[18px]" aria-hidden />}
            title="Credit risk distribution"
            description="Predicted default probabilities for the held-out test customers, split by actual outcome."
          />
          <CardBody>
            <ApiView state={viz} what="the risk distribution" loadingLines={8}>
              {(d) => <RiskHistogram data={d} />}
            </ApiView>
          </CardBody>
        </Card>

        <Card className="xl:col-span-2">
          <CardHeader icon={<Cpu className="size-[18px]" aria-hidden />} title="Model information" description="Fingerprint, trees used, threshold and training data." />
          <CardBody className="pt-2">
            <ApiView state={info} what="model information" loadingLines={8}>
              {(m) => <ModelDetails m={m} />}
            </ApiView>
          </CardBody>
        </Card>
      </div>

      <Card>
        <CardHeader icon={<ListChecks className="size-[18px]" aria-hidden />} title="Known limitations" description="As recorded with the model (GET /api/model-info)." />
        <CardBody>
          <ApiView state={info} what="limitations" loadingLines={4}>
            {(m) => (
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-fg-muted marker:text-fg-subtle">
                {m.limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            )}
          </ApiView>
        </CardBody>
      </Card>

      <Card>
        <CardHeader icon={<Info className="size-[18px]" aria-hidden />} title="About this prototype" />
        <CardBody className="grid gap-4 md:grid-cols-2">
          <Alert tone="info" title="What CreditScope does">
            Scores one credit-card customer with a gradient-boosted tree model trained on six months of
            billing and repayment history, and explains each score with SHAP feature contributions.
          </Alert>
          <Alert tone="warning" title="What it is not">
            Not a credit score, not a lending decision and not validated for real-world use. The data are
            from Taiwan in 2005. SEX is not a model input, but that does not guarantee equal outcomes across
            groups; see Fairness &amp; Bias.
          </Alert>
        </CardBody>
      </Card>
    </div>
  );
}
