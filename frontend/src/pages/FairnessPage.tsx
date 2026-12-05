import { BarChart3, Crosshair, GitCompareArrows, ListChecks, Table2, Users } from "lucide-react";
import { useState } from "react";
import { api, figureUrl } from "../api/client";
import type {
  AttributeModelResult,
  AttributeName,
  BootCi,
  DisparityName,
  FairnessMetrics,
  FairnessModelKey,
  GroupCalibration,
  GroupRow,
  RateName,
  ReferenceMeasure,
} from "../api/metricsTypes";
import { useApi } from "../api/useApi";
import { GroupIntervalChart } from "../components/charts/GroupIntervalChart";
import { ApiView } from "../components/data/ApiView";
import { Alert } from "../components/ui/Alert";
import { Badge } from "../components/ui/Badge";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { DataTable } from "../components/ui/DataTable";
import { PageHeader } from "../components/ui/PageHeader";
import { Tabs } from "../components/ui/Tabs";
import { cn } from "../lib/cn";
import { formatDecimal, formatInteger, formatInterval, formatSigned, isFiniteNumber, NOT_ESTIMABLE, type Maybe } from "../lib/format";

type ViewId = AttributeName | "SEX_x_AGE";

/** Context notes per attribute: approved Step 7 wording, not results. */
const VIEWS: Array<{ id: ViewId; label: string; note: string; figure: string }> = [
  {
    id: "SEX",
    label: "SEX",
    note:
      "SEX is not a model input: the model does not use SEX directly. Excluding SEX does not guarantee equal " +
      "outcomes across SEX groups, because other input features may be statistically associated with SEX.",
    figure: "step7_sex.png",
  },
  { id: "AGE", label: "AGE", note: "AGE is a model input. Groups: 21-29, 30-39, 40-49, 50+.", figure: "step7_age.png" },
  { id: "MARRIAGE", label: "MARRIAGE", note: "MARRIAGE is a model input. Code 0 has no documented meaning and is reported as 'undocumented'.", figure: "step7_marriage.png" },
  { id: "EDUCATION", label: "EDUCATION", note: "EDUCATION is a model input. Codes 0, 5 and 6 have no documented meaning and are grouped as 'undocumented'.", figure: "step7_education.png" },
  { id: "SEX_x_AGE", label: "SEX × AGE", note: "Intersectional view. Descriptive only: no gap tests between combined groups.", figure: "step7_group_calibration.png" },
];

const MODELS: Array<{ id: FairnessModelKey; label: string; tone: "primary" | "neutral" }> = [
  { id: "xgb", label: "XGBoost · frozen threshold", tone: "primary" },
  { id: "xgb_0.5", label: "XGBoost · 0.5 (comparison only)", tone: "neutral" },
  { id: "lr", label: "Logistic regression · its frozen threshold", tone: "neutral" },
];

const RATES: Array<{ id: RateName; label: string; help: string }> = [
  { id: "selection", label: "Flag rate", help: "Share of the group flagged" },
  { id: "tpr", label: "True positive rate", help: "Share of the group's defaulters who were flagged" },
  { id: "fpr", label: "False positive rate", help: "Share of the group's non-defaulters who were flagged" },
  { id: "ppv", label: "Precision (PPV)", help: "Share of flagged customers who defaulted" },
  { id: "npv", label: "NPV", help: "Share of not-flagged customers who did not default" },
  { id: "default_rate", label: "Observed default rate", help: "Share of the group who defaulted (does not depend on the model)" },
];

const DISPARITIES: Array<{ id: DisparityName; label: string; help: string }> = [
  { id: "demographic_parity_difference", label: "Demographic parity difference", help: "Highest minus lowest flag rate" },
  { id: "demographic_parity_ratio", label: "Demographic parity ratio", help: "Lowest flag rate divided by highest flag rate" },
  { id: "equal_opportunity_difference", label: "Equal opportunity difference", help: "Highest minus lowest true positive rate" },
  { id: "fpr_difference", label: "False positive rate difference", help: "Highest minus lowest false positive rate" },
  { id: "equalized_odds_difference", label: "Equalized odds difference", help: "Larger of the TPR and FPR differences" },
  { id: "ppv_difference", label: "Precision (PPV) difference", help: "Highest minus lowest precision" },
  { id: "npv_difference", label: "NPV difference", help: "Highest minus lowest NPV" },
];

const REFERENCE_MEASURES: Array<{ id: ReferenceMeasure; label: string; ratio?: boolean }> = [
  { id: "selection_diff", label: "Flag rate diff." },
  { id: "selection_ratio", label: "Flag rate ratio", ratio: true },
  { id: "tpr_diff", label: "TPR diff." },
  { id: "fpr_diff", label: "FPR diff." },
  { id: "ppv_diff", label: "PPV diff." },
  { id: "npv_diff", label: "NPV diff." },
];

const isSmall = (r: { reliability: string }) => r.reliability !== "reliable";

/** A value with its interval, or "n/e" with the recorded reason. */
function Est({ v, low, high, status, signed }: { v: Maybe; low?: Maybe; high?: Maybe; status?: string; signed?: boolean }) {
  if (!isFiniteNumber(v)) {
    return (
      <span className="text-fg-subtle" title={status}>
        {NOT_ESTIMABLE}
      </span>
    );
  }
  return (
    <span>
      <span className="font-medium text-fg">{signed ? formatSigned(v) : formatDecimal(v)}</span>
      {low !== undefined && <span className="ml-1 text-xs text-fg-muted">{formatInterval(low, high)}</span>}
    </span>
  );
}

function ReliabilityBadge({ r }: { r: { reliability: string } }) {
  return isSmall(r) ? <Badge tone="warning">small</Badge> : <Badge tone="neutral">reliable</Badge>;
}

function GroupTable({ rows, caption }: { rows: GroupRow[]; caption: string }) {
  return (
    <DataTable
      caption={caption}
      rows={rows}
      rowKey={(r) => r.group}
      columns={[
        { key: "g", header: "Group", render: (r) => <span className="font-medium">{r.group}</span> },
        { key: "n", header: "Customers", align: "right", render: (r) => formatInteger(r.n) },
        { key: "pos", header: "Defaulters", align: "right", render: (r) => formatInteger(r.pos) },
        { key: "rel", header: "Reliability", render: (r) => <ReliabilityBadge r={r} /> },
        ...RATES.map((rate) => ({
          key: rate.id,
          header: rate.label,
          align: "right" as const,
          render: (r: GroupRow) => <Est v={r[rate.id]} low={r[`${rate.id}_ci_low`]} high={r[`${rate.id}_ci_high`]} status={r[`${rate.id}_status`]} />,
        })),
      ]}
    />
  );
}

function bootFor(res: AttributeModelResult, id: DisparityName): BootCi | undefined {
  return res.boot?.headline[id];
}

function DisparityTable({ res }: { res: AttributeModelResult }) {
  const rows = DISPARITIES.map((d) => ({ d, s: res.summary_reliable[d.id] }));
  return (
    <div className="space-y-2">
      <DataTable
        caption="Disparity summary across reliable groups"
        rows={rows}
        rowKey={(r) => r.d.id}
        columns={[
          { key: "m", header: "Measure", render: (r) => <span title={r.d.help}>{r.d.label}<span className="block text-xs text-fg-subtle">{r.d.help}</span></span>, className: "whitespace-normal min-w-48" },
          {
            key: "v",
            header: "Value",
            align: "right",
            render: (r) => <Est v={"diff" in r.s ? r.s.diff : r.s.value} status={r.s.status} />,
          },
          {
            key: "ci",
            header: "95% CI",
            align: "right",
            render: (r) => {
              const b = bootFor(res, r.d.id);
              if (!b) return <span className="text-xs text-fg-subtle">not computed</span>;
              return b.status === "ok" ? formatInterval(b.ci[0], b.ci[1]) : <span className="text-fg-subtle" title={b.status}>{NOT_ESTIMABLE}</span>;
            },
          },
          {
            key: "g",
            header: "Highest / lowest group",
            render: (r) => ("max_group" in r.s && r.s.max_group ? `${r.s.max_group} / ${r.s.min_group}` : "—"),
          },
        ]}
      />
      <p className="text-xs leading-5 text-fg-subtle">
        Computed over groups marked reliable only. Intervals are bootstrap 95% intervals, unadjusted for multiple comparisons
        {res.boot ? "." : "; no intervals were computed for the 0.5 comparison threshold."}
      </p>
    </div>
  );
}

function ReferenceTable({ res }: { res: AttributeModelResult }) {
  if (res.reference.length === 0) return <p className="text-sm text-fg-muted">No comparison groups.</p>;
  return (
    <div className="space-y-2">
      <DataTable
        caption={`Each group compared with the reference group ${res.reference_group}`}
        rows={res.reference}
        rowKey={(r) => r.group}
        columns={[
          { key: "g", header: "Group", render: (r) => <span className="font-medium">{r.group}</span> },
          { key: "rel", header: "Reliability", render: (r) => <ReliabilityBadge r={r} /> },
          ...REFERENCE_MEASURES.map((m) => ({
            key: m.id,
            header: m.label,
            align: "right" as const,
            render: (r: (typeof res.reference)[number]) => {
              const b = res.boot?.reference[r.group]?.[m.id];
              const v = r[m.id];
              return (
                <span>
                  <span className="font-medium text-fg">{isFiniteNumber(v) ? (m.ratio ? formatDecimal(v) : formatSigned(v)) : <span className="text-fg-subtle" title={b?.status}>{NOT_ESTIMABLE}</span>}</span>
                  {b && isFiniteNumber(v) && <span className="ml-1 text-xs text-fg-muted">{b.status === "ok" ? formatInterval(b.ci[0], b.ci[1]) : NOT_ESTIMABLE}</span>}
                </span>
              );
            },
          })),
        ]}
      />
      <p className="text-xs leading-5 text-fg-subtle">
        Group minus reference group <strong>{res.reference_group}</strong> (ratio: group ÷ reference). An interval that excludes 0 (or 1 for
        the ratio) is an observed difference, not proof of discrimination; around 1 in 20 can exclude it by chance.
      </p>
    </div>
  );
}

function CalibrationByGroup({ rows }: { rows: GroupCalibration[] }) {
  return (
    <div className="space-y-4">
      <GroupIntervalChart
        label="Observed default rate with 95% interval and mean predicted probability, by group"
        valueName="Observed default rate"
        markerName="Mean predicted probability"
        rows={rows.map((r) => ({ group: r.group, value: r.observed_rate, low: r.observed_ci_low, high: r.observed_ci_high, marker: r.mean_predicted, small: isSmall(r) }))}
      />
      <DataTable
        caption="Calibration and AUC by group"
        rows={rows}
        rowKey={(r) => r.group}
        columns={[
          { key: "g", header: "Group", render: (r) => <span className="font-medium">{r.group}</span> },
          { key: "n", header: "Customers", align: "right", render: (r) => formatInteger(r.n) },
          { key: "rel", header: "Reliability", render: (r) => <ReliabilityBadge r={r} /> },
          { key: "o", header: "Observed rate", align: "right", render: (r) => <Est v={r.observed_rate} low={r.observed_ci_low} high={r.observed_ci_high} /> },
          { key: "p", header: "Mean predicted", align: "right", render: (r) => formatDecimal(r.mean_predicted) },
          { key: "d", header: "Predicted − observed", align: "right", render: (r) => formatSigned(r.predicted_minus_observed) },
          { key: "in", header: "Inside interval", render: (r) => (r.mean_predicted_inside_ci ? "Yes" : "No") },
          { key: "auc", header: "AUC", align: "right", render: (r) => <Est v={r.auc} low={r.auc_ci_low} high={r.auc_ci_high} status={r.auc_status} /> },
        ]}
      />
    </div>
  );
}

function RateSelector({ value, onChange }: { value: RateName; onChange: (r: RateName) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-2" role="radiogroup" aria-label="Rate shown in the chart">
      {RATES.map((r) => (
        <button key={r.id} type="button" role="radio" aria-checked={value === r.id} title={r.help} onClick={() => onChange(r.id)}
          className={cn("rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors", value === r.id ? "border-primary bg-primary-soft text-primary" : "border-border text-fg-muted hover:text-fg")}>
          {r.label}
        </button>
      ))}
    </div>
  );
}

function AttributeView({ f, view, model, rate, setRate }: { f: FairnessMetrics; view: (typeof VIEWS)[number]; model: FairnessModelKey; rate: RateName; setRate: (r: RateName) => void }) {
  const inter = view.id === "SEX_x_AGE";
  const attr = inter ? null : f.attributes[view.id as AttributeName];
  const table = inter ? f.intersectional_sex_x_age.table : attr![model].table;
  const calibration = inter ? f.intersectional_sex_x_age.calibration : model === "lr" ? attr!.calibration_lr : attr!.calibration_xgb;
  const rateInfo = RATES.find((r) => r.id === rate)!;
  const modelLabel = inter ? MODELS[0]!.label : MODELS.find((m) => m.id === model)!.label;

  return (
    <div className="space-y-6">
      <p className="text-sm text-fg-muted">{view.note}</p>

      <Card>
        <CardHeader icon={<Table2 className="size-[18px]" aria-hidden />} title={`Group metrics by ${view.label}`}
          description={`${modelLabel}. Rates per group with 95% Wilson intervals and reliability.`} />
        <CardBody>
          <GroupTable rows={table} caption={`Group metrics by ${view.label}`} />
          <p className="mt-2 text-xs text-fg-subtle">"{NOT_ESTIMABLE}" = not estimable (hover for the reason): too few customers in the denominator. It never means 0.</p>
        </CardBody>
      </Card>

      <Card>
        <CardHeader icon={<BarChart3 className="size-[18px]" aria-hidden />} title="Group comparison chart" description={`${rateInfo.label}: ${rateInfo.help.toLowerCase()}. Dot = estimate, line = 95% interval.`} />
        <CardBody className="space-y-4">
          <RateSelector value={rate} onChange={setRate} />
          <GroupIntervalChart
            label={`${rateInfo.label} by ${view.label} with 95% intervals`}
            valueName={rateInfo.label}
            rows={table.map((r) => ({ group: r.group, value: r[rate], low: r[`${rate}_ci_low`], high: r[`${rate}_ci_high`], status: r[`${rate}_status`], small: isSmall(r) }))}
          />
        </CardBody>
      </Card>

      {!inter && attr && (
        <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
          <Card>
            <CardHeader icon={<Users className="size-[18px]" aria-hidden />} title="Disparity summary"
              description="Demographic parity difference and ratio (lowest / highest flag rate), equal opportunity, equalized odds, PPV and NPV gaps." />
            <CardBody><DisparityTable res={attr[model]} /></CardBody>
          </Card>
          <Card>
            <CardHeader icon={<GitCompareArrows className="size-[18px]" aria-hidden />} title="Compared with the reference group" description="Pairwise differences: each group minus the reference group." />
            <CardBody><ReferenceTable res={attr[model]} /></CardBody>
          </Card>
        </div>
      )}

      <Card>
        <CardHeader icon={<Crosshair className="size-[18px]" aria-hidden />} title="Calibration and AUC by group"
          description={`Mean predicted vs observed default rate, and ranking quality within each group (${model === "lr" && !inter ? "logistic regression" : "XGBoost"}; does not depend on the threshold).`} />
        <CardBody><CalibrationByGroup rows={calibration} /></CardBody>
      </Card>

      <Card>
        <CardHeader icon={<BarChart3 className="size-[18px]" aria-hidden />} title="Original Step 7 chart" description="The figure saved with the Step 7 report, unchanged." />
        <CardBody>
          <a href={figureUrl(view.figure)} target="_blank" rel="noreferrer" className="block">
            <img src={figureUrl(view.figure)} alt={`Step 7 figure: ${inter ? "calibration by group" : `group metrics by ${view.label}`}`} loading="lazy" className="mx-auto max-h-[520px] rounded-lg border border-border bg-white" />
          </a>
        </CardBody>
      </Card>
    </div>
  );
}

function FairnessContent({ f }: { f: FairnessMetrics }) {
  const [active, setActive] = useState<ViewId>("SEX");
  const [model, setModel] = useState<FairnessModelKey>("xgb");
  const [rate, setRate] = useState<RateName>("selection");
  const view = VIEWS.find((v) => v.id === active) ?? VIEWS[0]!;
  const r = f.rules.reliable_if;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-sm font-medium text-fg">Model and threshold</span>
        <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Model and threshold">
          {MODELS.map((m) => (
            <button key={m.id} type="button" role="radio" aria-checked={model === m.id} onClick={() => setModel(m.id)} disabled={active === "SEX_x_AGE" && m.id !== "xgb"}
              className={cn("rounded-lg border px-3 py-1.5 text-sm font-medium transition-colors disabled:opacity-40", model === m.id ? "border-primary bg-primary-soft text-primary" : "border-border text-fg-muted hover:text-fg")}>
              {m.label}
            </button>
          ))}
        </div>
        <p className="w-full text-xs text-fg-subtle">
          XGBoost frozen threshold {String(f.thresholds.xgb_frozen)}; logistic regression {String(f.thresholds.lr_frozen)}; {f.thresholds.comparison_only} is for comparison only.
          Reliable groups: at least {r.n} customers, {r.defaulters} defaulters and {r.non_defaulters} non-defaulters.
          {active === "SEX_x_AGE" && " The SEX × AGE view was recorded for XGBoost at the frozen threshold only."}
        </p>
      </div>

      <Tabs label="Attribute" items={VIEWS.map((v) => ({ id: v.id, label: v.label }))} value={active} onChange={(id) => setActive(id as ViewId)}>
        <AttributeView f={f} view={view} model={active === "SEX_x_AGE" ? "xgb" : model} rate={rate} setRate={setRate} />
      </Tabs>

      <Card>
        <CardHeader icon={<ListChecks className="size-[18px]" aria-hidden />} title="Audit integrity checks" description={`Recorded by Step 7 (${f.generated_utc}). Input: ${f.input}.`} />
        <CardBody>
          <DataTable
            caption="Step 7 integrity checks"
            rows={f.integrity_checks}
            rowKey={(c) => c.check}
            columns={[
              { key: "c", header: "Check", render: (c) => <span className="whitespace-normal">{c.check}</span>, className: "min-w-72" },
              { key: "r", header: "Result", render: (c) => <Badge tone={c.result === "PASS" ? "success" : c.result === "INFO" ? "info" : "neutral"}>{c.result}</Badge> },
              { key: "d", header: "Detail", render: (c) => <span className="whitespace-normal text-fg-muted">{c.detail || "—"}</span>, className: "min-w-72" },
            ]}
          />
        </CardBody>
      </Card>
    </div>
  );
}

export function FairnessPage() {
  const fair = useApi((o) => api.fairness(o), "fairness");
  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={<Badge tone="primary">Step 7 · educational audit</Badge>}
        title="Fairness & Bias"
        description="Group-level outcomes of the XGBoost model on the held-out test predictions, at the frozen threshold, with 0.5 and logistic regression shown for context."
      />

      <Alert tone="warning" title="How to read this audit">
        Differences between groups are observed statistics, <strong>not proof of discrimination</strong>, and similar
        numbers are not proof of fairness. Confidence intervals are <strong>unadjusted</strong> for multiple
        comparisons. Groups with fewer than 100 customers, 30 defaulters or 30 non-defaulters are marked as small;
        values that cannot be estimated are shown as "n/e", never as 0. This is <strong>not a legal compliance
        certification</strong>. The model does not use SEX directly, but that does not guarantee equal outcomes.
      </Alert>

      <ApiView state={fair} what="the fairness audit" loadingLines={10}>
        {(f) => <FairnessContent f={f} />}
      </ApiView>
    </div>
  );
}
