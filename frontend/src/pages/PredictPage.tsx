import { CalendarClock, ChartColumn, Eraser, FileSpreadsheet, RefreshCw, ScanSearch, UserRound, Wallet } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, ApiError } from "../api/client";
import type { ExamplesResponse, FieldSpec, InputSchemaResponse, ModelInputName, PredictionResponse, SectionId } from "../api/types";
import { combineApi, useApi } from "../api/useApi";
import { ApiErrorMessage, ApiView } from "../components/data/ApiView";
import { Alert } from "../components/ui/Alert";
import { Button } from "../components/ui/Button";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { EmptyState, LoadingState } from "../components/ui/States";
import { cn } from "../lib/cn";
import { fromCustomerInput, toCustomerInput, trainingRangeNote, validateAll, validateField, type FormValues } from "./predict/fieldValidation";
import { PredictionResult } from "./predict/PredictionResult";

const SECTION_ICONS: Record<SectionId, ReactNode> = {
  profile: <UserRound className="size-[18px]" aria-hidden />,
  repayment: <CalendarClock className="size-[18px]" aria-hidden />,
  bill: <FileSpreadsheet className="size-[18px]" aria-hidden />,
  payment: <Wallet className="size-[18px]" aria-hidden />,
};

type Errors = Partial<Record<ModelInputName, string>>;

const inputClass =
  "h-10 w-full rounded-xl border bg-surface px-3 text-sm text-fg tabular-nums outline-none transition-colors focus:border-primary focus:ring-2 focus:ring-ring";

function Field({ spec, value, error, onChange }: { spec: FieldSpec; value: string; error?: string; onChange: (v: string) => void }) {
  const id = `field-${spec.name}`;
  const note = error ? null : trainingRangeNote(spec, value);
  const describedBy = [`${id}-help`, error && `${id}-error`, note && `${id}-note`].filter(Boolean).join(" ");
  return (
    <div>
      <label htmlFor={id} className="mb-1.5 flex items-baseline justify-between gap-2">
        <span className="text-sm font-medium text-fg">{spec.label}</span>{" "}
        <span className="font-mono text-[11px] text-fg-subtle">{spec.name}</span>
      </label>
      {spec.kind === "code" && spec.options ? (
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)} aria-invalid={!!error || undefined} aria-describedby={describedBy}
          className={cn(inputClass, error ? "border-danger" : "border-border-strong")}>
          <option value="">Select…</option>
          {spec.options.map((o) => (
            <option key={o.value} value={String(o.value)}>
              {o.label}
            </option>
          ))}
        </select>
      ) : (
        <div className="relative">
          {spec.unit && <span className="pointer-events-none absolute inset-y-0 left-3 flex items-center text-xs text-fg-subtle">{spec.unit}</span>}
          <input id={id} type="number" inputMode={spec.kind === "amount" ? "decimal" : "numeric"} step={spec.kind === "amount" ? "any" : 1}
            min={spec.min} max={spec.max} value={value} onChange={(e) => onChange(e.target.value)} aria-invalid={!!error || undefined} aria-describedby={describedBy}
            className={cn(inputClass, spec.unit && "pl-11", error ? "border-danger" : "border-border-strong")} />
        </div>
      )}
      <p id={`${id}-help`} className="mt-1 text-xs leading-4 text-fg-subtle">{spec.help}</p>
      {error && <p id={`${id}-error`} className="mt-1 text-xs font-medium text-danger">{error}</p>}
      {note && <p id={`${id}-note`} className="mt-1 text-xs text-warning">{note}</p>}
    </div>
  );
}

function PredictForm({ schema, examples }: { schema: InputSchemaResponse; examples: ExamplesResponse }) {
  const [values, setValues] = useState<FormValues>({});
  const [errors, setErrors] = useState<Errors>({});
  const [exampleId, setExampleId] = useState<string>(String(examples.customers[0]?.id ?? ""));
  const [loadedExample, setLoadedExample] = useState<number | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [resultValues, setResultValues] = useState<FormValues | null>(null);
  const [requestError, setRequestError] = useState<ApiError | null>(null);
  const [predicting, setPredicting] = useState(false);
  const controller = useRef<AbortController | null>(null);

  // Cancel an in-flight prediction when leaving the page.
  useEffect(() => () => controller.current?.abort(), []);

  const fields = schema.fields;
  const stale = result !== null && resultValues !== null && fields.some((f) => (values[f.name] ?? "") !== (resultValues[f.name] ?? ""));
  const example = examples.customers.find((c) => c.id === loadedExample);
  const unchangedExample = example && fields.every((f) => (values[f.name] ?? "") === String(example.inputs[f.name])) ? example : undefined;

  function setValue(name: ModelInputName, v: string) {
    setValues((s) => ({ ...s, [name]: v }));
    if (errors[name]) {
      const spec = fields.find((f) => f.name === name)!;
      setErrors((e) => ({ ...e, [name]: validateField(spec, v) ?? undefined }));
    }
  }

  function loadExample() {
    const c = examples.customers.find((x) => String(x.id) === exampleId);
    if (!c) return;
    setValues(fromCustomerInput(c.inputs));
    setErrors({});
    setRequestError(null);
    setLoadedExample(c.id);
  }

  function clearForm() {
    controller.current?.abort();
    setValues({});
    setErrors({});
    setResult(null);
    setResultValues(null);
    setRequestError(null);
    setLoadedExample(null);
    setPredicting(false);
  }

  async function predict() {
    const errs = validateAll(fields, values);
    setErrors(errs);
    setRequestError(null);
    if (Object.keys(errs).length > 0) {
      document.getElementById(`field-${Object.keys(errs)[0]}`)?.focus();
      return;
    }
    controller.current?.abort();
    const c = new AbortController();
    controller.current = c;
    setPredicting(true);
    const sent = { ...values };
    try {
      const r = await api.predict(toCustomerInput(fields, sent), c.signal);
      if (c.signal.aborted) return;
      setResult(r);
      setResultValues(sent);
    } catch (err) {
      if (c.signal.aborted) return;
      const e = err instanceof ApiError ? err : new ApiError("http", "Unexpected error.");
      if (e.kind === "aborted") return;
      if (e.kind === "validation") {
        const fe: Errors = {};
        for (const [k, msgs] of Object.entries(e.fieldErrors)) if (fields.some((f) => f.name === k)) fe[k as ModelInputName] = msgs.join(" ");
        setErrors(fe);
      }
      setRequestError(e);
    } finally {
      if (controller.current === c) setPredicting(false);
    }
  }

  const errorCount = Object.values(errors).filter(Boolean).length;

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_460px]">
      <form aria-label="Customer inputs" className="space-y-6" autoComplete="off" noValidate onSubmit={(e) => { e.preventDefault(); void predict(); }}>
        <Card>
          <CardBody className="flex flex-wrap items-end gap-3">
            <div className="min-w-56 flex-1">
              <label htmlFor="example-select" className="mb-1.5 block text-sm font-medium text-fg">Verified example customer</label>
              <select id="example-select" value={exampleId} onChange={(e) => setExampleId(e.target.value)} className={cn(inputClass, "border-border-strong")}>
                {examples.customers.map((c) => (
                  <option key={c.id} value={String(c.id)}>{c.label}</option>
                ))}
              </select>
            </div>
            <Button variant="secondary" onClick={loadExample}>Load example</Button>
            <Button variant="ghost" onClick={clearForm} icon={<Eraser className="size-4" aria-hidden />}>Clear</Button>
            <p className="w-full text-xs leading-5 text-fg-subtle">{examples.description}</p>
          </CardBody>
        </Card>

        {schema.sections.map((s) => (
          <Card key={s.id} aria-labelledby={`section-${s.id}`}>
            <CardHeader icon={SECTION_ICONS[s.id]} title={<span id={`section-${s.id}`}>{s.title}</span>} />
            <CardBody className="grid grid-cols-1 gap-x-4 gap-y-5 sm:grid-cols-2 2xl:grid-cols-3">
              {fields.filter((f) => f.section === s.id).map((f) => (
                <Field key={f.name} spec={f} value={values[f.name] ?? ""} error={errors[f.name]} onChange={(v) => setValue(f.name, v)} />
              ))}
            </CardBody>
          </Card>
        ))}

        <div className="flex flex-wrap items-center gap-3">
          <Button type="submit" size="lg" loading={predicting} icon={<ScanSearch className="size-4" aria-hidden />}>Predict Risk</Button>
          <p className="text-xs text-fg-subtle">{schema.note} Training ranges come from the {schema.training_rows.toLocaleString("en-US")} rows the model was fit on.</p>
        </div>
      </form>

      <div className="space-y-6 xl:sticky xl:top-24 xl:self-start">
        <Card aria-label="Prediction result">
          <CardHeader icon={<ChartColumn className="size-[18px]" aria-hidden />} title="Result" description="Probability, decision and explanation." />
          <CardBody>
            {errorCount > 0 && (
              <Alert tone="danger" title={`Please fix ${errorCount} input${errorCount === 1 ? "" : "s"}`} className="mb-4">
                {requestError?.kind === "validation" ? "The API rejected these values; see the highlighted fields." : "See the highlighted fields."}
              </Alert>
            )}
            {requestError && requestError.kind !== "validation" && (
              <Alert tone="danger" title="Prediction failed" className="mb-4">
                <ApiErrorMessage error={requestError} />
                {requestError.kind === "network" && (
                  <Button variant="secondary" size="sm" className="mt-3" icon={<RefreshCw className="size-4" aria-hidden />} onClick={() => void predict()}>
                    Try again
                  </Button>
                )}
              </Alert>
            )}
            {predicting && !result ? (
              <LoadingState label="Scoring customer…" lines={6} />
            ) : result ? (
              <PredictionResult result={result} stale={stale} example={unchangedExample} />
            ) : (
              <EmptyState title="No prediction yet">
                Load a verified example or fill in all 22 inputs, then click Predict Risk. You will see the model's default
                probability, whether it is flagged at the frozen threshold, a SHAP contribution chart and plain-language reasons.
              </EmptyState>
            )}
          </CardBody>
        </Card>
        <p className="px-1 text-xs leading-5 text-fg-subtle">
          Inputs stay in this browser tab and are sent only to the local API to compute the prediction. They are not saved or logged.
          SHAP values show how this model used each input for this customer; they are not causes.
        </p>
      </div>
    </div>
  );
}

export function PredictPage() {
  const schema = useApi((o) => api.inputSchema(o), "input-schema");
  const examples = useApi((o) => api.examples(o), "examples");
  const both = combineApi(schema, examples);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Risk Prediction"
        description="Enter the 22 approved model inputs for one customer. The trained XGBoost model returns a default probability, a decision at the frozen educational threshold, and a SHAP explanation."
      />
      <ApiView state={both} what="the input form" loadingLines={10}>
        {([s, e]) => <PredictForm schema={s} examples={e} />}
      </ApiView>
    </div>
  );
}
