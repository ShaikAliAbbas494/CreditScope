import { BookOpen, FileText, Images, ListOrdered } from "lucide-react";
import { useSearchParams } from "react-router";
import { api, figureUrl } from "../api/client";
import type { FigureListResponse, ReportListResponse } from "../api/types";
import { useApi } from "../api/useApi";
import { ApiView } from "../components/data/ApiView";
import { Badge } from "../components/ui/Badge";
import { Card, CardBody, CardHeader } from "../components/ui/Card";
import { PageHeader } from "../components/ui/PageHeader";
import { EmptyState } from "../components/ui/States";
import { cn } from "../lib/cn";
import { ReportMarkdown } from "./reports/ReportMarkdown";

function ReportViewer({ id, figures }: { id: string; figures: FigureListResponse | undefined }) {
  const report = useApi((o) => api.report(id, o), `report:${id}`);
  const names = new Set((figures?.figures ?? []).map((f) => f.name));
  return (
    <ApiView state={report} what="the report" loadingLines={12}>
      {(r) => <ReportMarkdown markdown={r.markdown} figureNames={names} />}
    </ApiView>
  );
}

function ReportList({ list, selected, onSelect }: { list: ReportListResponse; selected: string | null; onSelect: (id: string) => void }) {
  if (list.reports.length === 0) return <EmptyState title="No reports available" />;
  return (
    <nav aria-label="Reports">
      <ul className="space-y-1">
        {list.reports.map((r) => (
          <li key={r.id}>
            <button type="button" onClick={() => onSelect(r.id)} aria-current={selected === r.id ? "page" : undefined}
              className={cn("flex w-full items-start gap-2 rounded-lg px-3 py-2 text-left text-sm transition-colors", selected === r.id ? "bg-primary-soft text-primary" : "text-fg-muted hover:bg-surface-2 hover:text-fg")}>
              <FileText className="mt-0.5 size-4 shrink-0" aria-hidden />
              {r.title}
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function Gallery({ figures }: { figures: FigureListResponse }) {
  if (figures.figures.length === 0) return <EmptyState title="No figures available" />;
  return (
    <div className="space-y-2">
      <p className="text-sm text-fg-muted">{figures.figures.length} figures. Click a figure to open it full size.</p>
      <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {figures.figures.map((f) => (
          <li key={f.name}>
            <a href={figureUrl(f.name)} target="_blank" rel="noreferrer" className="group block overflow-hidden rounded-xl border border-border bg-surface hover:border-primary">
              <div className="flex h-48 items-center justify-center bg-white p-2">
                <img src={figureUrl(f.name)} alt={f.title} loading="lazy" className="max-h-full max-w-full object-contain" />
              </div>
              <div className="flex items-start justify-between gap-2 border-t border-border px-3 py-2">
                <span className="text-sm text-fg group-hover:text-primary">{f.title}</span>
                <Badge tone="neutral">Step {f.step}</Badge>
              </div>
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ReportsPage() {
  const list = useApi((o) => api.reports(o), "reports");
  const figures = useApi((o) => api.figures(o), "figures");
  const [params, setParams] = useSearchParams();
  const requested = params.get("report");
  const selected = list.data?.reports.some((r) => r.id === requested) ? requested : null;
  const title = list.data?.reports.find((r) => r.id === selected)?.title;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow={<Badge tone="neutral">Read-only</Badge>}
        title="Reports"
        description="The original Step 4-7 reports, the provenance notes and every existing chart, displayed exactly as they were written."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[300px_minmax(0,1fr)]">
        <Card className="lg:sticky lg:top-24 lg:self-start">
          <CardHeader icon={<ListOrdered className="size-[18px]" aria-hidden />} title="Documents" />
          <CardBody>
            <ApiView state={list} what="the report list">
              {(l) => <ReportList list={l} selected={selected} onSelect={(id) => setParams({ report: id })} />}
            </ApiView>
          </CardBody>
        </Card>

        <Card className="min-w-0">
          <CardHeader icon={<BookOpen className="size-[18px]" aria-hidden />} title={title ?? "Report viewer"} description={selected ? "Original Markdown, rendered read-only." : undefined} />
          <CardBody>
            {selected ? (
              <ReportViewer id={selected} figures={figures.data} />
            ) : (
              <EmptyState title="No report selected">Choose a document from the list to read it here.</EmptyState>
            )}
          </CardBody>
        </Card>
      </div>

      <Card>
        <CardHeader icon={<Images className="size-[18px]" aria-hidden />} title="Chart gallery" description="All existing figures from Steps 5-7, served unchanged by the API." />
        <CardBody>
          <ApiView state={figures} what="the figure list">{(f) => <Gallery figures={f} />}</ApiView>
        </CardBody>
      </Card>
    </div>
  );
}
