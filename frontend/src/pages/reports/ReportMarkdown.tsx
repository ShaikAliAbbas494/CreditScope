import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { figureUrl } from "../../api/client";

/**
 * Renders an original report exactly as written. Safety:
 *  - raw HTML inside the Markdown is NOT rendered (no rehype-raw), so it shows as text;
 *  - react-markdown's default URL filter removes javascript: and similar links;
 *  - images are shown only when they name one of the allow-listed figures served by the API;
 *  - external links open in a new tab without access to this page; relative file links are shown as text.
 */
export function ReportMarkdown({ markdown, figureNames }: { markdown: string; figureNames: ReadonlySet<string> }) {
  const components: Components = {
    h1: (p) => <h1 className="mb-4 text-2xl font-semibold tracking-tight text-fg" {...strip(p)} />,
    h2: (p) => <h2 className="mt-8 mb-3 border-b border-border pb-1.5 text-lg font-semibold text-fg" {...strip(p)} />,
    h3: (p) => <h3 className="mt-6 mb-2 text-base font-semibold text-fg" {...strip(p)} />,
    h4: (p) => <h4 className="mt-4 mb-2 text-sm font-semibold text-fg" {...strip(p)} />,
    p: (p) => <p className="my-3 text-sm leading-6 text-fg-muted" {...strip(p)} />,
    ul: (p) => <ul className="my-3 list-disc space-y-1 pl-5 text-sm leading-6 text-fg-muted" {...strip(p)} />,
    ol: (p) => <ol className="my-3 list-decimal space-y-1 pl-5 text-sm leading-6 text-fg-muted" {...strip(p)} />,
    strong: (p) => <strong className="font-semibold text-fg" {...strip(p)} />,
    blockquote: (p) => <blockquote className="my-3 border-l-2 border-border-strong pl-4 text-sm text-fg-muted" {...strip(p)} />,
    hr: () => <hr className="my-6 border-border" />,
    code: ({ className, children }) => <code className={`rounded bg-surface-3 px-1 py-0.5 font-mono text-[0.85em] text-fg ${className ?? ""}`}>{children}</code>,
    pre: (p) => <pre className="my-3 overflow-x-auto rounded-xl bg-surface-2 p-3 text-xs [&_code]:bg-transparent [&_code]:p-0" {...strip(p)} />,
    table: (p) => (
      <div className="my-4 overflow-x-auto rounded-xl border border-border">
        <table className="w-full min-w-max border-collapse text-xs tabular-nums" {...strip(p)} />
      </div>
    ),
    thead: (p) => <thead className="bg-surface-2 text-fg-muted" {...strip(p)} />,
    th: ({ style, children }) => <th style={style} className="border-b border-border px-3 py-2 text-left font-medium">{children}</th>,
    td: ({ style, children }) => <td style={style} className="border-b border-border px-3 py-1.5 text-fg">{children}</td>,
    a: ({ href, children }) => {
      if (href && /^https?:\/\//i.test(href)) {
        return <a href={href} target="_blank" rel="noopener noreferrer" className="text-primary underline underline-offset-2">{children}</a>;
      }
      return <span className="text-fg">{children}</span>;
    },
    img: ({ src, alt }) => {
      const name = typeof src === "string" ? src.split("/").pop() ?? "" : "";
      if (!figureNames.has(name)) return <span className="text-xs text-fg-subtle">[figure not available: {alt}]</span>;
      return (
        <a href={figureUrl(name)} target="_blank" rel="noreferrer" className="my-4 block">
          <img src={figureUrl(name)} alt={alt ?? name} loading="lazy" className="mx-auto max-h-[560px] rounded-lg border border-border bg-white" />
        </a>
      );
    },
  };
  return (
    <article className="min-w-0" aria-label="Report content">
      <Markdown remarkPlugins={[remarkGfm]} components={components}>
        {markdown}
      </Markdown>
    </article>
  );
}

/** react-markdown passes a `node` prop that must not reach the DOM. */
function strip<T extends { node?: unknown }>(p: T): Omit<T, "node"> {
  const rest = { ...p };
  delete rest.node;
  return rest;
}

